#include <filesystem>
#include <algorithm>
#include <cstdio>
#include <vector>
#include <png.h>
#include <dlfcn.h>
#include <cfloat>

#define TINYGLTF_IMPLEMENTATION
#define TINYGLTF_NO_STB_IMAGE_WRITE
#define STB_IMAGE_IMPLEMENTATION
#include <../tinygltf/tiny_gltf.h>
#define GLM_FORCE_SWIZZLE
#include <glm/gtc/quaternion.hpp>
#include <glm/glm.hpp>
using namespace glm;
struct samplerCube {};

// CPU equivalents of the resources used by the default DamagedHelmet scene.
struct PreviewTexture {
    const tinygltf::Image* image = nullptr;
};

inline vec4 samplePreview(PreviewTexture s, vec2 uv) {
    if (!s.image) {
        // Split-sum environment BRDF fit (Lazarov), with flipped LUT Y.
        vec4 r = (1.f - uv.y) * vec4(-1, -.0275, -.572, .022) + vec4(1, .0425, 1.04, -.04);
        float a = std::min(r.x * r.x, std::exp2(-9.28f * uv.x)) * r.x + r.y;
        return vec4(-1.04f * a + r.z, 1.04f * a + r.w, 0, 1);
    }
    const auto& im = *s.image;
    vec2 p = fract(uv) * vec2(im.width, im.height) - .5f;
    ivec2 base(floor(p));
    auto fetch = [&](int dx, int dy) {
        int x = (base.x + dx + im.width) % im.width;
        int y = (base.y + dy + im.height) % im.height;
        auto bytes = im.image.data() + (y * im.width + x) * im.component;
        return vec4(bytes[0], bytes[1], bytes[2], im.component == 4 ? bytes[3] : 255) / 255.f;
    };
    vec2 f = fract(p);
    return mix(mix(fetch(0,0), fetch(1,0), f.x), mix(fetch(0,1), fetch(1,1), f.x), f.y);
}

// Papermill is a little-endian KTX1 RGBA16F cubemap. Use its mip chain
// as an approximation to Vulkan's filtered specular and irradiance maps.
struct PreviewEnvironment {
    std::vector<std::vector<vec4>> levels;
    void load(const std::filesystem::path& file) {
        std::ifstream stream(file, std::ios::binary);
        uint32_t h[16]{};
        if (!stream.read(reinterpret_cast<char*>(h), sizeof h) || h[7] != 0x881a ||
            h[9] != 512 || h[10] != 512 || h[13] != 6 || h[14] != 10)
            throw std::runtime_error("Expected Papermill RGBA16F cubemap");
        stream.seekg(h[15], std::ios::cur);
        for (unsigned size = h[9]; size; size /= 2) {
            uint32_t bytes;
            if (!stream.read(reinterpret_cast<char*>(&bytes), 4) || bytes != size * size * 8)
                throw std::runtime_error("Invalid KTX face size");
            std::vector<uvec2> packed(6 * size * size);
            if (!stream.read(reinterpret_cast<char*>(packed.data()), 6 * bytes))
                throw std::runtime_error("Incomplete KTX mip");
            levels.emplace_back();
            levels.back().reserve(packed.size());
            for (auto v : packed)
                levels.back().emplace_back(unpackHalf2x16(v.x), unpackHalf2x16(v.y));
        }
    }
    vec4 sample(vec3 d, float lod) const {
        vec3 a = abs(d);
        int axis = a.x >= a.y && a.x >= a.z ? 0 : a.y >= a.z ? 1 : 2;
        int face = 2 * axis + (d[axis] < 0);
        vec2 coords[] = {{-d.z,-d.y},{d.z,-d.y},{d.x,d.z},{d.x,-d.z},{d.x,-d.y},{-d.x,-d.y}};
        vec2 uv = coords[face] * (.5f / a[axis]) + .5f;
        auto level = [&](int i) {
            int size = 512 >> i;
            vec2 p = uv * float(size) - .5f;
            ivec2 base(floor(p));
            auto fetch = [&](int x, int y) {
                ivec2 q = clamp(base + ivec2(x,y), ivec2(0), ivec2(size-1));
                return levels[i][(face * size + q.y) * size + q.x];
            };
            vec2 f = fract(p);
            return mix(mix(fetch(0,0), fetch(1,0), f.x), mix(fetch(0,1), fetch(1,1), f.x), f.y);
        };
        lod = clamp(lod, 0.f, 9.f);
        return mix(level(int(lod)), level(std::min(9, int(lod)+1)), fract(lod));
    }
} environment;

inline vec4 samplePreview(samplerCube, vec3 n) { return environment.sample(n, 8.f); }
inline vec4 samplePreview(samplerCube, vec3 d, float lod) { return environment.sample(d, lod); }

struct PreviewVertex { vec3 pos, normal; vec2 uv, screen; };
struct PreviewFragment { int triangle = -1; vec3 weights{}; float depth = 0; };
vec3 positionDx, positionDy;
vec2 uvDx, uvDy;
inline vec3 previewDx(vec3) { return positionDx; }
inline vec3 previewDy(vec3) { return positionDy; }
inline vec2 previewDx(vec2) { return uvDx; }
inline vec2 previewDy(vec2) { return uvDy; }

struct PreviewScene {
    tinygltf::Model model;
    std::vector<PreviewVertex> vertices;
    std::vector<unsigned short> indices;
    std::vector<PreviewFragment> fragments;
    float focal;

    // The bundled mesh uses tightly packed float attributes and uint16 indices.
    template<class T> std::vector<T> read(int id) const {
        const auto& acc = model.accessors.at(id);
        const auto& view = model.bufferViews.at(acc.bufferView);
        const auto& data = model.buffers.at(view.buffer).data;
        size_t offset = view.byteOffset + acc.byteOffset;
        if (acc.ByteStride(view) != sizeof(T) || offset > data.size() ||
            acc.count > (data.size()-offset)/sizeof(T))
            throw std::runtime_error("Unexpected helmet attribute layout");
        std::vector<T> values(acc.count);
        std::memcpy(values.data(), data.data()+offset, values.size()*sizeof(T));
        return values;
    }
    void load(const std::filesystem::path& data, int width, int height) {
        environment.load(data / "environments/papermill.ktx");
        tinygltf::TinyGLTF loader;
        std::string error, warning;
        if (!loader.LoadASCIIFromFile(&model, &error, &warning,
            (data / "models/DamagedHelmet/glTF-Embedded/DamagedHelmet.gltf").string()))
            throw std::runtime_error(error);
        const auto& mesh = model.meshes.at(0).primitives.at(0);
        indices = read<unsigned short>(mesh.indices);
        auto positions = read<vec3>(mesh.attributes.at("POSITION"));
        auto normals = read<vec3>(mesh.attributes.at("NORMAL"));
        auto uvs = read<vec2>(mesh.attributes.at("TEXCOORD_0"));
        const auto& q = model.nodes.at(0).rotation;
        mat3 rotation = mat3_cast(quat(q.at(3),q.at(0),q.at(1),q.at(2)));
        vec3 low(FLT_MAX), high(-FLT_MAX);
        for (auto& p : positions) {
            p = rotation * p;
            low = min(low,p);
            high = max(high,p);
        }
        vec3 extent = high-low;
        float scale = .5f / std::max({extent.x, extent.y, extent.z});
        focal = .5f * height / std::tan(radians(22.5f));
        for (size_t i=0; i<positions.size(); ++i) {
            vec3 p = (positions[i] - .5f*(low+high)) * scale;
            p.y = -p.y; // pbr.vert flips world position only
            vec2 screen = vec2(width,height)*.5f + vec2(p)*focal/(1.f-p.z);
            vertices.push_back({p, normalize(rotation*normals.at(i)), uvs.at(i), screen});
        }
        fragments.resize(width*height);
        for (int i=0; i<int(indices.size()); i+=3) {
            auto& a = vertices.at(indices.at(i));
            auto& b = vertices.at(indices.at(i+1));
            auto& c = vertices.at(indices.at(i+2));
            mat2 edges(b.screen-a.screen,c.screen-a.screen);
            if (std::abs(determinant(edges)) < 1e-7f) continue;
            mat2 inv = inverse(edges);
            ivec2 lo(max(vec2(0),min(a.screen,min(b.screen,c.screen))));
            ivec2 hi(min(vec2(width-1,height-1),max(a.screen,max(b.screen,c.screen))));
            vec3 invZ = 1.f / (1.f-vec3(a.pos.z,b.pos.z,c.pos.z));
            for (int y=lo.y; y<=hi.y; ++y) for (int x=lo.x; x<=hi.x; ++x) {
                vec2 bc = inv*(vec2(x,y)+.5f-a.screen);
                vec3 w(1.f-bc.x-bc.y,bc);
                if (any(lessThan(w,vec3(-1e-6f)))) continue;
                float depth = dot(w,invZ);
                auto& f = fragments[y*width+x];
                if (depth > f.depth) f = {i,w*invZ/depth,depth};
            }
        }
    }
};


// CPU bindings for the Vulkan-only storage block and fragment output.
struct ShaderMaterial;
extern ShaderMaterial materials[1];

// GLM's function swizzles return copies. Debug views need writable RGB
// and RGBA components, including preservation of alpha on RGB writes.
struct PreviewOutput : vec4 {
    using vec4::operator=;
    struct RGB {
        vec4& pixel;
        void operator=(vec3 color) { pixel = vec4(color, pixel.a); }
    };
    RGB rgb() { return {*this}; }
    vec4& rgba() { return *this; }
} outColor;

#undef M_PI
#define PBR_CPU_PREVIEW
#define layout(...)
#define uniform struct
#define in
#define out
#define discard return
#define xyz xyz()
#define rgb rgb()
#define rgba rgba()
#define rrr rrr()
#define bbb bbb()
#define ggg ggg()
#define sampler2D PreviewTexture
#define texture samplePreview
#define textureLod samplePreview
#define dFdx previewDx
#define dFdy previewDy
#include "material_pbr.frag"
#undef PBR_CPU_PREVIEW
#undef layout
#undef uniform
#undef in
#undef out
#undef discard
#undef xyz
#undef rgb
#undef rgba
#undef rrr
#undef bbb
#undef ggg
#undef sampler2D
#undef texture
#undef textureLod
#undef dFdx
#undef dFdy

ShaderMaterial materials[1]{};

int main() try {
    const auto root = std::filesystem::absolute(__FILE__).parent_path().parent_path().parent_path();
    constexpr int width = 1920;
    constexpr int height = 1080;
    PreviewScene scene;
    scene.load(root / "data", width, height);
    inColor0 = vec4(1);
    ubo.camPos = vec3(0,0,1);
    float xAngle = radians(75.f), yAngle = radians(-40.f);
    uboParams.lightDir = vec4(sin(xAngle)*cos(yAngle), sin(yAngle), cos(xAngle)*cos(yAngle), 0);
    uboParams.gamma = 2.2f;
    uboParams.exposure = 4.5f;
    uboParams.prefilteredCubeMipLevels = 10.f;
    uboParams.scaleIBLAmbient = 1.f;

    const auto& source = scene.model.materials.at(0);
    const auto& pbr = source.pbrMetallicRoughness;
    auto bindMap = [&](PreviewTexture& target, const auto& slot) {
        target.image = &scene.model.images.at(scene.model.textures.at(slot.index).source);
        return slot.texCoord;
    };
    auto& material = materials[0];
    material.baseColorFactor = vec4(1);
    material.emissiveFactor = vec4(1);
    material.emissiveStrength = 1.f;
    material.roughnessFactor = pbr.roughnessFactor;
    material.metallicFactor = pbr.metallicFactor;
    material.baseColorTextureSet = bindMap(colorMap, pbr.baseColorTexture);
    material.physicalDescriptorTextureSet = bindMap(physicalDescriptorMap, pbr.metallicRoughnessTexture);
    material.normalTextureSet = bindMap(normalMap, source.normalTexture);
    material.occlusionTextureSet = bindMap(aoMap, source.occlusionTexture);
    material.emissiveTextureSet = bindMap(emissiveMap, source.emissiveTexture);

    constexpr int centerX = width / 2;
    constexpr int centerY = height / 2;
    const bool trace = std::getenv("PBR_TRACE_PIXELS") != nullptr;

    std::vector<unsigned char> pixels(width * height * 4);
    auto renderPixel = [&](int offsetX, int offsetY, int diamondDistance) {
        const int x = centerX + offsetX;
        const int y = centerY + offsetY;
        if (x < 0 || x >= width || y < 0 || y >= height) {
            return;
        }

        const auto& f = scene.fragments[y*width+x];
        if (f.triangle < 0) {
            vec3 ray(offsetX+.5f, offsetY+.5f, -scene.focal);
            outColor = SRGBtoLINEAR(tonemap(environment.sample(ray, 1.5f)));
        } else {
            const auto& a = scene.vertices[scene.indices[f.triangle]];
            const auto& b = scene.vertices[scene.indices[f.triangle+1]];
            const auto& c = scene.vertices[scene.indices[f.triangle+2]];
            vec3 w = f.weights;
            inWorldPos = a.pos*w.x + b.pos*w.y + c.pos*w.z;
            inNormal = a.normal*w.x + b.normal*w.y + c.normal*w.z;
            inUV0 = a.uv*w.x + b.uv*w.y + c.uv*w.z;
            // Differentiate perspective-correct interpolation for getNormal().
            mat2 inv = inverse(mat2(b.screen-a.screen,c.screen-a.screen));
            auto gradient = [&](const auto& v0, const auto& v1, const auto& v2, auto value, vec2 delta) {
                return ((v0-value)*((-delta.x-delta.y)/(1.f-a.pos.z)) +
                        (v1-value)*(delta.x/(1.f-b.pos.z)) +
                        (v2-value)*(delta.y/(1.f-c.pos.z))) / f.depth;
            };
            positionDx = gradient(a.pos,b.pos,c.pos,inWorldPos,inv[0]);
            positionDy = gradient(a.pos,b.pos,c.pos,inWorldPos,inv[1]);
            uvDx = gradient(a.uv,b.uv,c.uv,inUV0,inv[0]);
            uvDy = gradient(a.uv,b.uv,c.uv,inUV0,inv[1]);
            shader();
        }

        const int offset = (y * width + x) * 4;
        for (int c = 0; c < 4; ++c) {
            float value = std::clamp(outColor[c], 0.0f, 1.0f);
            if (c < 3) value = value <= .0031308f ? 12.92f*value : 1.055f*std::pow(value,1.f/2.4f)-.055f;
            pixels[offset + c] = static_cast<unsigned char>(value * 255.0f + 0.5f);
        }

        if (trace) std::printf(
            "diamond = %d, pixel = (%d, %d), outColor = (%f, %f, %f, %f)\n",
            diamondDistance,
            x,
            y,
            outColor.r,
            outColor.g,
            outColor.b,
            outColor.a);
    };

    // Render one diamond at a time; each diamond satisfies
    // |offsetX| + |offsetY| = diamondDistance.
    for (int diamondDistance = 0;
         diamondDistance <= centerX + centerY;
         ++diamondDistance) {
        const int verticalLimit = std::min(diamondDistance, centerY);
        for (int offsetY = -verticalLimit; offsetY <= verticalLimit; ++offsetY) {
            const int offsetX = diamondDistance - std::abs(offsetY);
            if (offsetX > centerX) {
                continue;
            }

            renderPixel(-offsetX, offsetY, diamondDistance);
            if (offsetX != 0) {
                renderPixel(offsetX, offsetY, diamondDistance);
            }
        }
    }

    const auto output = root / "mem/figure/material_pbr.png";
    std::filesystem::create_directories(output.parent_path());

    png_image image{};
    image.version = PNG_IMAGE_VERSION;
    image.width = width;
    image.height = height;
    image.format = PNG_FORMAT_RGBA;

    // Older F6 sessions link shader wrappers without -lpng.
    void* png = dlopen("libpng16.so.16", RTLD_NOW);
    if (!png) {
        std::fprintf(stderr, "Cannot load libpng: %s\n", dlerror());
        return 1;
    }
    auto writePng = reinterpret_cast<decltype(&png_image_write_to_file)>(
        dlsym(png, "png_image_write_to_file"));
    if (!writePng) {
        std::fprintf(stderr, "Cannot load PNG writer: %s\n", dlerror());
        dlclose(png);
        return 1;
    }
    const int saved = writePng(&image, output.c_str(), 0, pixels.data(), 0, nullptr);
    dlclose(png);
    if (!saved) {
        std::fprintf(stderr, "Failed to write %s: %s\n", output.c_str(), image.message);
        return 1;
    }

    std::printf("Saved %s\n", output.c_str());
    return 0;
}
catch (const std::exception& e) {
    std::fprintf(stderr, "PBR preview failed: %s\n", e.what());
    return 1;
}
