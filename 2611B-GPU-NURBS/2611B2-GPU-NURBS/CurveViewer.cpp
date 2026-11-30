#include "CurveViewer.h"

#include <cstddef>
#include <exception>
#include <stdexcept>

#include <QCoreApplication>
#include <QDebug>
#include <QGuiApplication>
#include <QLocale>
#include <QPointF>
#include <QQmlApplicationEngine>
#include <QQuickWindow>
#include <QRegularExpression>
#include <QSGRendererInterface>
#include <QString>
#include <QStringList>
#include <QUrl>
#include <QVariant>
#include <QVulkanInstance>

namespace {

CurveValuePoints ParseValuePoints(const QString& text) {
    static const QRegularExpression kPairPattern(
        R"(^([^,\s]+)(?:\s*,\s*|\s+)([^,\s]+)$)");
    CurveValuePoints values{};
    std::size_t count = 0;
    const auto lines = text.split('\n');
    for (qsizetype line = 0; line < lines.size(); ++line) {
        const QString coordinates = lines[line].trimmed();
        if (coordinates.isEmpty()) {
            continue;
        }
        if (count == values.size()) {
            throw std::invalid_argument("Enter exactly 10 value points.");
        }

        const auto match = kPairPattern.match(coordinates);
        bool valid_x = false;
        bool valid_y = false;
        const double x = match.captured(1).toDouble(&valid_x);
        const double y = match.captured(2).toDouble(&valid_y);
        if (!valid_x || !valid_y) {
            throw std::invalid_argument(
                QStringLiteral("Line %1 needs two numbers, X and Y.")
                    .arg(line + 1)
                    .toStdString());
        }
        values[count++] = {x, y};
    }

    if (count != values.size()) {
        throw std::invalid_argument("Enter exactly 10 value points.");
    }
    return values;
}

template <typename Points>
QVariantList ToQmlPoints(const Points& points) {
    QVariantList result;
    result.reserve(points.size());
    for (const auto& point : points) {
        result.append(QPointF(point.x, point.y));
    }
    return result;
}

QString EvaluatorLabel(bool evaluated_on_cuda) {
    return evaluated_on_cuda
               ? QStringLiteral("CUDA evaluation")
               : QStringLiteral("CPU evaluation · CUDA unavailable");
}

QVariantMap ToQmlCurve(const InterpolatedCurve& curve) {
    return {
        {QStringLiteral("values"), ToQmlPoints(curve.value_points)},
        {QStringLiteral("controls"), ToQmlPoints(curve.control_points)},
        {QStringLiteral("samples"), ToQmlPoints(curve.display_points)},
        {QStringLiteral("evaluator"), EvaluatorLabel(curve.evaluated_on_cuda)}};
}

QVariantMap ToQmlSurface(const SampledSurface& surface) {
    QVariantList samples;
    samples.reserve(surface.points.size());
    for (const auto& point : surface.points) {
        samples.append(QPointF(0.8660254 * (point.x - point.y),
                               0.5 * (point.x + point.y) + point.z));
    }

    QVariantList paths;
    for (int u = 0; u < surface.u_count; u += 5) {
        QVariantList path;
        for (int v = 0; v < surface.v_count; ++v) {
            path.append(samples[u * surface.v_count + v]);
        }
        paths.append(QVariant(path));
    }
    for (int v = 0; v < surface.v_count; v += 4) {
        QVariantList path;
        for (int u = 0; u < surface.u_count; ++u) {
            path.append(samples[u * surface.v_count + v]);
        }
        paths.append(QVariant(path));
    }
    return {{QStringLiteral("values"), QVariantList{}},
            {QStringLiteral("controls"), QVariantList{}},
            {QStringLiteral("samples"), samples},
            {QStringLiteral("surfacePaths"), paths},
            {QStringLiteral("evaluator"),
             EvaluatorLabel(surface.evaluated_on_cuda)}};
}

QString TypeLabel(NurbsType type) {
    switch (type) {
        case NurbsType::kCurveStrip:
            return QStringLiteral("Curve strip");
        case NurbsType::kCurveLoop:
            return QStringLiteral("Curve loop");
        case NurbsType::kSurfaceStrip:
            return QStringLiteral("Surface strip");
        case NurbsType::kSurfaceLoop:
            return QStringLiteral("Surface loop");
    }
    return {};
}

QVariantMap ToQmlView(NurbsType type, const NurbsGeometry& geometry) {
    const auto* curve = std::get_if<InterpolatedCurve>(&geometry);
    QStringList lines;
    if (curve) {
        for (const auto& point : curve->value_points) {
            lines.append(
                QString::number(point.x, 'g', QLocale::FloatingPointShortest) +
                QStringLiteral(", ") +
                QString::number(point.y, 'g', QLocale::FloatingPointShortest));
        }
    }

    return {{QStringLiteral("index"), static_cast<int>(type)},
            {QStringLiteral("label"), TypeLabel(type)},
            {QStringLiteral("inputText"), lines.join('\n')},
            {QStringLiteral("surface"), curve == nullptr},
            {QStringLiteral("periodicCurve"), type == NurbsType::kCurveLoop},
            {QStringLiteral("result"),
             curve ? ToQmlCurve(*curve)
                   : ToQmlSurface(std::get<SampledSurface>(geometry))}};
}

class CurveModel : public QObject {
    Q_OBJECT

public:
    explicit CurveModel(NurbsInitializer initialize)
        : initialize_(initialize) {}

    Q_INVOKABLE QVariantMap Interpolate(const QString& text,
                                        bool periodic) const {
        try {
            const auto values = ParseValuePoints(text);
            return ToQmlCurve(InterpolateCurve(values, periodic));
        } catch (const std::exception& error) {
            return {{QStringLiteral("error"), QString::fromUtf8(error.what())}};
        }
    }

    Q_INVOKABLE QVariantMap SelectType(int index) const {
        if (index < 0 || index > static_cast<int>(NurbsType::kSurfaceLoop)) {
            return {{QStringLiteral("error"),
                     QStringLiteral("Invalid NURBS type.")}};
        }
        try {
            const auto type = static_cast<NurbsType>(index);
            return ToQmlView(type, initialize_(type));
        } catch (const std::exception& error) {
            return {{QStringLiteral("error"), QString::fromUtf8(error.what())}};
        }
    }

private:
    const NurbsInitializer initialize_;
};

}  // namespace

int RunNurbsViewer(int argc, char* argv[], NurbsType type,
                   const NurbsGeometry& geometry, NurbsInitializer initialize) {
    QGuiApplication app(argc, argv);
#if !QT_CONFIG(vulkan)
    qCritical() << "This Qt build does not support Vulkan.";
    return 1;
#else
    QQuickWindow::setGraphicsApi(QSGRendererInterface::Vulkan);
    QVulkanInstance vulkan;
    if (!vulkan.create()) {
        qCritical()
            << "Cannot create a Vulkan instance for Qt Quick. Vulkan error:"
            << vulkan.errorCode();
        return 1;
    }

    QStringList type_names;
    for (int i = 0; i <= static_cast<int>(NurbsType::kSurfaceLoop); ++i) {
        type_names.append(TypeLabel(static_cast<NurbsType>(i)));
    }
    CurveModel model(initialize);
    QQmlApplicationEngine engine;
    engine.setInitialProperties({
        {QStringLiteral("curveModel"), QVariant::fromValue(&model)},
        {QStringLiteral("typeNames"), type_names},
        {QStringLiteral("initialView"), ToQmlView(type, geometry)},
    });
    engine.load(QUrl(QStringLiteral("qrc:/CurveViewer.qml")));
    if (engine.rootObjects().isEmpty()) {
        return 1;
    }

    auto* window = qobject_cast<QQuickWindow*>(engine.rootObjects().front());
    if (!window) {
        return 1;
    }
    window->setVulkanInstance(&vulkan);

    QObject::connect(
        window, &QQuickWindow::sceneGraphError, &app,
        [](QQuickWindow::SceneGraphError, const QString& message) {
            qCritical().noquote()
                << "Cannot initialize Qt Quick with Vulkan:" << message;
            QCoreApplication::exit(1);
        },
        Qt::QueuedConnection);
    QObject::connect(
        window, &QQuickWindow::sceneGraphInitialized, &app,
        [window] {
            if (window->rendererInterface()->graphicsApi() !=
                QSGRendererInterface::Vulkan) {
                qCritical()
                    << "Qt Quick did not initialize the Vulkan renderer.";
                QCoreApplication::exit(1);
            }
        },
        Qt::QueuedConnection);
    window->show();
    return app.exec();
#endif
}

#include "CurveViewer.moc"
