#!/bin/bash
set -e

cd "$(dirname "$0")"

# Build VSIX package using Python
python3 <<'PY'
import json
import zipfile
import mimetypes
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

root = Path(".")
pkg = json.loads(Path("package.json").read_text())

manifest = f'''<?xml version="1.0" encoding="utf-8"?>
<PackageManifest Version="2.0.0"
 xmlns="http://schemas.microsoft.com/developer/vsx-schema/2011">
  <Metadata>
    <Identity
      Id={quoteattr(pkg["name"])}
      Version={quoteattr(pkg["version"])}
      Publisher={quoteattr(pkg["publisher"])}
      Language="en-US"/>
    <DisplayName>{escape(pkg.get("displayName", pkg["name"]))}</DisplayName>
    <Description>{escape(pkg.get("description", ""))}</Description>
  </Metadata>
  <Installation>
    <InstallationTarget Id="Microsoft.VisualStudio.Code"/>
  </Installation>
  <Dependencies/>
  <Assets>
    <Asset Type="Microsoft.VisualStudio.Code.Manifest"
           Path="extension/package.json"
           Addressable="true"/>
  </Assets>
</PackageManifest>
'''

types = {
    "xml": "text/xml",
    "vsixmanifest": "text/xml",
    "json": "application/json"
}

with zipfile.ZipFile("mem.vsix", "w", zipfile.ZIP_DEFLATED) as z:

    z.writestr("extension.vsixmanifest", manifest)

    for p in root.rglob("*"):
        if not p.is_file():
            continue

        if any(x in p.parts for x in (
            ".git", ".vscode", "__pycache__"
        )):
            continue

        if p.suffix == ".vsix":
            continue

        ext = p.suffix.lstrip(".")

        if ext:
            types[ext] = (
                mimetypes.guess_type(p.name)[0]
                or "application/octet-stream"
            )

        z.write(p, f"extension/{p.as_posix()}")

    content = "".join(
        f'<Default Extension={quoteattr(k)} '
        f'ContentType={quoteattr(v)}/>'
        for k, v in types.items()
    )

    z.writestr(
        "[Content_Types].xml",
        '<?xml version="1.0" encoding="utf-8"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/'
        f'package/2006/content-types">{content}</Types>'
    )

print("Build completed: mem.vsix")
PY

# Uninstall existing extension
if code --list-extensions | grep -Fqix "local.mem"; then
    code --uninstall-extension local.mem
fi

# Install new extension
code --install-extension mem.vsix --force
