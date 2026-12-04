#!/usr/bin/env bash
# Builds TextLens-Setup-<version>.exe on Linux (needs: makensis, curl, unzip, a Python with pip).
# It bundles a full Windows Python 3.12 (NuGet "python" package) and Windows wheels for every dependency,
# so the installed app works offline and installs nothing afterwards.
set -euo pipefail
VERSION="${VERSION:-2.0.0}"
PYVER="${PYVER:-3.12.10}"
PIP="${PIP:-python3 -m pip}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-$REPO/installer/build}"
STAGE="$WORK/stage"
rm -rf "$STAGE"; mkdir -p "$STAGE/app" "$WORK"

# 1. Windows Python (complete, not the stripped "embeddable" build)
[ -f "$WORK/python.$PYVER.nupkg" ] || curl -fsSL -o "$WORK/python.$PYVER.nupkg" "https://api.nuget.org/v3-flatcontainer/python/$PYVER/python.$PYVER.nupkg"
rm -rf "$WORK/py"; mkdir -p "$WORK/py"; unzip -q "$WORK/python.$PYVER.nupkg" -d "$WORK/py"
mv "$WORK/py/tools" "$STAGE/python"

# 2. Windows wheels into python\Lib\site-packages (uvicorn without the [standard] extras: uvloop is not for Windows)
SP="$STAGE/python/Lib/site-packages"
sed 's/uvicorn\[standard\]/uvicorn/' "$REPO/backend/requirements.txt" > "$WORK/req-win.txt"
printf 'pythonnet\nbottle\ntyping_extensions\ncolorama\n' >> "$WORK/req-win.txt"
$PIP install -q --target "$SP" --platform win_amd64 --python-version "${PYVER%.*}" --implementation cp \
    --abi "cp$(echo "${PYVER%.*}" | tr -d .)" --only-binary=:all: -r "$WORK/req-win.txt"
$PIP install -q --target "$SP" --no-deps pywebview==6.2.1 proxy_tools   # proxy_tools is pure Python, sdist only
find "$SP" -name "__pycache__" -type d -prune -exec rm -rf {} +

# 3. Application files
cd "$REPO"
git archive HEAD backend/app frontend/dist desktop scripts/windows README.md docs .env.example | tar -x -C "$STAGE/app"
cp backend/app/detection/artifacts/detector.joblib "$STAGE/app/backend/app/detection/artifacts/"   # in case of LFS
# neural detector (int8 ONNX + tokenizer); optional: without it TextLens uses the classic ensemble
if [ -f backend/app/detection/artifacts/transformer/model.onnx ]; then
  mkdir -p "$STAGE/app/backend/app/detection/artifacts/transformer"
  cp backend/app/detection/artifacts/transformer/{model.onnx,tokenizer.json,detector.json} \
     "$STAGE/app/backend/app/detection/artifacts/transformer/"
else
  echo "WARNING: no neural detector in backend/app/detection/artifacts/transformer - classic ensemble only"
fi
touch "$STAGE/app/.installed-app"

# 4. Installer
OUT="$WORK/TextLens-Setup-$VERSION.exe"
makensis -V2 -DVERSION="$VERSION" -DSTAGE="$STAGE" -DOUTFILE="$OUT" "$REPO/installer/textlens.nsi"
ls -la "$OUT"; sha256sum "$OUT"
