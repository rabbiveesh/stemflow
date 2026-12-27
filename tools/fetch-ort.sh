#!/usr/bin/env bash
# Fetch ONNX Runtime (from Microsoft's NuGet packages) into vendor/, and for CUDA,
# the CUDA 12 runtime libs it needs (from NVIDIA's PyPI wheels) next to it.
#   tools/fetch-ort.sh cpu     # ~30 MB
#   tools/fetch-ort.sh cuda    # ~2.5 GB (cuDNN and cuBLAS are most of it)
# On macOS (Apple Silicon) `cpu` is the only flavor; its library has the CoreML
# provider built in (`--device coreml`). On Windows run this in Git Bash.
set -euo pipefail
ORT_VERSION=1.31.1
root="$(cd "$(dirname "$0")/.." && pwd)"
flavor="${1:-cpu}"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

if [[ "$(uname -s)" == Darwin ]]; then
  [[ "$flavor" == cpu ]] || { echo "on macOS only the cpu flavor exists (it includes CoreML)" >&2; exit 1; }
  platform=osx-arm64
elif [[ "$(uname -s)" == MINGW* ]]; then # Git Bash
  platform=win-x64
else
  platform=linux-x64
fi

case "$flavor" in
  cpu)  package=microsoft.ml.onnxruntime;           dest="$root/vendor/ort-cpu" ;;
  cuda)
    package=microsoft.ml.onnxruntime.gpu.linux
    [[ $platform == win-x64 ]] && package=microsoft.ml.onnxruntime.gpu.windows
    dest="$root/vendor/ort-cuda"
    ;;
  *) echo "usage: $0 cpu|cuda" >&2; exit 1 ;;
esac

curl -fsSL -o "$tmp/ort.nupkg" \
  "https://api.nuget.org/v3-flatcontainer/$package/$ORT_VERSION/$package.$ORT_VERSION.nupkg"
if [[ $platform == win-x64 ]]; then
  # Git Bash has no unzip, and its tar can't read zips; Windows' own tar can.
  mkdir "$tmp/pkg"
  "$(cygpath "$SYSTEMROOT")/System32/tar.exe" -xf "$(cygpath -w "$tmp/ort.nupkg")" \
    -C "$(cygpath -w "$tmp/pkg")" "runtimes/$platform/native/*"
else
  unzip -q "$tmp/ort.nupkg" "runtimes/$platform/native/*" -d "$tmp/pkg"
fi
rm -rf "$dest" && mkdir -p "$dest/lib"
cp -a "$tmp"/pkg/runtimes/$platform/native/* "$dest/lib/"
chmod 755 "$dest"/lib/*
rm -f "$dest"/lib/*onnxruntime_providers_tensorrt.*

if [[ "$flavor" == cuda ]]; then
  libs=('nvidia-cuda-runtime-cu12==12.9.*' 'nvidia-cublas-cu12==12.9.*'
    'nvidia-cufft-cu12==11.4.*' 'nvidia-curand-cu12==10.3.*' 'nvidia-cudnn-cu12==9.*')
fi
if [[ "$flavor" == cuda && $platform == win-x64 ]]; then
  uv pip install -q --no-deps --only-binary :all: --python-version 3.12 \
    --python-platform windows --target "$tmp/libs" "${libs[@]}"
  cp "$tmp"/libs/nvidia/*/bin/*.dll "$dest/lib/"
elif [[ "$flavor" == cuda ]]; then
  uv venv -q -p 3.12 "$tmp/venv"
  uv pip install -q -p "$tmp/venv/bin/python" --no-deps "${libs[@]}"
  nv="$(echo "$tmp"/venv/lib/python3.12/site-packages/nvidia)"
  cp -a "$nv"/cuda_runtime/lib/libcudart.so.12 "$nv"/cublas/lib/libcublas{,Lt}.so.12 \
        "$nv"/cufft/lib/libcufft.so.11 "$nv"/curand/lib/libcurand.so.10 \
        "$nv"/cudnn/lib/libcudnn*.so.9 "$dest/lib/"
fi
du -sh "$dest"
