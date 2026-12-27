#!/usr/bin/env bash
# Fetch ONNX Runtime (Microsoft's builds, from NuGet or GitHub) into vendor/, and for CUDA,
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

# unpack ARCHIVE DIR: a zip, or a .tgz. Git Bash has no unzip and its tar can't read zips;
# Windows' own tar can.
unpack() {
  mkdir -p "$2"
  if [[ "$1" == *.tgz ]]; then
    tar -xzf "$1" -C "$2"
  elif [[ $platform == win-x64 ]]; then
    "$(cygpath "$SYSTEMROOT")/System32/tar.exe" -xf "$(cygpath -w "$1")" -C "$(cygpath -w "$2")"
  else
    unzip -q "$1" -d "$2"
  fi
}

case "$flavor" in
  cpu)
    dest="$root/vendor/ort-cpu"
    curl -fsSL -o "$tmp/ort.zip" \
      "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ORT_VERSION/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg"
    unpack "$tmp/ort.zip" "$tmp/pkg"
    libs="$tmp/pkg/runtimes/$platform/native"
    ;;
  cuda)
    # From GitHub: the NuGet package of this version is built for CUDA 13.
    dest="$root/vendor/ort-cuda"
    ext=tgz
    [[ $platform == win-x64 ]] && ext=zip
    name="onnxruntime-$platform-gpu_cuda12-$ORT_VERSION"
    curl -fsSL -o "$tmp/ort.$ext" \
      "https://github.com/microsoft/onnxruntime/releases/download/v$ORT_VERSION/$name.$ext"
    unpack "$tmp/ort.$ext" "$tmp/pkg"
    libs="$tmp/pkg/$name/lib"
    ;;
  *) echo "usage: $0 cpu|cuda" >&2; exit 1 ;;
esac

rm -rf "$dest" && mkdir -p "$dest/lib"
cp -a "$libs"/* "$dest/lib/"
rm -rf "$dest"/lib/{cmake,pkgconfig}
chmod 755 "$dest"/lib/*
rm -f "$dest"/lib/*onnxruntime_providers_tensorrt.* "$dest"/lib/*.pdb # 1 GB of debug files

if [[ "$flavor" == cuda ]]; then
  wheels=('nvidia-cuda-runtime-cu12==12.9.*' 'nvidia-cublas-cu12==12.9.*'
    'nvidia-cufft-cu12==11.4.*' 'nvidia-curand-cu12==10.3.*' 'nvidia-cudnn-cu12==9.*')
fi
if [[ "$flavor" == cuda && $platform == win-x64 ]]; then
  # (any Python will do; uv's newest failed to install on a computer without one)
  UV_PYTHON=3.12 uv pip install -q --no-deps --only-binary :all: --python-version 3.12 \
    --python-platform windows --target "$tmp/libs" "${wheels[@]}"
  cp "$tmp"/libs/nvidia/*/bin/*.dll "$dest/lib/"
elif [[ "$flavor" == cuda ]]; then
  uv venv -q -p 3.12 "$tmp/venv"
  uv pip install -q -p "$tmp/venv/bin/python" --no-deps "${wheels[@]}"
  nv="$(echo "$tmp"/venv/lib/python3.12/site-packages/nvidia)"
  cp -a "$nv"/cuda_runtime/lib/libcudart.so.12 "$nv"/cublas/lib/libcublas{,Lt}.so.12 \
        "$nv"/cufft/lib/libcufft.so.11 "$nv"/curand/lib/libcurand.so.10 \
        "$nv"/cudnn/lib/libcudnn*.so.9 "$dest/lib/"
fi
du -sh "$dest"
