#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source_dir="$script_dir/sherpa-onnx"
repo_url=https://github.com/k2-fsa/sherpa-onnx.git

if [[ ! -e "$source_dir/.git" ]]; then
    git clone --recurse-submodules "$repo_url" "$source_dir"
else
    git -C "$source_dir" submodule update --init --recursive
fi

cmake -S "$source_dir" -B "$source_dir/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$source_dir/build" --config Release --parallel "${BUILD_JOBS:-4}"
