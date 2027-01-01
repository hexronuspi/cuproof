#!/usr/bin/env bash
#un-tested: CUDA 12
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cuda=$(readlink -f "${CUDA_HOME:-/usr/local/cuda}")
out=$(mkdir -p "${1:-$root/dist}" && cd "${1:-$root/dist}" && pwd)
docker build -q -t cuproof-manylinux "$root/packaging"
docker run --rm -v "$root":/src:ro -v "$cuda":/usr/local/cuda:ro -v "$out":/out -e OWNER="$(id -u):$(id -g)" cuproof-manylinux bash -euc '
  mkdir /work && cd /src && tar --exclude=./build --exclude=./dist --exclude=__pycache__ -cf - . | tar -xf - -C /work && cd /work
  export OPENSSL_ROOT_DIR=/opt/ssl PATH=/usr/local/cuda/bin:/opt/python/cp312-cp312/bin:$PATH CMAKE_BUILD_PARALLEL_LEVEL=$(nproc)
  major=$(nvcc --version | sed -n "s/.*release \([0-9]*\).*/\1/p")
  sed -i "s/^version = \"\(.*\)\"/version = \"\1+cu$major\"/" pyproject.toml
  python -m build --wheel -o /tmp/raw -C cmake.define.CUPROOF_STATIC_DEPS=ON -C cmake.define.CUPROOF_TESTS=OFF -C wheel.py-api=py3
  auditwheel repair --plat manylinux_2_28_x86_64 --exclude "libcuda.so.*" --exclude "libcudart.so.*" --exclude "libcublasLt.so.*" -w /out /tmp/raw/*.whl
  chown -R "$OWNER" /out
'
