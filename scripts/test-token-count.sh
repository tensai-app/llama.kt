#!/usr/bin/env bash
# Host-side test of the count of sampled tokens nextToken() reports (LKT-56): the vendored llama,
# common and rn-* sources compiled for the host with the CPU backend only, run on a model of a few
# KiB that the test writes itself, so no GGUF to download. A grammar decides what gets sampled.
#
#   JOBS=8 scripts/test-token-count.sh   # compilers at a time, 2 by default
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CPP="$ROOT_DIR/llama-kt/src/main/cpp"

CXX_BIN="${CXX:-}"
if [ -z "$CXX_BIN" ]; then
  for c in c++ g++ clang++; do
    if command -v "$c" >/dev/null 2>&1; then CXX_BIN="$c"; break; fi
  done
fi
[ -n "$CXX_BIN" ] || { echo "ERROR: no C++ compiler found (set CXX)"; exit 1; }
CC_BIN="${CC:-cc}"

case "$(uname -m)" in
  x86_64) ARCH=x86 ;;
  aarch64|arm64) ARCH=arm ;;
  *) echo "ERROR: no ggml-cpu sources vendored for $(uname -m)"; exit 1 ;;
esac

OUT="$(mktemp -d)"
trap 'rm -rf "$OUT"' EXIT

INCLUDES=(-I"$CPP" -I"$CPP/common" -I"$CPP/common/jinja" -I"$CPP/nlohmann" -I"$CPP/ggml-cpu"
  -I"$CPP/tools/mtmd" -I"$CPP/hash" -I"$CPP/jsi")
# The CMakeLists.txt lists without the GPU backends and the JNI layer.
cd "$CPP"
SOURCES=(
  ggml.c ggml-alloc.c ggml-quants.c ggml-backend.cpp ggml-backend-reg.cpp ggml-backend-dl.cpp
  ggml-backend-meta.cpp ggml-opt.cpp ggml-threading.cpp gguf.cpp unicode.cpp unicode-data.cpp
  ggml-cpu/*.c ggml-cpu/*.cpp ggml-cpu/amx/*.cpp ggml-cpu/tiled/*.cpp ggml-cpu/arch/"$ARCH"/*.c ggml-cpu/arch/"$ARCH"/*.cpp
  llama*.cpp models/*.cpp common/*.cpp common/jinja/*.cpp common/parsers/*.cpp
  tools/mtmd/*.cpp tools/mtmd/models/*.cpp hash/hash.cpp hash/sha256/sha256.c
  rn-llama.cpp rn-completion.cpp rn-decision.cpp rn-slot.cpp rn-slot-manager.cpp tensai_tts_stub.cpp
  jsi/ThreadPool.cpp
)

export CPP OUT CXX_BIN CC_BIN
export INCLUDES_STR="${INCLUDES[*]} -DLM_GGML_USE_CPU -DLM_GGML_USE_CPU_REPACK -D_GNU_SOURCE -O1 -ffunction-sections -fdata-sections"
printf '%s\n' "${SOURCES[@]}" | xargs -P "${JOBS:-2}" -I{} bash -c '
  src="{}"; obj="$OUT/${src//\//_}.o"
  case "$src" in
    *.c) "$CC_BIN"  -std=c11 $INCLUDES_STR -c "$CPP/$src" -o "$obj" ;;
    *)   "$CXX_BIN" -std=c++17 $INCLUDES_STR -c "$CPP/$src" -o "$obj" ;;
  esac'

# No -Werror: the rn-* headers the test includes are upstream's and warn.
"$CXX_BIN" -std=c++17 -D_GNU_SOURCE -O1 -ffunction-sections -fdata-sections "${INCLUDES[@]}" \
  -c "$ROOT_DIR/scripts/test-token-count.cpp" -o "$OUT/test-token-count.o"
"$CXX_BIN" -Wl,--gc-sections "$OUT"/*.o -o "$OUT/test-token-count" -lpthread -lm -ldl
"$OUT/test-token-count" "$OUT/tiny.gguf"
