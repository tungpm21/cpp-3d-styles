#!/bin/sh
# gpu/build.sh film.cpp film : one source, one binary that draws on the NVIDIA card and falls back to the CPU.
# Needs clang++ 17 or newer. No CUDA toolkit. Extra flags: FLAGS="-Dx=y".
set -eu
here=$(cd "$(dirname "$0")" && pwd); src=$1; out=$2; CXX=${CLANG:-clang++}
o="-std=c++20 -O3 -fno-math-errno -ffp-contract=fast -nocudainc -nocudalib -x cuda -include stdlib.h -include $here/gpu.hpp -cuid=1 -Xclang -target-sdk-version=11.0 -Wno-unknown-cuda-version -I$here ${FLAGS:-}"
t=$(mktemp -d); trap 'rm -f "$t"/film.ptx "$t"/film.o "$t"/ptx.S "$t"/log; rmdir "$t"' EXIT
$CXX $o --cuda-device-only --cuda-gpu-arch=${GPU_ARCH:-sm_60} -S "$src" -o "$t/film.ptx" 2>"$t/log" & d=$!
$CXX $o -march=native --cuda-host-only -c "$src" -o "$t/film.o" || { wait $d; exit 1; }
wait $d || { cat "$t/log" >&2; exit 1; }
printf '.section .rodata\n.globl gpu_ptx\ngpu_ptx: .incbin "%s/film.ptx"\n.byte 0\n.section .note.GNU-stack,"",@progbits\n' "$t" > "$t/ptx.S"
$CXX "$t/film.o" "$t/ptx.S" -o "$out" -ldl
