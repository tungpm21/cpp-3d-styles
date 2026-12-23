# Draw a style on an NVIDIA card

`gpu.hpp` runs the per-pixel C++ a style already has on the graphics card. There is no second renderer and no shader language. Each style keeps its own materials, light, geometry and lens. The library only supplies the parts they share: a loop over pixels, a z-buffer, a shadow map and arrays that move between the processor and the card.

You need an NVIDIA card with its driver, Linux or WSL, and clang++ 17 or newer. The CUDA toolkit is not needed. The same program draws on the CPU when there is no card.

```sh
sh gpu/build.sh main.cpp render     # one program with both versions inside
GPU=1 ./render ...                  # stop if the card cannot be used
GPU=0 ./render ...                  # draw on the CPU
```

## Try a converted study

The patches in `examples/` show the whole change for five studies.

```sh
python3 styles.py extract 271 study-271        # "One for the Road", tilt-shift, z-buffer and shadow map
patch -d study-271 -p1 < gpu/examples/271.patch
GPU_DIR=$PWD/gpu bash study-271/run.sh --preview 63
```

`271.patch` converts studies 268 to 271, which share a folder. `586.patch` converts the recursive ray tracer of the glass tumbler.

## Convert a style

1. Replace `using std::vector` with `using gpu::vector`. Leave plain `std::vector` for arrays that only the processor uses.
2. Put `GPU_CODE_BEGIN` after the includes of every header and `GPU_CODE_END` at the end. In the main file, keep `main` outside. Do not put an `#include` between them.
3. Turn `const V X(1,0,0)` into `constexpr V X(1,0,0)`. A `static const` table inside a function becomes `static constexpr`.
4. Turn each loop over pixels into `gpu::each`. `continue` becomes `return`. Work out running indexes from `x` and `y`.

   ```cpp
   for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) { ... }
   gpu::each(w, h, [&](int x, int y) { ... });
   ```

   A blur with a running sum becomes one `gpu::each(h, ...)` over rows and one `gpu::each(w, ...)` over columns, with the inner loop unchanged.
5. Replace the triangle loop with `gpu::raster` for the picture and `gpu::rasterDepth` for the shadow map. `get(n, A, B, C)` returns the three screen points of triangle `n`, or false to skip it. `put(x, y, n, z, u, v)` receives the winner at each pixel. Copy the tolerances of the old loop into `gpu::Rule`. If the old loop walks a row with `u += du`, also set `step`: `gpu::ROW` when it starts afresh on each row, or 64 when it starts afresh every 64 pixels. Without it, a different surface can show where two of them lie in the same plane.
6. Declare a mutable global that a loop body reads with `GPU_VAR(T, name);`.
7. Compare the pictures: old program, new program with `GPU=0`, new program with `GPU=1`. Then run once with `GPU_CHECK=1`.

Building the geometry stays on the processor.

## What a loop body may do

- It may read anything the lambda captures by reference, including structs on the stack and arrays they point to.
- It may write only to elements of a `gpu::vector`, and each thread should write its own elements. A write to a plain variable is lost. `GPU_CHECK=1` stops with a message when that happens.
- It cannot call virtual functions or `std::function`, allocate memory, print or read files.
- Recursion works. Call `gpu::stack(16384)` before the first loop.
- `gpu::hostOnly(v)` marks a large `std::vector` that no loop body reads, such as the output frame, so it is not sent to the card. `gpu::copyOut(v, p)` copies a finished frame into plain memory.

`GPU_STATS=1` prints the time spent in each loop and each transfer.

## Which styles suit it

| Style | What to do |
|---|---|
| Triangles, shadow map, shading and lens per pixel (most of the library) | The steps above. Tested on 268 to 271, 432 and 549. |
| Ray tracing and ray marching from each pixel | One `gpu::each`, plus `gpu::stack` if it recurses. Tested on 586. |
| Shading through virtual functions (423, 614) | Turn the virtual calls into templates or a `switch` first. |
| Sprites or strokes blended over each other in order (steam in 423, overlays in 428) | That step can stay on the processor. The frame then travels to the processor and back, so convert the rest and measure. |
| Simulation where each step reads its neighbour's new value | Keep that step on the processor. |
| Little work per pixel | Start-up takes 0.3 to 0.6 s for each process, so a short or light shot gains nothing. |

## Speed and similarity

Measured at 1920x1080 on a Core i5-10400F and a GTX 1660 Ti under WSL, on 23 and 24 December 2026. "CPU" is six processes of the original program. The first three rows are films built on those studies and include x264; the card column is two processes. The last row is the study itself without encoding, one process on the card. Similarity covers 24 frames for each row.

| Style | CPU, ms per frame | Card, ms per frame | Faster | Lowest PSNR | Lowest SSIM |
|---|---|---|---|---|---|
| 271, z-buffer, soft lens | 427 | 49 | 8.7x | 59.0 dB | 0.99993 |
| 549, z-buffer | 286 | 36 | 7.9x | 57.4 dB | 0.99993 |
| 432, z-buffer, half-size shading | 168 | 58 | 2.9x | 55.6 dB | 0.99967 |
| 586, recursive ray tracing | 2079 | 194 | 10.7x | 58.3 dB | 0.99990 |

Each number is one run, and other light work was going on. A second process helps little, except on 432.

The card and the processor round differently in the last digit. The picture can differ where two surfaces lie in the same plane or an edge runs exactly through a sample. The original program differs in the same places when its compiler flags change: in three frames of studies 268 and 269, two CPU builds of the original are 46.1, 48.2 and 50.0 dB apart, and the card is 50.0, 64.5 and 54.2 dB from the build that shares its flags. So look at any frame below about 50 dB before you accept or reject it.

## Files

`gpu.hpp` is the interface. `gpu_host.hpp` loads the driver, keeps track of the arrays and launches loops. `gpu_math.hpp` holds `sinf`, `powf` and the other maths functions for the card, within about 5e-7 of the C library. `test/test.cpp` compares the card with the processor: `sh gpu/build.sh gpu/test/test.cpp t && ./t`.
