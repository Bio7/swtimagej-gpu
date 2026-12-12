# Simulations on the GPU: Game of Life and similar

Cellular automata, diffusion, reaction-diffusion and other grid simulations fit the GPU well:
every cell is computed from its neighbors in the last step, the same way for all cells. With
`GPU_Plugins.jar` such a simulation is a short ImageJ plugin: the grid stays in the memory of the
GPU, a small C function (the *kernel*) computes one step for all cells at once, and the image is
updated from time to time.

*Plugins > GPU > GPU Game of Life (10000 x 10000)* is such a plugin (source:
[GameOfLife_GPU.java](../swtimagej-gpu/src/main/java/ijgpu/GameOfLife_GPU.java)). This page shows
how to write your own.

* [Setup](#setup)
* [A complete plugin: the Game of Life](#a-complete-plugin-the-game-of-life)
* [How it works](#how-it-works)
* [Variations](#variations): other rules, heat diffusion, reaction-diffusion, random numbers
* [Tips](#tips)

## Setup

1. Copy `GPU_Plugins.jar` (from the [Releases](https://github.com/Bio7/swtimagej-gpu/releases))
   into `plugins/jars` of SWTImageJ, so the compiler of SWTImageJ finds the classes `ijgpu.*`, and
   restart SWTImageJ. In ImageJ 1 (Java 22 or later) the `plugins` folder is fine.
2. Save the plugin below as `plugins/My_Life.java` (the name needs an underscore) and run it with
   *Plugins > Compile and Run...*. After a restart it is in the *Plugins* menu.

## A complete plugin: the Game of Life

```java
import ij.IJ;
import ij.ImagePlus;
import ij.plugin.PlugIn;
import ij.process.ByteProcessor;
import ijgpu.GPU;
import ijgpu.GPUBuffer;
import ijgpu.GPUException;
import ijgpu.GPUKernel;
import java.util.Random;

public class My_Life implements PlugIn {

    /* One call per cell (x, y). 0 = dead, 255 = alive. The grid is a torus. */
    static final String KERNEL = """
        __kernel void life(__global const uchar *in, __global uchar *out, int w, int h) {
            int x = get_global_id(0), y = get_global_id(1);
            int l = (x + w - 1) % w, r = (x + 1) % w, u = (y + h - 1) % h, d = (y + 1) % h;
            int n = (in[u * w + l] != 0) + (in[u * w + x] != 0) + (in[u * w + r] != 0)
                  + (in[y * w + l] != 0)                          + (in[y * w + r] != 0)
                  + (in[d * w + l] != 0) + (in[d * w + x] != 0) + (in[d * w + r] != 0);
            int alive = in[y * w + x] != 0;
            out[y * w + x] = (n == 3 || (alive && n == 2)) ? 255 : 0;
        }
        """;

    public void run(String arg) {
        int w = 2000, h = 2000;
        ByteProcessor ip = new ByteProcessor(w, h);
        byte[] cells = (byte[]) ip.getPixels();
        Random random = new Random();
        for (int i = 0; i < cells.length; i++)
            cells[i] = random.nextDouble() < 0.3 ? (byte) 255 : 0;
        ImagePlus imp = new ImagePlus("My Life", ip);
        imp.show();

        GPU gpu;
        try {
            gpu = GPU.get();                          // the GPU (opened once, shared)
        } catch (GPUException e) {
            IJ.error("My Life", e.getMessage());      // no Metal or OpenCL
            return;
        }
        GPUBuffer a = gpu.buffer(cells);              // this generation, on the GPU
        GPUBuffer b = gpu.buffer((long) w * h);       // the next one (bytes)
        GPUKernel life = gpu.kernel(KERNEL, "life");  // compiled once, cached
        try {
            for (int gen = 1; gen <= 5000; gen++) {
                if (IJ.escapePressed() || imp.getWindow() == null) break;
                life.run2D(w, h, a, b, w, h);         // one generation for all cells
                GPUBuffer t = a; a = b; b = t;        // the buffers swap their roles
                if (gen % 5 == 0) {                   // show every 5th generation
                    a.read(cells);                    // waits for the GPU
                    imp.updateAndDraw();
                    IJ.showStatus("Generation " + gen);
                }
            }
        } finally {
            a.close();                                // frees the memory of the GPU
            b.close();
        }
    }
}
```

Press Esc or close the image to stop it.

## How it works

**The kernel** is written in OpenCL C (on Metal it is translated automatically). `run2D(w, h, ...)`
calls it exactly `w × h` times at the same time; in each call `get_global_id(0)` is x
(0 … w − 1) and `get_global_id(1)` is y. A cell can only *read* the old grid and *write* its own
cell of the new grid, so the result doesn't depend on the order of the calls.

**Two buffers ("ping-pong").** A step reads `in` and writes `out`; then the two buffers swap. A
single buffer would mix old and new cells.

**The arguments** of `run2D` after the range are the arguments of the C function, in order:

| Java | C |
|---|---|
| `GPUBuffer` | a pointer: `__global uchar *` for `byte[]` (8-bit images), `ushort *` (`short[]`, 16-bit), `float *` (`float[]`, 32-bit), `uint *` (`int[]`, RGB), `int *` |
| `int`, `long`, `short`, `byte` | `int`, `long`, `short`, `char` |
| `float`, `double` | `float` (a `double` is passed as `float`: many GPUs have no `double`) |
| `boolean` | `int` (0 or 1) |

**Copies.** `gpu.buffer(array)` copies the array to the GPU, `buffer.read(array)` copies it back
and waits until the GPU has finished. The simulation itself never leaves the GPU; only the reads
cost time, so read only the steps you show.

**Edges.** The example wraps around (a torus) with `% w`. For fixed edges clamp the neighbors
instead, e.g. `int l = max(x - 1, 0), r = min(x + 1, w - 1);`, or treat cells outside as dead.

## Variations

The plugin stays the same; only the kernel, the buffers and the arguments change.

### Other rules (HighLife, Day & Night, ...)

Life-like rules are written as B/S ("born with 3, survives with 2 or 3" = B3/S23). As bit masks
(bit n set = n neighbors) one kernel runs all of them:

```c
__kernel void rule(__global const uchar *in, __global uchar *out, int w, int h, int born, int survive) {
    int x = get_global_id(0), y = get_global_id(1);
    int l = (x + w - 1) % w, r = (x + 1) % w, u = (y + h - 1) % h, d = (y + 1) % h;
    int n = (in[u * w + l] != 0) + (in[u * w + x] != 0) + (in[u * w + r] != 0)
          + (in[y * w + l] != 0)                          + (in[y * w + r] != 0)
          + (in[d * w + l] != 0) + (in[d * w + x] != 0) + (in[d * w + r] != 0);
    int mask = in[y * w + x] != 0 ? survive : born;
    out[y * w + x] = ((mask >> n) & 1) ? 255 : 0;
}
```

```java
int born = 1 << 3 | 1 << 6, survive = 1 << 2 | 1 << 3;   // HighLife: B36/S23
rule.run2D(w, h, a, b, w, h, born, survive);
```

Day & Night is B3678/S34678, Seeds B2/S (survive = 0), Conway's Life B3/S23.

### Heat diffusion (32-bit)

A `FloatProcessor` as grid: each step moves a part of the difference to the 4 neighbors
(stable for `k ≤ 0.25`). The edges keep their neighbors inside the image (no flow out).

```c
__kernel void heat(__global const float *in, __global float *out, int w, int h, float k) {
    int x = get_global_id(0), y = get_global_id(1);
    float c = in[y * w + x];
    float sum = in[y * w + max(x - 1, 0)] + in[y * w + min(x + 1, w - 1)]
              + in[max(y - 1, 0) * w + x] + in[min(y + 1, h - 1) * w + x];
    out[y * w + x] = c + k * (sum - 4.0f * c);
}
```

```java
FloatProcessor fp = new FloatProcessor(w, h);              // e.g. hot spots of 1000, the rest 0
GPUBuffer a = gpu.buffer(fp), b = gpu.buffer(fp);           // the pixels of the image
heat.run2D(w, h, a, b, w, h, 0.2f);                         // then swap a and b as above
gpu.read(a, fp);                                            // into the image
fp.resetMinAndMax();
```

### Reaction-diffusion (Gray-Scott)

Two substances u and v in four float buffers (u and v, old and new). Spots, stripes and mazes
form depending on `feed` and `kill` (e.g. 0.037 / 0.06; `du` 0.2, `dv` 0.1). Start with u = 1 and
v = 0 everywhere, and a small square with v = 0.5 in the middle.

```c
float lap(__global const float *p, int x, int y, int w, int h) {
    int l = (x + w - 1) % w, r = (x + 1) % w, u = (y + h - 1) % h, d = (y + 1) % h;
    return p[y * w + l] + p[y * w + r] + p[u * w + x] + p[d * w + x] - 4.0f * p[y * w + x];
}

__kernel void grayScott(__global const float *u, __global const float *v,
                        __global float *u2, __global float *v2,
                        int w, int h, float du, float dv, float feed, float kill) {
    int x = get_global_id(0), y = get_global_id(1), i = y * w + x;
    float uvv = u[i] * v[i] * v[i];
    u2[i] = u[i] + du * lap(u, x, y, w, h) - uvv + feed * (1.0f - u[i]);
    v2[i] = v[i] + dv * lap(v, x, y, w, h) + uvv - (feed + kill) * v[i];
}
```

```java
grayScott.run2D(w, h, u, v, u2, v2, w, h, 0.2f, 0.1f, 0.037f, 0.06f);
GPUBuffer t = u; u = u2; u2 = t;  t = v; v = v2; v2 = t;   // both pairs swap
```

Show `v` (`gpu.read(v, fp)`) every 50–100 steps: the patterns grow slowly.

### Random numbers: a forest fire

A kernel has no `Random`. A hash of the cell and the step number gives each cell its own random
number in every step, without any state on the GPU. Forest fire: an empty cell (0) grows a tree
(1) with probability `grow`, a tree catches fire (2) from a burning neighbor or by lightning
(`lightning`), a fire burns out.

```c
uint hash(uint a) {                                  /* integer hash (Wang) */
    a = (a ^ 61u) ^ (a >> 16); a *= 9u; a ^= a >> 4; a *= 0x27d4eb2du; a ^= a >> 15;
    return a;
}

float random(int x, int y, int step, int w) {        /* 0 <= random < 1 */
    return (hash((uint)(y * w + x) ^ hash((uint)step)) & 0xFFFFFF) / 16777216.0f;
}

__kernel void fire(__global const uchar *in, __global uchar *out, int w, int h,
                   int step, float grow, float lightning) {
    int x = get_global_id(0), y = get_global_id(1), i = y * w + x;
    uchar c = in[i];
    float p = random(x, y, step, w);
    if (c == 0) {
        out[i] = p < grow ? 1 : 0;
    } else if (c == 2) {
        out[i] = 0;                                  /* burnt out */
    } else {
        int l = max(x - 1, 0), r = min(x + 1, w - 1), u = max(y - 1, 0), d = min(y + 1, h - 1);
        int burning = in[y * w + l] == 2 || in[y * w + r] == 2 || in[u * w + x] == 2 || in[d * w + x] == 2;
        out[i] = (burning || p < lightning) ? 2 : 1;
    }
}
```

```java
fire.run2D(w, h, a, b, w, h, step, 0.01f, 0.00001f);       // pass the step number each time
```

The states 0, 1, 2 are dark in an 8-bit image; show them with a lookup table
(*Image > Lookup Tables*) or multiply them for display (e.g. `imp.setDisplayRange(0, 2)`).

## Tips

* **Show less often than you compute.** Reading and drawing a 10000 × 10000 image takes longer than
  a step on the GPU. Several steps per frame (`gen % 5 == 0`) make the simulation much faster.
* **Very large grids in SWTImageJ:** `ij.gui.ImageCanvas.setViewportMegapixels(4)` draws only the
  visible region (the Game of Life plugin of this jar does this, see its source).
* **Long runs:** a kernel that runs for seconds can freeze the screen. Split it with
  `run(offset, range, args...)` into parts.
* **Metal:** kernels must not use `__local` memory, barriers or atomics (they can't be translated);
  choose OpenCL for those in *Plugins > GPU > GPU Device*. Everything on this page works on both.
* **Errors in a kernel:** `gpu.kernel(...)` throws a `GPUException` with the messages of the compiler
  and the numbered source.
* **Compare with Java:** for a new rule, run a small grid once on the CPU in plain Java and compare
  it with the GPU result before going big.
* **Free the buffers** with `close()` (in `finally`), or the memory of the GPU stays in use until
  SWTImageJ quits.
