# SWTImageJ GPU Plugins (Metal, OpenCL)

An add-on for SWTImageJ: ImageJ operations and own kernels on the GPU with Metal (macOS) or
OpenCL (all systems), called directly with the Foreign Function & Memory API of Java: no library
is needed. Metal and OpenCL are part of macOS (also on Apple Silicon); OpenCL comes with the
driver of the graphics card on Windows (`OpenCL.dll`) and Linux (`libOpenCL.so.1`). Start Java with `--enable-native-access=ALL-UNNAMED`,
else Java prints a warning (later Java versions will block native access).

## Installation

Copy `GPU_Plugins.jar` into the plugins folder of SWTImageJ and restart SWTImageJ. Nothing is
loaded until a GPU command is used; without a GPU API the commands show the reason in an error dialog.

The plugins also run in ImageJ 1 with AWT (tested with ImageJ 1.54u: the same results, Metal and
OpenCL, with the user interface and with `-batch`). They need Java 22 or later (the Foreign
Function & Memory API): the ImageJ download with its own Java 8 or 13 and Fiji with Java 21 can't
load them. Start ImageJ with a newer Java instead, e.g.
`java --enable-native-access=ALL-UNNAMED -jar ij.jar` (with the jar in `plugins`). Only the Game of
Life uses the viewport of SWTImageJ when it exists.

| System | API |
|---|---|
| macOS | Metal (default) and OpenCL: part of the system |
| Windows | Comes with the driver of the graphics card (NVIDIA, AMD, Intel) |
| Linux | The ICD loader (package `ocl-icd-libopencl1`) and the OpenCL driver of the GPU: NVIDIA (with its driver), AMD (ROCm), Intel (`intel-opencl-icd`), others (Mesa `rusticl`) |

## The API: Metal or OpenCL

On macOS the plugins use Metal, the GPU API of Apple; OpenCL is deprecated by Apple (still
included). Other systems use OpenCL. Plugins > GPU > GPU Device chooses the API: Automatic (Metal
on macOS, else OpenCL), Metal or OpenCL (saved in the preferences as `ijgpu.api`, used after a
restart; also the Java property `-Dijgpu.api=metal`, `opencl` or `auto`).

All kernels, also own kernels, are written in OpenCL C. With Metal they are translated to the
Metal Shading Language and compiled by Metal (without fast math: the results are the same as
with OpenCL). The translation covers kernels which work on buffers element by element (all
kernels of the plugins): `__global` and `__constant` pointers, numbers as arguments,
`get_global_id`, the math functions, `as_uint`/`as_float`, own helper functions. Kernels with
local memory, barriers, atomics or images can't be translated: they throw a `GPUException`; use
the API OpenCL for them. A compiler error shows the translated program with line numbers.

On Apple Silicon, Metal buffers are memory of the CPU and the GPU at the same time (copies are
memory copies), and the kernel runs are collected in command buffers (less time per run).

## The GPU device

All devices of the API are listed (Plugins > GPU > GPU Info; Automatic on macOS: the Metal and
the OpenCL devices) and the best one is used (on macOS a Metal device):
a GPU before other devices (e.g. OpenCL on the CPU), a dedicated GPU (own memory) before an
integrated one, then more memory and compute units. Plugins > GPU > GPU Device chooses another
device (saved in the preferences as `ijgpu.device`, used after a restart; also the Java property
`-Dijgpu.device=NVIDIA`, a part of the name).

Two more Java properties: `-Dijgpu.opencl.library=/path/to/libOpenCL.so.1` loads this OpenCL
library instead of the one of the system (e.g. an OpenCL installed with conda), and
`-Dijgpu.trace=true` prints the name of each kernel before its first run to the error output
(shows which kernel a crashing driver compiled).

OpenCL on the CPU with POCL: POCL's LLVM replaces the signal handlers of the JVM, and Java may
then crash at random places. Start Java with the signal chaining library of the JDK:
`LD_PRELOAD=$JAVA_HOME/lib/libjsig.so` (Linux) or
`DYLD_INSERT_LIBRARIES=$JAVA_HOME/lib/libjsig.dylib` (macOS).

Limits of the device are respected:

* **The size of a buffer.** Many GPUs allow only a part of their memory (often a quarter) in one
  buffer. Stack operations then work on parts of the stack (with the slices around each part
  which the filter needs); an image too large for one buffer gives a clear error message.
* **The time of a kernel.** Windows resets the graphics driver if a kernel runs longer than about
  2 seconds (Linux with a display: similar). Long work (large medians, 3D filters) is therefore
  split into several short kernel runs.

## The menu Plugins > GPU

The results equal those of ImageJ: 8-bit, 16-bit and RGB images to at most 1 (rounding), 32-bit
images to rounding differences of float (compared with ImageJ for all commands and types). The
2D commands work on 8-bit, 16-bit, 32-bit and RGB images, stacks (all slices), selections and
Undo. The command names start with "GPU" (ImageJ needs unique names); the macro recorder
records them, e.g. `run("GPU Median...", "radius=3");`.

| Submenu | Commands | As in ImageJ |
|---|---|---|
| Filters | Gaussian Blur, Convolve, Mean, Minimum, Maximum, Median, Variance, Unsharp Mask, Smooth, Sharpen, Find Edges | Process > Filters, Smooth, Sharpen, Find Edges |
| | Kuwahara, Bilateral Filter, Anisotropic Diffusion (Perona and Malik): smooth, keep edges | Not in ImageJ (definitions below) |
| Noise | Despeckle, Remove Outliers | Process > Noise |
| Morphology | Open, Close, Top Hat (gray level, circular kernels) | Process > Filters |
| Background | Subtract Background: rolling ball and sliding paraboloid, all options (light background, separate colors, create background, disable smoothing); the same results as ImageJ | Process > Subtract Background |
| | Median Polish: subtracts the median of each column, then the local median of each row (segments, linear between them), noisy columns scaled down; e.g. stripes and drifts in GC-IMS data. Macro: `run("GPU Median Polish...", "segments=12 equalize")` | – |
| Math | Add, Subtract, Multiply, Divide, Min, Max, Gamma, Log, Exp, Square, Square Root, Abs, Reciprocal, Invert, Formula | Process > Math (the rules of each type, e.g. 8-bit log scaled to 0 - 255) |
| Analysis | Find Maxima: all outputs (single points, maxima within tolerance, segmented, point selection, list, count), strict, exclude edge maxima, light background, above lower threshold; the same maxima in the same order as ImageJ. Segmented: the watershed of ImageJ | Process > Find Maxima |
| FFT | Bandpass Filter: all options (stripes, autoscale, saturate, display filter, stacks) | Process > FFT > Bandpass Filter |
| Deconvolution | Richardson-Lucy Deconvolution (2D slice by slice or 3D, each channel and frame; a measured or computed PSF), PSF (computes the one of a widefield or confocal microscope) | Not in ImageJ (see below) |
| Stacks | Z Project (average, max, min, sum, standard deviation, median), Gaussian Blur 3D, Mean 3D, Minimum 3D, Maximum 3D, Median 3D, Variance 3D | Image > Stacks > Z Project, Process > Filters > 3D filters |
| | Convolve 3D (a kernel of slices separated by empty lines), Open 3D, Close 3D, Top Hat 3D (ellipsoids of Minimum/Maximum 3D) | Not in ImageJ |
| | Image Calculator (Add, Subtract, Multiply, Divide, AND, OR, XOR, Min, Max, Average, Difference, Copy; 32-bit result) | Process > Image Calculator |
| | Game of Life (10000 x 10000), an own kernel with 100 million cells (Esc stops it) | |
| | Benchmark: the GPU against ImageJ on a 4096 x 4096 image (times and differences in the Log) | |
| | Device: the choice of the API (Metal, OpenCL) and the device (see below) | |
| | Info: the device in use, the API and all devices | |

Exceptions: RGB stacks are projected only with max, min and median (ImageJ scales the other
projections of RGB); Formula uses OpenCL C (`v` the value; `x`, `y`, `width`, `height`).

### Deconvolution

`GPU Richardson-Lucy Deconvolution...` removes the blur of the microscope. It needs the point spread function (PSF),
the image of a point: an open image (measured with small beads, its background subtracted, with the pixel size and
the z step of the image), the result of `GPU PSF...`, or a Gaussian. For a stack a PSF with slices deconvolves the
volume, for single images (or with 3D off) its middle slice is used.

* **Iterations**: 10 - 50; more of them sharpen more, but also increase the noise.
* **Regularization** (total variation, Dey et al. 2006): keeps the noise low, e.g. 0.002; 0: none.
* **Background**: the offset of the camera, subtracted before. With an offset which is too low the result stays blurred.
* The pixels around the image are its mirrored pixels. Within about the size of the PSF from the edges the result
  depends on this assumption. Images which are too large for the GPU are cut into overlapping tiles.

The method keeps the sum of the intensities and has no negative values. `GPU PSF...` calculates with the scalar theory
for an objective without aberrations: for measurements of small structures a measured PSF is better.

```
run("GPU PSF...", "type=Confocal numerical=1.4 refractive=1.515 emission=520 excitation=488 pixel=65 z_step=200 size=65 slices=33");
run("GPU Richardson-Lucy Deconvolution...", "psf=PSF iterations=20 regularization=0.002 background=100 centre 3d");
```

## The API (package `ijgpu`)

| Class | Purpose |
|---|---|
| `GPU` | The device (`GPU.get()`, shared), buffers, kernels and the operations below |
| `GPUBuffer` | Memory on the GPU: `write(array)`, `read(array)` (also at a position), `copyFrom(buffer)`, `close()` |
| `GPUKernel` | A `__kernel` function in OpenCL C: `run1D(n, args...)`, `run2D(w, h, args...)`, `run3D(...)` |
| `GPUException` | An error with the name of the OpenCL error, the Metal error or the messages of the compiler |

```java
import ijgpu.*;

GPU gpu = GPU.get();                                  // GPUException without a GPU API
gpu.median(ip, 2);                                    // the image (all channels of RGB)
gpu.gaussianBlur(ip, 2.0);
gpu.math(ip, "gamma", 0.5);                           // GPU.MATH: add, subtract, ..., invert
gpu.map(ip, "v > 128 ? 255 : 0");                     // a formula in OpenCL C
gpu.calculate(ip1, ip2, "difference");                // GPU.CALCULATOR: ip1 = ip1 op ip2
ImageProcessor max = gpu.zProject(stack, "max");      // GPU.PROJECTIONS: avg, max, min, sum, sd, median
ImageStack median = gpu.filter3D(stack, "median", 2, 2, 1);   // GPU.FILTERS_3D: mean, min, max, var, median
gpu.gaussianBlur3D(stack, 2, 2, 1);
ImageStack sharp = gpu.deconvolve(stack, psf, 20);    // Richardson-Lucy, 20 iterations, 32-bit
```

Also `convolve`, `smooth`, `sharpen`, `findEdges`, `mean`, `minimum`, `maximum`, `variance`,
`despeckle`, `removeOutliers`, `unsharpMask`, `open`, `close`, `topHat`, `subtractBackground`,
`getMaxima` and `findMaxima` (as `MaximumFinder`), `bandpassFilter`, `kuwahara`, `bilateral`,
`anisotropicDiffusion`, `convolve3D`, `open3D`, `close3D` and `topHat3D`.

The filters which are not in ImageJ:

| Filter | Definition |
|---|---|
| Kuwahara (radius r) | Each pixel the mean of the one of the 4 squares of (r + 1) x (r + 1) pixels with the pixel in a corner which has the smallest variance (the first of equal ones); outside of the image the nearest pixel |
| Bilateral (sigma spatial, sigma range) | The mean of the pixels within 2.5 sigma spatial, weighted by exp(-distance² / 2 sigma spatial²) · exp(-difference² / 2 sigma range²); pixels outside of the image don't count |
| Anisotropic diffusion (iterations, kappa, lambda) | Each iteration: v += lambda · Σ c(d) · d over the 4 neighbors (d the difference), c(d) = exp(-(d/kappa)²) or 1 / (1 + (d/kappa)²); no flow across the edges of the image; lambda ≤ 0.25 |
| Convolve 3D | The sum of kernel x voxel (times 1 / sum of the kernel if normalized); outside of the stack the nearest voxel |
| Open, Close, Top Hat 3D | Minimum 3D then Maximum 3D, the reverse, the stack minus the opening (light background: the closing minus the stack) |

Own plugins and scripts use the API with `import ijgpu.*;` when `GPU_Plugins.jar` is in the
plugins folder. For compiling own plugins in SWTImageJ (Compile and Run), put the jar into
`plugins/jars` instead: the compiler only adds jars with an underscore from that folder (the
menus are installed from there as well).

## Own kernels

```java
GPUBuffer pixels = gpu.buffer(fp);                           // a FloatProcessor on the GPU
GPUKernel gamma = gpu.kernel("""
    __kernel void gamma(__global float *p, int width, float g) {
        int x = get_global_id(0), y = get_global_id(1);   // the pixel of this call
        p[y * width + x] = 255.0f * pow(p[y * width + x] / 255.0f, g);
    }""", "gamma");                                          // compiled once, cached
gamma.run2D(fp.getWidth(), fp.getHeight(), pixels, fp.getWidth(), 0.5f);
gpu.read(pixels, fp);                                        // waits for the GPU
pixels.close();
```

How to write a simulation such as the Game of Life (a complete plugin, other rules, diffusion,
reaction-diffusion, random numbers): [docs/simulations.md](../docs/simulations.md).

Kernel arguments: `GPUBuffer` (a pointer), `Integer`, `Float`, `Double` (passed as `float`: many
GPUs have no `double`), `Long`, `Short`, `Byte`, `Boolean` (an `int`). The buffers of images
have the C types `uchar` (8-bit), `ushort` (16-bit), `float` (32-bit) and `uint` (RGB).

## Macros

Besides the menu commands (`run("GPU ...")`), static methods for the current image (slice), with
Undo; they return the time in ms:

```javascript
print(call("ijgpu.GPU.info"));
call("ijgpu.GPU.median", "3");              // also mean, minimum, maximum, variance, open, close
call("ijgpu.GPU.gaussianBlur", "2");
call("ijgpu.GPU.math", "gamma", "0.5");
call("ijgpu.GPU.map", "255 - v");
call("ijgpu.GPU.convolve", "-1 -1 -1\n-1 8 -1\n-1 -1 -1", "false");
```

## Tests

`src/test/java` compares all operations with ImageJ (8-bit, 16-bit, 32-bit and RGB images and
stacks), once normally and once with tiny limits which force the split into parts. The workflow
`.github/workflows/compare-with-imagej.yml` runs it on Linux and Windows with OpenCL on the CPU
(POCL): it checks the code and the results on each system, not the GPU drivers. Locally (after the
Tycho build of SWTImageJ, which downloads the bundles):

```
java --enable-native-access=ALL-UNNAMED -cp target/test-classes ijgpu.ImageJLauncher \
    target/classes target/test-classes lib/org.eclipse.swt.imagej.jar ~/.m2/repository/p2/osgi/bundle
```

(macOS: add `-XstartOnFirstThread`; Linux without a display: `xvfb-run`; `-Dijgpu.api=metal` or
`opencl` tests one API.) Subtract Background (all options, radii 3 to 120), Find Maxima (192 cases,
also plateaus and NaN) and the Bandpass Filter are compared with ImageJ, the filters which are
not in ImageJ with Java implementations of their definitions. Tested on a GPU: macOS (Apple M1 Max) with Metal and with OpenCL (the
same results). Linux and Windows: the workflow (OpenCL on the CPU); on their GPUs Plugins > GPU >
GPU Benchmark shows the speed and the largest difference to ImageJ.

## Speed (Apple M1 Max, the GPU times include the copies to and from the GPU)

| Operation | ImageJ (CPU, all cores) | GPU |
|---|---|---|
| Median, radius 5 (4096 x 4096 float) | 2341 ms | 190 ms |
| Convolution 9 x 9 (4096 x 4096 float) | 1909 ms | 19 ms |
| Gaussian blur, sigma 4 (4096 x 4096 float) | 62 ms | 19 ms |
| Maximum, radius 5 (4096 x 4096 float) | 71 ms | 21 ms |
| Median 3D, radius 2 (512 x 512 x 64, 16-bit) | 1471 ms | 490 ms |
| Z Project median (512 x 512 x 64, 16-bit) | 424 ms | 56 ms |
| Game of Life step (own kernel, 8-bit, 4096 x 4096) | 14 ms (Java, 10 cores) | 0.65 ms |
| Subtract Background, rolling ball 10 / 50 / 100 (4096 x 4096 float) | 10.7 s / 1.05 s / 2.7 s | 70 / 30 / 46 ms |
| Subtract Background, sliding paraboloid 50 (4096 x 4096 float) | 2.1 - 2.8 s | 0.56 - 0.9 s |
| Find Maxima, prominence 1 / 10 (4096 x 4096 noise, float) | 523 / 413 ms | 171 / 87 ms |
| Find Maxima, prominence 1 / 10 (4096 x 4096 noise, 8-bit) | 1160 / 958 ms | 233 / 133 ms |
| Bandpass Filter 40 / 3 (2048 x 2048 / 4096 x 4096 float) | 913 / 3960 ms | 78 / 305 ms |
| Open 3D radius 3, 3, 2 (512 x 512 x 64, 16-bit) | 2114 ms | 154 ms |
| Kuwahara radius 5 (4096 x 4096 float) | | 47 ms |
| Bilateral sigma 2 / 5 (4096 x 4096 float) | | 60 / 211 ms |
| Anisotropic diffusion, 50 iterations (4096 x 4096 float) | | 97 ms |
| Convolve 3D 7 x 7 x 7 (512 x 512 x 64, 16-bit) | | 78 ms |
| Deconvolution, 20 iterations (2048 x 2048, PSF 31 x 31) | | 0.31 s |
| Deconvolution, 20 iterations (512 x 512 x 64, PSF 17 x 17 x 17) | | 2.5 s |
| Deconvolution, 20 iterations (2048 x 2048 x 100, PSF 33 x 33 x 33) | | 46 s |

Find Maxima: the GPU removes most candidates (the maxima which are not prominent enough); the
CPU checks the rest as ImageJ does. With few maxima on large noise-free images the gain is
smaller. The sliding paraboloid runs along lines, which suits the GPU less.

Metal and OpenCL on the same GPU (Apple M1 Max, 4096 x 4096 float, with the copies):

| Operation | Metal | OpenCL |
|---|---|---|
| Gaussian blur, sigma 2 | 19 ms | 19 ms |
| Median, radius 2 | 63 ms | 67 ms |
| Median, radius 5 | 192 ms | 240 ms |
| Maximum, radius 4 | 25 ms | 20 ms |
| Formula (`map`) | 13 ms | 13 ms |
| A short kernel run (1024 elements) | 6 µs | 8 µs |

Large neighborhoods (median, rank filters, large kernels, 3D filters) and functions such as
gamma, log and exp of 32-bit images (gamma: 350 ms in ImageJ, 16 ms on the GPU) gain most.
Simple arithmetic (Add, Multiply, Image Calculator, Smooth) is limited by the copies (about
15 ms for a 4096 x 4096 image) and is hardly faster than ImageJ: it is useful in chains on
buffers which stay on the GPU. Plugins > GPU > GPU Benchmark measures your GPU.
