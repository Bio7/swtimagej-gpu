# SWTImageJ GPU Plugins

ImageJ operations on the GPU with Metal (macOS) or OpenCL, called directly with the Foreign
Function & Memory API of Java: no native library to install besides the GPU driver, the same
results as ImageJ. For SWTImageJ and ImageJ 1 (Java 22 or later).

Filters, noise, morphology, math, image calculator, Z project and 3D filters, Subtract
Background (rolling ball, sliding paraboloid), Find Maxima, FFT Bandpass Filter, Kuwahara,
bilateral filter, anisotropic diffusion, 3D convolution and morphology, Median Polish, and an
API for own OpenCL kernels.

## Supported operations and macro calls

All commands are in the menu **Plugins > GPU**. They work on the current image (8-bit, 16-bit,
32-bit and RGB; a selection limits the 2D filters to it) and give the same results as the
ImageJ command named in the last column (8/16-bit and RGB within 1, 32-bit within rounding).
In a macro, call them with `run("<command>", "<options>")`, like the ImageJ commands; the macro
recorder (Plugins > Macros > Record...) records them as well.

### Filters, noise, morphology

| Command | Macro call | As in ImageJ |
|---|---|---|
| GPU Gaussian Blur... | `run("GPU Gaussian Blur...", "sigma=2");` | Process > Filters > Gaussian Blur |
| GPU Convolve... | `run("GPU Convolve...", "text1=[-1 -1 -1\n-1 8 -1\n-1 -1 -1] normalize");` | Process > Filters > Convolve |
| GPU Mean... | `run("GPU Mean...", "radius=2");` | Process > Filters > Mean |
| GPU Minimum... / Maximum... / Median... / Variance... | `run("GPU Median...", "radius=2");` | Process > Filters |
| GPU Unsharp Mask... | `run("GPU Unsharp Mask...", "sigma=1 mask=0.6");` | Process > Filters > Unsharp Mask |
| GPU Smooth / Sharpen / Find Edges | `run("GPU Smooth");` | Process > Smooth, Sharpen, Find Edges |
| GPU Despeckle | `run("GPU Despeckle");` | Process > Noise > Despeckle |
| GPU Remove Outliers... | `run("GPU Remove Outliers...", "radius=2 threshold=50 which=Bright");` | Process > Noise > Remove Outliers |
| GPU Open... / Close... | `run("GPU Open...", "radius=3");` | Process > Filters > Minimum/Maximum (gray level) |
| GPU Top Hat... | `run("GPU Top Hat...", "radius=10 light");` (`don't`: only the open) | Process > Filters > Top Hat |
| GPU Kuwahara... | `run("GPU Kuwahara...", "radius=3");` | – (edge-preserving smoothing) |
| GPU Bilateral Filter... | `run("GPU Bilateral Filter...", "spatial=3 range=30");` | – |
| GPU Anisotropic Diffusion... | `run("GPU Anisotropic Diffusion...", "iterations=20 kappa=20 lambda=0.2 conduction=[Exponential (sharp edges)]");` | – (Perona and Malik) |

### Background, maxima, FFT

| Command | Macro call | As in ImageJ |
|---|---|---|
| GPU Subtract Background... | `run("GPU Subtract Background...", "rolling=50 light sliding");` (also `separate`, `create`, `disable`) | Process > Subtract Background |
| GPU Median Polish... | `run("GPU Median Polish...", "segments=12 equalize");` | – (stripes and drifts, e.g. GC-IMS) |
| GPU Find Maxima... | `run("GPU Find Maxima...", "prominence=10 strict exclude output=[Point Selection]");` (also `light`, `above`; output `[Single Points]`, `[Maxima Within Tolerance]`, `[Segmented Particles]`, `List`, `Count`) | Process > Find Maxima (the same maxima in the same order) |
| GPU Bandpass Filter... | `run("GPU Bandpass Filter...", "filter_large=40 filter_small=3 suppress=None tolerance=5 autoscale saturate");` (also `display`, `process` for the stack) | Process > FFT > Bandpass Filter |

### Math and image calculator

| Command | Macro call | As in ImageJ |
|---|---|---|
| GPU Add... / Subtract... / Multiply... / Divide... / Min... / Max... / Gamma... | `run("GPU Multiply...", "value=1.5");` | Process > Math |
| GPU Log / Exp / Square / Square Root / Abs / Reciprocal / Invert | `run("GPU Log");` | Process > Math, Edit > Invert |
| GPU Formula... | `run("GPU Formula...", "formula=[v > 128 ? 255 : 0]");` (OpenCL C; `v` the value, `x`, `y`, `width`, `height`) | Process > Math > Macro |
| GPU Image Calculator... | `run("GPU Image Calculator...", "image1=a.tif operation=Difference image2=b.tif create 32-bit");` | Process > Image Calculator |

### Stacks (3D)

| Command | Macro call | As in ImageJ |
|---|---|---|
| GPU Z Project... | `run("GPU Z Project...", "projection=[Max Intensity]");` (also `[Average Intensity]`, `[Min Intensity]`, `[Sum Slices]`, `[Standard Deviation]`, `Median`) | Image > Stacks > Z Project |
| GPU Gaussian Blur 3D... | `run("GPU Gaussian Blur 3D...", "x=2 y=2 z=1");` | Process > Filters > Gaussian Blur 3D |
| GPU Mean 3D... / Minimum 3D... / Maximum 3D... / Median 3D... / Variance 3D... | `run("GPU Median 3D...", "x=2 y=2 z=1");` | Process > Filters > 3D filters |
| GPU Open 3D... / Close 3D... | `run("GPU Open 3D...", "x=2 y=2 z=1");` | Minimum 3D, then Maximum 3D (or the reverse) |
| GPU Top Hat 3D... | `run("GPU Top Hat 3D...", "x=2 y=2 z=1 light");` | – |
| GPU Convolve 3D... | `run("GPU Convolve 3D...", "text1=[0 1 0\n1 1 1\n0 1 0\n\n1 1 1\n1 1 1\n1 1 1\n\n0 1 0\n1 1 1\n0 1 0] normalize");` (slices separated by an empty line) | – |

### Tools

| Command | Macro call |
|---|---|
| GPU Info | `run("GPU Info");` or `print(call("ijgpu.GPU.info"));` |
| GPU Device... | `run("GPU Device...");` (the API: Metal, OpenCL or automatic, and the device; also `-Dijgpu.api=metal\|opencl`) |
| GPU Benchmark | `run("GPU Benchmark");` (the GPU against ImageJ, times and differences in the Log) |
| GPU Game of Life (10000 x 10000) | `run("GPU Game of Life (10000 x 10000)");` (an own kernel, Esc stops it) |

### Short macro functions

Static functions for the current image (slice), with Undo; they return the time in ms:

```javascript
print(call("ijgpu.GPU.info"));                     // the device and the API
call("ijgpu.GPU.gaussianBlur", "2");
call("ijgpu.GPU.median", "3");                     // also mean, minimum, maximum, variance, open, close
call("ijgpu.GPU.unsharpMask", "1", "0.6");
call("ijgpu.GPU.math", "gamma", "0.5");            // add, subtract, multiply, divide, min, max, gamma,
                                                   // log, exp, square, sqrt, abs, reciprocal, invert
call("ijgpu.GPU.map", "255 - v");                  // a formula in OpenCL C
call("ijgpu.GPU.convolve", "-1 -1 -1\n-1 8 -1\n-1 -1 -1", "false");
call("ijgpu.GPU.medianPolish", "12", "true");
call("ijgpu.GPU.smooth");                          // also sharpen, findEdges, despeckle
```

A macro which uses the GPU only if the plugin is installed:

```javascript
gpu = false;
List.setCommands;
if (List.get("GPU Median...") != "")
    gpu = !startsWith(call("ijgpu.GPU.info"), "No GPU");
List.clear();
if (gpu)
    run("GPU Median...", "radius=2");
else
    run("Median...", "radius=2");
```

## Use in plugins and scripts (Java API)

Put `GPU_Plugins.jar` into the plugins folder (for compiling own plugins in SWTImageJ into
`plugins/jars`) and `import ijgpu.*;`. `GPU.get()` opens the device once (shared); the methods
work in place on an `ImageProcessor` (all channels of RGB) or return a new stack/processor.

```java
import ij.IJ;
import ij.ImagePlus;
import ij.plugin.PlugIn;
import ij.process.ImageProcessor;
import ijgpu.GPU;
import ijgpu.GPUException;

public class My_GPU_Filter implements PlugIn {

    public void run(String arg) {
        ImagePlus imp = IJ.getImage();
        ImageProcessor ip = imp.getProcessor();
        try {
            GPU gpu = GPU.get();                                 // GPUException: no GPU API
            gpu.subtractBackground(ip, 50, false, false, false, true, false);
            gpu.median(ip, 2);
            java.awt.Polygon maxima = gpu.getMaxima(ip, 10, true, false);
            imp.updateAndDraw();
            IJ.log(maxima.npoints + " maxima on " + gpu.getName() + " (" + gpu.getAPI() + ")");
        } catch (GPUException e) {
            IJ.error("GPU", e.getMessage());
        }
    }
}
```

| Group | Methods of `GPU` |
|---|---|
| Filters | `gaussianBlur(ip, sigma)`, `convolve(ip, kernel, kw, kh, normalize)`, `mean`, `minimum`, `maximum`, `median`, `variance` `(ip, radius)`, `unsharpMask(ip, sigma, weight)`, `smooth(ip)`, `sharpen(ip)`, `findEdges(ip)` |
| Noise, morphology | `despeckle(ip)`, `removeOutliers(ip, radius, threshold, bright)`, `open`, `close` `(ip, radius)`, `topHat(ip, radius, lightBackground, dontSubtract)` |
| Edge-preserving | `kuwahara(ip, radius)`, `bilateral(ip, sigmaSpatial, sigmaRange)`, `anisotropicDiffusion(ip, iterations, kappa, lambda, exponential)` |
| Background | `subtractBackground(ip, radius, lightBackground, createBackground, paraboloid, presmooth, separateColors)`, `medianPolish(ip, rectangle, segments, equalize)` |
| Maxima | `getMaxima(ip, prominence, strict, excludeOnEdges)` (a `Polygon`, as `MaximumFinder.getMaxima`), `findMaxima(ip, prominence, strict, threshold, outputType, excludeOnEdges)` (a `ByteProcessor`: single points 0 or maxima within tolerance 1) |
| FFT | `bandpassFilter(ip, filterLarge, filterSmall, stripes, tolerance, autoscale, saturate)` (stripes: 0 none, 1 horizontal, 2 vertical) |
| Math | `math(ip, operation, value)` (`GPU.MATH`), `map(ip, formula)`, `calculate(ip1, ip2, operation)` (`GPU.CALCULATOR`: ip1 = ip1 op ip2) |
| Stacks | `zProject(stack, method)` (`GPU.PROJECTIONS`: avg, max, min, sum, sd, median), `filter3D(stack, filter, rx, ry, rz)` (`GPU.FILTERS_3D`: mean, min, max, var, median), `gaussianBlur3D(stack, sx, sy, sz)`, `convolve3D(stack, kernel, kw, kh, kd, normalize)`, `open3D`, `close3D` `(stack, rx, ry, rz)`, `topHat3D(stack, rx, ry, rz, lightBackground)` |
| Device | `GPU.isAvailable()`, `getName()`, `getAPI()` (Metal or OpenCL), `getPlatform()`, `getMemory()`, `isGPU()` |

### Own kernels

Kernels are written in OpenCL C; on Metal they are translated automatically (no `__local`
memory, barriers or atomics there: use the OpenCL API for those).

```java
GPU gpu = GPU.get();
GPUBuffer pixels = gpu.buffer(fp);                         // a FloatProcessor on the GPU
GPUKernel gamma = gpu.kernel("""
    __kernel void gamma(__global float *p, int width, float g) {
        int x = get_global_id(0), y = get_global_id(1);    // the pixel of this call
        p[y * width + x] = 255.0f * pow(p[y * width + x] / 255.0f, g);
    }""", "gamma");                                        // compiled once, cached
gamma.run2D(fp.getWidth(), fp.getHeight(), pixels, fp.getWidth(), 0.5f);
gpu.read(pixels, fp);                                      // waits for the GPU
pixels.close();
```

**Simulations** (Game of Life, other cellular automata, diffusion, reaction-diffusion, random
numbers in kernels): a step-by-step guide with a complete plugin in
[docs/simulations.md](docs/simulations.md).

More details (all commands, tests, speed): [swtimagej-gpu/README.md](swtimagej-gpu/README.md).

### Installation

Download `GPU_Plugins.jar` from the [Releases](https://github.com/Bio7/swtimagej-gpu/releases),
copy it into the plugins folder of SWTImageJ (or ImageJ) and restart it (menu Plugins > GPU).

A release is made by pushing a tag of the version in `swtimagej-gpu/pom.xml`
(`git tag v1.0.0 && git push origin v1.0.0`): the jar is built, all operations are compared with
ImageJ on Linux and Windows, then the release with the jar is published.

* **Source code (Maven/Eclipse project) and documentation:** [swtimagej-gpu/](swtimagej-gpu/README.md)
* **Build:** [BUILDING.md](swtimagej-gpu/BUILDING.md)
* **License:** [Eclipse Public License 2.0](LICENSE)
