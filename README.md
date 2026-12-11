# SWTImageJ GPU Plugins

ImageJ operations on the GPU with Metal (macOS) or OpenCL, called directly with the Foreign
Function & Memory API of Java: no native library to install besides the GPU driver, the same
results as ImageJ. For SWTImageJ and ImageJ 1 (Java 22 or later).

Filters, noise, morphology, math, image calculator, Z project and 3D filters, Subtract
Background (rolling ball, sliding paraboloid), Find Maxima, FFT Bandpass Filter, Kuwahara,
bilateral filter, anisotropic diffusion, 3D convolution and morphology, Median Polish, and an
API for own OpenCL kernels.

### Installation

Copy `GPU_Plugins.jar` into the plugins folder of SWTImageJ (or ImageJ) and restart it
(menu Plugins > GPU).

* **Source code (Maven/Eclipse project) and documentation:** [swtimagej-gpu/](swtimagej-gpu/README.md)
* **Build:** [BUILDING.md](swtimagej-gpu/BUILDING.md)
* **License:** [Eclipse Public License 2.0](LICENSE)
