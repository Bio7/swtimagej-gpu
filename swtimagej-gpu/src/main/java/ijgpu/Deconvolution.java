package ijgpu;

import java.util.ArrayList;
import java.util.List;
import java.util.function.DoublePredicate;

import ij.ImageStack;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;

/*
 * Richardson-Lucy deconvolution of slices (2D) or volumes (3D) with the FFT on the GPU:
 *
 *   x(0) = H d,   x(k+1) = x(k) * H^T( d / (H x(k)) ) / (1 - lambda div(grad x(k) / |grad x(k)|))
 *
 * d: the data minus the background, H: the convolution with the point spread function (sum 1), H^T:
 * with the mirrored one, lambda: the total variation regularization of Dey et al. 2006 (0: none).
 * Around the image its mirrored pixels are used, on each side at least the size of the PSF (with
 * less the opposite side of the image has an influence on the edges).
 *
 * All numbers are real: two volumes (slices, tiles) are processed at once as the real and imaginary
 * part of complex numbers (a convolution with a real PSF keeps them apart). The FFT: Stockham passes
 * of radix 4, 2 and 3 along each axis. Images which don't fit into the GPU are cut into
 * overlapping tiles.
 */
final class Deconvolution {

	private static final String KERNELS = """
			/* Element i of the line of this work item along an axis (0 x, 1 y, 2 z) */
			#define LINE \\
			    int g0 = get_global_id(0), g1 = get_global_id(1), g2 = get_global_id(2); \\
			    int stride = axis == 0 ? 1 : axis == 1 ? nx : nx * ny; \\
			    int i = axis == 0 ? g0 : axis == 1 ? g1 : g2; \\
			    int base = (axis == 0 ? 0 : g0) + (axis == 1 ? 0 : g1 * nx) + (axis == 2 ? 0 : g2 * nx * ny); \\
			    int k = i % p;

			float2 times(float2 a, float2 w, int inverse) {
			    float wy = inverse ? -w.y : w.y;
			    float2 r;
			    r.x = a.x * w.x - a.y * wy;
			    r.y = a.x * wy + a.y * w.x;
			    return r;
			}

			/* Times -i (inverse: times i) */
			float2 turn(float2 a, int inverse) {
			    float2 r;
			    r.x = inverse ? -a.y : a.y;
			    r.y = inverse ? a.x : -a.x;
			    return r;
			}

			/* Passes of the Stockham FFT: sub-transforms of size p to r p; tw[j] = exp(-2 pi i j / n) */
			__kernel void pass2(__global const float2 *in, __global float2 *out, int nx, int ny, int axis, int n, int p,
			        __global const float2 *tw, int inverse) {
			    LINE
			    int m = n / 2, s = n / (2 * p);
			    float2 a = in[base + i * stride];
			    float2 b = times(in[base + (i + m) * stride], tw[k * s], inverse);
			    int j = (i - k) * 2 + k;
			    out[base + j * stride] = a + b;
			    out[base + (j + p) * stride] = a - b;
			}

			__kernel void pass3(__global const float2 *in, __global float2 *out, int nx, int ny, int axis, int n, int p,
			        __global const float2 *tw, int inverse) {
			    LINE
			    int m = n / 3, s = n / (3 * p);
			    float2 a = in[base + i * stride];
			    float2 b = times(in[base + (i + m) * stride], tw[k * s], inverse);
			    float2 c = times(in[base + (i + 2 * m) * stride], tw[2 * k * s], inverse);
			    float2 t = b + c, u = a - t * 0.5f, v = turn((b - c) * 0.8660254037844386f, inverse);
			    int j = (i - k) * 3 + k;
			    out[base + j * stride] = a + t;
			    out[base + (j + p) * stride] = u + v;
			    out[base + (j + 2 * p) * stride] = u - v;
			}

			__kernel void pass4(__global const float2 *in, __global float2 *out, int nx, int ny, int axis, int n, int p,
			        __global const float2 *tw, int inverse) {
			    LINE
			    int m = n / 4, s = n / (4 * p);
			    float2 a = in[base + i * stride];
			    float2 b = times(in[base + (i + m) * stride], tw[k * s], inverse);
			    float2 c = times(in[base + (i + 2 * m) * stride], tw[2 * k * s], inverse);
			    float2 d = times(in[base + (i + 3 * m) * stride], tw[3 * k * s], inverse);
			    float2 t0 = a + c, t1 = a - c, t2 = b + d, t3 = turn(b - d, inverse);
			    int j = (i - k) * 4 + k;
			    out[base + j * stride] = t0 + t2;
			    out[base + (j + p) * stride] = t1 + t3;
			    out[base + (j + 2 * p) * stride] = t0 - t2;
			    out[base + (j + 3 * p) * stride] = t1 - t3;
			}

			int mirror(int i, int n) {
			    int u = i % (2 * n);
			    if (u < 0)
			        u += 2 * n;
			    return u < n ? u : 2 * n - 1 - u;
			}

			/* Two blocks (w x h x d) at px, py, pz, mirrored around their edges, minus the background, scaled */
			__kernel void load(__global const float *a, __global const float *b, __global float2 *out, int nx, int ny, int w,
			        int h, int d, int px, int py, int pz, float background, float scaleA, float scaleB) {
			    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2);
			    int i = (mirror(z - pz, d) * h + mirror(y - py, h)) * w + mirror(x - px, w);
			    float2 c;
			    c.x = max(0.0f, a[i] - background) * scaleA;
			    c.y = max(0.0f, b[i] - background) * scaleB;
			    out[(z * ny + y) * nx + x] = c;
			}

			/* The PSF (w x h x d) with its centre cx, cy, cz at the origin (periodic) */
			__kernel void psf(__global const float *in, __global float2 *out, int nx, int ny, int nz, int w, int h, int d,
			        int cx, int cy, int cz) {
			    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2);
			    int u = (x + cx) % nx, v = (y + cy) % ny, t = (z + cz) % nz;
			    float2 c;
			    c.x = 0.0f;
			    c.y = 0.0f;
			    if (u < w && v < h && t < d)
			        c.x = in[(t * h + v) * w + u];
			    out[(z * ny + y) * nx + x] = c;
			}

			/* Times the transform of the PSF (conjugate: the mirrored PSF) */
			__kernel void multiply(__global float2 *c, __global const float2 *h, int nx, int ny, float scale, int conjugate) {
			    int i = (get_global_id(2) * ny + get_global_id(1)) * nx + get_global_id(0);
			    c[i] = times(c[i], h[i] * scale, conjugate);
			}

			/* The data divided by the estimate as the microscope would see it */
			__kernel void ratio(__global const float2 *data, __global float2 *c, int nx, int ny) {
			    int i = (get_global_id(2) * ny + get_global_id(1)) * nx + get_global_id(0);
			    float2 r;
			    r.x = data[i].x / max(c[i].x, 1e-6f);
			    r.y = data[i].y / max(c[i].y, 1e-6f);
			    c[i] = r;
			}

			/* The gradient along an axis divided by its length, at x, y, z (forward differences, periodic) */
			float2 direction(__global const float2 *e, int x, int y, int z, int nx, int ny, int nz, int axis) {
			    x = x < 0 ? nx - 1 : x;
			    y = y < 0 ? ny - 1 : y;
			    z = z < 0 ? nz - 1 : z;
			    float2 c = e[(z * ny + y) * nx + x];
			    float2 gx = e[(z * ny + y) * nx + (x + 1 < nx ? x + 1 : 0)] - c;
			    float2 gy = e[(z * ny + (y + 1 < ny ? y + 1 : 0)) * nx + x] - c;
			    float2 gz = e[((z + 1 < nz ? z + 1 : 0) * ny + y) * nx + x] - c;
			    float2 g = axis == 0 ? gx : axis == 1 ? gy : gz;
			    g.x = g.x / sqrt(gx.x * gx.x + gy.x * gy.x + gz.x * gz.x + 1e-12f);
			    g.y = g.y / sqrt(gx.y * gx.y + gy.y * gy.y + gz.y * gz.y + 1e-12f);
			    return g;
			}

			/* The next estimate */
			__kernel void update(__global const float2 *e, __global const float2 *c, __global float2 *out, int nx, int ny, int nz,
			        float lambda) {
			    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2);
			    int i = (z * ny + y) * nx + x;
			    float2 r = e[i] * c[i];
			    if (lambda > 0.0f) {
			        float2 div = direction(e, x, y, z, nx, ny, nz, 0) - direction(e, x - 1, y, z, nx, ny, nz, 0)
			                + direction(e, x, y, z, nx, ny, nz, 1) - direction(e, x, y - 1, z, nx, ny, nz, 1);
			        if (nz > 1)
			            div = div + direction(e, x, y, z, nx, ny, nz, 2) - direction(e, x, y, z - 1, nx, ny, nz, 2);
			        r.x = r.x / max(0.1f, 1.0f - lambda * div.x);
			        r.y = r.y / max(0.1f, 1.0f - lambda * div.y);
			    }
			    r.x = max(r.x, 0.0f);
			    r.y = max(r.y, 0.0f);
			    out[i] = r;
			}

			/* A block of the estimate back into two buffers */
			__kernel void store(__global const float2 *e, __global float *a, __global float *b, int nx, int ny, int w, int h,
			        int px, int py, int pz, float scaleA, float scaleB) {
			    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2);
			    float2 c = e[((z + pz) * ny + y + py) * nx + x + px];
			    int i = (z * h + y) * w + x;
			    a[i] = c.x * scaleA;
			    b[i] = c.y * scaleB;
			}
			""";

	/* A tile: the volume, the start of its region and of the part that is used (relative to the region) with its size */
	private record Job(int volume, int[] start, int[] from, int[] size) {
	}

	private final GPU gpu;
	/* The size of the transform, the factors of exp(-2 pi i j / n) */
	private int nx, ny, nz;
	private final GPUBuffer[] twiddles = new GPUBuffer[3];

	Deconvolution(GPU gpu) {

		this.gpu = gpu;
	}

	/*
	 * volumes[v]: the slices (1 ...) of volume v in the stack, one for 2D. psf: pw x ph x pd values with
	 * the centre at cx, cy, cz. Returns a 32-bit stack with the slices at the same positions, or null
	 * if progress returned false.
	 */
	ImageStack run(ImageStack stack, int[][] volumes, float[] psf, int[] psfSize, int[] centre, int iterations, double lambda, double background,
			long bufferLimit, DoublePredicate progress) {

		if(iterations < 1)
			throw new GPUException("At least one iteration is needed");
		if(stack.getProcessor(1).getNChannels() > 1)
			throw new GPUException("RGB images are not supported: split the channels first");
		float[] h = normalize(psf);
		int[] size = {stack.getWidth(), stack.getHeight(), volumes[0].length};
		int[] parts = {1, 1, 1}, region = new int[3], n = new int[3];
		long limit = Math.min(bufferLimit, Math.min(gpu.getMaxBufferSize(), (long)(gpu.getMemory() * 0.6 / 6)));
		limit = Math.min(limit, 8L * (Integer.MAX_VALUE - 8));
		while(true) {
			int largest = 0;
			for(int a = 0; a < 3; a++) {
				region[a] = parts[a] == 1 ? size[a] : Math.min(size[a], (size[a] + parts[a] - 1) / parts[a] + 2 * halo(psfSize[a]));
				n[a] = length(psfSize[a] == 1 ? region[a] : region[a] + 2 * psfSize[a]);
				/* Only an axis with more than its halos can be cut */
				if(2 * halo(psfSize[a]) + 1 < region[a] && (region[a] > region[largest] || 2 * halo(psfSize[largest]) + 1 >= region[largest]))
					largest = a;
			}
			if((long)n[0] * n[1] * n[2] * 8 <= limit)
				break;
			if(2 * halo(psfSize[largest]) + 1 >= region[largest] || parts[largest] >= size[largest])
				throw new GPUException("Too large for the GPU: the PSF has " + psfSize[0] + " x " + psfSize[1] + " x " + psfSize[2] + " pixels, crop it");
			parts[largest]++;
		}
		nx = n[0];
		ny = n[1];
		nz = n[2];
		List<Job> jobs = new ArrayList<>();
		for(int v = 0; v < volumes.length; v++)
			for(int z = 0; z < parts[2]; z++)
				for(int y = 0; y < parts[1]; y++)
					for(int x = 0; x < parts[0]; x++)
						jobs.add(job(v, new int[]{x, y, z}, parts, size, region));
		ImageStack result = new ImageStack(size[0], size[1]);
		for(int i = 1; i <= stack.size(); i++)
			result.addSlice(stack.getSliceLabel(i), new FloatProcessor(size[0], size[1]));
		long complex = (long)nx * ny * nz * 8, block = (long)region[0] * region[1] * region[2] * 4;
		int[] pad = {(nx - region[0]) / 2, (ny - region[1]) / 2, (nz - region[2]) / 2};
		float unscale = (float)(1.0 / ((double)nx * ny * nz));
		try (GPUBuffer a = gpu.buffer(block); GPUBuffer b = gpu.buffer(block); GPUBuffer data = gpu.buffer(complex); GPUBuffer otf = gpu.buffer(complex);
				GPUBuffer b0 = gpu.buffer(complex); GPUBuffer b1 = gpu.buffer(complex); GPUBuffer b2 = gpu.buffer(complex); GPUBuffer kernel = gpu.buffer(h)) {
			for(int axis = 0; axis < 3; axis++)
				twiddles[axis] = gpu.buffer(twiddles(n[axis]));
			run("psf", kernel, b0, nx, ny, nz, psfSize[0], psfSize[1], psfSize[2], centre[0], centre[1], centre[2]);
			otf.copyFrom(fft(b0, b0, b1, false));
			for(int j = 0; j < jobs.size(); j += 2) {
				Job first = jobs.get(j), second = j + 1 < jobs.size() ? jobs.get(j + 1) : first;
				float max1 = load(stack, volumes, first, region, a, background), max2 = second == first ? max1 : load(stack, volumes, second, region, b, background);
				GPUBuffer other = second == first ? a : b;
				run("load", a, other, data, nx, ny, region[0], region[1], region[2], pad[0], pad[1], pad[2], (float)background, 1 / max1, 1 / max2);
				/* The estimate and two buffers for the transforms */
				GPUBuffer[] s = {b0, b1, b2};
				GPUBuffer c = convolve(data, s[1], s[2], otf, unscale, false);
				if(c != s[1])
					swap(s, 1, 2);
				run("update", c, ones(s[2]), s[0], nx, ny, nz, 0f); // not negative
				for(int i = 0; i < iterations; i++) {
					c = convolve(s[0], s[1], s[2], otf, unscale, false);
					run("ratio", data, c, nx, ny);
					c = convolve(c, s[1], s[2], otf, unscale, true);
					if(c != s[1])
						swap(s, 1, 2);
					run("update", s[0], c, s[2], nx, ny, nz, (float)lambda);
					swap(s, 0, 2);
					gpu.finish();
					if(progress != null && !progress.test((j / 2 * (double)iterations + i + 1) / ((jobs.size() + 1) / 2 * (double)iterations)))
						return null;
				}
				store(s[0], a, b, first, second, region, pad, max1, max2, volumes, result);
			}
		} finally {
			for(int axis = 0; axis < 3; axis++) {
				if(twiddles[axis] != null)
					twiddles[axis].close();
				twiddles[axis] = null;
			}
		}
		return result;
	}

	/* The overlap of the tiles on each side: the errors at the edge of a tile spread with the iterations */
	private static int halo(int psf) {

		return psf == 1 ? 0 : psf + 8;
	}

	private static Job job(int volume, int[] tile, int[] parts, int[] size, int[] region) {

		int[] start = new int[3], from = new int[3], part = new int[3];
		for(int a = 0; a < 3; a++) {
			int step = (size[a] + parts[a] - 1) / parts[a];
			int p0 = Math.min(size[a], tile[a] * step), p1 = Math.min(size[a], p0 + step);
			start[a] = Math.max(0, Math.min(size[a] - region[a], p0 - (region[a] - step) / 2));
			from[a] = p0 - start[a];
			part[a] = p1 - p0;
		}
		return new Job(volume, start, from, part);
	}

	/* The smallest 2^a 3^b (b at most 2) with at least n */
	static int length(int n) {

		long best = Long.MAX_VALUE;
		for(int f = 1; f <= 9; f *= 3) {
			long v = f;
			while(v < n)
				v *= 2;
			best = Math.min(best, v);
		}
		if(best > Integer.MAX_VALUE)
			throw new GPUException("Too large: " + n);
		return (int)best;
	}

	private static float[] normalize(float[] psf) {

		double sum = 0;
		for(float v : psf)
			sum += Math.max(0, v);
		if(!(sum > 0) || Double.isInfinite(sum))
			throw new GPUException("The PSF has no positive values");
		float[] h = new float[psf.length];
		for(int i = 0; i < h.length; i++)
			h[i] = (float)(Math.max(0, psf[i]) / sum);
		return h;
	}

	private static float[] twiddles(int n) {

		float[] t = new float[2 * n];
		for(int j = 0; j < n; j++) {
			double angle = -2 * Math.PI * j / n;
			t[2 * j] = (float)Math.cos(angle);
			t[2 * j + 1] = (float)Math.sin(angle);
		}
		return t;
	}

	private static void swap(GPUBuffer[] s, int i, int j) {

		GPUBuffer t = s[i];
		s[i] = s[j];
		s[j] = t;
	}

	/* Fills a buffer with 1 + i */
	private GPUBuffer ones(GPUBuffer b) {

		try (GPUBuffer one = gpu.buffer(new float[]{1})) {
			run("load", one, one, b, nx, ny, 1, 1, 1, 0, 0, 0, 0f, 1f, 1f);
			gpu.finish();
		}
		return b;
	}

	/* A kernel for all elements, in short runs (the driver of Windows is reset after about 2 s) */
	private void run(String name, Object... args) {

		launch(name, nx, ny, nz, args);
	}

	private void launch(String name, int w, int h, int d, Object... args) {

		GPUKernel k = gpu.kernel(KERNELS, name);
		int slices = (int)Math.max(1, Math.min(d, (1L << 28) / ((long)w * h)));
		for(int z = 0; z < d; z += slices) {
			k.run(new long[]{0, 0, z}, new long[]{w, h, Math.min(slices, d - z)}, args);
			if(slices < d)
				gpu.finish();
		}
	}

	/* src convolved with the PSF, or with the mirrored one: in a or b (src may be one of them) */
	private GPUBuffer convolve(GPUBuffer src, GPUBuffer a, GPUBuffer b, GPUBuffer otf, float scale, boolean mirrored) {

		GPUBuffer c = fft(src, a, b, false);
		run("multiply", c, otf, nx, ny, scale, mirrored ? 1 : 0);
		return fft(c, a, b, true);
	}

	/* The FFT of src along all axes: the result is in a or b */
	private GPUBuffer fft(GPUBuffer src, GPUBuffer a, GPUBuffer b, boolean inverse) {

		int[] n = {nx, ny, nz};
		GPUBuffer in = src;
		for(int axis = 0; axis < 3; axis++)
			for(int p = 1; p < n[axis];) {
				int left = n[axis] / p, radix = left % 4 == 0 ? 4 : left % 2 == 0 ? 2 : 3;
				GPUBuffer out = in == a ? b : a;
				launch("pass" + radix, axis == 0 ? nx / radix : nx, axis == 1 ? ny / radix : ny, axis == 2 ? nz / radix : nz, in, out, nx, ny, axis, n[axis], p,
						twiddles[axis], inverse ? 1 : 0);
				in = out;
				p *= radix;
			}
		if(in == src && src != a && src != b) { // 1 x 1 x 1
			a.copyFrom(src);
			return a;
		}
		return in;
	}

	/* Copies the region of a tile to the GPU; returns its maximum above the background (1 if there is none) */
	private static float load(ImageStack stack, int[][] volumes, Job job, int[] region, GPUBuffer buffer, double background) {

		int w = region[0], h = region[1], width = stack.getWidth();
		float[] v = new float[w * h];
		float max = 0;
		FloatProcessor fp = null;
		for(int z = 0; z < region[2]; z++) {
			ImageProcessor ip = stack.getProcessor(volumes[job.volume][job.start[2] + z]);
			fp = ip.toFloat(0, fp);
			float[] pixels = (float[])fp.getPixels();
			for(int y = 0; y < h; y++)
				for(int x = 0, from = (job.start[1] + y) * width + job.start[0]; x < w; x++) {
					float p = pixels[from + x];
					if(!(Math.abs(p) <= Float.MAX_VALUE)) // NaN, infinite
						p = 0;
					v[y * w + x] = p;
					max = Math.max(max, p);
				}
			buffer.write(v, (long)z * w * h * 4);
		}
		max -= (float)background;
		return max > 0 ? max : 1;
	}

	private void store(GPUBuffer estimate, GPUBuffer a, GPUBuffer b, Job first, Job second, int[] region, int[] pad, float scaleA, float scaleB,
			int[][] volumes, ImageStack result) {

		launch("store", region[0], region[1], region[2], estimate, a, b, nx, ny, region[0], region[1], pad[0], pad[1], pad[2], scaleA, scaleB);
		copy(a, first, region, volumes, result);
		if(second != first)
			copy(b, second, region, volumes, result);
	}

	private static void copy(GPUBuffer buffer, Job job, int[] region, int[][] volumes, ImageStack result) {

		int w = region[0], h = region[1];
		float[] v = new float[w * h];
		for(int z = 0; z < job.size[2]; z++) {
			buffer.read(v, (long)(job.from[2] + z) * w * h * 4);
			float[] pixels = (float[])result.getPixels(volumes[job.volume][job.start[2] + job.from[2] + z]);
			for(int y = 0; y < job.size[1]; y++)
				System.arraycopy(v, (job.from[1] + y) * w + job.from[0], pixels, (job.start[1] + job.from[1] + y) * result.getWidth() + job.start[0] + job.from[0],
						job.size[0]);
		}
	}

	// ---------------------------------------------------------------- point spread functions

	/** A Gaussian (sum 1): sigmas in pixels, odd sizes of at least 4 sigmas on each side. */
	static ImageStack gaussian(double sx, double sy, double sz) {

		int rx = (int)Math.ceil(4 * sx), ry = (int)Math.ceil(4 * sy), rz = (int)Math.ceil(4 * sz);
		ImageStack s = new ImageStack(2 * rx + 1, 2 * ry + 1);
		double sum = 0;
		for(int z = -rz; z <= rz; z++) {
			float[] v = new float[(2 * rx + 1) * (2 * ry + 1)];
			for(int y = -ry, i = 0; y <= ry; y++)
				for(int x = -rx; x <= rx; x++, i++) {
					double e = square(x, sx) + square(y, sy) + square(z, sz);
					v[i] = (float)Math.exp(-e / 2);
					sum += v[i];
				}
			s.addSlice(new FloatProcessor(2 * rx + 1, 2 * ry + 1, v));
		}
		for(int z = 1; z <= s.size(); z++)
			s.getProcessor(z).multiply(1 / sum);
		return s;
	}

	private static double square(double v, double sigma) {

		return sigma > 0 ? v * v / (sigma * sigma) : 0;
	}

	/**
	 * The PSF of a light microscope without aberrations (scalar theory of Debye):
	 * |integral of J0(k NA rho r) exp(i k n z sqrt(1 - (NA rho / n)^2)) rho drho, rho = 0 ... 1|^2.
	 *
	 * @param excitation
	 *            the wavelength of the excitation of a confocal microscope with a small pinhole (the
	 *            product of both PSFs), or 0: widefield
	 * @param wavelength
	 *            of the emission; all lengths in the same unit, e.g. nm
	 * @param size
	 *            the width and height, depth: the slices (odd: the centre is a pixel)
	 */
	static ImageStack microscope(double na, double n, double wavelength, double excitation, double pixel, double step, int size, int depth) {

		if(!(na > 0) || !(n > na))
			throw new GPUException("The numerical aperture must be larger than 0 and smaller than the refractive index");
		if(!(wavelength > 0) || !(pixel > 0) || !(step > 0) || size < 1 || depth < 1 || excitation < 0)
			throw new GPUException("The wavelength, the pixel size and the size of the PSF must be larger than 0");
		ImageStack s = new ImageStack(size, size);
		int c = size / 2, samples = 8;
		float[][] slices = new float[depth][];
		java.util.stream.IntStream.range(0, depth).parallel().forEach(i -> {
			double z = Math.abs(i - depth / 2) * step;
			double[] radial = radial(na, n, wavelength, pixel / samples, z, (int)(c * 1.5 + 2) * samples);
			if(excitation > 0) {
				double[] e = radial(na, n, excitation, pixel / samples, z, radial.length);
				for(int k = 0; k < e.length; k++)
					radial[k] *= e[k];
			}
			float[] v = new float[size * size];
			for(int y = 0; y < size; y++)
				for(int x = 0; x < size; x++) {
					double r = Math.hypot(x - c, y - c) * samples;
					int k = (int)r;
					v[y * size + x] = (float)(radial[k] + (r - k) * (radial[k + 1] - radial[k]));
				}
			slices[i] = v;
		});
		double sum = 0;
		for(float[] v : slices)
			for(float p : v)
				sum += p;
		for(float[] v : slices) {
			for(int i = 0; i < v.length; i++)
				v[i] /= (float)sum;
			s.addSlice(new FloatProcessor(size, size, v));
		}
		return s;
	}

	/* The intensity at the distances 0, step, 2 step, ... from the axis (Simpson's rule) */
	private static double[] radial(double na, double n, double wavelength, double step, double z, int count) {

		double k = 2 * Math.PI / wavelength, range = k * na * step * count + k * n * z * (1 - Math.sqrt(1 - na * na / (n * n)));
		int m = 2 * (int)Math.ceil(50 + range * 2);
		double[] re = new double[m + 1], im = new double[m + 1], v = new double[count];
		for(int i = 0; i <= m; i++) {
			double rho = (double)i / m, weight = (i == 0 || i == m ? 1 : i % 2 == 1 ? 4 : 2) * rho / (3.0 * m);
			double phase = k * n * z * (Math.sqrt(1 - na * na * rho * rho / (n * n)) - 1);
			re[i] = weight * Math.cos(phase);
			im[i] = weight * Math.sin(phase);
		}
		for(int r = 0; r < count; r++) {
			double a = 0, b = 0, f = k * na * r * step / m;
			for(int i = 0; i <= m; i++) {
				double j = j0(f * i);
				a += re[i] * j;
				b += im[i] * j;
			}
			v[r] = a * a + b * b;
		}
		return v;
	}

	/* The Bessel function J0 (Abramowitz and Stegun 9.4.1 and 9.4.3: errors below 1e-7) */
	static double j0(double x) {

		x = Math.abs(x);
		if(x <= 3) {
			double t = x * x / 9;
			return 1 + t * (-2.2499997 + t * (1.2656208 + t * (-0.3163866 + t * (0.0444479 + t * (-0.0039444 + t * 0.0002100)))));
		}
		double t = 3 / x;
		double f = 0.79788456 + t * (-0.00000077 + t * (-0.00552740 + t * (-0.00009512 + t * (0.00137237 + t * (-0.00072805 + t * 0.00013558)))));
		double p = x - 0.78539816 + t * (-0.04166397 + t * (-0.00003954 + t * (0.00262573 + t * (-0.00054125 + t * (-0.00029333 + t * 0.00013558)))));
		return f * Math.cos(p) / Math.sqrt(x);
	}
}
