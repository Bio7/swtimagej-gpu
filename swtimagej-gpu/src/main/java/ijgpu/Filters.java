package ijgpu;

import ij.ImageStack;
import ij.process.ImageProcessor;

/*
 * Edge-preserving filters (Kuwahara, bilateral, anisotropic diffusion) and 3D filters (convolve,
 * open, close, top hat) on the GPU. ImageJ has no such commands (Fiji has plugins): the
 * definitions are given at each kernel, and the tests compare with Java implementations of them.
 */
final class Filters {

	private static final String KERNELS = """
			#pragma OPENCL FP_CONTRACT OFF
			#define AT(xx, yy) in[clamp(yy, 0, height - 1) * width + clamp(xx, 0, width - 1)]

			/* Kuwahara: the mean of the one of the 4 (r + 1) x (r + 1) squares with the pixel in a corner
			   (upper left, upper right, lower left, lower right) with the smallest variance (the first
			   of equal ones). Edges: the nearest pixel. */
			__kernel void kuwahara(__global const float *in, __global float *out, int width, int height, int r) {
			    int x = get_global_id(0), y = get_global_id(1);
			    float n = (float)((r + 1) * (r + 1));
			    float bestMean = 0.0f, bestVariance = 0.0f;
			    for (int q = 0; q < 4; q++) {
			        int x0 = (q & 1) ? x : x - r, y0 = (q & 2) ? y : y - r;
			        float sum = 0.0f;
			        for (int j = 0; j <= r; j++)
			            for (int i = 0; i <= r; i++)
			                sum += AT(x0 + i, y0 + j);
			        float mean = sum / n, squares = 0.0f;
			        for (int j = 0; j <= r; j++)
			            for (int i = 0; i <= r; i++) {
			                float d = AT(x0 + i, y0 + j) - mean;
			                squares += d * d;
			            }
			        float variance = squares / n;
			        if (q == 0 || variance < bestVariance) {
			            bestVariance = variance;
			            bestMean = mean;
			        }
			    }
			    out[y * width + x] = bestMean;
			}

			/* Bilateral: the mean of the pixels within the radius, weighted by
			   exp(-distance^2 / (2 sigmaS^2)) * exp(-(value difference)^2 / (2 sigmaR^2));
			   pixels outside of the image don't count. spatial[(dy + r) * (2r + 1) + dx + r]: the first factor */
			__kernel void bilateral(__global const float *in, __global float *out, int width, int height, int r,
			        __global const float *spatial, float rangeFactor) {
			    int x = get_global_id(0), y = get_global_id(1);
			    float v = in[y * width + x], sum = 0.0f, weights = 0.0f;
			    for (int dy = -r; dy <= r; dy++) {
			        int yy = y + dy;
			        if (yy < 0 || yy >= height)
			            continue;
			        for (int dx = -r; dx <= r; dx++) {
			            int xx = x + dx;
			            if (xx < 0 || xx >= width)
			                continue;
			            float u = in[yy * width + xx], d = u - v;
			            float w = spatial[(dy + r) * (2 * r + 1) + dx + r] * exp(-d * d * rangeFactor);
			            sum += w * u;
			            weights += w;
			        }
			    }
			    out[y * width + x] = sum / weights;
			}

			/* One step of the anisotropic diffusion of Perona and Malik: the flow from the 4 neighbors,
			   each the difference times the conduction exp(-(d / kappa)^2) (exponential 1) or
			   1 / (1 + (d / kappa)^2); none across the edges of the image */
			float conduction(float d, float kappa, int exponential) {
			    float g = d / kappa;
			    return exponential ? exp(-g * g) : 1.0f / (1.0f + g * g);
			}

			__kernel void diffusion(__global const float *in, __global float *out, int width, int height, float kappa,
			        float lambda, int exponential) {
			    int x = get_global_id(0), y = get_global_id(1), i = y * width + x;
			    float v = in[i], flow = 0.0f;
			    if (y > 0) {
			        float d = in[i - width] - v;
			        flow += conduction(d, kappa, exponential) * d;
			    }
			    if (y < height - 1) {
			        float d = in[i + width] - v;
			        flow += conduction(d, kappa, exponential) * d;
			    }
			    if (x > 0) {
			        float d = in[i - 1] - v;
			        flow += conduction(d, kappa, exponential) * d;
			    }
			    if (x < width - 1) {
			        float d = in[i + 1] - v;
			        flow += conduction(d, kappa, exponential) * d;
			    }
			    out[i] = v + lambda * flow;
			}

			/* A 3D convolution with a kernel of kw x kh x kd values (times scale); outside of the stack
			   the nearest voxel. The buffer holds the slices from zStart. */
			__kernel void convolve3D(__global const float *in, __global float *out, int width, int height, int depth,
			        int zStart, __global const float *k, int kw, int kh, int kd, float scale) {
			    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2);
			    float sum = 0.0f;
			    for (int c = 0; c < kd; c++) {
			        int zz = clamp(z + c - kd / 2, 0, depth - 1) - zStart;
			        for (int b = 0; b < kh; b++) {
			            int yy = clamp(y + b - kh / 2, 0, height - 1);
			            for (int a = 0; a < kw; a++) {
			                int xx = clamp(x + a - kw / 2, 0, width - 1);
			                sum += k[(c * kh + b) * kw + a] * in[(zz * height + yy) * width + xx];
			            }
			        }
			    }
			    out[((z - zStart) * height + y) * width + x] = sum * scale;
			}
			""";

	private final GPU gpu;

	Filters(GPU gpu) {

		this.gpu = gpu;
	}

	/* Runs a kernel (in, out, width, height, args...) for each channel */
	private void filter(ImageProcessor ip, String name, double cost, Object... args) {

		GPUKernel k = gpu.kernel(KERNELS, name);
		int w = ip.getWidth(), h = ip.getHeight();
		Object[] all = new Object[args.length + 4];
		System.arraycopy(args, 0, all, 4, args.length);
		all[2] = w;
		all[3] = h;
		gpu.forEachChannel(ip, (a, b) -> {
			all[0] = a;
			all[1] = b;
			gpu.launch(k, w, h, cost, all);
			a.copyFrom(b);
		});
	}

	void kuwahara(ImageProcessor ip, int radius) {

		if(radius < 1)
			throw new GPUException("Kuwahara: a radius of at least 1");
		filter(ip, "kuwahara", 8.0 * (radius + 1) * (radius + 1), radius);
	}

	void bilateral(ImageProcessor ip, double sigmaSpatial, double sigmaRange) {

		if(sigmaSpatial <= 0 || sigmaRange <= 0)
			throw new GPUException("Bilateral filter: sigmas > 0");
		int r = (int)Math.ceil(2.5 * sigmaSpatial);
		float[] spatial = spatial(sigmaSpatial, r);
		float rangeFactor = (float)(1 / (2 * sigmaRange * sigmaRange));
		try (GPUBuffer s = gpu.buffer(spatial)) {
			filter(ip, "bilateral", 2.0 * spatial.length, r, s, rangeFactor);
		}
	}

	/* The spatial weights of the bilateral filter (radius ceil(2.5 sigma)) */
	static float[] spatial(double sigma, int r) {

		float[] s = new float[(2 * r + 1) * (2 * r + 1)];
		for(int dy = -r; dy <= r; dy++) {
			for(int dx = -r; dx <= r; dx++) {
				s[(dy + r) * (2 * r + 1) + dx + r] = (float)Math.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma));
			}
		}
		return s;
	}

	void anisotropicDiffusion(ImageProcessor ip, int iterations, double kappa, double lambda, boolean exponential) {

		if(kappa <= 0 || lambda <= 0 || lambda > 0.25)
			throw new GPUException("Anisotropic diffusion: kappa > 0, 0 < lambda <= 0.25 (stable)");
		GPUKernel k = gpu.kernel(KERNELS, "diffusion");
		int w = ip.getWidth(), h = ip.getHeight();
		gpu.forEachChannel(ip, (a, b) -> {
			for(int i = 0; i < iterations; i++) {
				gpu.launch(k, w, h, 4, i % 2 == 0 ? a : b, i % 2 == 0 ? b : a, w, h, (float)kappa, (float)lambda, exponential ? 1 : 0);
			}
			if(iterations % 2 == 1)
				a.copyFrom(b);
		});
	}

	ImageStack convolve3D(ImageStack stack, float[] kernel, int kw, int kh, int kd, boolean normalize) {

		if(kernel.length != kw * kh * kd || kw % 2 == 0 || kh % 2 == 0 || kd % 2 == 0)
			throw new GPUException("The 3D kernel needs kw x kh x kd values, odd sizes");
		double sum = 0;
		for(float v : kernel) {
			sum += v;
		}
		float scale = normalize && sum != 0 ? (float)(1 / sum) : 1f;
		int w = stack.getWidth(), h = stack.getHeight(), d = stack.size();
		ImageStack result = ImageStack.create(w, h, d, stack.getBitDepth());
		GPUKernel k = gpu.kernel(KERNELS, "convolve3D");
		try (GPUBuffer kb = gpu.buffer(kernel)) {
			gpu.inParts(stack, result, kd / 2,
					(in, out, z0, z1, zs) -> k.run(new long[] {0, 0, z0}, new long[] {w, h, z1 - z0}, in, out, w, h, d, zs, kb, kw, kh, kd, scale),
					kernel.length);
		}
		return result;
	}
}
