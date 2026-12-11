package ijgpu;

import java.awt.Rectangle;

import ij.ImagePlus;
import ij.plugin.ContrastEnhancer;
import ij.process.Blitter;
import ij.process.ColorProcessor;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;

/*
 * Process > FFT > Bandpass Filter of ImageJ (FFTFilter) with the FFT on the GPU.
 *
 * As ImageJ: the image (selection) mirrored into a square of a power of 2 (>= 1.5 x the size),
 * transformed, multiplied by the filter (large and small structures, stripes), transformed back,
 * cropped, autoscaled. ImageJ uses the Hartley transform; here a complex FFT (Stockham, radix 2:
 * log2(n) passes along the rows and along the columns, each a kernel for all lines). The filter is
 * symmetric (f(-k) = f(k)), so both give the same result.
 */
final class Fourier {

	private static final String KERNELS = """
			#pragma OPENCL FP_CONTRACT OFF

			/* Element e of line l: rows (contiguous) or columns */
			#define AT(e) ((rows) ? (line * n + (e)) : ((e) * n + line))

			/* One pass of the radix-2 Stockham FFT: sub-transforms of size p to 2p; tw[j] = exp(-2 pi i j / n) */
			__kernel void fftPass(__global const float2 *in, __global float2 *out, int n, int p, int rows,
			        __global const float2 *tw, int inverse) {
			    /* Both ids first, then chosen (POCL wrote nothing with get_global_id in a conditional) */
			    int g0 = get_global_id(0), g1 = get_global_id(1);
			    int i = rows ? g0 : g1;
			    int line = rows ? g1 : g0;
			    int m = n / 2, k = i & (p - 1);
			    float2 u0 = in[AT(i)], u1 = in[AT(i + m)];
			    float2 w = tw[k * (m / p)];
			    if (inverse)
			        w.y = -w.y;
			    float2 t;
			    t.x = u1.x * w.x - u1.y * w.y;
			    t.y = u1.x * w.y + u1.y * w.x;
			    int j = (i << 1) - k;
			    out[AT(j)] = u0 + t;
			    out[AT(j + p)] = u0 - t;
			}

			/* The image (w x h) at fx, fy in the n x n square, mirrored around its edges (tileMirror of
			   FFTFilter), as complex numbers */
			__kernel void mirror(__global const float *in, __global float2 *out, int n, int fx, int fy, int w, int h) {
			    int x = get_global_id(0), y = get_global_id(1);
			    int u = (x - fx) % (2 * w), v = (y - fy) % (2 * h);
			    if (u < 0)
			        u += 2 * w;
			    if (v < 0)
			        v += 2 * h;
			    if (u >= w)
			        u = 2 * w - 1 - u;
			    if (v >= h)
			        v = 2 * h - 1 - v;
			    float2 c;
			    c.x = in[v * w + u];
			    c.y = 0.0f;
			    out[y * n + x] = c;
			}

			/* Times the filter: q is a quarter ((n/2 + 1)^2), the filter is symmetric */
			__kernel void multiply(__global float2 *c, __global const float *q, int n) {
			    int x = get_global_id(0), y = get_global_id(1), m = n / 2;
			    int qx = x <= m ? x : n - x, qy = y <= m ? y : n - y;
			    c[y * n + x] = c[y * n + x] * q[qy * (m + 1) + qx];
			}

			/* The real part of the w x h image at fx, fy, times scale */
			__kernel void crop(__global const float2 *c, __global float *out, int n, int fx, int fy, int w, float scale) {
			    int x = get_global_id(0), y = get_global_id(1);
			    out[y * w + x] = c[(y + fy) * n + x + fx].x * scale;
			}
			""";

	private final GPU gpu;

	Fourier(GPU gpu) {

		this.gpu = gpu;
	}

	/*
	 * The filter of FFTFilter.filter(ip): large and small structures in pixels, stripes 0 none, 1
	 * horizontal, 2 vertical, tolerance of the direction in %. Returns the filter (null unless
	 * wanted), in the order of the transform (the origin at 0, 0).
	 */
	float[] bandpass(ImageProcessor ip, double filterLargeDia, double filterSmallDia, int stripes, double toleranceDia, boolean doScaling,
			boolean saturate, boolean wantFilter) {

		ImageProcessor ip2 = ip;
		if(ip2 instanceof ColorProcessor cp)
			ip2 = cp.getBrightness();
		Rectangle roiRect = ip2.getRoi();
		int maxN = Math.max(roiRect.width, roiRect.height);
		double sharpness = (100.0 - toleranceDia) / 100.0;
		int n = 2;
		while(n < 1.5 * maxN)
			n *= 2;
		double filterLarge = 2.0 * filterLargeDia / n;
		double filterSmall = 2.0 * filterSmallDia / n;
		Rectangle fitRect = new Rectangle();
		fitRect.x = (int)Math.round((n - roiRect.width) / 2.0);
		fitRect.y = (int)Math.round((n - roiRect.height) / 2.0);
		fitRect.width = roiRect.width;
		fitRect.height = roiRect.height;
		ImageProcessor crop = ip2.crop();
		float[] quarter = quarter(n, filterLarge, filterSmall, stripes, sharpness);
		float[] pixels = (float[])(crop instanceof FloatProcessor ? crop.getPixels() : crop.convertToFloat().getPixels());
		ip2 = new FloatProcessor(fitRect.width, fitRect.height, transform(pixels, fitRect, quarter, n));
		if(doScaling) {
			ImagePlus imp2 = new ImagePlus("filtered", ip2);
			new ContrastEnhancer().stretchHistogram(imp2, saturate ? 1.0 : 0.0);
			ip2 = imp2.getProcessor();
		}
		int bitDepth = ip.getBitDepth();
		switch(bitDepth) {
			case 8 -> ip2 = ip2.convertToByte(doScaling);
			case 16 -> ip2 = ip2.convertToShort(doScaling);
			case 24 -> ((ColorProcessor)ip).setBrightness((FloatProcessor)ip2);
			default -> {
			}
		}
		if(bitDepth != 24)
			ip.copyBits(ip2, roiRect.x, roiRect.y, Blitter.COPY);
		ip.resetMinAndMax();
		return wantFilter ? full(quarter, n) : null;
	}

	/* Mirrored into n x n, FFT, multiplied by the filter (a quarter), inverse FFT: the real part of the image area */
	float[] transform(float[] pixels, Rectangle fit, float[] quarter, int n) {

		long complexBytes = (long)n * n * 8;
		float[] twiddles = new float[n];
		for(int j = 0; j < n / 2; j++) {
			double angle = -2 * Math.PI * j / n;
			twiddles[2 * j] = (float)Math.cos(angle);
			twiddles[2 * j + 1] = (float)Math.sin(angle);
		}
		int w = fit.width, h = fit.height;
		float[] out = new float[w * h];
		try (GPUBuffer image = gpu.buffer(pixels); GPUBuffer a = gpu.buffer(complexBytes); GPUBuffer b = gpu.buffer(complexBytes);
				GPUBuffer tw = gpu.buffer(twiddles); GPUBuffer q = gpu.buffer(quarter)) {
			gpu.launch(gpu.kernel(KERNELS, "mirror"), n, n, 1, image, a, n, fit.x, fit.y, w, h);
			GPUBuffer[] buffers = {a, b};
			int current = fft2D(buffers, 0, tw, n, false);
			gpu.launch(gpu.kernel(KERNELS, "multiply"), n, n, 1, buffers[current], q, n);
			current = fft2D(buffers, current, tw, n, true);
			gpu.launch(gpu.kernel(KERNELS, "crop"), w, h, 1, buffers[current], image, n, fit.x, fit.y, w, (float)(1.0 / ((double)n * n)));
			image.read(out);
		}
		return out;
	}

	/* The 2D FFT (rows, then columns) of buffers[current]: the index of the buffer with the result */
	private int fft2D(GPUBuffer[] buffers, int current, GPUBuffer tw, int n, boolean inverse) {

		GPUKernel pass = gpu.kernel(KERNELS, "fftPass");
		for(int rows = 1; rows >= 0; rows--) {
			for(int p = 1; p < n; p *= 2) {
				GPUBuffer in = buffers[current], out = buffers[1 - current];
				if(rows == 1)
					gpu.launch(pass, n / 2, n, 1, in, out, n, p, 1, tw, inverse ? 1 : 0);
				else
					gpu.launch(pass, n, n / 2, 1, in, out, n, p, 0, tw, inverse ? 1 : 0);
				current = 1 - current;
			}
		}
		return current;
	}

	/*
	 * filterLargeSmall of FFTFilter: the factor of each frequency, the same float arithmetic (the
	 * same values). The filter is symmetric (col and n - col, row and n - row have the same
	 * factor): only the quarter of rows and columns 0 ... n/2, q[row * (n/2 + 1) + col].
	 */
	static float[] quarter(int maxN, double filterLarge, double filterSmall, int stripes, double scaleStripes) {

		int m = maxN / 2, qw = m + 1;
		double scaleLarge = filterLarge * filterLarge;
		double scaleSmall = filterSmall * filterSmall;
		double scaleStripes2 = scaleStripes * scaleStripes;
		/* The factors of FFTFilter, (float)exp(-(i*i) * scale) */
		float[] large = new float[qw], small = new float[qw], stripe = new float[qw];
		for(int i = 0; i <= m; i++) {
			large[i] = (float)Math.exp(-(i * i) * scaleLarge);
			small[i] = (float)Math.exp(-(i * i) * scaleSmall);
			stripe[i] = (float)Math.exp(-(i * i) * scaleStripes2);
		}
		float[] q = new float[qw * qw];
		q[0] = 1f;
		java.util.stream.IntStream.range(1, m).parallel().forEach(j -> {
			float rowFactLarge = large[j], rowFactSmall = small[j];
			for(int col = 1; col < m; col++) {
				float factor = (1 - rowFactLarge * large[col]) * rowFactSmall * small[col];
				switch(stripes) {
					case 1 -> factor *= (1 - stripe[col]);
					case 2 -> factor *= (1 - stripe[j]);
					default -> {
					}
				}
				q[j * qw + col] = factor;
			}
		});
		float rowFactLarge = large[m], rowFactSmall = small[m], factStripes = stripe[m];
		q[m] = 1f * ((1 - rowFactLarge) * rowFactSmall); // (maxN/2, 0)
		q[m * qw] = 1f * ((1 - rowFactLarge) * rowFactSmall); // (0, maxN/2)
		q[m * qw + m] = 1f * ((1 - rowFactLarge * rowFactLarge) * rowFactSmall * rowFactSmall);
		switch(stripes) {
			case 1 -> {
				q[m] *= (1 - factStripes);
				q[m * qw] = 0;
				q[m * qw + m] *= (1 - factStripes);
			}
			case 2 -> {
				q[m] = 0;
				q[m * qw] *= (1 - factStripes);
				q[m * qw + m] *= (1 - factStripes);
			}
			default -> {
			}
		}
		/* Row 0 and row maxN/2 */
		for(int col = 1; col < m; col++) {
			float colFactLarge = large[col], colFactSmall = small[col];
			switch(stripes) {
				case 0 -> {
					q[col] = 1f * ((1 - colFactLarge) * colFactSmall);
					q[m * qw + col] = 1f * ((1 - colFactLarge * rowFactLarge) * colFactSmall * rowFactSmall);
				}
				case 1 -> {
					float fs = stripe[col];
					q[col] = 1f * ((1 - colFactLarge) * colFactSmall * (1 - fs));
					q[m * qw + col] = 1f * ((1 - colFactLarge * rowFactLarge) * colFactSmall * rowFactSmall * (1 - fs));
				}
				default -> {
					float fs = stripe[m];
					q[col] = 0;
					q[m * qw + col] = 1f * ((1 - colFactLarge * rowFactLarge) * colFactSmall * rowFactSmall * (1 - fs));
				}
			}
		}
		/* Column 0 and column maxN/2 */
		float colFactLarge = large[m], colFactSmall = small[m];
		for(int j = 1; j < m; j++) {
			float rl = large[j], rs = small[j];
			switch(stripes) {
				case 0 -> {
					q[j * qw] = 1f * ((1 - rl) * rs);
					q[j * qw + m] = 1f * ((1 - rl * colFactLarge) * rs * colFactSmall);
				}
				case 1 -> {
					float fs = stripe[m];
					q[j * qw] = 0;
					q[j * qw + m] = 1f * ((1 - rl * colFactLarge) * rs * colFactSmall * (1 - fs));
				}
				default -> {
					float fs = stripe[j];
					q[j * qw] = 1f * ((1 - rl) * rs * (1 - fs));
					q[j * qw + m] = 1f * ((1 - rl * colFactLarge) * rs * colFactSmall * (1 - fs));
				}
			}
		}
		return q;
	}

	/* The whole filter (n x n) of a quarter */
	static float[] full(float[] q, int n) {

		int m = n / 2;
		float[] f = new float[n * n];
		for(int y = 0; y < n; y++) {
			for(int x = 0; x < n; x++) {
				f[y * n + x] = q[(y <= m ? y : n - y) * (m + 1) + (x <= m ? x : n - x)];
			}
		}
		return f;
	}

	/* filterLargeSmall of FFTFilter: the factor of each frequency (the same arithmetic) */
	static float[] filter(int maxN, double filterLarge, double filterSmall, int stripesHorVert, double scaleStripes) {

		float[] filter = new float[maxN * maxN];
		java.util.Arrays.fill(filter, 1f);
		int row, backrow, col, backcol;
		float rowFactLarge, rowFactSmall, factor, colFactLarge, colFactSmall, factStripes;
		double scaleLarge = filterLarge * filterLarge;
		double scaleSmall = filterSmall * filterSmall;
		scaleStripes = scaleStripes * scaleStripes;
		for(int j = 1; j < maxN / 2; j++) {
			row = j * maxN;
			backrow = (maxN - j) * maxN;
			rowFactLarge = (float)Math.exp(-(j * j) * scaleLarge);
			rowFactSmall = (float)Math.exp(-(j * j) * scaleSmall);
			for(col = 1; col < maxN / 2; col++) {
				backcol = maxN - col;
				colFactLarge = (float)Math.exp(-(col * col) * scaleLarge);
				colFactSmall = (float)Math.exp(-(col * col) * scaleSmall);
				factor = (1 - rowFactLarge * colFactLarge) * rowFactSmall * colFactSmall;
				switch(stripesHorVert) {
					case 1 -> factor *= (1 - (float)Math.exp(-(col * col) * scaleStripes));
					case 2 -> factor *= (1 - (float)Math.exp(-(j * j) * scaleStripes));
					default -> {
					}
				}
				filter[col + row] *= factor;
				filter[col + backrow] *= factor;
				filter[backcol + row] *= factor;
				filter[backcol + backrow] *= factor;
			}
		}
		int rowmid = maxN * (maxN / 2);
		rowFactLarge = (float)Math.exp(-(maxN / 2) * (maxN / 2) * scaleLarge);
		rowFactSmall = (float)Math.exp(-(maxN / 2) * (maxN / 2) * scaleSmall);
		factStripes = (float)Math.exp(-(maxN / 2) * (maxN / 2) * scaleStripes);
		filter[maxN / 2] *= (1 - rowFactLarge) * rowFactSmall;
		filter[rowmid] *= (1 - rowFactLarge) * rowFactSmall;
		filter[maxN / 2 + rowmid] *= (1 - rowFactLarge * rowFactLarge) * rowFactSmall * rowFactSmall;
		switch(stripesHorVert) {
			case 1 -> {
				filter[maxN / 2] *= (1 - factStripes);
				filter[rowmid] = 0;
				filter[maxN / 2 + rowmid] *= (1 - factStripes);
			}
			case 2 -> {
				filter[maxN / 2] = 0;
				filter[rowmid] *= (1 - factStripes);
				filter[maxN / 2 + rowmid] *= (1 - factStripes);
			}
			default -> {
			}
		}
		rowFactLarge = (float)Math.exp(-(maxN / 2) * (maxN / 2) * scaleLarge);
		rowFactSmall = (float)Math.exp(-(maxN / 2) * (maxN / 2) * scaleSmall);
		for(col = 1; col < maxN / 2; col++) {
			backcol = maxN - col;
			colFactLarge = (float)Math.exp(-(col * col) * scaleLarge);
			colFactSmall = (float)Math.exp(-(col * col) * scaleSmall);
			switch(stripesHorVert) {
				case 0 -> {
					filter[col] *= (1 - colFactLarge) * colFactSmall;
					filter[backcol] *= (1 - colFactLarge) * colFactSmall;
					filter[col + rowmid] *= (1 - colFactLarge * rowFactLarge) * colFactSmall * rowFactSmall;
					filter[backcol + rowmid] *= (1 - colFactLarge * rowFactLarge) * colFactSmall * rowFactSmall;
				}
				case 1 -> {
					factStripes = (float)Math.exp(-(col * col) * scaleStripes);
					filter[col] *= (1 - colFactLarge) * colFactSmall * (1 - factStripes);
					filter[backcol] *= (1 - colFactLarge) * colFactSmall * (1 - factStripes);
					filter[col + rowmid] *= (1 - colFactLarge * rowFactLarge) * colFactSmall * rowFactSmall * (1 - factStripes);
					filter[backcol + rowmid] *= (1 - colFactLarge * rowFactLarge) * colFactSmall * rowFactSmall * (1 - factStripes);
				}
				case 2 -> {
					factStripes = (float)Math.exp(-(maxN / 2) * (maxN / 2) * scaleStripes);
					filter[col] = 0;
					filter[backcol] = 0;
					filter[col + rowmid] *= (1 - colFactLarge * rowFactLarge) * colFactSmall * rowFactSmall * (1 - factStripes);
					filter[backcol + rowmid] *= (1 - colFactLarge * rowFactLarge) * colFactSmall * rowFactSmall * (1 - factStripes);
				}
				default -> {
				}
			}
		}
		colFactLarge = (float)Math.exp(-(maxN / 2) * (maxN / 2) * scaleLarge);
		colFactSmall = (float)Math.exp(-(maxN / 2) * (maxN / 2) * scaleSmall);
		for(int j = 1; j < maxN / 2; j++) {
			row = j * maxN;
			backrow = (maxN - j) * maxN;
			rowFactLarge = (float)Math.exp(-(j * j) * scaleLarge);
			rowFactSmall = (float)Math.exp(-(j * j) * scaleSmall);
			switch(stripesHorVert) {
				case 0 -> {
					filter[row] *= (1 - rowFactLarge) * rowFactSmall;
					filter[backrow] *= (1 - rowFactLarge) * rowFactSmall;
					filter[row + maxN / 2] *= (1 - rowFactLarge * colFactLarge) * rowFactSmall * colFactSmall;
					filter[backrow + maxN / 2] *= (1 - rowFactLarge * colFactLarge) * rowFactSmall * colFactSmall;
				}
				case 1 -> {
					factStripes = (float)Math.exp(-(maxN / 2) * (maxN / 2) * scaleStripes);
					filter[row] = 0;
					filter[backrow] = 0;
					filter[row + maxN / 2] *= (1 - rowFactLarge * colFactLarge) * rowFactSmall * colFactSmall * (1 - factStripes);
					filter[backrow + maxN / 2] *= (1 - rowFactLarge * colFactLarge) * rowFactSmall * colFactSmall * (1 - factStripes);
				}
				case 2 -> {
					factStripes = (float)Math.exp(-(j * j) * scaleStripes);
					filter[row] *= (1 - rowFactLarge) * rowFactSmall * (1 - factStripes);
					filter[backrow] *= (1 - rowFactLarge) * rowFactSmall * (1 - factStripes);
					filter[row + maxN / 2] *= (1 - rowFactLarge * colFactLarge) * rowFactSmall * colFactSmall * (1 - factStripes);
					filter[backrow + maxN / 2] *= (1 - rowFactLarge * colFactLarge) * rowFactSmall * colFactSmall * (1 - factStripes);
				}
				default -> {
				}
			}
		}
		return filter;
	}
}
