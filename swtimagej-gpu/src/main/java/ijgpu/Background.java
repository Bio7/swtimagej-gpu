package ijgpu;

import ij.process.ByteProcessor;
import ij.process.ColorProcessor;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;
import ij.process.ShortProcessor;

/*
 * Process > Subtract Background of ImageJ on the GPU (the algorithms of BackgroundSubtracter,
 * the same results):
 *
 * Rolling ball: (3 x 3 mean), the image shrunk (the minimum of s x s pixels, s = 1, 2, 4 or 8
 * by the radius), the ball rolled under the image (for each position of the ball the lowest
 * height where it touches the image: an erosion with the ball; then the highest ball surface
 * over each pixel: a dilation), enlarged again (bilinear). Each step a kernel for all pixels.
 *
 * Sliding paraboloid: a parabola slides along all rows, columns and diagonals (9 passes); each
 * line is a sequence, but all lines of a direction run in parallel (a GPU thread for each line).
 * The 3 x 3 maximum and mean and the correction of the corners (8 lines) run on the CPU.
 */
final class Background {

	private static final String KERNELS = """
			#pragma OPENCL FP_CONTRACT OFF
			#define BIG 3.4028234663852886e38f

			/* The 3 x 3 mean of BackgroundSubtracter along the rows (horizontal 1) or the columns */
			__kernel void mean3(__global const float *in, __global float *out, int width, int height, int horizontal) {
			    int x = get_global_id(0), y = get_global_id(1), i = y * width + x;
			    float v2 = in[i], v1, v3;
			    if (horizontal) {
			        v1 = x > 0 ? in[i - 1] : v2;
			        v3 = x < width - 1 ? in[i + 1] : v2;
			    } else {
			        v1 = y > 0 ? in[i - width] : v2;
			        v3 = y < height - 1 ? in[i + width] : v2;
			    }
			    float mean = (v1 + v2 + v3) * 0.333333333f;
			    out[i] = isnan(mean) ? v2 : mean;
			}

			__kernel void negate(__global float *p, int width) {
			    int i = get_global_id(1) * width + get_global_id(0);
			    p[i] = -p[i];
			}

			/* The shrunk image: the minimum of s x s pixels */
			__kernel void shrink(__global const float *in, __global float *out, int width, int height, int s, int sw) {
			    int xs = get_global_id(0), ys = get_global_id(1);
			    float m = BIG;
			    for (int j = 0, y = s * ys; j < s && y < height; j++, y++)
			        for (int k = 0, x = s * xs; k < s && x < width; k++, x++) {
			            float v = in[y * width + x];
			            if (v < m)
			                m = v;
			        }
			    out[ys * sw + xs] = m;
			}

			/* The height of the ball at each position (also r pixels outside of the image): the lowest
			   pixel minus the ball surface below it */
			__kernel void erode(__global const float *in, __global float *z, int width, int height,
			        __global const float *ball, int bw) {
			    int r = bw / 2, X = get_global_id(0) - r, Y = get_global_id(1) - r;
			    int x0 = max(X - r, 0), x1 = min(X + r, width - 1), y0 = max(Y - r, 0), y1 = min(Y + r, height - 1);
			    float m = BIG;
			    for (int yp = y0; yp <= y1; yp++)
			        for (int xp = x0; xp <= x1; xp++) {
			            float v = in[yp * width + xp] - ball[(yp - Y + r) * bw + xp - X + r];
			            if (m > v)
			                m = v;
			        }
			    z[(Y + r) * (width + 2 * r) + X + r] = m;
			}

			/* The background: the highest ball surface over each pixel */
			__kernel void dilate(__global const float *z, __global float *out, int width, int height,
			        __global const float *ball, int bw) {
			    int r = bw / 2, x = get_global_id(0), y = get_global_id(1), zw = width + 2 * r;
			    float m = -BIG;
			    for (int Y = y - r; Y <= y + r; Y++)
			        for (int X = x - r; X <= x + r; X++) {
			            float v = z[(Y + r) * zw + X + r] + ball[(y - Y + r) * bw + x - X + r];
			            if (m < v)
			                m = v;
			        }
			    out[y * width + x] = m;
			}

			/* The shrunk background enlarged (bilinear; extrapolated at the edges) */
			__kernel void enlarge(__global const float *small, __global float *out, int width, int height, int s,
			        int sw, int sh) {
			    int x = get_global_id(0), y = get_global_id(1);
			    int sx = (x - s / 2) / s, sy = (y - s / 2) / s;
			    if (sx >= sw - 1)
			        sx = sw - 2;
			    if (sy >= sh - 1)
			        sy = sh - 2;
			    float wx = 1.0f - ((x + 0.5f) / s - (sx + 0.5f)), wy = 1.0f - ((y + 0.5f) / s - (sy + 0.5f));
			    int i0 = sy * sw + sx, i1 = i0 + sw;
			    float line0 = small[i0] * wx + small[i0 + 1] * (1.0f - wx);
			    float line1 = small[i1] * wx + small[i1 + 1] * (1.0f - wx);
			    out[y * width + x] = line0 * wy + line1 * (1.0f - wy);
			}

			/* The result: the background (mode 0), image - background (1: float), or for 8-bit and
			   16-bit rounded and clipped as ImageJ (2, offset 0.5 or max + 0.5 for a light background) */
			__kernel void result(__global float *a, __global const float *bg, int width, int mode, float offset, float max) {
			    int i = get_global_id(1) * width + get_global_id(0);
			    if (mode == 0)
			        a[i] = bg[i];
			    else if (mode == 1)
			        a[i] = a[i] - bg[i];
			    else {
			        float v = a[i] - bg[i] + offset;
			        a[i] = floor(clamp(v, 0.0f, max));
			    }
			}

			/* Sliding paraboloid: the parabola slides along one line (lineSlideParabola of ImageJ);
			   next: the points which may touch the parabola (a work array, one int for each pixel) */
			void slide(__global float *pixels, __global int *next, int start, int inc, int length, float coeff2) {
			    float minValue = BIG, vPrevious1 = 0.0f, vPrevious2 = 0.0f, curvatureTest = 1.999f * coeff2;
			    int lastpoint = 0;
			    for (int i = 0, p = start; i < length; i++, p += inc) {
			        float v = pixels[p];
			        if (v < minValue)
			            minValue = v;
			        if (i >= 2 && (vPrevious1 + vPrevious1 - vPrevious2 - v < curvatureTest
			                || ((isnan(vPrevious2) || isnan(v)) && !isnan(vPrevious1)))) {
			            next[start + lastpoint * inc] = i - 1;
			            lastpoint = i - 1;
			        }
			        vPrevious2 = vPrevious1;
			        vPrevious1 = v;
			    }
			    if (isnan(pixels[start + (length - 1) * inc])) {
			        next[start + lastpoint * inc] = 0x7FFFFFFF;
			    } else {
			        next[start + lastpoint * inc] = length - 1;
			        next[start + (length - 1) * inc] = 0x7FFFFFFF;
			    }
			    int i1 = 0;
			    if (isnan(pixels[start]))
			        i1 = next[start];
			    while (i1 < length - 1) {
			        float v1 = pixels[start + i1 * inc];
			        float minSlope = BIG;
			        int i2 = 0, searchTo = length, recalculateLimitNow = 0;
			        for (int j = next[start + i1 * inc]; j < searchTo; j = next[start + j * inc], recalculateLimitNow++) {
			            float v2 = pixels[start + j * inc];
			            if (isnan(v2)) {
			                i1 = length - 1;
			                break;
			            }
			            float slope = (v2 - v1) / (j - i1) + coeff2 * (j - i1);
			            if (slope < minSlope) {
			                minSlope = slope;
			                i2 = j;
			                recalculateLimitNow = -3;
			            }
			            if (recalculateLimitNow == 0) {
			                float b = 0.5f * minSlope / coeff2;
			                float limit = b + sqrt(b * b + (v1 - minValue) / coeff2) + 2.0f; /* ImageJ: + 1 in double */
			                if (limit < (float)length) {
			                    int maxSearch = i1 + (int)limit;
			                    if (maxSearch < searchTo && maxSearch > 0)
			                        searchTo = maxSearch;
			                }
			            }
			        }
			        if (i2 <= i1)
			            i2 = length - 1;
			        for (int j = i1 + 1; j < i2; j++)
			            pixels[start + j * inc] = v1 + (j - i1) * (minSlope - (j - i1) * coeff2);
			        i1 = i2;
			    }
			}

			/* All lines of a direction (filter1D of ImageJ): 0 x, 1 y, 2 - 5 the diagonals */
			__kernel void paraboloid(__global float *pixels, __global int *next, int width, int height, int direction,
			        float coeff2, int startLine) {
			    int i = startLine + get_global_id(0);
			    int start = 0, inc = 1, length = 0;
			    if (direction == 0) {
			        start = i * width; inc = 1; length = width;
			    } else if (direction == 1) {
			        start = i; inc = width; length = height;
			    } else if (direction == 2) {
			        start = i; inc = width + 1; length = min(height, width - i);
			    } else if (direction == 3) {
			        start = i * width; inc = width + 1; length = min(width, height - i);
			    } else if (direction == 4) {
			        start = i; inc = width - 1; length = min(height, i + 1);
			    } else {
			        start = i * width + width - 1; inc = width - 1; length = min(width, height - i);
			    }
			    slide(pixels, next, start, inc, length, coeff2);
			}

			/* The end of the sliding paraboloid: the shift of the 3 x 3 maximum, and back from inverted */
			__kernel void paraboloidEnd(__global float *p, int width, int invert, float shift) {
			    int i = get_global_id(1) * width + get_global_id(0);
			    p[i] = invert ? -(p[i] - shift) : p[i] - shift;
			}
			""";

	private final GPU gpu;

	Background(GPU gpu) {

		this.gpu = gpu;
	}

	/*
	 * Subtracts (or creates) the background of all channels; RGB: of the brightness unless
	 * separateColors. invert: a light background (or a dark one with an inverting LUT).
	 */
	void subtract(ImageProcessor ip, double radius, boolean createBackground, boolean invert, boolean paraboloid, boolean presmooth,
			boolean separateColors) {

		if(radius <= 0.0001)
			throw new GPUException("The radius must be > 0");
		if(ip instanceof ColorProcessor cp && !separateColors) {
			int w = cp.getWidth(), h = cp.getHeight();
			byte[] hue = new byte[w * h], saturation = new byte[w * h], brightness = new byte[w * h];
			cp.getHSB(hue, saturation, brightness);
			ByteProcessor bp = new ByteProcessor(w, h, brightness, null);
			subtract(bp, radius, createBackground, invert, paraboloid, presmooth, true);
			cp.setHSB(hue, saturation, (byte[])bp.getPixels());
			return;
		}
		int w = ip.getWidth(), h = ip.getHeight();
		int mode = createBackground ? 0 : ip instanceof FloatProcessor ? 1 : 2;
		float max = ip instanceof ShortProcessor ? 65535f : 255f;
		float offset = invert ? max + 0.5f : 0.5f;
		gpu.forEachChannel(ip, (a, b) -> {
			if(paraboloid)
				paraboloid(a, b, w, h, (float)radius, invert, presmooth);
			else
				rollingBall(a, b, w, h, radius, invert, presmooth);
			gpu.launch(gpu.kernel(KERNELS, "result"), w, h, 1, a, b, w, mode, offset, max);
		});
	}

	/* The background of a (unchanged) into bg with the rolling ball */
	private void rollingBall(GPUBuffer a, GPUBuffer bg, int w, int h, double radius, boolean invert, boolean presmooth) {

		Ball ball = new Ball(radius);
		bg.copyFrom(a);
		if(invert)
			gpu.launch(gpu.kernel(KERNELS, "negate"), w, h, 1, bg, w);
		int s = ball.shrinkFactor;
		int sw = (w + s - 1) / s, sh = (h + s - 1) / s, r = ball.width / 2;
		try (GPUBuffer t = gpu.buffer((long)w * h * 4); GPUBuffer small = gpu.buffer((long)sw * sh * 4);
				GPUBuffer small2 = gpu.buffer((long)sw * sh * 4); GPUBuffer z = gpu.buffer((long)(sw + 2 * r) * (sh + 2 * r) * 4);
				GPUBuffer ballData = gpu.buffer(ball.data)) {
			if(presmooth) {
				GPUKernel mean = gpu.kernel(KERNELS, "mean3");
				gpu.launch(mean, w, h, 3, bg, t, w, h, 1);
				gpu.launch(mean, w, h, 3, t, bg, w, h, 0);
			}
			GPUBuffer in = bg;
			if(s > 1) {
				gpu.launch(gpu.kernel(KERNELS, "shrink"), sw, sh, s * s, bg, small, w, h, s, sw);
				in = small;
			}
			double cost = ball.width * ball.width;
			gpu.launch(gpu.kernel(KERNELS, "erode"), sw + 2 * r, sh + 2 * r, cost, in, z, sw, sh, ballData, ball.width);
			GPUBuffer out = s > 1 ? small2 : bg;
			gpu.launch(gpu.kernel(KERNELS, "dilate"), sw, sh, cost, z, out, sw, sh, ballData, ball.width);
			if(s > 1) {
				if(sw < 2 || sh < 2)
					throw new GPUException("The image is too small for the radius " + radius);
				gpu.launch(gpu.kernel(KERNELS, "enlarge"), w, h, 4, small2, bg, w, h, s, sw, sh);
			}
		}
		if(invert)
			gpu.launch(gpu.kernel(KERNELS, "negate"), w, h, 1, bg, w);
	}

	/* The background of a (unchanged) into bg with the sliding paraboloid */
	private void paraboloid(GPUBuffer a, GPUBuffer bg, int w, int h, float radius, boolean invert, boolean presmooth) {

		float[] pixels = new float[w * h];
		a.read(pixels);
		if(invert) {
			for(int i = 0; i < pixels.length; i++) {
				pixels[i] = -pixels[i];
			}
		}
		float shiftBy = 0;
		if(presmooth) {
			shiftBy = (float)filter3x3(pixels, w, h, true);
			filter3x3(pixels, w, h, false);
		}
		float coeff2 = 0.5f / radius, coeff2diag = 1.f / radius;
		correctCorners(pixels, w, h, coeff2);
		bg.write(pixels);
		GPUKernel k = gpu.kernel(KERNELS, "paraboloid");
		try (GPUBuffer next = gpu.buffer((long)w * h * 4)) {
			/* The passes of ImageJ: x, y, x, the diagonals, the first diagonals again */
			int[] directions = {0, 1, 0, 2, 3, 4, 5, 2, 3};
			for(int d : directions) {
				int start = 0, end;
				switch(d) {
					case 0 -> end = h;
					case 1 -> end = w;
					case 2 -> end = w - 2;
					case 3 -> {
						start = 1;
						end = h - 2;
					}
					case 4 -> {
						start = 2;
						end = w;
					}
					default -> end = h - 2;
				}
				if(end > start)
					k.run1D(end - start, bg, next, w, h, d, d < 2 ? coeff2 : coeff2diag, start);
			}
		}
		float shift = presmooth || invert ? 2 * shiftBy : 0;
		if(invert || presmooth)
			gpu.launch(gpu.kernel(KERNELS, "paraboloidEnd"), w, h, 1, bg, w, invert ? 1 : 0, shift);
	}

	// ---------------------------------------------------------------- the CPU parts (ports of BackgroundSubtracter)

	/* The 3 x 3 maximum (returns the mean increase) or mean, rows and then columns */
	private static double filter3x3(float[] pixels, int width, int height, boolean maximum) {

		double[] shiftByAndN = new double[2];
		for(int y = 0; y < height; y++) {
			filter3(pixels, width, y * width, 1, shiftByAndN, maximum);
		}
		for(int x = 0; x < width; x++) {
			filter3(pixels, height, x, width, shiftByAndN, maximum);
		}
		return shiftByAndN[0] / shiftByAndN[1];
	}

	private static void filter3(float[] pixels, int length, int pixel0, int inc, double[] shiftByAndN, boolean maximum) {

		float v3 = pixels[pixel0];
		float v2 = v3;
		float v1;
		for(int i = 0, p = pixel0; i < length; i++, p += inc) {
			v1 = v2;
			v2 = v3;
			if(i < length - 1)
				v3 = pixels[p + inc];
			if(maximum) {
				float max = v1 > v3 || Double.isNaN(v3) ? v1 : v3;
				if(v2 > max || Double.isNaN(max))
					max = v2;
				float shift = max - v2;
				if(!Double.isNaN(shift)) {
					shiftByAndN[0] += shift;
					shiftByAndN[1]++;
				}
				pixels[p] = max;
			} else {
				float mean = (v1 + v2 + v3) * 0.333333333f;
				if(!Float.isNaN(mean))
					pixels[p] = mean;
			}
		}
	}

	/* Corner particles: the corner pixels replaced by the background estimated along 3 lines */
	private static void correctCorners(float[] pixels, int width, int height, float coeff2) {

		float[] cache = new float[Math.max(width, height)];
		int[] nextPoint = new int[Math.max(width, height)];
		float[] corners = new float[4];
		int[] cornersN = new int[4];
		float[] e = new float[2];
		lineSlideParabola(pixels, 0, 1, width, coeff2, cache, nextPoint, e);
		add(corners, cornersN, 0, e[0]);
		add(corners, cornersN, 1, e[1]);
		lineSlideParabola(pixels, (height - 1) * width, 1, width, coeff2, cache, nextPoint, e);
		add(corners, cornersN, 2, e[0]);
		add(corners, cornersN, 3, e[1]);
		lineSlideParabola(pixels, 0, width, height, coeff2, cache, nextPoint, e);
		add(corners, cornersN, 0, e[0]);
		add(corners, cornersN, 2, e[1]);
		lineSlideParabola(pixels, width - 1, width, height, coeff2, cache, nextPoint, e);
		add(corners, cornersN, 1, e[0]);
		add(corners, cornersN, 3, e[1]);
		int diagLength = Math.min(width, height);
		float coeff2diag = 2 * coeff2;
		lineSlideParabola(pixels, 0, 1 + width, diagLength, coeff2diag, cache, nextPoint, e);
		add(corners, cornersN, 0, e[0]);
		lineSlideParabola(pixels, width - 1, -1 + width, diagLength, coeff2diag, cache, nextPoint, e);
		add(corners, cornersN, 1, e[0]);
		lineSlideParabola(pixels, (height - 1) * width, 1 - width, diagLength, coeff2diag, cache, nextPoint, e);
		add(corners, cornersN, 2, e[0]);
		lineSlideParabola(pixels, width * height - 1, -1 - width, diagLength, coeff2diag, cache, nextPoint, e);
		add(corners, cornersN, 3, e[0]);
		int[] index = {0, width - 1, (height - 1) * width, width * height - 1};
		for(int i = 0; i < 4; i++) {
			float avg = corners[i] / cornersN[i];
			if(pixels[index[i]] > avg || Float.isNaN(pixels[index[i]]))
				pixels[index[i]] = avg;
		}
	}

	private static void add(float[] corners, int[] cornersN, int i, float value) {

		if(Float.isNaN(value))
			return;
		corners[i] += value;
		cornersN[i]++;
	}

	/* lineSlideParabola of ImageJ (with the estimated edge values) */
	private static void lineSlideParabola(float[] pixels, int start, int inc, int length, float coeff2, float[] cache, int[] nextPoint,
			float[] correctedEdges) {

		float minValue = Float.MAX_VALUE;
		int lastpoint = 0;
		float vPrevious1 = 0f;
		float vPrevious2 = 0f;
		float curvatureTest = 1.999f * coeff2;
		for(int i = 0, p = start; i < length; i++, p += inc) {
			float v = pixels[p];
			cache[i] = v;
			if(v < minValue)
				minValue = v;
			if(i >= 2 && (vPrevious1 + vPrevious1 - vPrevious2 - v < curvatureTest || ((Float.isNaN(vPrevious2) || Float.isNaN(v)) && !Float.isNaN(vPrevious1)))) {
				nextPoint[lastpoint] = i - 1;
				lastpoint = i - 1;
			}
			vPrevious2 = vPrevious1;
			vPrevious1 = v;
		}
		if(Float.isNaN(cache[length - 1])) {
			nextPoint[lastpoint] = Integer.MAX_VALUE;
		} else {
			nextPoint[lastpoint] = length - 1;
			nextPoint[length - 1] = Integer.MAX_VALUE;
		}
		int firstCorner = length;
		int lastCorner = 0;
		int i1 = 0;
		if(Float.isNaN(cache[i1]))
			i1 = nextPoint[i1];
		while(i1 < length - 1) {
			float v1 = cache[i1];
			float minSlope = Float.MAX_VALUE;
			int i2 = 0;
			int searchTo = length;
			int recalculateLimitNow = 0;
			for(int j = nextPoint[i1]; j < searchTo; j = nextPoint[j], recalculateLimitNow++) {
				float v2 = cache[j];
				if(Float.isNaN(v2)) {
					i1 = length - 1;
					break;
				}
				float slope = (v2 - v1) / (j - i1) + coeff2 * (j - i1);
				if(slope < minSlope) {
					minSlope = slope;
					i2 = j;
					recalculateLimitNow = -3;
				}
				if(recalculateLimitNow == 0) {
					double b = 0.5f * minSlope / coeff2;
					int maxSearch = i1 + (int)(b + Math.sqrt(b * b + (v1 - minValue) / coeff2) + 1);
					if(maxSearch < searchTo && maxSearch > 0)
						searchTo = maxSearch;
				}
			}
			if(i2 <= i1)
				i2 = length - 1;
			if(firstCorner >= length && i1 > 0)
				firstCorner = i1;
			if(i2 < length - 1)
				lastCorner = i2;
			for(int j = i1 + 1, p = start + j * inc; j < i2; j++, p += inc)
				pixels[p] = v1 + (j - i1) * (minSlope - (j - i1) * coeff2);
			i1 = i2;
		}
		if(firstCorner > lastCorner) {
			correctedEdges[0] = Float.NaN;
			correctedEdges[1] = Float.NaN;
		} else {
			if(4 * firstCorner >= length && !Float.isNaN(cache[0]))
				firstCorner = 0;
			if(4 * (length - 1 - lastCorner) >= length && !Float.isNaN(cache[length - 1]))
				lastCorner = length - 1;
			float v1 = cache[firstCorner];
			float v2 = cache[lastCorner];
			float slope = lastCorner - firstCorner > length / 4 + 1 ? (v2 - v1) / (lastCorner - firstCorner) : Float.NaN;
			float value0 = v1 - slope * firstCorner;
			float coeff6 = 0;
			float mid = 0.5f * (lastCorner + firstCorner);
			for(int i = (length + 2) / 3; i <= (2 * length) / 3; i++) {
				float dx = (i - mid) * 2f / (lastCorner - firstCorner);
				float poly6 = dx * dx * dx * dx * dx * dx - 1f;
				if(cache[i] < value0 + slope * i + coeff6 * poly6) {
					coeff6 = -(value0 + slope * i - cache[i]) / poly6;
				}
			}
			float dx = (firstCorner - mid) * 2f / (lastCorner - firstCorner);
			correctedEdges[0] = value0 + coeff6 * (dx * dx * dx * dx * dx * dx - 1f) + coeff2 * firstCorner * firstCorner;
			dx = (lastCorner - mid) * 2f / (lastCorner - firstCorner);
			correctedEdges[1] = value0 + (length - 1) * slope + coeff6 * (dx * dx * dx * dx * dx * dx - 1f) + coeff2 * (length - 1 - lastCorner) * (length - 1 - lastCorner);
		}
	}

	/* The rolling ball of ImageJ: a square part of the ball; large balls on a shrunk image */
	static final class Ball {

		final float[] data;
		final int width;
		final int shrinkFactor;

		Ball(double radius) {

			int arcTrimPer;
			if(radius <= 10) {
				shrinkFactor = 1;
				arcTrimPer = 24;
			} else if(radius <= 30) {
				shrinkFactor = 2;
				arcTrimPer = 24;
			} else if(radius <= 100) {
				shrinkFactor = 4;
				arcTrimPer = 32;
			} else {
				shrinkFactor = 8;
				arcTrimPer = 40;
			}
			double small = radius / shrinkFactor;
			if(small < 1)
				small = 1;
			double rsquare = small * small;
			int xtrim = (int)(arcTrimPer * small) / 100;
			int halfWidth = (int)Math.round(small - xtrim);
			width = 2 * halfWidth + 1;
			data = new float[width * width];
			for(int y = 0, p = 0; y < width; y++) {
				for(int x = 0; x < width; x++, p++) {
					int xval = x - halfWidth, yval = y - halfWidth;
					double temp = rsquare - xval * xval - yval * yval;
					data[p] = temp > 0. ? (float)(Math.sqrt(temp)) : 0f;
				}
			}
		}
	}
}
