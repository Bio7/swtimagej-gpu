package ijgpu;

import java.awt.Polygon;
import java.awt.Rectangle;
import java.util.Arrays;

import ij.process.ByteProcessor;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;
import ij.process.ShortProcessor;

/*
 * Process > Find Maxima of ImageJ (MaximumFinder) with the GPU, the same results.
 *
 * ImageJ finds all local maxima (no higher neighbor), sorts them and analyzes them from the
 * highest: a flood fill from each maximum over the pixels within the prominence; it is no
 * maximum if the flood reaches a higher pixel (or one of a higher maximum). Most local maxima of
 * noisy images are rejected so, each after a flood fill.
 *
 * Here the GPU finds the local maxima and rejects those which a higher pixel can be reached from
 * without going below the value of the maximum minus the prominence: a morphological
 * reconstruction (the marker f - prominence under the image f; in the ordered bits of the floats
 * the limit ">= value - prominence" is exact). It is computed with sweeps along all rows and all
 * columns in parallel until nothing changes. Such maxima are rejected by ImageJ too (a flood
 * from them reaches a higher pixel), and skipping them doesn't change the analysis of the others.
 * The remaining maxima (the true ones, equal neighbors, edge maxima) are analyzed by the flood
 * fill of ImageJ on the CPU (ported), in the same order: the same points, areas and lists.
 * Images with NaN: all maxima are analyzed (as ImageJ: NaN pixels are maxima there, rejected
 * when a neighbor was in the flood of any maximum before).
 */
final class Maxima {

	/* The output types of MaximumFinder */
	static final int SINGLE_POINTS = 0, IN_TOLERANCE = 1, SEGMENTED = 2, POINT_SELECTION = 3, LIST = 4, COUNT = 5;

	private static final String KERNELS = """
			/* The order of floats as unsigned ints (-0 as 0) */
			uint key(float f) {
			    if (f == 0.0f)
			        f = 0.0f;
			    uint u = as_uint(f);
			    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
			}

			/* lambda: the limit of each pixel (key + 1: a level <= the value passes); c: the marker */
			__kernel void init(__global const float *v, __global uint *lambda, __global uint *c, int width, float tolerance) {
			    int i = get_global_id(1) * width + get_global_id(0);
			    float f = v[i];
			    if (isnan(f)) {
			        lambda[i] = 0u;
			        c[i] = 0u;
			    } else {
			        uint l = key(f) + 1u, m = key(f - tolerance);
			        lambda[i] = l;
			        c[i] = min(m, l);
			    }
			}

			/* A sweep along each line (rows: one thread for each row; else each column), forward and
			   back: each pixel gets the highest level of its 8 neighbors and itself, limited by its
			   lambda. A sliding 3 x 3 window in registers (0 outside of the image: the lowest key).
			   The neighbor lines may change at the same time: the levels only grow, any order ends
			   at the same result. */
			__kernel void sweep(__global const uint *lambda, __global uint *c, int width, int height, int rows) {
			    int line = get_global_id(0);
			    int lines = rows ? height : width, length = rows ? width : height;
			    int along = rows ? 1 : width, cross = rows ? width : 1;
			    int base = rows ? line * width : line;
			    bool before = line > 0, after = line < lines - 1;
			    for (int pass = 0; pass < 2; pass++) {
			        int dir = pass == 0 ? 1 : -1, i = pass == 0 ? 0 : length - 1;
			        uint a0 = 0u, a1 = 0u, a2 = 0u;
			        int p = base + i * along;
			        uint b0 = before ? c[p - cross] : 0u, b1 = c[p], b2 = after ? c[p + cross] : 0u;
			        for (int k = 0; k < length; k++, i += dir) {
			            p = base + i * along;
			            int n = i + dir;
			            uint d0 = 0u, d1 = 0u, d2 = 0u;
			            if (n >= 0 && n < length) {
			                int q = base + n * along;
			                d0 = before ? c[q - cross] : 0u;
			                d1 = c[q];
			                d2 = after ? c[q + cross] : 0u;
			            }
			            uint best = max(max(max(a0, a1), max(a2, b0)), max(max(b1, b2), max(d0, max(d1, d2))));
			            best = min(best, lambda[p]);
			            if (best > b1) {
			                c[p] = best;
			                b1 = best;
			            }
			            a0 = b0; a1 = b1; a2 = b2;
			            b0 = d0; b1 = d1; b2 = d2;
			        }
			    }
			}

			/* The number of maxima not rejected yet in each row */
			__kernel void count(__global const uchar *flags, __global int *counts, int width) {
			    int y = get_global_id(0), n = 0;
			    for (int x = 0; x < width; x++)
			        n += flags[y * width + x] == 1;
			    counts[y] = n;
			}

			/* The local maxima (getSortedMaxPoints of ImageJ, without the threshold): 1 a maximum,
			   2 a maximum which reaches a higher pixel within the prominence (rejected) */
			__kernel void flags(__global const float *v, __global const uint *c, __global uchar *flags, int width, int height,
			        float tolerance, float globalMin, int rx, int ry, int rw, int rh, int excludeEdges) {
			    int x = get_global_id(0), y = get_global_id(1), i = y * width + x;
			    uchar f = 0;
			    float value = v[i];
			    bool edge = x == 0 || x == width - 1 || y == 0 || y == height - 1;
			    if (x >= rx && x < rx + rw && y >= ry && y < ry + rh && !(value == globalMin) && !(excludeEdges && edge)) {
			        bool isMax = true;
			        for (int dy = -1; dy <= 1 && isMax; dy++) {
			            int yy = y + dy;
			            if (yy < 0 || yy >= height)
			                continue;
			            for (int dx = -1; dx <= 1; dx++) {
			                int xx = x + dx;
			                if ((dx != 0 || dy != 0) && xx >= 0 && xx < width && v[yy * width + xx] > value) {
			                    isMax = false;
			                    break;
			                }
			            }
			        }
			        if (isMax)
			            f = !isnan(value) && c[i] > key(value - tolerance) ? 2 : 1;
			    }
			    flags[i] = f;
			}
			""";

	/* The pixel types of MaximumFinder */
	private static final byte LISTED = 2, PROCESSED = 4, MAX_AREA = 8, EQUAL = 16, MAX_POINT = 32;
	private static final int[] DIR_X_OFFSET = {0, 1, 1, 1, 0, -1, -1, -1};
	private static final int[] DIR_Y_OFFSET = {-1, -1, 0, 1, 1, 1, 0, -1};

	/** The result: the points (point selection, list, count) or the image (single points, areas). */
	record Result(Polygon points, ByteProcessor image, int candidates, int analyzed, int sweeps) {
	}

	private static final boolean PROFILE = Boolean.getBoolean("ijgpu.profile");
	static int MAX_SWEEPS = Integer.getInteger("ijgpu.sweeps", 1000000);
	private final GPU gpu;
	private int width, height;
	private int[] dirOffset;

	Maxima(GPU gpu) {

		this.gpu = gpu;
	}

	/*
	 * findMaxima of MaximumFinder (not SEGMENTED): ip with its roi (rectangle) and mask; roi: the
	 * selection for the points (null: all).
	 */
	Result find(ImageProcessor ip, double tolerance, boolean strict, double threshold, int outputType, boolean excludeOnEdges,
			ij.gui.Roi roi) {

		if(outputType == SEGMENTED)
			throw new GPUException("Segmented Particles: use Process > Find Maxima of ImageJ");
		width = ip.getWidth();
		height = ip.getHeight();
		dirOffset = new int[] {-width, -width + 1, +1, +width + 1, +width, +width - 1, -1, -width - 1};
		Rectangle r = ip.getRoi();
		byte[] mask = ip.getMaskArray();
		if(threshold != ImageProcessor.NO_THRESHOLD && ip.getCalibrationTable() != null && threshold > 0 && threshold < ip.getCalibrationTable().length)
			threshold = ip.getCalibrationTable()[(int)threshold];
		long T0 = System.nanoTime();
		float[] v = values(ip);
		float globalMin = Float.MAX_VALUE, globalMax = -Float.MAX_VALUE;
		for(int y = r.y; y < r.y + r.height; y++) {
			for(int x = r.x, i = y * width + x; x < r.x + r.width; x++, i++) {
				float f = v[i];
				if(globalMin > f)
					globalMin = f;
				if(globalMax < f)
					globalMax = f;
			}
		}
		boolean maximumPossible = globalMax > globalMin;
		if(strict && globalMax - globalMin <= tolerance)
			maximumPossible = false;
		if(threshold != ImageProcessor.NO_THRESHOLD)
			threshold -= (globalMax - globalMin) * 1e-6;
		byte[] types = new byte[width * height];
		long[] maxPoints = new long[0];
		int candidates = 0, sweeps = 0;
		if(maximumPossible) {
			byte[] flags = new byte[width * height];
			long T1 = System.nanoTime();
			sweeps = flags(v, (float)tolerance, globalMin, r, excludeOnEdges, flags);
			if(PROFILE) System.out.printf("  values+minmax %.1f ms, gpu %.1f ms (%d sweeps)%n", (T1 - T0) / 1e6, (System.nanoTime() - T1) / 1e6, sweeps);
			T0 = System.nanoTime();
			boolean checkThreshold = threshold != ImageProcessor.NO_THRESHOLD;
			/* NaN pixels are "maxima" in ImageJ, analyzed last: rejected if a neighbor was in the
			   flood of any maximum before, also of a rejected one. With NaN: analyze all as ImageJ */
			boolean nan = false;
			for(int i = 0; i < v.length && !nan; i++) {
				nan = Float.isNaN(v[i]);
			}
			float vFactor = (float)(2e9 / (globalMax - globalMin));
			int n = 0;
			for(int i = 0; i < flags.length; i++) {
				if(flags[i] != 0) {
					if(checkThreshold && v[i] < threshold)
						flags[i] = 0;
					else {
						candidates++;
						if(nan)
							flags[i] = 1;
						if(flags[i] == 1)
							n++;
					}
				}
			}
			maxPoints = new long[n];
			for(int i = 0, k = 0; i < flags.length; i++) {
				if(flags[i] == 1) {
					int iValue = (int)((v[i] - globalMin) * vFactor);
					maxPoints[k++] = (long)iValue << 32 | i;
				}
			}
			Arrays.parallelSort(maxPoints);
			if(PROFILE) System.out.printf("  list+sort %.1f ms: %d candidates, %d analyzed%n", (System.nanoTime() - T0) / 1e6, candidates, n);
		}
		long T2 = System.nanoTime();
		float maxSortingError = 0;
		if(ip instanceof FloatProcessor)
			maxSortingError = 1.1f * (globalMax - globalMin) / 2e9f;
		boolean displayOrCount = outputType == POINT_SELECTION || outputType == LIST || outputType == COUNT;
		Polygon points = analyze(v, types, maxPoints, excludeOnEdges, tolerance, strict, displayOrCount, maxSortingError, roi);
		if(PROFILE) System.out.printf("  analyze %.1f ms%n", (System.nanoTime() - T2) / 1e6);
		if(maxPoints.length == 0 && candidates == 0)
			Arrays.fill(types, (byte)(PROCESSED | MAX_AREA));
		if(displayOrCount)
			return new Result(points, null, candidates, maxPoints.length, sweeps);
		byte typeMask = outputType == SINGLE_POINTS ? MAX_POINT : MAX_AREA;
		for(int i = 0; i < types.length; i++) {
			types[i] = (byte)((types[i] & typeMask) != 0 ? 255 : 0);
		}
		for(int y = 0, i = 0; y < height; y++) {
			for(int x = 0; x < width; x++, i++) {
				if(x < r.x || x >= r.x + r.width || y < r.y || y >= r.y + r.height)
					types[i] = 0;
				else if(mask != null && mask[x - r.x + r.width * (y - r.y)] == 0)
					types[i] = 0;
			}
		}
		return new Result(null, new ByteProcessor(width, height, types), candidates, maxPoints.length, sweeps);
	}

	/* The values as getPixelValue of ImageJ (calibrated) */
	private static float[] values(ImageProcessor ip) {

		if(ip instanceof FloatProcessor)
			return (float[])ip.getPixels();
		if(ip.getCalibrationTable() == null && (ip instanceof ByteProcessor || ip instanceof ShortProcessor))
			return (float[])ip.toFloat(0, null).getPixels();
		int w = ip.getWidth(), h = ip.getHeight();
		float[] v = new float[w * h];
		for(int y = 0, i = 0; y < h; y++) {
			for(int x = 0; x < w; x++, i++) {
				v[i] = ip.getPixelValue(x, y);
			}
		}
		return v;
	}

	/* The local maxima on the GPU (flags 1, or 2: rejected); the number of sweeps */
	private int flags(float[] v, float tolerance, float globalMin, Rectangle r, boolean excludeEdges, byte[] flags) {

		int w = width, h = height;
		int sweeps = 0;
		try (GPUBuffer values = gpu.buffer(v); GPUBuffer lambda = gpu.buffer((long)w * h * 4); GPUBuffer c = gpu.buffer((long)w * h * 4);
				GPUBuffer changed = gpu.buffer((long)h * 4); GPUBuffer out = gpu.buffer((long)w * h)) {
			gpu.launch(gpu.kernel(KERNELS, "init"), w, h, 1, values, lambda, c, w, tolerance);
			GPUKernel sweep = gpu.kernel(KERNELS, "sweep"), mark = gpu.kernel(KERNELS, "flags"), count = gpu.kernel(KERNELS, "count");
			/* Sweeps until another one rejects few more maxima (those left are analyzed on the CPU) */
			int[] counts = new int[h];
			long before = Long.MAX_VALUE;
			while(true) {
				sweep.run1D(h, lambda, c, w, h, 1);
				sweep.run1D(w, lambda, c, w, h, 0);
				sweeps++;
				gpu.launch(mark, w, h, 9, values, c, out, w, h, tolerance, globalMin, r.x, r.y, r.width, r.height, excludeEdges ? 1 : 0);
				count.run1D(h, out, changed, w);
				changed.read(counts);
				long left = 0;
				for(int k : counts) {
					left += k;
				}
				if(PROFILE)
					System.out.println("  sweep " + sweeps + ": " + left + " maxima left");
				if(left > before * 0.98 || left == 0 || sweeps >= MAX_SWEEPS)
					break;
				before = left;
			}
			out.read(flags);
		}
		return sweeps;
	}

	/* analyzeAndMarkMaxima of MaximumFinder (not for EDMs): the flood fill from each maximum */
	private Polygon analyze(float[] v, byte[] types, long[] maxPoints, boolean excludeEdgesNow, double tolerance, boolean strict,
			boolean displayOrCount, float maxSortingError, ij.gui.Roi roi) {

		int nMax = maxPoints.length;
		int[] pList = new int[width * height];
		Polygon xyCoordinates = displayOrCount ? new Polygon() : null;
		for(int iMax = nMax - 1; iMax >= 0; iMax--) {
			int offset0 = (int)maxPoints[iMax];
			if((types[offset0] & PROCESSED) != 0)
				continue;
			int x0 = offset0 % width;
			int y0 = offset0 / width;
			float v0 = v[offset0];
			boolean sortingError;
			do {
				pList[0] = offset0;
				types[offset0] |= (EQUAL | LISTED);
				int listLen = 1;
				int listI = 0;
				boolean isEdgeMaximum = (x0 == 0 || x0 == width - 1 || y0 == 0 || y0 == height - 1);
				sortingError = false;
				boolean maxPossible = true;
				double xEqual = x0;
				double yEqual = y0;
				int nEqual = 1;
				do {
					int offset = pList[listI];
					int x = offset % width;
					int y = offset / width;
					boolean isInner = (y != 0 && y != height - 1) && (x != 0 && x != width - 1);
					for(int d = 0; d < 8; d++) {
						int offset2 = offset + dirOffset[d];
						if((isInner || isWithin(x, y, d)) && (types[offset2] & LISTED) == 0) {
							if((types[offset2] & PROCESSED) != 0) {
								maxPossible = false;
								break;
							}
							int x2 = x + DIR_X_OFFSET[d];
							int y2 = y + DIR_Y_OFFSET[d];
							float v2 = v[offset2];
							if(v2 > v0 + maxSortingError) {
								maxPossible = false;
								break;
							} else if(v2 >= v0 - (float)tolerance) {
								if(v2 > v0) {
									sortingError = true;
									offset0 = offset2;
									v0 = v2;
									x0 = x2;
									y0 = y2;
								}
								pList[listLen] = offset2;
								listLen++;
								types[offset2] |= LISTED;
								if((x2 == 0 || x2 == width - 1 || y2 == 0 || y2 == height - 1) && (strict || v2 >= v0)) {
									isEdgeMaximum = true;
									if(excludeEdgesNow) {
										maxPossible = false;
										break;
									}
								}
								if(v2 == v0) {
									types[offset2] |= EQUAL;
									xEqual += x2;
									yEqual += y2;
									nEqual++;
								}
							}
						}
					}
					listI++;
				} while(listI < listLen);
				if(sortingError) {
					for(listI = 0; listI < listLen; listI++)
						types[pList[listI]] = 0;
				} else {
					int resetMask = ~(maxPossible ? LISTED : (LISTED | EQUAL));
					xEqual /= nEqual;
					yEqual /= nEqual;
					double minDist2 = 1e20;
					int nearestI = 0;
					for(listI = 0; listI < listLen; listI++) {
						int offset = pList[listI];
						int x = offset % width;
						int y = offset / width;
						types[offset] &= resetMask;
						types[offset] |= PROCESSED;
						if(maxPossible) {
							types[offset] |= MAX_AREA;
							if((types[offset] & EQUAL) != 0) {
								double dist2 = (xEqual - x) * (double)(xEqual - x) + (yEqual - y) * (double)(yEqual - y);
								if(dist2 < minDist2) {
									minDist2 = dist2;
									nearestI = listI;
								}
							}
						}
					}
					if(maxPossible) {
						int offset = pList[nearestI];
						types[offset] |= MAX_POINT;
						if(displayOrCount && !(excludeEdgesNow && isEdgeMaximum)) {
							int x = offset % width;
							int y = offset / width;
							if(roi == null || roi.contains(x, y))
								xyCoordinates.addPoint(x, y);
						}
					}
				}
			} while(sortingError);
		}
		return xyCoordinates;
	}

	private boolean isWithin(int x, int y, int direction) {

		int xmax = width - 1;
		int ymax = height - 1;
		return switch(direction) {
			case 0 -> y > 0;
			case 1 -> x < xmax && y > 0;
			case 2 -> x < xmax;
			case 3 -> x < xmax && y < ymax;
			case 4 -> y < ymax;
			case 5 -> x > 0 && y < ymax;
			case 6 -> x > 0;
			case 7 -> x > 0 && y > 0;
			default -> false;
		};
	}
}
