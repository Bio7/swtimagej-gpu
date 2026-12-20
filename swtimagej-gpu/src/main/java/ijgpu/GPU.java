package ijgpu;

import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.Map;

import ij.IJ;
import ij.ImagePlus;
import ij.Undo;
import ij.WindowManager;
import ij.ImageStack;
import ij.process.ByteProcessor;
import ij.process.ColorProcessor;
import ij.process.FloatProcessor;
import ij.process.ShortProcessor;
import ij.process.ImageProcessor;

/**
 * The GPU for SWTImageJ plugins (the add-on GPU_Plugins.jar): image processing and own kernels
 * with Metal (macOS) or OpenCL (all systems), called directly with the Foreign Function &amp;
 * Memory API of Java (no library needed). Own plugins, macros and scripts use it when
 * GPU_Plugins.jar is in the plugins folder. Metal and OpenCL are part of macOS; OpenCL comes with
 * the driver of the graphics card on Windows and Linux.
 * <p>
 * The API: {@link #API_PREFERENCE} "auto" (Metal on macOS, else OpenCL), "metal" or "opencl".
 * The kernels are written in OpenCL C; with Metal they are translated to the Metal Shading
 * Language (kernels with local memory or barriers: OpenCL only).
 *
 * <h2>Ready-made (8-bit, 16-bit, 32-bit and RGB images, the whole image)</h2>
 *
 * <pre>
 * GPU gpu = GPU.get(); // the GPU (shared)
 * gpu.gaussianBlur(ip, 2.0); // a Gaussian blur, sigma 2 pixels
 * gpu.convolve(ip, new float[]{-1, -1, -1, -1, 8, -1, -1, -1, -1}, 3, 3, false); // a convolution
 * gpu.map(ip, "v * 1.5f + 10"); // a formula for each pixel: v (the value), x, y, width, height
 * gpu.median(ip, 2); // mean, minimum, maximum, median, variance in a circle (as RankFilters)
 * gpu.smooth(ip); gpu.sharpen(ip); gpu.findEdges(ip); gpu.unsharpMask(ip, 1, 0.6);
 * </pre>
 *
 * <h2>Own kernels (OpenCL C)</h2>
 *
 * <pre>
 * FloatProcessor fp = ip.convertToFloatProcessor();
 * GPUBuffer pixels = gpu.buffer(fp); // the pixels on the GPU
 * GPUKernel kernel = gpu.kernel("""
 *     __kernel void gamma(__global float *p, int width, float g) {
 *         int x = get_global_id(0), y = get_global_id(1);   // the pixel of this call
 *         int i = y * width + x;
 *         p[i] = 255.0f * pow(p[i] / 255.0f, g);
 *     }""", "gamma");
 * kernel.run2D(fp.getWidth(), fp.getHeight(), pixels, fp.getWidth(), 0.5f);
 * gpu.read(pixels, fp); // the result back into the image
 * </pre>
 *
 * <h2>Macros</h2>
 *
 * <pre>
 * print(call("ijgpu.GPU.info"));
 * call("ijgpu.GPU.gaussianBlur", "2");      // the current image (Undo works)
 * call("ijgpu.GPU.map", "255 - v");
 * </pre>
 *
 * Other languages on the JVM, or with a bridge to Java, use the same classes, e.g.
 * {@code GPU.get()} in Groovy, BeanShell or JavaScript.
 */
public class GPU {

	private static GPU instance;

	final Backend backend;
	private final Map<String, GPUKernel> kernels = new HashMap<>();
	private final Device chosen;

	/** The preference (and Java system property) with the device to use: a part of its name, e.g. "NVIDIA". */
	public static final String DEVICE_PREFERENCE = "ijgpu.device";

	/**
	 * The preference (and Java system property) with the API: "auto" (or empty: Metal on macOS,
	 * else OpenCL), "metal" or "opencl".
	 */
	public static final String API_PREFERENCE = "ijgpu.api";

	private static final boolean MAC = System.getProperty("os.name", "").toLowerCase().startsWith("mac");

	/*
	 * The work of one kernel run (about the number of pixel reads), above which a kernel is run in
	 * parts: a single run must stay short (Windows resets the driver after about 2 s).
	 */
	static long maxWork = Long.getLong("ijgpu.maxWork", 1_000_000_000L);

	/* At most this many bytes in one buffer for stacks (else in parts); 0: the limit of the device */
	static long maxStackBuffer = Long.getLong("ijgpu.maxBuffer", 0L);

	/** The GPU, shared by all: the device of {@link #DEVICE_PREFERENCE}, else the best device (see {@link #devices()}). */
	public static synchronized GPU get() {

		if(instance == null)
			instance = new GPU();
		return instance;
	}

	/** True if Metal or OpenCL and a device are available. */
	public static boolean isAvailable() {

		try {
			get();
			return true;
		} catch(Throwable e) {
			return false;
		}
	}

	/* A device of an API: OpenCL (a device of a platform, a driver) or Metal (platform "Metal", no compute units) */
	record Device(String api, MemorySegment platformId, MemorySegment id, String platform, String name, String version, boolean gpu,
			boolean integrated, int computeUnits, long memory, long maxBuffer) {

		/* GPUs first, then dedicated GPUs (own memory) before integrated ones, then more memory and compute units */
		static final java.util.Comparator<Device> BEST = java.util.Comparator.comparing((Device d) -> !d.gpu)
				.thenComparing(d -> d.integrated).thenComparing(d -> -d.memory).thenComparing(d -> -d.computeUnits);

		@Override
		public String toString() {

			return platform + ": " + name + " (" + (gpu ? integrated ? "integrated GPU" : "GPU" : "not a GPU") + ", " + version
					+ (computeUnits > 0 ? ", " + computeUnits + " compute units" : "") + ", " + (memory >> 20) + " MB)";
		}
	}

	/**
	 * All devices of the API of {@link #API_PREFERENCE} (auto: Metal and OpenCL), the best first (the
	 * order of the automatic choice: on macOS Metal first).
	 */
	public static java.util.List<String> devices() {

		return listDevices().stream().map(Device::toString).toList();
	}

	/** The API preference: "auto", "metal" or "opencl". */
	public static String apiPreference() {

		String api = System.getProperty(API_PREFERENCE);
		if(api == null || api.isBlank()) {
			try {
				api = ij.Prefs.get(API_PREFERENCE, "auto");
			} catch(Throwable e) {
				api = "auto"; // ImageJ not initialized
			}
		}
		api = api.trim().toLowerCase();
		return api.equals("metal") || api.equals("opencl") ? api : "auto";
	}

	private static java.util.List<Device> listDevices() {

		String api = apiPreference();
		java.util.List<Device> list = new java.util.ArrayList<>();
		java.util.List<String> problems = new java.util.ArrayList<>();
		if(!api.equals("opencl") && MAC) {
			try {
				list.addAll(MetalBackend.devices());
			} catch(Throwable e) {
				problems.add(e.getMessage());
			}
		}
		if(!api.equals("metal")) {
			try {
				list.addAll(OpenCLBackend.devices());
			} catch(Throwable e) {
				problems.add(e.getMessage());
			}
		}
		if(list.isEmpty()) {
			if(api.equals("metal") && !MAC)
				problems.add("Metal: only on macOS");
			throw new GPUException(problems.isEmpty() ? "No " + (api.equals("metal") ? "Metal" : "OpenCL") + " device: install the OpenCL driver of the graphics card"
					: String.join("\n", problems));
		}
		/* On macOS Metal before OpenCL, then the best device */
		list.sort(java.util.Comparator.comparing((Device d) -> !d.api().equals("Metal")).thenComparing(Device.BEST));
		return list;
	}

	/* The preferred device (a part of its name, case ignored), else the best one */
	private static Device choose(java.util.List<Device> devices) {

		String wanted = System.getProperty(DEVICE_PREFERENCE);
		if(wanted == null || wanted.isBlank()) {
			try {
				wanted = ij.Prefs.get(DEVICE_PREFERENCE, "");
			} catch(Throwable e) {
				wanted = ""; // ImageJ not initialized
			}
		}
		String part = wanted.trim().toLowerCase();
		if(!part.isEmpty()) {
			for(Device d : devices) {
				if(d.toString().toLowerCase().contains(part))
					return d;
			}
		}
		return devices.get(0);
	}

	private GPU() {

		chosen = choose(listDevices());
		backend = chosen.api().equals("Metal") ? new MetalBackend(chosen) : new OpenCLBackend(chosen);
	}

	// ---------------------------------------------------------------- the device

	/** The name of the GPU, e.g. "Apple M1 Max". */
	public String getName() {

		return chosen.name();
	}

	/** The API: "Metal" or "OpenCL". */
	public String getAPI() {

		return chosen.api();
	}

	/** The name of the OpenCL platform (the driver), e.g. "NVIDIA CUDA"; "Metal" for Metal. */
	public String getPlatform() {

		return chosen.platform();
	}

	/** The memory of the GPU in bytes. */
	public long getMemory() {

		return chosen.memory();
	}

	/** The largest buffer the GPU allows, in bytes. */
	public long getMaxBufferSize() {

		return chosen.maxBuffer();
	}

	/** The number of compute units (cores) of the GPU (OpenCL; 0 with Metal: not known). */
	public int getComputeUnits() {

		return chosen.computeUnits();
	}

	/** True for a GPU (not a CPU or another OpenCL device). */
	public boolean isGPU() {

		return chosen.gpu();
	}

	@Override
	public String toString() {

		return chosen.toString();
	}

	/** Waits until the GPU has done all kernels and copies (the GPU works asynchronously). */
	public void finish() {

		try {
			synchronized(this) {
				backend.finish();
			}
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("finish", e);
		}
	}

	// ---------------------------------------------------------------- buffers

	/** A new (empty) buffer of a size in bytes. */
	public GPUBuffer buffer(long bytes) {

		return new GPUBuffer(this, bytes);
	}

	/** A new buffer with a copy of a Java array (byte[], short[], int[], float[], long[], double[]). */
	public GPUBuffer buffer(Object array) {

		MemorySegment heap = GPUBuffer.heap(array);
		return new GPUBuffer(this, heap.byteSize()).write(array);
	}

	/** A new buffer with the pixels of an image: 8-bit (uchar), 16-bit (ushort), 32-bit (float) or RGB (uint). */
	public GPUBuffer buffer(ImageProcessor ip) {

		return buffer(ip.getPixels());
	}

	/** Copies a buffer into the pixels of an image (of the same size and type). */
	public void read(GPUBuffer buffer, ImageProcessor ip) {

		buffer.read(ip.getPixels());
	}

	// ---------------------------------------------------------------- kernels

	/**
	 * The kernel of a program in OpenCL C: the function {@code __kernel void name(...)} of the
	 * source. The program is compiled once by the driver of the GPU (cached: the same source and
	 * name give the same kernel); with Metal it is translated to the Metal Shading Language before.
	 * A program which doesn't compile throws a {@link GPUException} with the messages of the
	 * compiler.
	 */
	public synchronized GPUKernel kernel(String source, String name) {

		String key = name + '\0' + source;
		GPUKernel k = kernels.get(key);
		if(k == null) {
			k = new GPUKernel(this, backend.kernel(source, name), name);
			kernels.put(key, k);
		}
		return k;
	}

	// ---------------------------------------------------------------- image processing

	/* The kernels of the operations (float pixels). In the 2D filters, out-of-image pixels are
	   the nearest edge pixels (as in ImageJ). */
	private static final String KERNELS = """
			#define AT(xx, yy) in[clamp(yy, 0, height - 1) * width + clamp(xx, 0, width - 1)]

			/* A float as an unsigned int with the same order, and back (for medians) */
			uint orderedKey(float f) {
			    uint u = as_uint(f);
			    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
			}

			float keyValue(uint k) {
			    return as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
			}

			/* A convolution with a kernel of kw x kh values (multiplied by scale) */
			__kernel void convolve(__global const float *in, __global float *out, int width, int height,
			        __global const float *k, int kw, int kh, float scale) {
			    int x = get_global_id(0), y = get_global_id(1);
			    float sum = 0.0f;
			    for (int j = 0; j < kh; j++)
			        for (int i = 0; i < kw; i++)
			            sum += k[j * kw + i] * AT(x + i - kw / 2, y + j - kh / 2);
			    out[y * width + x] = sum * scale;
			}

			/* One direction of a separable filter (dx, dy: 1, 0 horizontal; 0, 1 vertical) */
			__kernel void convolve1D(__global const float *in, __global float *out, int width, int height,
			        __global const float *k, int radius, int dx, int dy) {
			    int x = get_global_id(0), y = get_global_id(1);
			    float sum = 0.0f;
			    for (int r = -radius; r <= radius; r++)
			        sum += k[r + radius] * AT(x + r * dx, y + r * dy);
			    out[y * width + x] = sum;
			}

			/* Find Edges of ImageJ: the magnitude of the Sobel gradient */
			__kernel void sobel(__global const float *in, __global float *out, int width, int height) {
			    int x = get_global_id(0), y = get_global_id(1);
			    float v1 = AT(x - 1, y - 1), v2 = AT(x, y - 1), v3 = AT(x + 1, y - 1);
			    float v4 = AT(x - 1, y),                        v6 = AT(x + 1, y);
			    float v7 = AT(x - 1, y + 1), v8 = AT(x, y + 1), v9 = AT(x + 1, y + 1);
			    float sum1 = v1 + 2 * v2 + v3 - v7 - 2 * v8 - v9;
			    float sum2 = v1 + 2 * v4 + v7 - v3 - 2 * v6 - v9;
			    out[y * width + x] = sqrt(sum1 * sum1 + sum2 * sum2);
			}

			/* The k-th smallest value (from 0) in the circle of RankFilters around x, y: a bisection
			   over the ordered bits (exact, without an array). lines[dy + kr]: the half width of line dy */
			float circleKth(__global const float *in, int width, int height, __global const int *lines, int kr,
			        int x, int y, int k) {
			    uint lo = 0u, hi = 0xFFFFFFFFu;
			    while (lo < hi) {
			        uint mid = lo + (hi - lo) / 2u;
			        int count = 0;
			        for (int dy = -kr; dy <= kr; dy++) {
			            int dx = lines[dy + kr];
			            for (int i = -dx; i <= dx; i++)
			                count += orderedKey(AT(x + i, y + dy)) <= mid;
			        }
			        if (count > k) hi = mid; else lo = mid + 1u;
			    }
			    return keyValue(lo);
			}

			/* The rank filters of ImageJ in a circle. type: 0 mean, 1 minimum, 2 maximum, 3 variance, 4 median */
			__kernel void rank(__global const float *in, __global float *out, int width, int height,
			        __global const int *lines, int kr, int n, int type) {
			    int x = get_global_id(0), y = get_global_id(1);
			    float result;
			    if (type == 4) {
			        result = circleKth(in, width, height, lines, kr, x, y, n / 2);
			    } else {
			        float sum = 0.0f, mn = INFINITY, mx = -INFINITY;
			        for (int dy = -kr; dy <= kr; dy++) {
			            int dx = lines[dy + kr];
			            for (int i = -dx; i <= dx; i++) {
			                float v = AT(x + i, y + dy);
			                sum += v;
			                mn = fmin(mn, v);
			                mx = fmax(mx, v);
			            }
			        }
			        result = type == 0 ? sum / n : type == 1 ? mn : mx;
			        if (type == 3) {
			            /* The variance in a second pass: the squared deviations from the mean (precise in float) */
			            float mean = sum / n, squares = 0.0f;
			            for (int dy = -kr; dy <= kr; dy++) {
			                int dx = lines[dy + kr];
			                for (int i = -dx; i <= dx; i++) {
			                    float d = AT(x + i, y + dy) - mean;
			                    squares += d * d;
			                }
			            }
			            result = squares / n;
			        }
			    }
			    out[y * width + x] = result;
			}

			/* Remove Outliers of ImageJ: a pixel beyond the median by more than the threshold becomes the median
			   (sign -1: bright outliers, +1: dark outliers) */
			__kernel void outliers(__global const float *in, __global float *out, int width, int height,
			        __global const int *lines, int kr, int n, float sign, float threshold) {
			    int x = get_global_id(0), y = get_global_id(1);
			    float v = AT(x, y);
			    float median = circleKth(in, width, height, lines, kr, x, y, n / 2);
			    out[y * width + x] = v * sign + threshold < median * sign ? median : v;
			}

			/* b = a - b + offset (the top hat: the original minus the opened image) */
			__kernel void difference(__global const float *a, __global float *b, int width, int height, float offset) {
			    int i = get_global_id(1) * width + get_global_id(0);
			    b[i] = a[i] - b[i] + offset;
			}

			/* Unsharp mask: (original - weight * blurred) / (1 - weight) */
			__kernel void unsharp(__global const float *original, __global float *blurred, int width, int height, float weight) {
			    int i = get_global_id(1) * width + get_global_id(0);
			    blurred[i] = (original[i] - weight * blurred[i]) / (1.0f - weight);
			}

			/* Process > Math of ImageJ. kind: 0 8-bit and RGB, 1 16-bit, 2 32-bit; min, max: the display
			   range (16-bit and 32-bit). The results of 8-bit and 16-bit are rounded and clipped later. */
			__kernel void math(__global float *p, int width, int height, int op, int kind, float value, float min, float max) {
			    int i = get_global_id(1) * width + get_global_id(0);
			    float v = p[i], r = v;
			    float range = max - min;
			    switch (op) {
			        case 0: r = kind == 2 ? v + value : v + (int)value; break;                         /* add */
			        case 1: r = kind == 2 ? v * value : round(v * value); break;                       /* multiply */
			        case 2: r = v < value ? (kind == 2 ? value : (int)value) : v; break;               /* min */
			        case 3: r = v > value ? (kind == 2 ? value : (int)value) : v; break;               /* max */
			        case 4:                                                                            /* gamma */
			            if (kind == 0) r = round(exp(log(v / 255.0f) * value) * 255.0f);
			            else if (kind == 1) r = (range <= 0.0f || v == min) ? v : round(exp(value * log((v - min) / range)) * range + min);
			            else r = v <= 0.0f ? 0.0f : exp(value * log(v));
			            break;
			        case 5:                                                                            /* log */
			            if (kind == 0) r = v == 0.0f ? 0.0f : round(log(v) * (255.0f / log(255.0f)));
			            else if (kind == 1) r = v <= 0.0f ? 0.0f : round(log(v) * (max / log(max)));
			            else r = log(v);
			            break;
			        case 6:                                                                            /* exp */
			            if (kind == 0) r = round(exp(v / (255.0f / log(255.0f))));
			            else if (kind == 1) r = round(exp(v * (log(max) / max)));
			            else r = exp(v);
			            break;
			        case 7: r = v * v; break;                                                          /* square */
			        case 8: r = kind == 2 ? (v <= 0.0f ? 0.0f : sqrt(v)) : round(sqrt(v)); break;      /* square root */
			        case 9: r = kind == 0 ? v : fabs(v); break;                                        /* abs */
			        case 10: r = v == 0.0f ? NAN : 1.0f / v; break;                                    /* reciprocal */
			        case 11: r = kind == 0 ? 255.0f - v : max - (v - min); break;                      /* invert */
			    }
			    p[i] = r;
			}

			/* The Image Calculator of ImageJ (a = a op b). kind: 0 8-bit and RGB, 1 16-bit, 2 32-bit.
			   op: 0 add, 1 subtract, 2 multiply, 3 divide, 4 and, 5 or, 6 xor, 7 min, 8 max, 9 average,
			   10 difference, 11 copy */
			__kernel void calculate(__global float *a, __global const float *b, int width, int height, int op, int kind,
			        int useDbz, float dbz) {
			    int i = get_global_id(1) * width + get_global_id(0);
			    float d = a[i], s = b[i], r;
			    if (kind < 2) {
			        long di = (long)d, si = (long)s, ri, maxValue = kind == 0 ? 255 : 65535;
			        switch (op) {
			            case 0: ri = di + si; break;
			            case 1: ri = di - si; break;
			            case 2: ri = di * si; break;
			            case 3: ri = si == 0 ? maxValue : di / si; break;
			            case 4: ri = di & si; break;
			            case 5: ri = di | si; break;
			            case 6: ri = di ^ si; break;
			            case 7: ri = min(di, si); break;
			            case 8: ri = max(di, si); break;
			            case 9: ri = (di + si) / 2; break;
			            case 10: ri = di > si ? di - si : si - di; break;
			            default: ri = si;
			        }
			        r = (float)clamp(ri, (long)0, maxValue);
			    } else {
			        switch (op) {
			            case 0: r = d + s; break;
			            case 1: r = d - s; break;
			            case 2: r = d * s; break;
			            case 3: r = (useDbz && s == 0.0f) ? dbz : d / s; break;
			            case 4: r = (int)d & (int)s; break;
			            case 5: r = (int)d | (int)s; break;
			            case 6: r = (int)d ^ (int)s; break;
			            case 7: r = fmin(d, s); break;
			            case 8: r = fmax(d, s); break;
			            case 9: r = (d + s) / 2.0f; break;
			            case 10: r = fabs(d - s); break;
			            default: r = s;
			        }
			    }
			    a[i] = r;
			}

			/* ---- stacks: the voxels of a stack of depth slices, slice after slice. In a part of a stack
			   (filter3D, convolveZ) the buffer starts with the slice zStart. */
			#define VOXEL(xx, yy, zz) in[((zz) * height + (yy)) * width + (xx)]
			#define VOXELZ(xx, yy, zz) in[(((zz) - zStart) * height + (yy)) * width + (xx)]

			/* The k-th smallest value (from 0) of the column x, y through the stack */
			float columnKth(__global const float *in, int width, int height, int depth, int x, int y, int k) {
			    uint lo = 0u, hi = 0xFFFFFFFFu;
			    while (lo < hi) {
			        uint mid = lo + (hi - lo) / 2u;
			        int count = 0;
			        for (int z = 0; z < depth; z++)
			            count += orderedKey(VOXEL(x, y, z)) <= mid;
			        if (count > k) hi = mid; else lo = mid + 1u;
			    }
			    return keyValue(lo);
			}

			/* Image > Stacks > Z Project. method: 0 average, 1 max, 2 min, 3 sum, 4 standard deviation, 5 median */
			__kernel void zproject(__global const float *in, __global float *out, int width, int height, int depth, int method) {
			    int x = get_global_id(0), y = get_global_id(1);
			    float r;
			    if (method == 5) {
			        r = columnKth(in, width, height, depth, x, y, depth / 2);
			        if (depth % 2 == 0)
			            r = (columnKth(in, width, height, depth, x, y, depth / 2 - 1) + r) / 2.0f;
			    } else {
			        float sum = 0.0f, mn = INFINITY, mx = -INFINITY;
			        for (int z = 0; z < depth; z++) {
			            float v = VOXEL(x, y, z);
			            sum += v;
			            mn = fmin(mn, v);
			            mx = fmax(mx, v);
			        }
			        r = method == 0 ? sum / depth : method == 1 ? mx : method == 2 ? mn : sum;
			        if (method == 4) {
			            float mean = sum / depth, squares = 0.0f;
			            for (int z = 0; z < depth; z++) {
			                float d = VOXEL(x, y, z) - mean;
			                squares += d * d;
			            }
			            r = depth > 1 ? sqrt(squares / (depth - 1)) : 0.0f;
			        }
			    }
			    out[y * width + x] = r;
			}

			/* The voxels of the ellipsoid ker around x, y, z which are in the stack: the loop bounds are
			   clipped to the stack and the index of ker computed (simple loops: some OpenCL compilers,
			   e.g. POCL, crashed on loops with two counters and bounds checks in the body) */
			#define ELLIPSOID_LOOP(BODY) { \
			    int x0 = max(x - vx, 0), x1 = min(x + vx, width - 1); \
			    int y0 = max(y - vy, 0), y1 = min(y + vy, height - 1); \
			    int z0 = max(z - vz, 0), z1 = min(z + vz, depth - 1); \
			    int kw = 2 * vx + 1, kh = 2 * vy + 1; \
			    for (int kz = z0; kz <= z1; kz++) \
			        for (int ky = y0; ky <= y1; ky++) { \
			            int row = ((kz - z + vz) * kh + (ky - y + vy)) * kw - (x - vx); \
			            for (int kx = x0; kx <= x1; kx++) \
			                if (ker[row + kx]) { BODY } \
			        } }

			/* The k-th smallest value (from 0) in the ellipsoid around x, y, z (voxels in the stack only) */
			float ellipsoidKth(__global const float *in, int width, int height, int depth, int zStart, __global const int *ker,
			        int vx, int vy, int vz, int x, int y, int z, int k) {
			    uint lo = 0u, hi = 0xFFFFFFFFu;
			    while (lo < hi) {
			        uint mid = lo + (hi - lo) / 2u;
			        int count = 0;
			        ELLIPSOID_LOOP(count += orderedKey(VOXELZ(kx, ky, kz)) <= mid;)
			        if (count > k) hi = mid; else lo = mid + 1u;
			    }
			    return keyValue(lo);
			}

			/* Process > Filters > 3D filters of ImageJ (Filters3D): the ellipsoid ker of (2vx+1)(2vy+1)(2vz+1)
			   values, only voxels in the stack. type: 0 mean, 1 minimum, 2 maximum, 3 variance, 4 median */
			__kernel void filter3D(__global const float *in, __global float *out, int width, int height, int depth,
			        int zStart, __global const int *ker, int vx, int vy, int vz, int type) {
			    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2);
			    float sum = 0.0f, mn = INFINITY, mx = -INFINITY;
			    int n = 0;
			    ELLIPSOID_LOOP(
			        float v = VOXELZ(kx, ky, kz);
			        sum += v;
			        mn = fmin(mn, v);
			        mx = fmax(mx, v);
			        n++;
			    )
			    float r = type == 0 ? sum / n : type == 1 ? mn : mx;
			    if (type == 3) {
			        float mean = sum / n, squares = 0.0f;
			        ELLIPSOID_LOOP(
			            float d = VOXELZ(kx, ky, kz) - mean;
			            squares += d * d;
			        )
			        r = n > 1 ? squares / (n - 1) : 0.0f;
			    } else if (type == 4) {
			        r = ellipsoidKth(in, width, height, depth, zStart, ker, vx, vy, vz, x, y, z, n / 2);
			        if (n % 2 == 0)
			            r = 0.5f * (ellipsoidKth(in, width, height, depth, zStart, ker, vx, vy, vz, x, y, z, n / 2 - 1) + r);
			    }
			    out[((z - zStart) * height + y) * width + x] = r;
			}

			/* The z direction of a 3D Gaussian blur (out-of-stack voxels: the nearest slice) */
			__kernel void convolveZ(__global const float *in, __global float *out, int width, int height, int depth,
			        int zStart, __global const float *k, int radius) {
			    int x = get_global_id(0), y = get_global_id(1), z = get_global_id(2);
			    float sum = 0.0f;
			    for (int r = -radius; r <= radius; r++)
			        sum += k[r + radius] * VOXELZ(x, y, clamp(z + r, 0, depth - 1));
			    out[((z - zStart) * height + y) * width + x] = sum;
			}

			/* ---- median polish: the background of the columns and rows of a rectangle (x0, y0) */

			/* The k-th smallest value (from 0) of column x, rows y0 ... y0 + h - 1 */
			float polishColumnKth(__global const float *in, int width, int x, int y0, int h, int k) {
			    uint lo = 0u, hi = 0xFFFFFFFFu;
			    while (lo < hi) {
			        uint mid = lo + (hi - lo) / 2u;
			        int count = 0;
			        for (int j = 0; j < h; j++)
			            count += orderedKey(in[(y0 + j) * width + x]) <= mid;
			        if (count > k) hi = mid; else lo = mid + 1u;
			    }
			    return keyValue(lo);
			}

			/* For each column i: the median and the values of the ranks kLo and kHi (for the noise) */
			__kernel void polishColumns(__global const float *in, int width, int x0, int y0, int h, int kLo, int kHi,
			        __global float *med, __global float *lo, __global float *hi) {
			    int i = get_global_id(0), x = x0 + i;
			    float m = polishColumnKth(in, width, x, y0, h, h / 2);
			    if (h % 2 == 0)
			        m = 0.5f * (polishColumnKth(in, width, x, y0, h, h / 2 - 1) + m);
			    med[i] = m;
			    lo[i] = polishColumnKth(in, width, x, y0, h, kLo);
			    hi[i] = polishColumnKth(in, width, x, y0, h, kHi);
			}

			/* The k-th smallest of (value - column median) / column scale in a segment of row y (every step-th column) */
			float polishSegmentKth(__global const float *in, int width, int x0, int y, int start, int end, int step,
			        __global const float *med, __global const float *scale, int k) {
			    uint lo = 0u, hi = 0xFFFFFFFFu;
			    while (lo < hi) {
			        uint mid = lo + (hi - lo) / 2u;
			        int count = 0;
			        for (int i = start; i < end; i += step)
			            count += orderedKey((in[y * width + x0 + i] - med[i]) / scale[i]) <= mid;
			        if (count > k) hi = mid; else lo = mid + 1u;
			    }
			    return keyValue(lo);
			}

			/* The median of each segment k of each row j: seg[j * n + k] */
			__kernel void polishSegments(__global const float *in, int width, int x0, int y0, int n, __global const int *starts,
			        int step, __global const float *med, __global const float *scale, __global float *seg) {
			    int k = get_global_id(0), j = get_global_id(1);
			    int start = starts[k], end = starts[k + 1], m = (end - start - 1) / step + 1;
			    float r = polishSegmentKth(in, width, x0, y0 + j, start, end, step, med, scale, m / 2);
			    if (m % 2 == 0)
			        r = 0.5f * (polishSegmentKth(in, width, x0, y0 + j, start, end, step, med, scale, m / 2 - 1) + r);
			    seg[j * n + k] = r;
			}

			/* value * factor - offset - the row background (linear between the segment centres, constant outside) */
			__kernel void polishApply(__global float *a, int width, int x0, int y0, int n, __global const float *factor,
			        __global const float *offset, __global const float *centres, __global const float *seg) {
			    int i = get_global_id(0), j = get_global_id(1);
			    __global const float *s = seg + j * n;
			    float b;
			    if (i <= centres[0])
			        b = s[0];
			    else if (i > centres[n - 1])
			        b = s[n - 1];
			    else {
			        int k = 1;
			        while (i > centres[k])
			            k++;
			        b = s[k - 1] + (i - centres[k - 1]) * (s[k] - s[k - 1]) / (centres[k] - centres[k - 1]);
			    }
			    int p = (y0 + j) * width + x0 + i;
			    a[p] = a[p] * factor[i] - offset[i] - b;
			}
			""";

	private static final int MEAN = 0, MINIMUM = 1, MAXIMUM = 2, VARIANCE = 3, MEDIAN = 4;

	// ---------------------------------------------------------------- background (median polish)

	/**
	 * Removes the background of the rectangle r (null: the whole image) by a median polish, e.g. of
	 * stripes, bands and drifts in images of scans (rows) of a detector (columns), such as GC-IMS:
	 * <ol>
	 * <li>the median of each column is subtracted;</li>
	 * <li>equalize: columns with a higher noise than the typical noise (the robust standard
	 * deviation, (84.13th - 15.87th percentile) / 2, averaged over +/- 10 columns) are scaled down
	 * to it (never up);</li>
	 * <li>the local background of each row is subtracted: the medians of segments along the row
	 * (at least 50 columns each, from every second column in rows of 200 columns or more),
	 * linearly interpolated between the segment centres (constant outside of them).</li>
	 * </ol>
	 * Objects which cover only a small part of a column and segment (peaks, blobs) don't change the
	 * medians and stay. The pixels outside of the rectangle are not changed. 8-bit and 16-bit
	 * results are clipped (negative values: use 32-bit).
	 */
	public void medianPolish(ImageProcessor ip, java.awt.Rectangle r, int segments, boolean equalize) {

		int W = ip.getWidth();
		if(r == null)
			r = new java.awt.Rectangle(0, 0, W, ip.getHeight());
		int x0 = r.x, y0 = r.y, w = r.width, h = r.height;
		if(w < 1 || h < 1)
			return;
		int kLo = (int)Math.floor(0.1587 * (h - 1)), kHi = (int)Math.floor(0.8413 * (h - 1));
		/* The segments along the rows */
		int n = Math.min(Math.max(1, segments), Math.max(1, w / 50));
		int[] starts = new int[n + 1];
		for(int k = 0; k <= n; k++)
			starts[k] = (int)Math.floor((double)k * w / n);
		float[] centres = new float[n];
		for(int k = 0; k < n; k++)
			centres[k] = (float)(0.5 * (starts[k] + starts[k + 1] - 1));
		int step = w >= 200 ? 2 : 1;
		GPUKernel columns = kernel(KERNELS, "polishColumns"), rows = kernel(KERNELS, "polishSegments"), apply = kernel(KERNELS, "polishApply");
		forEachChannel(ip, (a, b) -> {
			float[] med = new float[w], lo = new float[w], hi = new float[w];
			try (GPUBuffer bMed = buffer((long)w * 4); GPUBuffer bLo = buffer((long)w * 4); GPUBuffer bHi = buffer((long)w * 4)) {
				columns.run1D(w, a, W, x0, y0, h, kLo, kHi, bMed, bLo, bHi);
				bMed.read(med);
				bLo.read(lo);
				bHi.read(hi);
			}
			/* The scale of each column (noise equalization, on the CPU: w values) */
			float[] scale = new float[w];
			java.util.Arrays.fill(scale, 1f);
			if(equalize) {
				double[] sigma = new double[w];
				for(int i = 0; i < w; i++)
					sigma[i] = 0.5 * ((double)hi[i] - lo[i]);
				double[] sorted = sigma.clone();
				java.util.Arrays.sort(sorted);
				double typical = w % 2 == 1 ? sorted[w / 2] : 0.5 * (sorted[w / 2 - 1] + sorted[w / 2]);
				int radius = 10;
				double sum = 0;
				int count = 0;
				for(int i = 0; i < Math.min(radius, w); i++) {
					sum += sigma[i];
					count++;
				}
				for(int i = 0; i < w; i++) {
					if(i + radius < w) {
						sum += sigma[i + radius];
						count++;
					}
					if(i - radius - 1 >= 0) {
						sum -= sigma[i - radius - 1];
						count--;
					}
					double smoothed = sum / count;
					if(typical > 0 && smoothed > 1.5 * typical)
						scale[i] = (float)(smoothed / typical);
				}
			}
			float[] factor = new float[w], offset = new float[w];
			for(int i = 0; i < w; i++) {
				factor[i] = 1f / scale[i];
				offset[i] = med[i] / scale[i];
			}
			try (GPUBuffer bMed = buffer(med); GPUBuffer bScale = buffer(scale); GPUBuffer bStarts = buffer(starts);
					GPUBuffer bSeg = buffer((long)n * h * 4); GPUBuffer bFactor = buffer(factor); GPUBuffer bOffset = buffer(offset);
					GPUBuffer bCentres = buffer(centres)) {
				rows.run2D(n, h, a, W, x0, y0, n, bStarts, step, bMed, bScale, bSeg);
				apply.run2D(w, h, a, W, x0, y0, n, bFactor, bOffset, bCentres, bSeg);
			}
		});
	}

	// ---------------------------------------------------------------- filters (Process > Filters)

	/**
	 * A Gaussian blur of the whole image (all channels of RGB) with the standard deviation sigma
	 * in pixels, as Process &gt; Filters &gt; Gaussian Blur (the kernel to the accuracy of ImageJ:
	 * 0.002 for 8-bit and RGB, else 0.0002).
	 */
	public void gaussianBlur(ImageProcessor ip, double sigma) {

		if(sigma > 0)
			forEachChannel(ip, (a, b) -> blur(a, b, ip.getWidth(), ip.getHeight(), sigma, accuracy(ip)));
	}

	private static double accuracy(ImageProcessor ip) {

		return ip instanceof ByteProcessor || ip instanceof ColorProcessor ? 0.002 : 0.0002;
	}

	/* The weights of a Gaussian (sum 1) to a relative accuracy */
	private static float[] gaussian(double sigma, double accuracy) {

		int radius = Math.max(1, (int)Math.ceil(sigma * Math.sqrt(-2 * Math.log(accuracy))));
		float[] k = new float[2 * radius + 1];
		double sum = 0;
		for(int r = -radius; r <= radius; r++) {
			k[r + radius] = (float)Math.exp(-r * r / (2 * sigma * sigma));
			sum += k[r + radius];
		}
		for(int i = 0; i < k.length; i++) {
			k[i] /= sum;
		}
		return k;
	}

	/* Blurs buffer a (b: a temporary buffer) */
	private void blur(GPUBuffer a, GPUBuffer b, int w, int h, double sigma, double accuracy) {

		float[] k = gaussian(sigma, accuracy);
		GPUKernel pass = kernel(KERNELS, "convolve1D");
		try (GPUBuffer weights = buffer(k)) {
			launch(pass, w, h, k.length, a, b, w, h, weights, k.length / 2, 1, 0);
			launch(pass, w, h, k.length, b, a, w, h, weights, k.length / 2, 0, 1);
		}
	}

	/**
	 * A convolution of the whole image (all channels of RGB) with a kernel of kw x kh values (row by
	 * row, odd sizes). normalize: divide by the sum of the kernel (if it is not 0), as the
	 * Convolver of ImageJ (Process &gt; Filters &gt; Convolve).
	 */
	public void convolve(ImageProcessor ip, float[] kernel, int kw, int kh, boolean normalize) {

		if(kernel.length != kw * kh)
			throw new GPUException("The kernel has " + kernel.length + " values, not " + kw + " x " + kh);
		double sum = 0;
		for(float v : kernel) {
			sum += v;
		}
		float scale = normalize && sum != 0 ? (float)(1 / sum) : 1f;
		try (GPUBuffer weights = buffer(kernel)) {
			filter(ip, "convolve", kernel.length, weights, kw, kh, scale);
		}
	}

	/** The mean of 3 x 3 pixels, as Process &gt; Smooth. */
	public void smooth(ImageProcessor ip) {

		float[] k = {1, 1, 1, 1, 1, 1, 1, 1, 1};
		convolve(ip, k, 3, 3, true);
	}

	/** Sharpens with the 3 x 3 kernel of Process &gt; Sharpen. */
	public void sharpen(ImageProcessor ip) {

		float[] k = {-1, -1, -1, -1, 12, -1, -1, -1, -1};
		convolve(ip, k, 3, 3, true);
	}

	/** The magnitude of the Sobel gradient, as Process &gt; Find Edges. */
	public void findEdges(ImageProcessor ip) {

		filter(ip, "sobel", 9);
	}

	/** The mean in a circle of the radius (pixels), as Process &gt; Filters &gt; Mean. */
	public void mean(ImageProcessor ip, double radius) {

		rank(ip, radius, MEAN);
	}

	/** The minimum in a circle of the radius (an erosion of bright objects), as Process &gt; Filters &gt; Minimum. */
	public void minimum(ImageProcessor ip, double radius) {

		rank(ip, radius, MINIMUM);
	}

	/** The maximum in a circle of the radius (a dilation of bright objects), as Process &gt; Filters &gt; Maximum. */
	public void maximum(ImageProcessor ip, double radius) {

		rank(ip, radius, MAXIMUM);
	}

	/** The median in a circle of the radius (removes noise, keeps edges), as Process &gt; Filters &gt; Median. */
	public void median(ImageProcessor ip, double radius) {

		rank(ip, radius, MEDIAN);
	}

	/** The variance in a circle of the radius, as Process &gt; Filters &gt; Variance. */
	public void variance(ImageProcessor ip, double radius) {

		rank(ip, radius, VARIANCE);
	}

	/** The median of 3 x 3 pixels (the circle of radius 1), as Process &gt; Noise &gt; Despeckle. */
	public void despeckle(ImageProcessor ip) {

		rank(ip, 1, MEDIAN);
	}

	/**
	 * Replaces a pixel by the median of the circle (radius) if it deviates from it by more than the
	 * threshold, as Process &gt; Noise &gt; Remove Outliers. bright: bright outliers, else dark ones
	 * (for an inverted LUT the other way round, as in ImageJ).
	 */
	public void removeOutliers(ImageProcessor ip, double radius, double threshold, boolean bright) {

		float sign = ip.isInvertedLut() == !bright ? -1f : 1f;
		try (GPUBuffer circle = circle(radius)) {
			filter(ip, "outliers", 33.0 * circlePoints(radius), circle, circleRadius(radius), circlePoints(radius), sign, (float)threshold);
		}
	}

	/**
	 * Sharpens by subtracting a blurred image (sigma in pixels, weight 0 - 0.99), as Process &gt;
	 * Filters &gt; Unsharp Mask.
	 */
	public void unsharpMask(ImageProcessor ip, double sigma, double weight) {

		float w = (float)Math.max(0, Math.min(0.99, weight));
		GPUKernel unsharp = kernel(KERNELS, "unsharp");
		int width = ip.getWidth(), height = ip.getHeight();
		try (GPUBuffer original = buffer((long)width * height * 4)) {
			forEachChannel(ip, (a, b) -> {
				original.copyFrom(a);
				blur(a, b, width, height, sigma, 0.01);
				launch(unsharp, width, height, 1, original, a, width, height, w);
			});
		}
	}

	// ---------------------------------------------------------------- morphology (the gray-level filters of RankFilters)

	/** Minimum, then maximum in a circle of the radius (removes small bright objects), as Process &gt; Filters &gt; Open. */
	public void open(ImageProcessor ip, double radius) {

		rank2(ip, radius, MINIMUM, MAXIMUM, Float.NaN);
	}

	/** Maximum, then minimum in a circle of the radius (removes small dark holes), as Process &gt; Filters &gt; Close. */
	public void close(ImageProcessor ip, double radius) {

		rank2(ip, radius, MAXIMUM, MINIMUM, Float.NaN);
	}

	/**
	 * The top hat of Process &gt; Filters &gt; Top Hat: the image minus its opening (small bright
	 * objects remain); lightBackground: the image minus its closing plus the maximum value (small
	 * dark objects). dontSubtract: only the opening or closing.
	 */
	public void topHat(ImageProcessor ip, double radius, boolean lightBackground, boolean dontSubtract) {

		boolean invert = ip.isInvertedLut() != lightBackground;
		float offset = invert && !(ip instanceof FloatProcessor) ? (float)ip.maxValue() : 0f;
		if(invert)
			rank2(ip, radius, MAXIMUM, MINIMUM, dontSubtract ? Float.NaN : offset);
		else
			rank2(ip, radius, MINIMUM, MAXIMUM, dontSubtract ? Float.NaN : offset);
	}

	/* Two rank filters after each other; offset not NaN: then original - result + offset */
	private void rank2(ImageProcessor ip, double radius, int first, int second, float offset) {

		GPUKernel rank = kernel(KERNELS, "rank");
		GPUKernel difference = kernel(KERNELS, "difference");
		int w = ip.getWidth(), h = ip.getHeight(), kr = circleRadius(radius), n = circlePoints(radius);
		try (GPUBuffer circle = circle(radius); GPUBuffer original = buffer((long)w * h * 4)) {
			forEachChannel(ip, (a, b) -> {
				if(!Float.isNaN(offset))
					original.copyFrom(a);
				launch(rank, w, h, n, a, b, w, h, circle, kr, n, first);
				launch(rank, w, h, n, b, a, w, h, circle, kr, n, second);
				if(!Float.isNaN(offset))
					launch(difference, w, h, 1, original, a, w, h, offset);
			});
		}
	}

	/* A filter of RankFilters: the circle of ImageJ (see RankFilters.makeLineRadii) */
	private void rank(ImageProcessor ip, double radius, int type) {

		try (GPUBuffer circle = circle(radius)) {
			int n = circlePoints(radius);
			filter(ip, "rank", type == MEDIAN ? 33.0 * n : 2.0 * n, circle, circleRadius(radius), n, type);
		}
	}

	/* The half widths of the lines of the circle (as RankFilters.makeLineRadii) */
	private static int[] circleLines(double radius) {

		if(radius >= 1.5 && radius < 1.75)
			radius = 1.75;
		else if(radius >= 2.5 && radius < 2.85)
			radius = 2.85;
		int r2 = (int)(radius * radius) + 1;
		int kr = (int)Math.sqrt(r2 + 1e-10);
		int[] lines = new int[2 * kr + 1];
		for(int dy = -kr; dy <= kr; dy++) {
			lines[dy + kr] = (int)Math.sqrt(r2 - dy * dy + 1e-10);
		}
		return lines;
	}

	private GPUBuffer circle(double radius) {

		return buffer(circleLines(radius));
	}

	private static int circleRadius(double radius) {

		return circleLines(radius).length / 2;
	}

	private static int circlePoints(double radius) {

		int n = 0;
		for(int dx : circleLines(radius)) {
			n += 2 * dx + 1;
		}
		return n;
	}

	/* Runs a kernel (in, out, width, height, args...) of KERNELS for each channel of the image (cost: the work for a pixel) */
	private void filter(ImageProcessor ip, String name, double cost, Object... args) {

		GPUKernel k = kernel(KERNELS, name);
		int w = ip.getWidth(), h = ip.getHeight();
		Object[] all = new Object[args.length + 4];
		System.arraycopy(args, 0, all, 4, args.length);
		all[2] = w;
		all[3] = h;
		forEachChannel(ip, (a, b) -> {
			all[0] = a;
			all[1] = b;
			launch(k, w, h, cost, all);
			a.copyFrom(b);
		});
	}

	// ---------------------------------------------------------------- background (Process > Subtract Background)

	/**
	 * Process &gt; Subtract Background: subtracts the background (createBackground: replaces the
	 * image by the background) with the rolling ball or the sliding paraboloid of ImageJ (the same
	 * results). lightBackground: a light background (inverted with an inverting LUT, as ImageJ);
	 * presmooth: the 3 x 3 mean before (ImageJ: not "Disable smoothing"); RGB: of the brightness,
	 * or of each color with separateColors.
	 */
	public void subtractBackground(ImageProcessor ip, double radius, boolean lightBackground, boolean createBackground,
			boolean paraboloid, boolean presmooth, boolean separateColors) {

		boolean invert = ip.isInvertedLut() != lightBackground;
		new Background(this).subtract(ip, radius, createBackground, invert, paraboloid, presmooth, separateColors);
	}

	// ---------------------------------------------------------------- maxima (Process > Find Maxima)

	/**
	 * Process &gt; Find Maxima: the maxima as points (in the order of ImageJ: the highest first),
	 * as MaximumFinder.getMaxima of ImageJ (the same points). prominence: the height above the
	 * surroundings ("Prominence &gt;"); strict: no maximum if all pixels are within the
	 * prominence; excludeOnEdges: no maxima whose area touches the edge. The roi of ip (rectangle)
	 * limits the search. Light background: find the maxima of an inverted copy.
	 */
	public java.awt.Polygon getMaxima(ImageProcessor ip, double prominence, boolean strict, boolean excludeOnEdges) {

		return new Maxima(this).find(ip, prominence, strict, ImageProcessor.NO_THRESHOLD, Maxima.POINT_SELECTION, excludeOnEdges, null).points();
	}

	/**
	 * Process &gt; Find Maxima as an image (as MaximumFinder.findMaxima of ImageJ): outputType 0
	 * single points, 1 maxima within tolerance (the areas); 255 for the maxima, 0 else.
	 * threshold: only maxima above it (ImageProcessor.NO_THRESHOLD: all).
	 */
	public ByteProcessor findMaxima(ImageProcessor ip, double prominence, boolean strict, double threshold, int outputType,
			boolean excludeOnEdges) {

		if(outputType != Maxima.SINGLE_POINTS && outputType != Maxima.IN_TOLERANCE)
			throw new GPUException("The output type of an image: 0 (single points) or 1 (maxima within tolerance)");
		return new Maxima(this).find(ip, prominence, strict, threshold, outputType, excludeOnEdges, null).image();
	}

	// ---------------------------------------------------------------- FFT (Process > FFT > Bandpass Filter)

	/**
	 * Process &gt; FFT &gt; Bandpass Filter (as FFTFilter of ImageJ, the FFT on the GPU): removes
	 * structures larger than filterLarge and smaller than filterSmall pixels; stripes 0 none, 1
	 * horizontal, 2 vertical (tolerance of the direction in %); autoscale (saturate 1 %) as
	 * ImageJ. The selection (rectangle) of ip is filtered; RGB: the brightness.
	 */
	public void bandpassFilter(ImageProcessor ip, double filterLarge, double filterSmall, int stripes, double tolerance,
			boolean autoscale, boolean saturate) {

		new Fourier(this).bandpass(ip, filterLarge, filterSmall, stripes, tolerance, autoscale, saturate, false);
	}

	// ---------------------------------------------------------------- edge-preserving filters

	/**
	 * Kuwahara filter: each pixel the mean of the one of the 4 squares of (radius + 1) x (radius + 1)
	 * pixels with the pixel in a corner which has the smallest variance (smooths, keeps edges).
	 */
	public void kuwahara(ImageProcessor ip, int radius) {

		new Filters(this).kuwahara(ip, radius);
	}

	/**
	 * Bilateral filter: the mean of the pixels within 2.5 sigmaSpatial, weighted by the distance
	 * (Gaussian, sigmaSpatial pixels) and by the difference of the values (Gaussian, sigmaRange):
	 * smooths, keeps edges higher than about sigmaRange.
	 */
	public void bilateral(ImageProcessor ip, double sigmaSpatial, double sigmaRange) {

		new Filters(this).bilateral(ip, sigmaSpatial, sigmaRange);
	}

	/**
	 * Anisotropic diffusion (Perona and Malik): iterations of a diffusion which stops at edges:
	 * the flow between neighbors is the difference times exp(-(difference / kappa)^2)
	 * (exponential) or 1 / (1 + (difference / kappa)^2); lambda the time step (at most 0.25).
	 */
	public void anisotropicDiffusion(ImageProcessor ip, int iterations, double kappa, double lambda, boolean exponential) {

		new Filters(this).anisotropicDiffusion(ip, iterations, kappa, lambda, exponential);
	}

	// ---------------------------------------------------------------- 3D convolution and morphology

	/**
	 * A 3D convolution of a stack with a kernel of kw x kh x kd values (x fastest, then y, then z;
	 * odd sizes; outside of the stack the nearest voxel). normalize: divided by the sum of the
	 * kernel (if not 0). The result has the type of the stack (rounded and clipped).
	 */
	public ImageStack convolve3D(ImageStack stack, float[] kernel, int kw, int kh, int kd, boolean normalize) {

		return new Filters(this).convolve3D(stack, kernel, kw, kh, kd, normalize);
	}

	/** A 3D opening: the 3D minimum, then the 3D maximum (ellipsoids of Filters3D). */
	public ImageStack open3D(ImageStack stack, float rx, float ry, float rz) {

		return filter3D(filter3D(stack, "min", rx, ry, rz), "max", rx, ry, rz);
	}

	/** A 3D closing: the 3D maximum, then the 3D minimum (ellipsoids of Filters3D). */
	public ImageStack close3D(ImageStack stack, float rx, float ry, float rz) {

		return filter3D(filter3D(stack, "max", rx, ry, rz), "min", rx, ry, rz);
	}

	/**
	 * A 3D top hat: the stack minus its 3D opening (bright structures smaller than the
	 * ellipsoid); lightBackground: the closing minus the stack (dark structures).
	 */
	public ImageStack topHat3D(ImageStack stack, float rx, float ry, float rz, boolean lightBackground) {

		ImageStack other = lightBackground ? close3D(stack, rx, ry, rz) : open3D(stack, rx, ry, rz);
		ImageStack result = stack.duplicate();
		for(int z = 1; z <= result.size(); z++) {
			result.getProcessor(z).copyBits(other.getProcessor(z), 0, 0, ij.process.Blitter.DIFFERENCE);
		}
		return result;
	}

	// ---------------------------------------------------------------- math (Process > Math)

	/** The operations of {@link #math(ImageProcessor, String, double)}. */
	public static final String[] MATH = {"add", "subtract", "multiply", "divide", "min", "max", "gamma", "log", "exp",
			"square", "sqrt", "abs", "reciprocal", "invert"};

	/**
	 * An operation of Process &gt; Math with the rules of ImageJ for each type (8-bit and RGB with a
	 * lookup table, 16-bit with the display range for gamma, log, exp and invert): "add",
	 * "subtract", "multiply", "divide", "min", "max", "gamma" (value: the exponent), "log", "exp",
	 * "square", "sqrt", "abs", "reciprocal" (32-bit only), "invert" (as Edit &gt; Invert: 8-bit
	 * and RGB 255 - v, 16-bit the full or the data range, 32-bit the display range).
	 */
	public void math(ImageProcessor ip, String operation, double value) {

		int op;
		switch(operation) {
			case "add" -> op = 0;
			case "subtract" -> {
				op = 0;
				value = -value;
			}
			case "multiply" -> op = 1;
			case "divide" -> {
				if(value == 0 && !(ip instanceof FloatProcessor))
					return; // as ImageJ: dividing integers by 0 does nothing
				op = 1;
				value = 1 / value;
			}
			case "min" -> op = 2;
			case "max" -> op = 3;
			case "gamma" -> op = 4;
			case "log" -> op = 5;
			case "exp" -> op = 6;
			case "square" -> op = 7;
			case "sqrt" -> op = 8;
			case "abs" -> op = 9;
			case "reciprocal" -> {
				if(!(ip instanceof FloatProcessor))
					throw new GPUException("Reciprocal needs a 32-bit image");
				op = 10;
			}
			case "invert" -> op = 11;
			default -> throw new GPUException("Unknown operation: " + operation + " (" + String.join(", ", MATH) + ")");
		}
		int kind = kind(ip);
		float v = (float)value, min = (float)ip.getMin(), max = (float)ip.getMax();
		if(op == 11 && ip instanceof ShortProcessor sp) {
			/* As ShortProcessor.invert(): the full range (Edit > Options > Conversions), else the data range */
			if(ij.Prefs.fullRange16bitInversions) {
				int bits = ImagePlus.getDefault16bitRange();
				min = 0;
				max = (bits > 0 && !sp.isSigned16Bit() ? (int)Math.pow(2, bits) : 65536) - 1;
			} else {
				double min0 = sp.getMin(), max0 = sp.getMax();
				sp.resetMinAndMax();
				min = (float)sp.getMin();
				max = (float)sp.getMax();
				sp.setMinAndMax(min0, max0);
			}
		}
		int code = op;
		float min2 = min, max2 = max;
		GPUKernel k = kernel(KERNELS, "math");
		int w = ip.getWidth(), h = ip.getHeight();
		forEachChannel(ip, (a, b) -> launch(k, w, h, 1, a, w, h, code, kind, v, min2, max2));
	}

	/* 0: 8-bit and RGB (the rules of 8-bit for each channel), 1: 16-bit, 2: 32-bit */
	static int kind(ImageProcessor ip) {

		return ip instanceof FloatProcessor ? 2 : ip instanceof ShortProcessor ? 1 : 0;
	}

	/**
	 * A formula in OpenCL C for each pixel of the whole image (all channels of RGB): v is the value
	 * (float), x and y the position, width and height the size of the image. E.g. "255 - v",
	 * "v * 1.5f + 10", "sqrt(v) * 16", "v > 128 ? 255 : 0", "v * sin(x / 20.0f)". The results are
	 * stored as in ImageJ (8-bit and 16-bit: rounded and clipped).
	 */
	public void map(ImageProcessor ip, String formula) {

		String source = "__kernel void map(__global float *p, int width, int height) {\n"
				+ "    int x = get_global_id(0), y = get_global_id(1), i = y * width + x;\n"
				+ "    float v = p[i];\n"
				+ "    p[i] = (float)(" + formula + ");\n"
				+ "}\n";
		GPUKernel k = kernel(source, "map");
		int w = ip.getWidth(), h = ip.getHeight();
		forEachChannel(ip, (a, b) -> launch(k, w, h, 1, a, w, h));
	}

	// ---------------------------------------------------------------- the image calculator (Process > Image Calculator)

	/** The operations of {@link #calculate(ImageProcessor, ImageProcessor, String)}. */
	public static final String[] CALCULATOR = {"add", "subtract", "multiply", "divide", "and", "or", "xor", "min", "max",
			"average", "difference", "copy"};

	/**
	 * ip1 = ip1 op ip2 with the rules of Process &gt; Image Calculator (8-bit, 16-bit and RGB:
	 * integers, clipped; dividing by 0 gives the maximum; 32-bit: dividing by 0 gives the value of
	 * Edit &gt; Options &gt; Misc). The images need the same size and type (for a 32-bit result,
	 * convert both with convertToFloat() first).
	 */
	public void calculate(ImageProcessor ip1, ImageProcessor ip2, String operation) {

		int op = java.util.Arrays.asList(CALCULATOR).indexOf(operation);
		if(op < 0)
			throw new GPUException("Unknown operation: " + operation + " (" + String.join(", ", CALCULATOR) + ")");
		if(ip1.getWidth() != ip2.getWidth() || ip1.getHeight() != ip2.getHeight() || ip1.getClass() != ip2.getClass())
			throw new GPUException("The images need the same size and type");
		int kind = kind(ip1);
		float dbz = ij.process.FloatBlitter.divideByZeroValue;
		int useDbz = Float.isInfinite(dbz) ? 0 : 1;
		GPUKernel k = kernel(KERNELS, "calculate");
		int w = ip1.getWidth(), h = ip1.getHeight();
		long bytes = (long)w * h * 4;
		try (GPUBuffer a = buffer(bytes); GPUBuffer b = buffer(bytes)) {
			FloatProcessor f1 = null, f2 = null;
			for(int c = 0; c < ip1.getNChannels(); c++) {
				f1 = ip1.toFloat(c, f1);
				f2 = ip2.toFloat(c, f2);
				a.write(f1.getPixels());
				b.write(f2.getPixels());
				launch(k, w, h, 1, a, b, w, h, op, kind, useDbz, dbz);
				a.read(f1.getPixels());
				ip1.setPixels(c, f1);
			}
		}
	}

	// ---------------------------------------------------------------- stacks

	/** The methods of {@link #zProject(ImageStack, String)}. */
	public static final String[] PROJECTIONS = {"avg", "max", "min", "sum", "sd", "median"};

	/**
	 * Image &gt; Stacks &gt; Z Project: "avg", "max", "min", "sum", "sd" (standard deviation) or
	 * "median" of all slices. As ImageJ: sum and sd give 32-bit images, avg, max and min the type
	 * of the stack, median 32-bit (8-bit for 8-bit stacks); RGB stacks: max, min and median of each channel.
	 */
	public ImageProcessor zProject(ImageStack stack, String method) {

		int m = java.util.Arrays.asList(PROJECTIONS).indexOf(method);
		if(m < 0)
			throw new GPUException("Unknown projection: " + method + " (" + String.join(", ", PROJECTIONS) + ")");
		int w = stack.getWidth(), h = stack.getHeight(), d = stack.size();
		ImageProcessor first = stack.getProcessor(1);
		boolean rgb = first instanceof ColorProcessor;
		if(rgb && (m == 0 || m == 3 || m == 4))
			throw new GPUException("RGB stacks: only max, min and median (ImageJ scales the other projections of RGB)");
		ImageProcessor result = rgb ? new ColorProcessor(w, h) : null;
		GPUKernel k = kernel(KERNELS, "zproject");
		/* All slices of a part of the rows at once (the whole image if the GPU has the memory) */
		long rowBytes = (long)w * d * 4;
		int rows = (int)Math.min(h, stackBuffer() / rowBytes);
		if(rows < 1)
			throw new GPUException("Too large for the GPU: one row of all " + d + " slices needs " + (rowBytes >> 20) + " MB");
		double cost = m == 5 ? 66.0 * d : 2.0 * d;
		try (GPUBuffer in = buffer(rows * rowBytes); GPUBuffer out = buffer((long)w * rows * 4)) {
			for(int c = 0; c < first.getNChannels(); c++) {
				FloatProcessor fp = new FloatProcessor(w, h);
				float[] pixels = (float[])fp.getPixels();
				for(int y0 = 0; y0 < h; y0 += rows) {
					int n = Math.min(rows, h - y0);
					FloatProcessor slice = null;
					for(int z = 0; z < d; z++) {
						slice = stack.getProcessor(z + 1).toFloat(c, slice);
						float[] part = java.util.Arrays.copyOfRange((float[])slice.getPixels(), y0 * w, (y0 + n) * w);
						in.write(part, (long)z * n * w * 4);
					}
					launch(k, w, n, cost, in, out, w, n, d, m);
					float[] part = new float[n * w];
					out.read(part);
					System.arraycopy(part, 0, pixels, y0 * w, n * w);
				}
				if(rgb)
					result.setPixels(c, fp);
				else if((m == 0 || m == 1 || m == 2) && first instanceof ShortProcessor)
					result = fp.convertToShortProcessor(false);
				else if((m == 0 || m == 1 || m == 2 || m == 5) && first instanceof ByteProcessor)
					result = fp.convertToByteProcessor(false);
				else {
					fp.resetMinAndMax();
					result = fp;
				}
			}
		}
		return result;
	}

	/** The filters of {@link #filter3D(ImageStack, String, float, float, float)}. */
	public static final String[] FILTERS_3D = {"mean", "min", "max", "var", "median"};

	/**
	 * Process &gt; Filters &gt; 3D filters (Mean 3D, Minimum 3D, Maximum 3D, Variance 3D, Median 3D):
	 * "mean", "min", "max", "var" or "median" in an ellipsoid with the radii in pixels and slices
	 * (only voxels inside the stack). As ImageJ: a new stack of the same type (var: 32-bit); RGB:
	 * each channel.
	 */
	public ImageStack filter3D(ImageStack stack, String filter, float rx, float ry, float rz) {

		int type = java.util.Arrays.asList(FILTERS_3D).indexOf(filter);
		if(type < 0)
			throw new GPUException("Unknown 3D filter: " + filter + " (" + String.join(", ", FILTERS_3D) + ")");
		int vx = (int)Math.ceil(rx), vy = (int)Math.ceil(ry), vz = (int)Math.ceil(rz);
		int[] ker = ellipsoid(rx, ry, rz);
		int w = stack.getWidth(), h = stack.getHeight(), d = stack.size();
		int bitDepth = type == 3 && stack.getBitDepth() != 24 ? 32 : stack.getBitDepth();
		ImageStack result = ImageStack.create(w, h, d, bitDepth);
		GPUKernel k = kernel(KERNELS, "filter3D");
		int points = 0;
		for(int v : ker) {
			points += v;
		}
		double cost = type == 4 ? 66.0 * points : 2.0 * points;
		try (GPUBuffer kb = buffer(ker)) {
			inParts(stack, result, vz, (in, out, z0, z1, zs) -> k.run(new long[] {0, 0, z0}, new long[] {w, h, z1 - z0}, in, out, w, h, d, zs, kb, vx, vy, vz, type), cost);
		}
		return result;
	}

	/* The ellipsoid of Filters3D (StackProcessor.createKernelEllipsoid): 1 inside */
	private static int[] ellipsoid(float radx, float rady, float radz) {

		int vx = (int)Math.ceil(radx), vy = (int)Math.ceil(rady), vz = (int)Math.ceil(radz);
		int[] ker = new int[(2 * vx + 1) * (2 * vy + 1) * (2 * vz + 1)];
		double rx2 = radx != 0 ? 1.0 / (radx * radx) : 0;
		double ry2 = rady != 0 ? 1.0 / (rady * rady) : 0;
		double rz2 = radz != 0 ? 1.0 / (radz * radz) : 0;
		int idx = 0;
		for(int k = -vz; k <= vz; k++)
			for(int j = -vy; j <= vy; j++)
				for(int i = -vx; i <= vx; i++) {
					double dist = ((double)(i * i)) * rx2 + ((double)(j * j)) * ry2 + ((double)(k * k)) * rz2;
					ker[idx++] = dist <= 1.0 ? 1 : 0;
				}
		return ker;
	}

	/**
	 * Process &gt; Filters &gt; Gaussian Blur 3D: each slice in x and y (rounded to the type of the
	 * stack, as ImageJ), then in z, in place. Sigmas in pixels and slices.
	 */
	public void gaussianBlur3D(ImageStack stack, double sigmaX, double sigmaY, double sigmaZ) {

		int w = stack.getWidth(), h = stack.getHeight(), d = stack.size();
		ImageProcessor first = stack.getProcessor(1);
		double accuracy = accuracy(first);
		if(sigmaX > 0 || sigmaY > 0) {
			for(int z = 1; z <= d; z++) {
				ImageProcessor ip = stack.getProcessor(z);
				forEachChannel(ip, (a, b) -> {
					GPUKernel pass = kernel(KERNELS, "convolve1D");
					if(sigmaX > 0) {
						float[] k = gaussian(sigmaX, accuracy);
						try (GPUBuffer weights = buffer(k)) {
							launch(pass, w, h, k.length, a, b, w, h, weights, k.length / 2, 1, 0);
							a.copyFrom(b);
						}
					}
					if(sigmaY > 0) {
						float[] k = gaussian(sigmaY, accuracy);
						try (GPUBuffer weights = buffer(k)) {
							launch(pass, w, h, k.length, a, b, w, h, weights, k.length / 2, 0, 1);
							a.copyFrom(b);
						}
					}
				});
			}
		}
		if(sigmaZ > 0 && d > 1) {
			float[] k = gaussian(sigmaZ, accuracy);
			GPUKernel pass = kernel(KERNELS, "convolveZ");
			int radius = k.length / 2;
			try (GPUBuffer weights = buffer(k)) {
				inParts(stack, stack, radius, (in, out, z0, z1, zs) -> pass.run(new long[] {0, 0, z0}, new long[] {w, h, z1 - z0}, in, out, w, h, d, zs, weights, radius), k.length);
			}
		}
	}

	/* A run of a stack kernel for the output slices z0 ... z1 - 1; the buffers start with slice zs */
	interface StackRun {

		void run(GPUBuffer in, GPUBuffer out, int z0, int z1, int zs);
	}

	/**
	 * Richardson-Lucy deconvolution with the PSF (a stack; a single slice, or the middle one of a
	 * stack, for 2D) of each volume of a stack.
	 *
	 * @param volumes
	 *            the slices (1 ...) of each volume; volumes of one slice: 2D
	 * @param centre
	 *            the PSF is centred at its maximum (otherwise at the middle pixel)
	 * @param regularization
	 *            the factor of the total variation, against noise: 0 (none), e.g. 0.002
	 * @param background
	 *            subtracted before (the offset of the camera)
	 * @param progress
	 *            gets 0 - 1 and returns false to cancel, or null
	 * @return a new 32-bit stack, or null if cancelled
	 */
	public ImageStack deconvolve(ImageStack stack, int[][] volumes, ImageStack psf, boolean centre, int iterations, double regularization,
			double background, java.util.function.DoublePredicate progress) {

		int w = psf.getWidth(), h = psf.getHeight(), d = volumes[0].length > 1 ? psf.size() : 1, first = d == psf.size() ? 1 : psf.size() / 2 + 1;
		float[] v = new float[Math.multiplyExact(Math.multiplyExact(w, h), d)];
		int max = 0;
		for(int z = 0; z < d; z++) {
			ImageProcessor ip = psf.getProcessor(first + z);
			for(int i = 0; i < w * h; i++) {
				v[z * w * h + i] = ip.getf(i);
				if(v[z * w * h + i] > v[max])
					max = z * w * h + i;
			}
		}
		int[] c = centre ? new int[] {max % w, max / w % h, max / (w * h)} : new int[] {w / 2, h / 2, d / 2};
		return new Deconvolution(this).run(stack, volumes, v, new int[] {w, h, d}, c, iterations, regularization, background,
				maxStackBuffer > 0 ? maxStackBuffer : Long.MAX_VALUE, progress);
	}

	/**
	 * Richardson-Lucy deconvolution of a stack as one volume (a PSF with several slices) or slice by
	 * slice (a PSF with one slice), without regularization.
	 */
	public ImageStack deconvolve(ImageStack stack, ImageStack psf, int iterations) {

		boolean volume = psf.size() > 1 && stack.size() > 1;
		int[][] v = new int[volume ? 1 : stack.size()][volume ? stack.size() : 1];
		for(int i = 0; i < stack.size(); i++)
			v[volume ? 0 : i][volume ? i : 0] = i + 1;
		return deconvolve(stack, v, psf, true, iterations, 0, 0, null);
	}

	/* The most bytes of one stack buffer: the limit of the device (two buffers in at most half of the memory) */
	private long stackBuffer() {

		long limit = Math.min(getMaxBufferSize(), getMemory() / 4);
		return maxStackBuffer > 0 ? Math.min(limit, maxStackBuffer) : limit;
	}

	/*
	 * Runs a stack kernel for each channel on parts of the stack which fit into the GPU (all slices
	 * at once if they fit): each part with halo slices before and after it (the reach of the
	 * kernel in z). The results go into the slices of result (may be the stack itself: a part is
	 * stored when no later part reads its slices any more).
	 */
	void inParts(ImageStack stack, ImageStack result, int halo, StackRun run, double cost) {

		int w = stack.getWidth(), h = stack.getHeight(), d = stack.size();
		long sliceBytes = (long)w * h * 4;
		int slices = (int)Math.min(d, stackBuffer() / sliceBytes);
		int part = slices >= d ? d : slices - 2 * halo;
		if(part < 1)
			throw new GPUException("Too large for the GPU: " + (2 * halo + 1) + " slices of " + (sliceBytes >> 20) + " MB at once");
		/* Short kernel runs: the slices of one run (at most maxWork) */
		int perRun = (int)Math.max(1, Math.min(part, maxWork / Math.max(1.0, cost * w * h)));
		try (GPUBuffer in = buffer(slices * sliceBytes); GPUBuffer out = buffer(slices * sliceBytes)) {
			for(int c = 0; c < stack.getProcessor(1).getNChannels(); c++) {
				java.util.ArrayDeque<int[]> ends = new java.util.ArrayDeque<>(); // the end slice of each pending part
				java.util.ArrayDeque<Runnable> pending = new java.util.ArrayDeque<>();
				for(int z0 = 0; z0 < d; z0 += part) {
					int z1 = Math.min(d, z0 + part), zs = Math.max(0, z0 - halo), ze = Math.min(d, z1 + halo);
					while(!pending.isEmpty() && ends.peek()[0] <= zs) { // slices this and later parts don't read
						ends.poll();
						pending.poll().run();
					}
					FloatProcessor fp = null;
					for(int z = zs; z < ze; z++) {
						fp = stack.getProcessor(z + 1).toFloat(c, fp);
						in.write(fp.getPixels(), (z - zs) * sliceBytes);
					}
					for(int r = z0; r < z1; r += perRun) {
						run.run(in, out, r, Math.min(z1, r + perRun), zs);
						if(perRun < part)
							finish();
					}
					float[][] parts = new float[z1 - z0][w * h];
					for(int z = z0; z < z1; z++) {
						out.read(parts[z - z0], (z - zs) * sliceBytes);
					}
					int channel = c, first = z0;
					ends.add(new int[] {z1});
					pending.add(() -> {
						for(int i = 0; i < parts.length; i++) {
							ImageProcessor ip = result.getProcessor(first + i + 1);
							if(ip instanceof FloatProcessor) {
								System.arraycopy(parts[i], 0, (float[])ip.getPixels(), 0, parts[i].length);
								ip.resetMinAndMax();
							} else
								ip.setPixels(channel, new FloatProcessor(w, h, parts[i]));
						}
					});
				}
				while(!pending.isEmpty())
					pending.poll().run();
			}
		}
	}

	/*
	 * Runs a 2D kernel for width x height pixels; long work (cost: the work for one pixel) in
	 * several short runs of rows (a single kernel run must stay short: Windows resets the driver
	 * after about 2 s).
	 */
	void launch(GPUKernel k, int width, int height, double cost, Object... args) {

		int rows = (int)Math.max(1, Math.min(height, maxWork / Math.max(1.0, cost * width)));
		if(rows >= height) {
			k.run2D(width, height, args);
			return;
		}
		for(int y = 0; y < height; y += rows) {
			k.run(new long[] {0, y}, new long[] {width, Math.min(rows, height - y)}, args);
			finish();
		}
	}

	/*
	 * The channels of an image (1 for gray, 3 for RGB) as float pixels in buffer a (b: a second
	 * buffer of the same size): processed on the GPU, the result in a is stored back (8-bit and
	 * 16-bit rounded and clipped as in ImageJ).
	 */
	void forEachChannel(ImageProcessor ip, java.util.function.BiConsumer<GPUBuffer, GPUBuffer> process) {

		long bytes = (long)ip.getWidth() * ip.getHeight() * 4;
		try (GPUBuffer a = buffer(bytes); GPUBuffer b = buffer(bytes)) {
			FloatProcessor fp = null;
			for(int c = 0; c < ip.getNChannels(); c++) {
				fp = ip.toFloat(c, fp);
				a.write(fp.getPixels());
				process.accept(a, b);
				a.read(fp.getPixels());
				ip.setPixels(c, fp);
			}
		}
	}

	// ---------------------------------------------------------------- macros: call("ijgpu.GPU.<method>", ...)

	/** For macros: the GPU, e.g. print(call("ijgpu.GPU.info")). */
	public static String info() {

		try {
			return get().toString();
		} catch(Throwable e) {
			return "No GPU: " + e.getMessage();
		}
	}

	/*
	 * For macros: the filters on the current image (slice) with Undo; they return the time in ms.
	 * call("ijgpu.GPU.gaussianBlur", "2"); call("ijgpu.GPU.median", "3"); call("ijgpu.GPU.findEdges");
	 * call("ijgpu.GPU.math", "gamma", "0.5"). The menu commands (Plugins > GPU) also record macros.
	 */

	public static String gaussianBlur(String sigma) {

		return onCurrentImage(ip -> get().gaussianBlur(ip, number(sigma)));
	}

	public static String map(String formula) {

		return onCurrentImage(ip -> get().map(ip, formula));
	}

	public static String math(String operation, String value) {

		return onCurrentImage(ip -> get().math(ip, operation.trim(), number(value)));
	}

	public static String smooth() {

		return onCurrentImage(ip -> get().smooth(ip));
	}

	public static String sharpen() {

		return onCurrentImage(ip -> get().sharpen(ip));
	}

	public static String findEdges() {

		return onCurrentImage(ip -> get().findEdges(ip));
	}

	public static String despeckle() {

		return onCurrentImage(ip -> get().despeckle(ip));
	}

	public static String mean(String radius) {

		return onCurrentImage(ip -> get().mean(ip, number(radius)));
	}

	public static String minimum(String radius) {

		return onCurrentImage(ip -> get().minimum(ip, number(radius)));
	}

	public static String maximum(String radius) {

		return onCurrentImage(ip -> get().maximum(ip, number(radius)));
	}

	public static String median(String radius) {

		return onCurrentImage(ip -> get().median(ip, number(radius)));
	}

	public static String variance(String radius) {

		return onCurrentImage(ip -> get().variance(ip, number(radius)));
	}

	public static String open(String radius) {

		return onCurrentImage(ip -> get().open(ip, number(radius)));
	}

	public static String close(String radius) {

		return onCurrentImage(ip -> get().close(ip, number(radius)));
	}

	public static String unsharpMask(String sigma, String weight) {

		return onCurrentImage(ip -> get().unsharpMask(ip, number(sigma), number(weight)));
	}

	/**
	 * For macros: the median polish of the selection (its bounding rectangle; no selection: the
	 * whole image), e.g. call("ijgpu.GPU.medianPolish", "12", "true"): 12 segments along the rows,
	 * noisy columns equalized. See {@link #medianPolish(ImageProcessor, java.awt.Rectangle, int, boolean)}.
	 */
	public static String medianPolish(String segments, String equalize) {

		ImagePlus imp = WindowManager.getCurrentImage();
		java.awt.Rectangle r = imp != null && imp.getRoi() != null ? imp.getRoi().getBounds().intersection(new java.awt.Rectangle(0, 0, imp.getWidth(), imp.getHeight())) : null;
		return onCurrentImage(ip -> get().medianPolish(ip, r, (int)number(segments), Boolean.parseBoolean(equalize.trim())));
	}

	public static String convolve(String kernel, String normalize) {

		/* The kernel as text, e.g. "-1 -1 -1\n-1 8 -1\n-1 -1 -1" (rows on lines, as in Process > Filters > Convolve) */
		float[] k = parseKernel(kernel);
		int kh = kernel.trim().split("\\s*\\n\\s*").length, kw = k.length / kh;
		return onCurrentImage(ip -> get().convolve(ip, k, kw, kh, Boolean.parseBoolean(normalize.trim())));
	}

	/** The numbers of a kernel as text (rows on lines). */
	public static float[] parseKernel(String kernel) {

		String[] values = kernel.trim().split("[\\s,]+");
		float[] k = new float[values.length];
		for(int i = 0; i < k.length; i++) {
			k[i] = (float)number(values[i]);
		}
		return k;
	}

	private static double number(String s) {

		return Double.parseDouble(s.trim());
	}

	private static String onCurrentImage(java.util.function.Consumer<ImageProcessor> process) {

		ImagePlus imp = WindowManager.getCurrentImage();
		if(imp == null) {
			IJ.error("GPU", "No image");
			return "";
		}
		ImageProcessor ip = imp.getProcessor();
		ip.snapshot();
		Undo.setup(Undo.FILTER, imp);
		long t = System.nanoTime();
		process.accept(ip);
		imp.updateAndDraw();
		return String.format("%.1f", (System.nanoTime() - t) / 1e6); // the time in ms
	}
}
