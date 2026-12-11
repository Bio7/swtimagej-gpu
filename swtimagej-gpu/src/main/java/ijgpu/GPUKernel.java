package ijgpu;



/**
 * A function in OpenCL C which runs on the GPU once for each element (each pixel) at the same
 * time. Created with {@link GPU#kernel(String, String)}; the arguments are given to run in the
 * order of the C function:
 *
 * <pre>
 * GPUKernel invert = gpu.kernel("""
 *     __kernel void invert(__global float *p, float max) {
 *         int i = get_global_id(0);       // the number of this call: the index of the pixel
 *         p[i] = max - p[i];
 *     }""", "invert");
 * invert.run1D(width * height, buffer, 255f);
 * </pre>
 *
 * Arguments: a {@link GPUBuffer} (a pointer in C), Integer (int), Float (float), Double (as float:
 * many GPUs have no double), Long (long), Short (short), Byte (char), Boolean (int 0 or 1).
 * <p>
 * run1D, run2D and run3D only start the kernel on the GPU (they don't wait): the next
 * {@link GPUBuffer#read(Object)} waits for it, or {@link GPU#finish()}.
 * <p>
 * With Metal the kernel is translated to the Metal Shading Language: the arguments are the same.
 */
public class GPUKernel {

	private final GPU gpu;
	private final Object kernel; // the kernel of the backend (OpenCL or Metal)
	private final String name;
	private boolean ran; // for the trace: the first run of this kernel

	/*
	 * -Dijgpu.trace=true: prints the name of each kernel to System.err before its first run (an
	 * OpenCL driver may compile a kernel only then): shows which kernel a crashing driver compiled.
	 */
	private static final boolean TRACE = Boolean.getBoolean("ijgpu.trace");

	GPUKernel(GPU gpu, Object kernel, String name) {

		this.gpu = gpu;
		this.kernel = kernel;
		this.name = name;
	}

	/** Runs the kernel n times: get_global_id(0) is 0 ... n - 1. */
	public void run1D(long n, Object... args) {

		run(new long[]{n}, args);
	}

	/** Runs the kernel for each pixel of an image: get_global_id(0) is x (0 ... width - 1), get_global_id(1) is y. */
	public void run2D(long width, long height, Object... args) {

		run(new long[]{width, height}, args);
	}

	/** Runs the kernel for each voxel of a stack: get_global_id(0) is x, (1) y, (2) z. */
	public void run3D(long width, long height, long depth, Object... args) {

		run(new long[]{width, height, depth}, args);
	}

	/** Runs the kernel for a range of 1 to 3 dimensions with the arguments of the C function. */
	public void run(long[] range, Object... args) {

		run(null, range, args);
	}

	/**
	 * Runs the kernel for a part of a range: get_global_id(i) goes from offset[i] to offset[i] +
	 * range[i] - 1 (null: from 0). Long work can so be split into several short runs.
	 */
	public void run(long[] offset, long[] range, Object... args) {

		if(range.length < 1 || range.length > 3)
			throw new GPUException("A range of 1, 2 or 3 dimensions");
		if(offset != null && offset.length != range.length)
			throw new GPUException("The offset needs " + range.length + " dimensions");
		for(long r : range) {
			if(r <= 0)
				return; // nothing to do
		}
		Object[] values = new Object[args.length];
		for(int i = 0; i < args.length; i++) {
			values[i] = args[i] instanceof GPUBuffer b ? buffer(i, b) : args[i];
		}
		synchronized(gpu) {
			if(TRACE && !ran) {
				ran = true;
				System.err.println("ijgpu.trace: first run of kernel " + name + " " + java.util.Arrays.toString(range));
				System.err.flush();
			}
			gpu.backend.run(kernel, name, offset, range, values);
		}
	}

	/** The name of the kernel (the C function). */
	public String getName() {

		return name;
	}

	private Object buffer(int index, GPUBuffer b) {

		if(b.gpu != gpu)
			throw new GPUException("The buffer of argument " + index + " belongs to another GPU");
		if(b.isClosed())
			throw new GPUException("The buffer of argument " + index + " of the kernel " + name + " is closed");
		return b.handle;
	}
}
