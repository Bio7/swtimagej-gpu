package ijgpu;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static java.lang.foreign.ValueLayout.JAVA_SHORT;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.HashMap;
import java.util.Map;

/* The GPU with OpenCL (all systems): a context and an in-order queue on the device. */
final class OpenCLBackend implements Backend {

	/* A buffer: the cl_mem and a pointer to it (the argument of a kernel) */
	record Buffer(MemorySegment mem, MemorySegment arg) {
	}

	private final MemorySegment device, context, queue;
	private final Arena arena = Arena.ofShared();
	private final Map<String, MemorySegment> programs = new HashMap<>();

	/** All OpenCL devices of all platforms (empty if OpenCL is missing; problem: why). */
	static java.util.List<GPU.Device> devices() {

		if(OpenCL.problem != null)
			throw new GPUException(OpenCL.problem);
		java.util.List<GPU.Device> list = new java.util.ArrayList<>();
		Arena arena = Arena.ofAuto(); // the ids stay valid (they belong to the driver)
		try {
			MemorySegment count = arena.allocate(JAVA_INT);
			OpenCL.check((int)OpenCL.clGetPlatformIDs.invokeExact(0, MemorySegment.NULL, count), "clGetPlatformIDs");
			int platforms = count.get(JAVA_INT, 0);
			MemorySegment platformIds = arena.allocate(ADDRESS, Math.max(1, platforms));
			OpenCL.check((int)OpenCL.clGetPlatformIDs.invokeExact(platforms, platformIds, MemorySegment.NULL), "clGetPlatformIDs");
			for(int p = 0; p < platforms; p++) {
				MemorySegment platform = platformIds.getAtIndex(ADDRESS, p);
				if((int)OpenCL.clGetDeviceIDs.invokeExact(platform, OpenCL.CL_DEVICE_TYPE_ALL, 0, MemorySegment.NULL, count) != 0)
					continue; // a platform without devices
				int n = count.get(JAVA_INT, 0);
				MemorySegment ids = arena.allocate(ADDRESS, Math.max(1, n));
				if((int)OpenCL.clGetDeviceIDs.invokeExact(platform, OpenCL.CL_DEVICE_TYPE_ALL, n, ids, MemorySegment.NULL) != 0)
					continue;
				String platformName = info(OpenCL.clGetPlatformInfo, platform, OpenCL.CL_PLATFORM_NAME, arena).getString(0).trim();
				for(int i = 0; i < n; i++) {
					MemorySegment id = ids.getAtIndex(ADDRESS, i);
					long type = info(OpenCL.clGetDeviceInfo, id, OpenCL.CL_DEVICE_TYPE, arena).get(JAVA_LONG, 0);
					list.add(new GPU.Device("OpenCL", platform, id, platformName,
							info(OpenCL.clGetDeviceInfo, id, OpenCL.CL_DEVICE_NAME, arena).getString(0).trim(),
							info(OpenCL.clGetDeviceInfo, id, OpenCL.CL_DEVICE_VERSION, arena).getString(0).trim(),
							(type & OpenCL.CL_DEVICE_TYPE_GPU) != 0,
							info(OpenCL.clGetDeviceInfo, id, OpenCL.CL_DEVICE_HOST_UNIFIED_MEMORY, arena).get(JAVA_INT, 0) != 0,
							info(OpenCL.clGetDeviceInfo, id, OpenCL.CL_DEVICE_MAX_COMPUTE_UNITS, arena).get(JAVA_INT, 0),
							info(OpenCL.clGetDeviceInfo, id, OpenCL.CL_DEVICE_GLOBAL_MEM_SIZE, arena).get(JAVA_LONG, 0),
							info(OpenCL.clGetDeviceInfo, id, OpenCL.CL_DEVICE_MAX_MEM_ALLOC_SIZE, arena).get(JAVA_LONG, 0)));
				}
			}
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("OpenCL is not available: " + e.getMessage(), e);
		}
		return list;
	}

	/* A property of a platform or device (at most 1024 bytes, zeroed: strings end with 0) */
	private static MemorySegment info(java.lang.invoke.MethodHandle function, MemorySegment object, int param, Arena arena) throws Throwable {

		MemorySegment value = arena.allocate(1024);
		OpenCL.check((int)function.invokeExact(object, param, 1024L, value, MemorySegment.NULL), "the property " + param);
		return value;
	}

	OpenCLBackend(GPU.Device chosen) {

		try {
			MemorySegment error = arena.allocate(JAVA_INT);
			device = chosen.id();
			MemorySegment deviceId = arena.allocateFrom(ADDRESS, device);
			/* A context on the platform of the device, and a queue (the GPU works off its commands in order) */
			MemorySegment properties = arena.allocate(JAVA_LONG, 3);
			properties.setAtIndex(JAVA_LONG, 0, OpenCL.CL_CONTEXT_PLATFORM);
			properties.setAtIndex(JAVA_LONG, 1, chosen.platformId().address());
			properties.setAtIndex(JAVA_LONG, 2, 0L);
			context = (MemorySegment)OpenCL.clCreateContext.invokeExact(properties, 1, deviceId, MemorySegment.NULL, MemorySegment.NULL, error);
			OpenCL.check(error.get(JAVA_INT, 0), "clCreateContext");
			queue = (MemorySegment)OpenCL.clCreateCommandQueue.invokeExact(context, device, 0L, error);
			OpenCL.check(error.get(JAVA_INT, 0), "clCreateCommandQueue");
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("OpenCL is not available: " + e.getMessage(), e);
		}
	}

	@Override
	public String api() {

		return "OpenCL";
	}

	@Override
	public Object buffer(long bytes) {

		try (Arena temp = Arena.ofConfined()) {
			MemorySegment error = temp.allocate(JAVA_INT);
			MemorySegment mem = (MemorySegment)OpenCL.clCreateBuffer.invokeExact(context, OpenCL.CL_MEM_READ_WRITE, bytes, MemorySegment.NULL, error);
			OpenCL.check(error.get(JAVA_INT, 0), "clCreateBuffer (" + bytes + " bytes)");
			return new Buffer(mem, Arena.ofAuto().allocateFrom(ADDRESS, mem));
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("clCreateBuffer", e);
		}
	}

	@Override
	public void write(Object buffer, long offset, MemorySegment source, long n) {

		try (Arena temp = Arena.ofConfined()) {
			MemorySegment host = temp.allocate(n);
			MemorySegment.copy(source, 0, host, 0, n);
			OpenCL.check((int)OpenCL.clEnqueueWriteBuffer.invokeExact(queue, ((Buffer)buffer).mem(), OpenCL.CL_TRUE, offset, n, host, 0, MemorySegment.NULL, MemorySegment.NULL), "clEnqueueWriteBuffer");
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("clEnqueueWriteBuffer", e);
		}
	}

	@Override
	public void read(Object buffer, long offset, MemorySegment target, long n) {

		try (Arena temp = Arena.ofConfined()) {
			MemorySegment host = temp.allocate(n);
			OpenCL.check((int)OpenCL.clEnqueueReadBuffer.invokeExact(queue, ((Buffer)buffer).mem(), OpenCL.CL_TRUE, offset, n, host, 0, MemorySegment.NULL, MemorySegment.NULL), "clEnqueueReadBuffer");
			MemorySegment.copy(host, 0, target, 0, n);
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("clEnqueueReadBuffer", e);
		}
	}

	@Override
	public void copy(Object from, Object to, long n) {

		try {
			OpenCL.check((int)OpenCL.clEnqueueCopyBuffer.invokeExact(queue, ((Buffer)from).mem(), ((Buffer)to).mem(), 0L, 0L, n, 0, MemorySegment.NULL, MemorySegment.NULL), "clEnqueueCopyBuffer");
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("clEnqueueCopyBuffer", e);
		}
	}

	@Override
	public Runnable releaser(Object buffer) {

		MemorySegment mem = ((Buffer)buffer).mem();
		return () -> {
			try {
				int ignored = (int)OpenCL.clReleaseMemObject.invokeExact(mem);
			} catch(Throwable e) {
				/* Released with the context */
			}
		};
	}

	@Override
	public Object kernel(String source, String name) {

		try (Arena temp = Arena.ofConfined()) {
			MemorySegment error = temp.allocate(JAVA_INT);
			MemorySegment kernel = (MemorySegment)OpenCL.clCreateKernel.invokeExact(program(source), temp.allocateFrom(name), error);
			OpenCL.check(error.get(JAVA_INT, 0), "the kernel " + name);
			return kernel;
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("the kernel " + name, e);
		}
	}

	private MemorySegment program(String source) throws Throwable {

		MemorySegment program = programs.get(source);
		if(program != null)
			return program;
		try (Arena temp = Arena.ofConfined()) {
			MemorySegment error = temp.allocate(JAVA_INT);
			MemorySegment strings = temp.allocateFrom(ADDRESS, temp.allocateFrom(source));
			program = (MemorySegment)OpenCL.clCreateProgramWithSource.invokeExact(context, 1, strings, MemorySegment.NULL, error);
			OpenCL.check(error.get(JAVA_INT, 0), "clCreateProgramWithSource");
			MemorySegment devices = temp.allocateFrom(ADDRESS, device);
			int built = (int)OpenCL.clBuildProgram.invokeExact(program, 1, devices, MemorySegment.NULL, MemorySegment.NULL, MemorySegment.NULL);
			if(built != 0) {
				MemorySegment log = temp.allocate(32768);
				int ignored = (int)OpenCL.clGetProgramBuildInfo.invokeExact(program, device, OpenCL.CL_PROGRAM_BUILD_LOG, 32768L, log, MemorySegment.NULL);
				ignored = (int)OpenCL.clReleaseProgram.invokeExact(program);
				throw new GPUException("The OpenCL program does not compile:\n" + log.getString(0).trim());
			}
		}
		programs.put(source, program);
		return program;
	}

	@Override
	public void run(Object kernel, String name, long[] offset, long[] range, Object[] args) {

		MemorySegment k = (MemorySegment)kernel;
		try (Arena temp = Arena.ofConfined()) {
			for(int i = 0; i < args.length; i++) {
				setArg(temp, k, name, i, args[i]);
			}
			MemorySegment global = temp.allocateFrom(JAVA_LONG, range);
			MemorySegment start = offset == null ? MemorySegment.NULL : temp.allocateFrom(JAVA_LONG, offset);
			OpenCL.check((int)OpenCL.clEnqueueNDRangeKernel.invokeExact(queue, k, range.length, start, global, MemorySegment.NULL, 0, MemorySegment.NULL, MemorySegment.NULL), "the kernel " + name);
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("the kernel " + name, e);
		}
	}

	private static void setArg(Arena arena, MemorySegment kernel, String name, int index, Object value) throws Throwable {

		MemorySegment v;
		long size;
		switch(value) {
			case Buffer b -> {
				v = b.arg();
				size = ADDRESS.byteSize();
			}
			case Integer i -> {
				v = arena.allocateFrom(JAVA_INT, i);
				size = 4;
			}
			case Float f -> {
				v = arena.allocateFrom(JAVA_FLOAT, f);
				size = 4;
			}
			case Double d -> {
				v = arena.allocateFrom(JAVA_FLOAT, d.floatValue());
				size = 4;
			}
			case Long l -> {
				v = arena.allocateFrom(JAVA_LONG, l);
				size = 8;
			}
			case Short s -> {
				v = arena.allocateFrom(JAVA_SHORT, s);
				size = 2;
			}
			case Byte b -> {
				v = arena.allocateFrom(JAVA_BYTE, b);
				size = 1;
			}
			case Boolean b -> {
				v = arena.allocateFrom(JAVA_INT, b ? 1 : 0);
				size = 4;
			}
			case null, default -> throw new GPUException("Argument " + index + " of the kernel " + name + ": a GPUBuffer or a number, not " + (value == null ? "null" : value.getClass().getSimpleName()));
		}
		OpenCL.check((int)OpenCL.clSetKernelArg.invokeExact(kernel, index, size, v), "argument " + index + " of the kernel " + name);
	}

	@Override
	public void finish() {

		try {
			OpenCL.check((int)OpenCL.clFinish.invokeExact(queue), "clFinish");
		} catch(GPUException e) {
			throw e;
		} catch(Throwable e) {
			throw new GPUException("clFinish", e);
		}
	}
}
