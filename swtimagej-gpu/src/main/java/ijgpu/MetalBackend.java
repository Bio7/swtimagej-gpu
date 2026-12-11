package ijgpu;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;
import static java.lang.foreign.ValueLayout.JAVA_SHORT;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/*
 * The GPU with Metal (macOS): a command queue on the device, buffers in memory shared by the CPU
 * and the GPU (on Apple Silicon one memory: a copy to or from the GPU is a copy in memory), the
 * kernels in OpenCL C translated to the Metal Shading Language (MetalTranslator) and compiled
 * without fast math (the results as with OpenCL). The runs are collected in a command buffer
 * (one encoder: they run one after the other), which is sent to the GPU when the CPU needs the
 * results (read, write, finish) or when it holds much work (a short time on the GPU, as the runs
 * in parts with OpenCL); finish waits for all sent command buffers.
 */
final class MetalBackend implements Backend {

	/* A buffer: the MTLBuffer and its memory */
	record Buffer(MemorySegment buffer, MemorySegment contents) {
	}

	/* A kernel: the compute pipeline, the parameters and the threads of a group */
	record Kernel(MemorySegment pipeline, List<MetalTranslator.Param> params, long threadWidth, long maxThreads) {
	}

	private final MemorySegment device, queue;
	private final Map<String, MemorySegment> libraries = new HashMap<>();
	private final Map<String, Map<String, List<MetalTranslator.Param>>> signatures = new HashMap<>();
	private final List<MemorySegment> pending = new ArrayList<>(); // the sent (retained) command buffers
	private MemorySegment commands, encoder; // the open command buffer and its encoder (retained), else null
	private int runs; // the runs in the open command buffer
	private double work; // their work items

	/* The sent command buffers before finish waits for them (bounds the memory) */
	private static final int MAX_PENDING = 64;
	/* The runs and work items of one command buffer */
	private static final int MAX_RUNS = 256;

	/** The Metal devices (empty on other systems). */
	static List<GPU.Device> devices() {

		Metal.check();
		List<GPU.Device> list = new ArrayList<>();
		MemorySegment pool = Metal.pool();
		try {
			MemorySegment all = Metal.allDevices(); // retained: the devices stay valid
			long n = Metal.sendLong(all, "count");
			for(long i = 0; i < n; i++) {
				MemorySegment d = Metal.send(all, "objectAtIndex:", i);
				String name = Metal.string(Metal.send(d, "name"));
				boolean unified = Metal.sendBoolean(d, "hasUnifiedMemory");
				long memory = Metal.sendLong(d, "recommendedMaxWorkingSetSize");
				long maxBuffer = Metal.sendLong(d, "maxBufferLength");
				list.add(new GPU.Device("Metal", MemorySegment.NULL, d, "Metal", name, "Metal", true, unified, 0, memory, maxBuffer));
			}
		} finally {
			Metal.drain(pool);
		}
		return list;
	}

	MetalBackend(GPU.Device chosen) {

		Metal.check();
		device = chosen.id();
		queue = Metal.send(device, "newCommandQueue");
		if(queue.address() == 0)
			throw new GPUException("Metal: no command queue for " + chosen.name());
	}

	@Override
	public String api() {

		return "Metal";
	}

	// ---------------------------------------------------------------- buffers

	@Override
	public Object buffer(long bytes) {

		MemorySegment pool = Metal.pool();
		try {
			/* MTLResourceStorageModeShared (0): memory of the CPU and the GPU */
			MemorySegment b = Metal.send(device, "newBufferWithLength:options:", bytes, 0L);
			if(b.address() == 0)
				throw new GPUException("Metal: no buffer of " + bytes + " bytes");
			MemorySegment contents = Metal.send(b, "contents").reinterpret(bytes);
			return new Buffer(b, contents);
		} finally {
			Metal.drain(pool);
		}
	}

	/* The CPU may only touch the memory of a buffer when no kernel uses it: wait for the kernels */
	@Override
	public void write(Object buffer, long offset, MemorySegment source, long n) {

		finish();
		MemorySegment.copy(source, 0, ((Buffer)buffer).contents(), offset, n);
	}

	@Override
	public void read(Object buffer, long offset, MemorySegment target, long n) {

		finish();
		MemorySegment.copy(((Buffer)buffer).contents(), offset, target, 0, n);
	}

	@Override
	public void copy(Object from, Object to, long n) {

		finish();
		MemorySegment.copy(((Buffer)from).contents(), 0, ((Buffer)to).contents(), 0, n);
	}

	@Override
	public Runnable releaser(Object buffer) {

		MemorySegment b = ((Buffer)buffer).buffer();
		/* A command buffer keeps the buffers of its kernels until it is done (release is safe) */
		return () -> {
			MemorySegment pool = Metal.pool();
			try {
				Metal.release(b);
			} finally {
				Metal.drain(pool);
			}
		};
	}

	// ---------------------------------------------------------------- kernels

	@Override
	public Object kernel(String source, String name) {

		MemorySegment pool = Metal.pool();
		try (Arena arena = Arena.ofConfined()) {
			MemorySegment library = libraries.get(source);
			if(library == null) {
				MetalTranslator.Result translated = MetalTranslator.translate(source);
				MemorySegment options = Metal.send(Metal.send(Metal.cls("MTLCompileOptions"), "alloc"), "init");
				Metal.sendVoid(options, "setFastMathEnabled:", false); // IEEE results (NaN, infinity, exact division) as OpenCL
				MemorySegment error = arena.allocate(ADDRESS);
				library = Metal.send(device, "newLibraryWithSource:options:error:", Metal.nsString(translated.source()), options, error);
				Metal.release(options);
				if(library.address() == 0) {
					throw new GPUException("The kernel does not compile for Metal (translated from OpenCL C):\n"
							+ Metal.errorText(error.get(ADDRESS, 0)) + "\n\nThe translated program:\n" + numbered(translated.source()));
				}
				libraries.put(source, library);
				signatures.put(source, translated.kernels());
			}
			List<MetalTranslator.Param> params = signatures.get(source).get(name);
			if(params == null)
				throw new GPUException("The program has no kernel " + name);
			MemorySegment function = Metal.send(library, "newFunctionWithName:", Metal.nsString(name));
			if(function.address() == 0)
				throw new GPUException("The program has no kernel " + name);
			MemorySegment error = arena.allocate(ADDRESS);
			MemorySegment pipeline = Metal.send(device, "newComputePipelineStateWithFunction:error:", function, error);
			Metal.release(function);
			if(pipeline.address() == 0)
				throw new GPUException("Metal: the kernel " + name + ": " + Metal.errorText(error.get(ADDRESS, 0)));
			return new Kernel(pipeline, params, Metal.sendLong(pipeline, "threadExecutionWidth"), Metal.sendLong(pipeline, "maxTotalThreadsPerThreadgroup"));
		} finally {
			Metal.drain(pool);
		}
	}

	private static String numbered(String source) {

		String[] lines = source.split("\n");
		StringBuilder s = new StringBuilder();
		for(int i = 0; i < lines.length; i++) {
			s.append(String.format("%4d  ", i + 1)).append(lines[i]).append('\n');
		}
		return s.toString();
	}

	@Override
	public void run(Object kernel, String name, long[] offset, long[] range, Object[] args) {

		Kernel k = (Kernel)kernel;
		List<MetalTranslator.Param> params = k.params();
		if(args.length != params.size())
			throw new GPUException("The kernel " + name + " has " + params.size() + " parameters, not " + args.length);
		MemorySegment pool = Metal.pool();
		try (Arena arena = Arena.ofConfined()) {
			if(encoder == null) {
				if(pending.size() >= MAX_PENDING)
					finish();
				commands = Metal.retain(Metal.send(queue, "commandBuffer"));
				encoder = Metal.retain(Metal.send(commands, "computeCommandEncoder"));
			}
			Metal.sendVoid(encoder, "setComputePipelineState:", k.pipeline());
			for(int i = 0; i < args.length; i++) {
				MetalTranslator.Param p = params.get(i);
				if(p.pointer()) {
					if(!(args[i] instanceof Buffer b))
						throw new GPUException("Argument " + i + " (" + p.name() + ") of the kernel " + name + ": a GPUBuffer, not " + describe(args[i]));
					Metal.sendVoid(encoder, "setBuffer:offset:atIndex:", b.buffer(), 0L, (long)i);
				} else {
					MemorySegment value = scalar(arena, p, args[i], name, i);
					Metal.sendVoid(encoder, "setBytes:length:atIndex:", value, value.byteSize(), (long)i);
				}
			}
			/* The offset and the range of this run (unused dimensions: 1) */
			MemorySegment off = arena.allocate(JAVA_INT, 4), rng = arena.allocate(JAVA_INT, 4);
			long[] size = {1, 1, 1};
			for(int d = 0; d < range.length; d++) {
				size[d] = range[d];
				if(range[d] > 0xFFFFFFFFL)
					throw new GPUException("The kernel " + name + ": a range of at most 2^32 - 1 per dimension");
				off.setAtIndex(JAVA_INT, d, offset == null ? 0 : (int)offset[d]);
			}
			for(int d = 0; d < 3; d++) {
				rng.setAtIndex(JAVA_INT, d, (int)size[d]);
			}
			Metal.sendVoid(encoder, "setBytes:length:atIndex:", off, 16L, (long)args.length);
			Metal.sendVoid(encoder, "setBytes:length:atIndex:", rng, 16L, (long)args.length + 1);
			long[] group = group(range.length, k.threadWidth(), k.maxThreads());
			MemorySegment groups = arena.allocate(Metal.MTL_SIZE), threads = arena.allocate(Metal.MTL_SIZE);
			for(int d = 0; d < 3; d++) {
				groups.setAtIndex(JAVA_LONG, d, (size[d] + group[d] - 1) / group[d]);
				threads.setAtIndex(JAVA_LONG, d, group[d]);
			}
			Metal.sendVoidSizes(encoder, "dispatchThreadgroups:threadsPerThreadgroup:", groups, threads);
			runs++;
			work += (double)size[0] * size[1] * size[2];
			if(runs >= MAX_RUNS || work >= GPU.maxWork)
				commit();
		} finally {
			Metal.drain(pool);
		}
	}

	/* Sends the open command buffer to the GPU */
	private void commit() {

		if(encoder == null)
			return;
		MemorySegment pool = Metal.pool();
		try {
			Metal.sendVoid(encoder, "endEncoding");
			Metal.sendVoid(commands, "commit");
			Metal.release(encoder);
			pending.add(commands);
		} finally {
			encoder = null;
			commands = null;
			runs = 0;
			work = 0;
			Metal.drain(pool);
		}
	}

	/* The threads of a group: a multiple of the SIMD width (32), at most 256 and the limit of the kernel */
	private static long[] group(int dims, long width, long max) {

		long w = Math.max(1, Math.min(width, max));
		long limit = Math.max(w, Math.min(256, max));
		return switch(dims) {
			case 1 -> new long[] {limit, 1, 1};
			case 2 -> new long[] {w, Math.max(1, limit / w), 1};
			default -> new long[] {w, Math.max(1, Math.min(4, limit / w)), Math.max(1, limit / (w * Math.max(1, Math.min(4, limit / w))))};
		};
	}

	/* A number as the bytes of the C type of the parameter */
	private static MemorySegment scalar(Arena arena, MetalTranslator.Param p, Object value, String kernel, int index) {

		Number n;
		if(value instanceof Boolean b)
			n = b ? 1 : 0;
		else if(value instanceof Number number)
			n = number;
		else
			throw new GPUException("Argument " + index + " (" + p.name() + ") of the kernel " + kernel + ": a number, not " + describe(value));
		return switch(p.type()) {
			case "float" -> arena.allocateFrom(JAVA_FLOAT, n.floatValue());
			case "int", "uint" -> arena.allocateFrom(JAVA_INT, n.intValue());
			case "long", "ulong", "size_t" -> arena.allocateFrom(JAVA_LONG, n.longValue());
			case "short", "ushort" -> arena.allocateFrom(JAVA_SHORT, n.shortValue());
			case "char", "uchar", "bool" -> arena.allocateFrom(JAVA_BYTE, n.byteValue());
			default -> throw new GPUException("The kernel " + kernel + ": the type " + p.type() + " of " + p.name());
		};
	}

	private static String describe(Object value) {

		return value == null ? "null" : value instanceof OpenCLBackend.Buffer || value instanceof Buffer ? "a GPUBuffer" : value.getClass().getSimpleName();
	}

	@Override
	public void finish() {

		commit();
		if(pending.isEmpty())
			return;
		MemorySegment pool = Metal.pool();
		String failure = null;
		try {
			for(MemorySegment commands : pending) {
				Metal.sendVoid(commands, "waitUntilCompleted");
				if(Metal.sendLong(commands, "status") == 5 && failure == null) // MTLCommandBufferStatusError
					failure = Metal.errorText(Metal.send(commands, "error"));
				Metal.release(commands);
			}
		} finally {
			pending.clear();
			Metal.drain(pool);
		}
		if(failure != null)
			throw new GPUException("Metal: a kernel failed: " + failure);
	}
}
