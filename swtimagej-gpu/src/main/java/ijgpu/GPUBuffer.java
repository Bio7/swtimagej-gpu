package ijgpu;

import java.lang.foreign.MemorySegment;
import java.lang.ref.Cleaner;

/**
 * Memory on the GPU, e.g. the pixels of an image. Arrays of Java (byte[], short[], int[],
 * float[], double[], long[]) are copied to the GPU with {@link #write(Object)} and back with
 * {@link #read(Object)}. In a kernel the buffer is a pointer, e.g. {@code __global float *pixels}.
 *
 * <pre>
 * GPUBuffer buffer = gpu.buffer(pixels); // a new buffer with a copy of the array
 * kernel.run2D(width, height, buffer, width);
 * buffer.read(pixels); // the result back into the array
 * buffer.close(); // frees the GPU memory (else when the buffer is garbage collected)
 * </pre>
 */
public class GPUBuffer implements AutoCloseable {

	private static final Cleaner CLEANER = Cleaner.create();

	final GPU gpu;
	final Object handle; // the buffer of the backend (OpenCL or Metal)
	private final long bytes;
	private final Cleaner.Cleanable cleanable;
	private volatile boolean closed;

	GPUBuffer(GPU gpu, long bytes) {

		this.gpu = gpu;
		this.bytes = bytes;
		if(bytes <= 0)
			throw new GPUException("A buffer needs a size > 0 (bytes: " + bytes + ")");
		if(bytes > gpu.getMaxBufferSize())
			throw new GPUException("Too large for the GPU: a buffer of " + (bytes >> 20) + " MB, but " + gpu.getName() + " allows at most "
					+ (gpu.getMaxBufferSize() >> 20) + " MB in one buffer (" + (gpu.getMemory() >> 20) + " MB in all)");
		synchronized(gpu) {
			handle = gpu.backend.buffer(bytes);
			cleanable = CLEANER.register(this, gpu.backend.releaser(handle));
		}
	}

	/** The size in bytes. */
	public long size() {

		return bytes;
	}

	/** Copies a Java array (byte[], short[], int[], float[], long[], double[]) to the GPU (from the start of the buffer). */
	public GPUBuffer write(Object array) {

		return write(array, 0);
	}

	/** Copies a Java array to the GPU, starting at a position of the buffer (in bytes), e.g. a slice of a stack. */
	public GPUBuffer write(Object array, long offset) {

		checkOpen();
		MemorySegment source = heap(array);
		checkOffset(offset);
		long n = Math.min(source.byteSize(), bytes - offset);
		synchronized(gpu) {
			gpu.backend.write(handle, offset, source, n);
		}
		return this;
	}

	/** Copies the buffer from the GPU into a Java array of the same type (waits for the kernels before). */
	public void read(Object array) {

		read(array, 0);
	}

	/** Copies a part of the buffer, starting at a position (in bytes), into a Java array, e.g. a slice of a stack. */
	public void read(Object array, long offset) {

		checkOpen();
		MemorySegment target = heap(array);
		checkOffset(offset);
		long n = Math.min(target.byteSize(), bytes - offset);
		synchronized(gpu) {
			gpu.backend.read(handle, offset, target, n);
		}
	}

	/** Copies another buffer into this one on the GPU (without Java). */
	public void copyFrom(GPUBuffer other) {

		checkOpen();
		other.checkOpen();
		long n = Math.min(other.bytes, bytes);
		if(other.gpu != gpu)
			throw new GPUException("The buffer belongs to another GPU");
		synchronized(gpu) {
			gpu.backend.copy(other.handle, handle, n);
		}
	}

	/** Frees the memory on the GPU. */
	@Override
	public void close() {

		closed = true;
		cleanable.clean();
	}

	/** True after {@link #close()}: the buffer can't be used any more. */
	public boolean isClosed() {

		return closed;
	}

	private void checkOffset(long offset) {

		if(offset < 0 || offset >= bytes)
			throw new GPUException("The position " + offset + " is outside the buffer (" + bytes + " bytes)");
	}

	/* A released buffer must not reach the GPU (the driver would use freed memory) */
	void checkOpen() {

		if(closed)
			throw new GPUException("The GPU buffer is closed");
	}

	/* A Java array as memory segment */
	static MemorySegment heap(Object array) {

		return switch(array) {
			case byte[] a -> MemorySegment.ofArray(a);
			case short[] a -> MemorySegment.ofArray(a);
			case int[] a -> MemorySegment.ofArray(a);
			case float[] a -> MemorySegment.ofArray(a);
			case long[] a -> MemorySegment.ofArray(a);
			case double[] a -> MemorySegment.ofArray(a);
			case char[] a -> MemorySegment.ofArray(a);
			case null, default -> throw new GPUException("Not an array of numbers: " + (array == null ? "null" : array.getClass().getSimpleName()));
		};
	}
}
