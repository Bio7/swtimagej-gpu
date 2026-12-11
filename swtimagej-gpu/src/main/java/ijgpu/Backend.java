package ijgpu;

import java.lang.foreign.MemorySegment;

/*
 * The API of the GPU: OpenCL (all systems) or Metal (macOS). GPU, GPUBuffer and GPUKernel use only
 * this interface; the handles (buffers, kernels) are objects of the backend. The callers
 * synchronize on the GPU object.
 */
interface Backend {

	/** The name of the API: "OpenCL" or "Metal". */
	String api();

	/** A buffer of a size in bytes. */
	Object buffer(long bytes);

	/** Copies n bytes of a Java array (a heap segment) to the buffer at offset. */
	void write(Object buffer, long offset, MemorySegment source, long n);

	/** Copies n bytes of the buffer at offset into a Java array (waits for the kernels before). */
	void read(Object buffer, long offset, MemorySegment target, long n);

	/** Copies n bytes from one buffer into another (from the start). */
	void copy(Object from, Object to, long n);

	/** Frees a buffer (for the Cleaner: must not refer to the GPUBuffer). */
	Runnable releaser(Object buffer);

	/** The kernel of a program in OpenCL C (Metal: translated). */
	Object kernel(String source, String name);

	/** Starts a kernel for a range (and an offset, null: 0); args: buffer handles and numbers. */
	void run(Object kernel, String name, long[] offset, long[] range, Object[] args);

	/** Waits until all kernels and copies are done. */
	void finish();
}
