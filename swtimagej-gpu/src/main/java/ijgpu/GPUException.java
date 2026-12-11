package ijgpu;

/** An error of the GPU (OpenCL): no GPU, a kernel which does not compile, wrong arguments, ... */
public class GPUException extends RuntimeException {

	private static final long serialVersionUID = 1L;

	public GPUException(String message) {

		super(message);
	}

	public GPUException(String message, Throwable cause) {

		super(message, cause);
	}
}
