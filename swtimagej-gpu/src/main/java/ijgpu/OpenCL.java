package ijgpu;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.util.Map;

/**
 * The functions of OpenCL (the C API of cl.h) called with the Foreign Function &amp; Memory API
 * of Java. Internal: use {@link GPU}, {@link GPUBuffer} and {@link GPUKernel}.
 * <p>
 * OpenCL is part of macOS (also on Apple Silicon) and comes with the driver of the graphics card
 * on Windows (OpenCL.dll) and Linux (libOpenCL.so.1).
 */
final class OpenCL {

	/* Constants of cl.h */
	static final long CL_DEVICE_TYPE_GPU = 1 << 2, CL_DEVICE_TYPE_ALL = 0xFFFFFFFFL;
	static final int CL_DEVICE_NAME = 0x102B, CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F, CL_DEVICE_MAX_COMPUTE_UNITS = 0x1002;
	static final int CL_PLATFORM_NAME = 0x0902, CL_DEVICE_VERSION = 0x102F, CL_DEVICE_TYPE = 0x1000;
	static final int CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010, CL_DEVICE_HOST_UNIFIED_MEMORY = 0x1035;
	static final long CL_CONTEXT_PLATFORM = 0x1084;
	static final int CL_PROGRAM_BUILD_LOG = 0x1183;
	static final long CL_MEM_READ_WRITE = 1;
	static final int CL_TRUE = 1;

	/* The C types: cl_int and cl_uint are 32-bit, size_t and the bit fields 64-bit, the objects pointers */
	private static final MemoryLayout INT = JAVA_INT, LONG = JAVA_LONG, PTR = ADDRESS;

	private static final Linker LINKER = Linker.nativeLinker();
	/** Why OpenCL can't be used (no library, a missing function), else null. */
	static String problem;
	private static final SymbolLookup LIBRARY = library();

	static final MethodHandle clGetPlatformIDs = function("clGetPlatformIDs", INT, INT, PTR, PTR);
	static final MethodHandle clGetPlatformInfo = function("clGetPlatformInfo", INT, PTR, INT, LONG, PTR, PTR);
	static final MethodHandle clGetDeviceIDs = function("clGetDeviceIDs", INT, PTR, LONG, INT, PTR, PTR);
	static final MethodHandle clGetDeviceInfo = function("clGetDeviceInfo", INT, PTR, INT, LONG, PTR, PTR);
	static final MethodHandle clCreateContext = function("clCreateContext", PTR, PTR, INT, PTR, PTR, PTR, PTR);
	static final MethodHandle clCreateCommandQueue = function("clCreateCommandQueue", PTR, PTR, PTR, LONG, PTR);
	static final MethodHandle clCreateProgramWithSource = function("clCreateProgramWithSource", PTR, PTR, INT, PTR, PTR, PTR);
	static final MethodHandle clBuildProgram = function("clBuildProgram", INT, PTR, INT, PTR, PTR, PTR, PTR);
	static final MethodHandle clGetProgramBuildInfo = function("clGetProgramBuildInfo", INT, PTR, PTR, INT, LONG, PTR, PTR);
	static final MethodHandle clCreateKernel = function("clCreateKernel", PTR, PTR, PTR, PTR);
	static final MethodHandle clCreateBuffer = function("clCreateBuffer", PTR, PTR, LONG, LONG, PTR, PTR);
	static final MethodHandle clSetKernelArg = function("clSetKernelArg", INT, PTR, INT, LONG, PTR);
	static final MethodHandle clEnqueueNDRangeKernel = function("clEnqueueNDRangeKernel", INT, PTR, PTR, INT, PTR, PTR, PTR, INT, PTR,
			PTR);
	static final MethodHandle clEnqueueReadBuffer = function("clEnqueueReadBuffer", INT, PTR, PTR, INT, LONG, LONG, PTR, INT, PTR, PTR);
	static final MethodHandle clEnqueueWriteBuffer = function("clEnqueueWriteBuffer", INT, PTR, PTR, INT, LONG, LONG, PTR, INT, PTR, PTR);
	static final MethodHandle clEnqueueCopyBuffer = function("clEnqueueCopyBuffer", INT, PTR, PTR, PTR, LONG, LONG, LONG, INT, PTR, PTR);
	static final MethodHandle clFinish = function("clFinish", INT, PTR);
	static final MethodHandle clReleaseMemObject = function("clReleaseMemObject", INT, PTR);
	static final MethodHandle clReleaseKernel = function("clReleaseKernel", INT, PTR);
	static final MethodHandle clReleaseProgram = function("clReleaseProgram", INT, PTR);

	private OpenCL() {
	}

	/** Throws an exception with the name of the error if code is not CL_SUCCESS (0). */
	static void check(int code, String function) {
		if(code != 0)
			throw new GPUException(function + " failed: " + ERRORS.getOrDefault(code, "OpenCL error " + code));
	}

	/* The OpenCL library of the system, else null (and the problem) */
	private static SymbolLookup library() {
		try {
			return SymbolLookup.libraryLookup(libraryName(), Arena.global());
		} catch(RuntimeException e) {
			if(System.getProperty("ijgpu.opencl.library") != null)
				problem = "The OpenCL library " + libraryName() + " (-Dijgpu.opencl.library) could not be loaded: missing, or a"
						+ " library it needs is missing (" + e.getMessage() + ")";
			else
				problem = "The OpenCL library " + libraryName() + " was not found: install the driver of the graphics card"
						+ " (Linux: the package ocl-icd-libopencl1 and the OpenCL driver of the GPU)";
			return null;
		}
	}

	/* A MethodHandle for a C function of OpenCL (null if OpenCL or the function is missing) */
	private static MethodHandle function(String name, MemoryLayout result, MemoryLayout... arguments) {
		if(LIBRARY == null)
			return null;
		MemorySegment address = LIBRARY.find(name).orElse(null);
		if(address == null) {
			if(problem == null)
				problem = "The OpenCL library has no function " + name;
			return null;
		}
		return LINKER.downcallHandle(address, FunctionDescriptor.of(result, arguments));
	}

	/*
	 * The OpenCL library: -Dijgpu.opencl.library=<path> (e.g. an OpenCL of conda), else the ICD
	 * loader of the system.
	 */
	private static String libraryName() {
		String library = System.getProperty("ijgpu.opencl.library");
		if(library != null && !library.isBlank())
			return library;
		String os = System.getProperty("os.name").toLowerCase();
		if(os.contains("mac"))
			return "/System/Library/Frameworks/OpenCL.framework/OpenCL";
		return os.contains("win") ? "OpenCL" : "libOpenCL.so.1";
	}

	private static final Map<Integer, String> ERRORS = Map.ofEntries(Map.entry(-1, "CL_DEVICE_NOT_FOUND"),
			Map.entry(-2, "CL_DEVICE_NOT_AVAILABLE"), Map.entry(-4, "CL_MEM_OBJECT_ALLOCATION_FAILURE (not enough GPU memory)"),
			Map.entry(-5, "CL_OUT_OF_RESOURCES"), Map.entry(-6, "CL_OUT_OF_HOST_MEMORY"),
			Map.entry(-11, "CL_BUILD_PROGRAM_FAILURE"), Map.entry(-30, "CL_INVALID_VALUE"),
			Map.entry(-34, "CL_INVALID_CONTEXT"), Map.entry(-38, "CL_INVALID_MEM_OBJECT"),
			Map.entry(-46, "CL_INVALID_KERNEL_NAME (no __kernel with this name)"), Map.entry(-48, "CL_INVALID_KERNEL"),
			Map.entry(-49, "CL_INVALID_ARG_INDEX (too many arguments)"), Map.entry(-50, "CL_INVALID_ARG_VALUE"),
			Map.entry(-51, "CL_INVALID_ARG_SIZE (a wrong type of an argument, e.g. a double for a float)"),
			Map.entry(-52, "CL_INVALID_KERNEL_ARGS (an argument is missing)"), Map.entry(-54, "CL_INVALID_WORK_GROUP_SIZE"),
			Map.entry(-61, "CL_INVALID_BUFFER_SIZE"), Map.entry(-63, "CL_INVALID_GLOBAL_WORK_SIZE"),
			Map.entry(-1001, "CL_PLATFORM_NOT_FOUND_KHR (no OpenCL driver)"));
}
