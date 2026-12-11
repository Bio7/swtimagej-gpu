package ijgpu;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.StructLayout;
import java.lang.foreign.SymbolLookup;
import java.lang.invoke.MethodHandle;
import java.util.concurrent.ConcurrentHashMap;

/*
 * Metal (macOS) with the Foreign Function & Memory API of Java: the Objective-C runtime of the
 * system (objc_msgSend, called with the C signature of each method) and two functions of
 * Metal.framework. No library is needed. Loaded only when Metal is used, and only on macOS.
 *
 * Objective-C objects are pointers (MemorySegment). Objects of new..., alloc and copy belong to
 * the caller (release them); other objects are autoreleased: the calls run in an autorelease
 * pool (pool / drain), an object to keep is retained.
 */
final class Metal {

	/* Why Metal is not available (null: available) */
	static final String problem;

	private static final Linker LINKER = Linker.nativeLinker();
	private static MemorySegment msgSend;
	private static MethodHandle getClass, registerName, poolPush, poolPop, copyAllDevices;
	private static final ConcurrentHashMap<String, MemorySegment> SELECTORS = new ConcurrentHashMap<>();

	/* struct MTLSize { NSUInteger width, height, depth; } */
	static final StructLayout MTL_SIZE = MemoryLayout.structLayout(JAVA_LONG.withName("width"), JAVA_LONG.withName("height"), JAVA_LONG.withName("depth"));

	/* The signatures of objc_msgSend (receiver, selector, arguments) */
	private static MethodHandle P, PP, PL, PLL, PPP, PPPP, L, B, V, VP, VB, VPLL, VSS;

	static {
		String p = null;
		try {
			if(!System.getProperty("os.name", "").toLowerCase().startsWith("mac"))
				throw new IllegalStateException("only on macOS");
			SymbolLookup objc = SymbolLookup.libraryLookup("/usr/lib/libobjc.A.dylib", Arena.global());
			SymbolLookup metal = SymbolLookup.libraryLookup("/System/Library/Frameworks/Metal.framework/Metal", Arena.global());
			SymbolLookup.libraryLookup("/System/Library/Frameworks/Foundation.framework/Foundation", Arena.global()); // NSString
			msgSend = objc.find("objc_msgSend").orElseThrow();
			getClass = LINKER.downcallHandle(objc.find("objc_getClass").orElseThrow(), FunctionDescriptor.of(ADDRESS, ADDRESS));
			registerName = LINKER.downcallHandle(objc.find("sel_registerName").orElseThrow(), FunctionDescriptor.of(ADDRESS, ADDRESS));
			poolPush = LINKER.downcallHandle(objc.find("objc_autoreleasePoolPush").orElseThrow(), FunctionDescriptor.of(ADDRESS));
			poolPop = LINKER.downcallHandle(objc.find("objc_autoreleasePoolPop").orElseThrow(), FunctionDescriptor.ofVoid(ADDRESS));
			copyAllDevices = LINKER.downcallHandle(metal.find("MTLCopyAllDevices").orElseThrow(), FunctionDescriptor.of(ADDRESS));
			P = send(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS));
			PP = send(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, ADDRESS));
			PL = send(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG));
			PLL = send(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, JAVA_LONG));
			PPP = send(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
			PPPP = send(FunctionDescriptor.of(ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS));
			L = send(FunctionDescriptor.of(JAVA_LONG, ADDRESS, ADDRESS));
			B = send(FunctionDescriptor.of(JAVA_BYTE, ADDRESS, ADDRESS));
			V = send(FunctionDescriptor.ofVoid(ADDRESS, ADDRESS));
			VP = send(FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS));
			VB = send(FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, JAVA_BYTE));
			VPLL = send(FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, ADDRESS, JAVA_LONG, JAVA_LONG));
			VSS = send(FunctionDescriptor.ofVoid(ADDRESS, ADDRESS, MTL_SIZE, MTL_SIZE));
		} catch(Throwable e) {
			p = "Metal is not available: " + (e.getMessage() == null ? e.toString() : e.getMessage());
		}
		problem = p;
	}

	private static MethodHandle send(FunctionDescriptor descriptor) {

		return LINKER.downcallHandle(msgSend, descriptor);
	}

	private Metal() {
	}

	static void check() {

		if(problem != null)
			throw new GPUException(problem);
	}

	// ---------------------------------------------------------------- the runtime

	static MemorySegment cls(String name) {

		try (Arena arena = Arena.ofConfined()) {
			return (MemorySegment)getClass.invokeExact(arena.allocateFrom(name));
		} catch(Throwable e) {
			throw new GPUException("Metal: the class " + name, e);
		}
	}

	static MemorySegment sel(String name) {

		return SELECTORS.computeIfAbsent(name, n -> {
			try (Arena arena = Arena.ofConfined()) {
				return (MemorySegment)registerName.invokeExact(arena.allocateFrom(n));
			} catch(Throwable e) {
				throw new GPUException("Metal: the selector " + n, e);
			}
		});
	}

	/** Starts an autorelease pool (end it with drain). */
	static MemorySegment pool() {

		try {
			return (MemorySegment)poolPush.invokeExact();
		} catch(Throwable e) {
			throw new GPUException("Metal: autorelease pool", e);
		}
	}

	static void drain(MemorySegment pool) {

		try {
			poolPop.invokeExact(pool);
		} catch(Throwable e) {
			throw new GPUException("Metal: autorelease pool", e);
		}
	}

	/** All Metal devices (a retained NSArray of id<MTLDevice>). */
	static MemorySegment allDevices() {

		try {
			return (MemorySegment)copyAllDevices.invokeExact();
		} catch(Throwable e) {
			throw new GPUException("MTLCopyAllDevices", e);
		}
	}

	// ---------------------------------------------------------------- messages (objc_msgSend)

	/** [object selector] returning an object or pointer. */
	static MemorySegment send(MemorySegment object, String selector) {

		try {
			return (MemorySegment)P.invokeExact(object, sel(selector));
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	static MemorySegment send(MemorySegment object, String selector, MemorySegment a) {

		try {
			return (MemorySegment)PP.invokeExact(object, sel(selector), a);
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	static MemorySegment send(MemorySegment object, String selector, long a) {

		try {
			return (MemorySegment)PL.invokeExact(object, sel(selector), a);
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	static MemorySegment send(MemorySegment object, String selector, long a, long b) {

		try {
			return (MemorySegment)PLL.invokeExact(object, sel(selector), a, b);
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	static MemorySegment send(MemorySegment object, String selector, MemorySegment a, MemorySegment b) {

		try {
			return (MemorySegment)PPP.invokeExact(object, sel(selector), a, b);
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	static MemorySegment send(MemorySegment object, String selector, MemorySegment a, MemorySegment b, MemorySegment c) {

		try {
			return (MemorySegment)PPPP.invokeExact(object, sel(selector), a, b, c);
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	/** [object selector] returning NSUInteger, NSInteger or uint64_t. */
	static long sendLong(MemorySegment object, String selector) {

		try {
			return (long)L.invokeExact(object, sel(selector));
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	/** [object selector] returning BOOL. */
	static boolean sendBoolean(MemorySegment object, String selector) {

		try {
			return (byte)B.invokeExact(object, sel(selector)) != 0;
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	static void sendVoid(MemorySegment object, String selector) {

		try {
			V.invokeExact(object, sel(selector));
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	static void sendVoid(MemorySegment object, String selector, MemorySegment a) {

		try {
			VP.invokeExact(object, sel(selector), a);
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	static void sendVoid(MemorySegment object, String selector, boolean a) {

		try {
			VB.invokeExact(object, sel(selector), (byte)(a ? 1 : 0));
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	/** E.g. setBuffer:offset:atIndex: and setBytes:length:atIndex: */
	static void sendVoid(MemorySegment object, String selector, MemorySegment a, long b, long c) {

		try {
			VPLL.invokeExact(object, sel(selector), a, b, c);
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	/** dispatchThreadgroups:threadsPerThreadgroup: (two MTLSize) */
	static void sendVoidSizes(MemorySegment object, String selector, MemorySegment size1, MemorySegment size2) {

		try {
			VSS.invokeExact(object, sel(selector), size1, size2);
		} catch(Throwable e) {
			throw error(selector, e);
		}
	}

	private static GPUException error(String selector, Throwable e) {

		return e instanceof GPUException g ? g : new GPUException("Metal: " + selector, e);
	}

	// ---------------------------------------------------------------- Foundation

	/** A Java string of an NSString (null for nil). */
	static String string(MemorySegment nsString) {

		if(nsString.address() == 0)
			return null;
		MemorySegment utf8 = send(nsString, "UTF8String");
		return utf8.address() == 0 ? null : utf8.reinterpret(Long.MAX_VALUE).getString(0);
	}

	/** An (autoreleased) NSString. */
	static MemorySegment nsString(String s) {

		try (Arena arena = Arena.ofConfined()) {
			return send(cls("NSString"), "stringWithUTF8String:", arena.allocateFrom(s));
		}
	}

	/** The text of an NSError (localizedDescription). */
	static String errorText(MemorySegment nsError) {

		if(nsError.address() == 0)
			return "unknown error";
		String text = string(send(nsError, "localizedDescription"));
		return text == null ? "unknown error" : text;
	}

	static void release(MemorySegment object) {

		if(object != null && object.address() != 0)
			sendVoid(object, "release");
	}

	static MemorySegment retain(MemorySegment object) {

		return send(object, "retain");
	}
}
