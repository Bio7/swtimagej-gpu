package ijgpu;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/*
 * Translates kernels in OpenCL C into the Metal Shading Language (MSL, C++ based): the subset of
 * OpenCL C of the kernels of this plugin and of most image kernels (one work item per element,
 * no local memory and no barriers):
 *
 *   __kernel void f(__global float *p, int width)       kernel void f(device float *p [[buffer(0)]],
 *                                                            constant int &_a_width [[buffer(1)]],
 *                                                            constant uint4 &_off [[buffer(2)]],
 *                                                            constant uint4 &_rng [[buffer(3)]],
 *                                                            uint3 _gid [[thread_position_in_grid]]) {
 *                                                         if (outside of the range) return;
 *                                                         int width = _a_width;
 *   get_global_id(0)                                    (_gid[0] + _off[0])
 *   __global / __constant / as_uint / as_float          device / constant / as_type<uint> / as_type<float>
 *
 * The numbers are passed as constant references (setBytes), the global offset of a run (a kernel
 * in parts) and the range as two more buffers. Local memory, barriers, work groups, images and
 * vector arguments are not translated: such a kernel throws a GPUException (use OpenCL for it).
 */
final class MetalTranslator {

	/** A parameter of a kernel: a pointer (a buffer) or a number of a scalar type. */
	record Param(String name, String type, boolean pointer) {
	}

	/** The source in MSL and the parameters of each kernel. */
	record Result(String source, Map<String, List<Param>> kernels) {
	}

	private static final String PRELUDE = """
			#include <metal_stdlib>
			using namespace metal;
			#define get_global_id(d) (_gid[d] + _off[d])
			#define get_global_size(d) (_rng[d])
			#define get_global_offset(d) (_off[d])
			#define as_uint(x) as_type<uint>(x)
			#define as_int(x) as_type<int>(x)
			#define as_float(x) as_type<float>(x)
			#ifndef M_PI
			#define M_PI M_PI_F
			#endif
			""";

	private static final Pattern UNSUPPORTED = Pattern.compile("\\b(__local|barrier|mem_fence|get_local_id|get_local_size|get_group_id|get_num_groups|image2d_t|image3d_t|sampler_t|read_imagef|write_imagef|atomic_\\w+|atom_\\w+|printf)\\b");
	private static final Pattern KERNEL = Pattern.compile("\\b(?:__kernel|kernel)\\s+void\\s+(\\w+)\\s*\\(");
	/* The scalar types of kernel arguments and their sizes in bytes */
	static final Map<String, Integer> SCALARS = Map.ofEntries(Map.entry("char", 1), Map.entry("uchar", 1), Map.entry("unsigned char", 1),
			Map.entry("short", 2), Map.entry("ushort", 2), Map.entry("unsigned short", 2), Map.entry("int", 4), Map.entry("uint", 4),
			Map.entry("unsigned int", 4), Map.entry("unsigned", 4), Map.entry("float", 4), Map.entry("long", 8), Map.entry("ulong", 8),
			Map.entry("unsigned long", 8), Map.entry("bool", 1), Map.entry("size_t", 8));

	private MetalTranslator() {
	}

	static Result translate(String opencl) {

		String code = stripComments(opencl);
		Matcher unsupported = UNSUPPORTED.matcher(code);
		if(unsupported.find())
			throw new GPUException("The kernel uses \"" + unsupported.group(1) + "\", which the translation from OpenCL C to Metal does not support: use OpenCL (Plugins > GPU > GPU Device..., API OpenCL)");
		Map<String, List<Param>> kernels = new LinkedHashMap<>();
		StringBuilder out = new StringBuilder(PRELUDE);
		Matcher m = KERNEL.matcher(code);
		int pos = 0;
		while(m.find()) {
			String name = m.group(1);
			int open = m.end() - 1;
			int close = matching(code, open);
			int brace = code.indexOf('{', close);
			if(brace < 0 || !code.substring(close + 1, brace).isBlank())
				throw new GPUException("The kernel " + name + ": its body was not found");
			List<Param> params = new ArrayList<>();
			for(String p : splitParams(code.substring(open + 1, close))) {
				params.add(param(name, p));
			}
			kernels.put(name, params);
			out.append(code, pos, m.start());
			out.append("kernel void ").append(name).append("(");
			StringBuilder copies = new StringBuilder();
			for(int i = 0; i < params.size(); i++) {
				Param p = params.get(i);
				if(p.pointer()) {
					out.append(p.type()).append(" *").append(p.name()).append(" [[buffer(").append(i).append(")]], ");
				} else {
					out.append("constant ").append(p.type()).append(" &_a_").append(p.name()).append(" [[buffer(").append(i).append(")]], ");
					copies.append("\n    ").append(p.type()).append(' ').append(p.name()).append(" = _a_").append(p.name()).append(';');
				}
			}
			int n = params.size();
			out.append("constant uint4 &_off [[buffer(").append(n).append(")]], constant uint4 &_rng [[buffer(").append(n + 1)
					.append(")]], uint3 _gid [[thread_position_in_grid]]) {");
			out.append("\n    if (_gid.x >= _rng.x || _gid.y >= _rng.y || _gid.z >= _rng.z) return;");
			out.append(copies);
			pos = brace + 1;
		}
		if(kernels.isEmpty())
			throw new GPUException("No __kernel function in the OpenCL program");
		out.append(code.substring(pos));
		/* FP_CONTRACT: no a * b + c in one step (fma), as Java */
		String msl = out.toString().replace("#pragma OPENCL FP_CONTRACT", "#pragma STDC FP_CONTRACT").replaceAll("\\b__global\\b|\\bglobal\\b", "device").replaceAll("\\b__constant\\b", "constant")
				.replaceAll("\\b__private\\b", "");
		return new Result(msl, kernels);
	}

	/* A parameter: "__global const float *in" (a pointer in device or constant memory) or "int width" */
	private static Param param(String kernel, String text) {

		String p = text.trim().replaceAll("\\s+", " ");
		Matcher nm = Pattern.compile("(\\w+)\\s*$").matcher(p);
		if(!nm.find())
			throw new GPUException("The kernel " + kernel + ": the parameter \"" + text.trim() + "\" can't be translated to Metal");
		String name = nm.group(1);
		String type = p.substring(0, nm.start()).trim();
		if(type.endsWith("*")) {
			type = type.substring(0, type.length() - 1).trim();
			String space;
			if(type.matches(".*\\b(__global|global)\\b.*"))
				space = "device";
			else if(type.matches(".*\\b(__constant|constant)\\b.*"))
				space = "constant";
			else
				throw new GPUException("The kernel " + kernel + ": the pointer " + name + " needs __global or __constant for Metal");
			type = type.replaceAll("\\b(__global|global|__constant|constant)\\b", "").replaceAll("\\s+", " ").trim();
			if(type.contains("*"))
				throw new GPUException("The kernel " + kernel + ": the pointer to a pointer " + name + " can't be translated to Metal");
			if(space.equals("constant") && !type.startsWith("const"))
				type = "const " + type;
			return new Param(name, space + " " + type, true);
		}
		type = type.replaceAll("\\bconst\\b", "").replaceAll("\\s+", " ").trim();
		if(!SCALARS.containsKey(type))
			throw new GPUException("The kernel " + kernel + ": the argument " + name + " of the type " + type + " can't be passed to Metal (numbers only)");
		if(type.equals("unsigned"))
			type = "uint";
		else if(type.startsWith("unsigned "))
			type = "u" + type.substring(9);
		return new Param(name, type, false);
	}

	/* The parameters, split at the commas outside of parentheses */
	private static List<String> splitParams(String params) {

		List<String> list = new ArrayList<>();
		int depth = 0, start = 0;
		for(int i = 0; i < params.length(); i++) {
			char c = params.charAt(i);
			if(c == '(')
				depth++;
			else if(c == ')')
				depth--;
			else if(c == ',' && depth == 0) {
				list.add(params.substring(start, i));
				start = i + 1;
			}
		}
		if(!params.isBlank())
			list.add(params.substring(start));
		return list;
	}

	private static int matching(String code, int open) {

		int depth = 0;
		for(int i = open; i < code.length(); i++) {
			char c = code.charAt(i);
			if(c == '(')
				depth++;
			else if(c == ')' && --depth == 0)
				return i;
		}
		throw new GPUException("The OpenCL program: a parenthesis is not closed");
	}

	/* The program without comments (the line breaks stay: the line numbers of errors fit) */
	static String stripComments(String code) {

		StringBuilder out = new StringBuilder(code.length());
		int i = 0;
		while(i < code.length()) {
			if(code.startsWith("/*", i)) {
				int end = code.indexOf("*/", i + 2);
				end = end < 0 ? code.length() : end + 2;
				for(int j = i; j < end; j++) {
					if(code.charAt(j) == '\n')
						out.append('\n');
				}
				out.append(' ');
				i = end;
			} else if(code.startsWith("//", i)) {
				int end = code.indexOf('\n', i);
				i = end < 0 ? code.length() : end;
			} else {
				out.append(code.charAt(i++));
			}
		}
		return out.toString();
	}
}
