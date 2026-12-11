package ijgpu;

/* Plugins > GPU > GPU Info, GPU Device and GPU Benchmark (the argument in plugins.config: "info",
   "device" or "benchmark"). GPU Device chooses the OpenCL device (saved in the preferences, used
   after a restart); without a choice the best device is used (a dedicated GPU before an integrated
   one before a CPU).
   The benchmark compares the GPU with ImageJ on all CPU cores on a 4096 x 4096 32-bit image (the
   times of the GPU include the copies to and from the GPU) and logs the largest difference.
*/
import java.util.Random;

import ij.IJ;
import ij.plugin.PlugIn;
import ij.plugin.filter.Convolver;
import ij.plugin.filter.GaussianBlur;
import ij.plugin.filter.RankFilters;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;

public class GPU_Tools implements PlugIn {

	public void run(String arg) {

		if(arg.equals("info")) {
			info();
			return;
		}
		if(arg.equals("device")) {
			device();
			return;
		}
		GPU gpu;
		try {
			gpu = GPU.get();
		} catch(GPUException e) {
			IJ.error("GPU", "No GPU:\n" + e.getMessage());
			return;
		}
		benchmark(gpu);
	}

	private static void info() {

		java.util.List<String> devices;
		try {
			devices = GPU.devices();
		} catch(GPUException e) {
			IJ.showMessage("GPU", "No GPU: " + e.getMessage());
			return;
		}
		StringBuilder text = new StringBuilder("In use: " + GPU.info() + "\n \nAll devices (the best first):\n");
		for(String d : devices) {
			text.append("   ").append(d).append('\n');
		}
		String wanted = ij.Prefs.get(GPU.DEVICE_PREFERENCE, "");
		text.append(" \nAPI (Plugins > GPU > GPU Device): ").append(GPU.apiPreference());
		text.append("\nDevice: ").append(wanted.isEmpty() ? "automatic" : wanted);
		IJ.showMessage("GPU", text.toString());
	}

	private static final String[] APIS = {"auto", "metal", "opencl"};
	private static final String[] API_NAMES = {"Automatic (Metal on macOS, else OpenCL)", "Metal (macOS)", "OpenCL"};

	private static void device() {

		/* All devices of both APIs (the list for the dialog) */
		String api = GPU.apiPreference();
		java.util.List<String> devices;
		String saved = System.getProperty(GPU.API_PREFERENCE);
		try {
			System.setProperty(GPU.API_PREFERENCE, "auto");
			devices = GPU.devices();
		} catch(GPUException e) {
			IJ.error("GPU", "No GPU: " + e.getMessage());
			return;
		} finally {
			if(saved == null)
				System.clearProperty(GPU.API_PREFERENCE);
			else
				System.setProperty(GPU.API_PREFERENCE, saved);
		}
		String[] choices = new String[devices.size() + 1];
		choices[0] = "Automatic (the best device)";
		for(int i = 0; i < devices.size(); i++) {
			choices[i + 1] = devices.get(i);
		}
		String wanted = ij.Prefs.get(GPU.DEVICE_PREFERENCE, "");
		String current = choices[0];
		for(String c : choices) {
			if(!wanted.isEmpty() && c.startsWith(wanted + " ("))
				current = c;
		}
		ij.gui.GenericDialog gd = new ij.gui.GenericDialog("GPU Device");
		gd.addChoice("API", API_NAMES, API_NAMES[java.util.Arrays.asList(APIS).indexOf(api)]);
		gd.addChoice("Device", choices, current);
		gd.addMessage("A device of the other API also sets its API. Metal runs the\nkernels translated from OpenCL C.");
		gd.addMessage("Used after a restart of SWTImageJ.");
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		String newApi = APIS[gd.getNextChoiceIndex()];
		int index = gd.getNextChoiceIndex();
		/* Platform and name (without the version and memory, which a new driver may change) */
		String choice = index == 0 ? "" : choices[index].substring(0, choices[index].lastIndexOf(" ("));
		/* A device of the other API: the API of the device */
		if(choice.startsWith("Metal: "))
			newApi = "metal";
		else if(!choice.isEmpty() && newApi.equals("metal"))
			newApi = "opencl";
		ij.Prefs.set(GPU.DEVICE_PREFERENCE, choice);
		ij.Prefs.set(GPU.API_PREFERENCE, newApi);
		IJ.showStatus("GPU: " + newApi + ", " + choices[index] + " (after a restart)");
	}

	private interface Op {

		void run(ImageProcessor ip);
	}

	private static void benchmark(GPU gpu) {

		int size = 4096;
		FloatProcessor image = new FloatProcessor(size, size);
		Random random = new Random(1);
		for(int i = 0; i < size * size; i++) {
			image.setf(i, (float)(random.nextGaussian() * 40 + 128));
		}
		IJ.log("\\Clear");
		IJ.log("GPU benchmark: " + gpu + ", " + size + " x " + size + " 32-bit");
		IJ.log(String.format("%-24s %12s %12s %8s %12s", "Operation", "ImageJ (ms)", "GPU (ms)", "Speed", "Difference"));
		float[] k9 = new float[81];
		java.util.Arrays.fill(k9, 1f);
		test("Gaussian Blur sigma 4", image, ip -> new GaussianBlur().blurGaussian(ip, 4, 4, 0.0002), ip -> gpu.gaussianBlur(ip, 4));
		test("Convolve 9 x 9", image, ip -> new Convolver().convolve(ip, k9, 9, 9), ip -> gpu.convolve(ip, k9, 9, 9, true));
		test("Mean radius 5", image, ip -> new RankFilters().rank(ip, 5, RankFilters.MEAN), ip -> gpu.mean(ip, 5));
		test("Maximum radius 5", image, ip -> new RankFilters().rank(ip, 5, RankFilters.MAX), ip -> gpu.maximum(ip, 5));
		test("Median radius 3", image, ip -> new RankFilters().rank(ip, 3, RankFilters.MEDIAN), ip -> gpu.median(ip, 3));
		test("Open radius 5", image, ip -> new RankFilters().rank(ip, 5, RankFilters.OPEN), ip -> gpu.open(ip, 5));
		test("Find Edges", image, ImageProcessor::findEdges, ip -> gpu.findEdges(ip));
		test("Gamma 0.5", image, ip -> ip.gamma(0.5), ip -> gpu.math(ip, "gamma", 0.5));
		test("Subtract Background 50", image, ip -> new ij.plugin.filter.BackgroundSubtracter().rollingBallBackground(ip, 50, false, false, false, true, true),
				ip -> gpu.subtractBackground(ip, 50, false, false, false, true, true));
		test("Sliding Paraboloid 50", image, ip -> new ij.plugin.filter.BackgroundSubtracter().rollingBallBackground(ip, 50, false, false, true, true, true),
				ip -> gpu.subtractBackground(ip, 50, false, false, true, true, true));
		test("Bandpass 40 / 3", image,
				ip -> IJ.run(new ij.ImagePlus("bandpass", ip), "Bandpass Filter...", "filter_large=40 filter_small=3 suppress=None tolerance=5 autoscale saturate"),
				ip -> gpu.bandpassFilter(ip, 40, 3, 0, 5, true, true));
		test("Find Maxima 10", image,
				ip -> ip.setPixels(new ij.plugin.filter.MaximumFinder().findMaxima(ip, 10, ImageProcessor.NO_THRESHOLD, 0, false, false).convertToFloat().getPixels()),
				ip -> ip.setPixels(gpu.findMaxima(ip, 10, false, ImageProcessor.NO_THRESHOLD, 0, false).convertToFloat().getPixels()));
		IJ.log("The GPU times include the copies to and from the GPU (most of the time of simple operations).");
	}

	private static void test(String name, FloatProcessor image, Op cpu, Op gpu) {

		IJ.showStatus("GPU benchmark: " + name);
		ImageProcessor a = image.duplicate(), b = image.duplicate();
		gpu.run(image.duplicate()); // the first run compiles the kernel
		long t = System.nanoTime();
		cpu.run(a);
		double tc = (System.nanoTime() - t) / 1e6;
		t = System.nanoTime();
		gpu.run(b);
		double tg = (System.nanoTime() - t) / 1e6;
		double diff = 0;
		for(int i = 0; i < a.getPixelCount(); i++) {
			diff = Math.max(diff, Math.abs(a.getf(i) - b.getf(i)));
		}
		IJ.log(String.format("%-24s %12.1f %12.1f %7.1fx %12.5f", name, tc, tg, tc / tg, diff));
	}
}
