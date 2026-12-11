package ijgpu;

/* The stack commands of Plugins > GPU > Stacks: Z Project, Gaussian Blur 3D and the 3D filters (Mean,
   Minimum, Maximum, Median, Variance) on the GPU, with the results of ImageJ (Image > Stacks >
   Z Project, Process > Filters > Gaussian Blur 3D and 3D filters). The argument (plugins.config)
   is the command: "zproject", "gaussian3d", "mean", "min", "max", "median", "var".
*/
import ij.IJ;
import ij.ImagePlus;
import ij.ImageStack;
import ij.WindowManager;
import ij.gui.GenericDialog;
import ij.plugin.PlugIn;
import ij.process.ImageProcessor;

public class GPU_Stack implements PlugIn {

	private static final String[] METHODS = {"Average Intensity", "Max Intensity", "Min Intensity", "Sum Slices",
			"Standard Deviation", "Median"};
	private static final String[] PREFIXES = {"AVG_", "MAX_", "MIN_", "SUM_", "STD_", "MED_"};

	/* The last values of the dialogs */
	private static int method = 1;
	private static double sx = 2, sy = 2, sz = 2, rx = 2, ry = 2, rz = 2;
	private static boolean lightBackground, normalize3D = true;
	private static String kernel3D = "0 1 0\n1 1 1\n0 1 0\n\n1 1 1\n1 1 1\n1 1 1\n\n0 1 0\n1 1 1\n0 1 0";

	public void run(String arg) {

		ImagePlus imp = WindowManager.getCurrentImage();
		if(imp == null) {
			IJ.noImage();
			return;
		}
		if(imp.getStackSize() < 2) {
			IJ.error("GPU", "A stack is required");
			return;
		}
		GPU gpu;
		try {
			gpu = GPU.get();
		} catch(GPUException e) {
			IJ.error("GPU", "No GPU:\n" + e.getMessage());
			return;
		}
		try {
			switch(arg) {
				case "zproject" -> zProject(gpu, imp);
				case "gaussian3d" -> gaussian3D(gpu, imp);
				case "convolve3d" -> convolve3D(gpu, imp);
				case "open3d", "close3d", "tophat3d" -> morphology3D(gpu, imp, arg);
				default -> filter3D(gpu, imp, arg);
			}
		} catch(GPUException e) {
			IJ.error("GPU", e.getMessage());
		}
	}

	private void zProject(GPU gpu, ImagePlus imp) {

		GenericDialog gd = new GenericDialog("GPU Z Project");
		gd.addChoice("Projection type", METHODS, METHODS[method]);
		gd.addMessage("GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		method = gd.getNextChoiceIndex();
		long t = System.nanoTime();
		ImageProcessor ip = gpu.zProject(imp.getStack(), GPU.PROJECTIONS[method]);
		ImagePlus result = new ImagePlus(PREFIXES[method] + imp.getTitle(), ip);
		result.setCalibration(imp.getCalibration());
		result.show();
		status("Z Project", t, gpu);
	}

	private void gaussian3D(GPU gpu, ImagePlus imp) {

		GenericDialog gd = new GenericDialog("GPU Gaussian Blur 3D");
		gd.addNumericField("X sigma", sx, 1);
		gd.addNumericField("Y sigma", sy, 1);
		gd.addNumericField("Z sigma", sz, 1);
		gd.addMessage("GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		sx = gd.getNextNumber();
		sy = gd.getNextNumber();
		sz = gd.getNextNumber();
		long t = System.nanoTime();
		gpu.gaussianBlur3D(imp.getStack(), sx, sy, sz);
		imp.updateAndDraw();
		status("Gaussian Blur 3D", t, gpu);
	}

	private void filter3D(GPU gpu, ImagePlus imp, String filter) {

		String name = switch(filter) {
			case "mean" -> "Mean 3D";
			case "min" -> "Minimum 3D";
			case "max" -> "Maximum 3D";
			case "median" -> "Median 3D";
			case "var" -> "Variance 3D";
			default -> throw new GPUException("Unknown command: " + filter);
		};
		GenericDialog gd = new GenericDialog("GPU " + name);
		gd.addNumericField("X radius", rx, 1);
		gd.addNumericField("Y radius", ry, 1);
		gd.addNumericField("Z radius", rz, 1);
		gd.addMessage("GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		rx = gd.getNextNumber();
		ry = gd.getNextNumber();
		rz = gd.getNextNumber();
		long t = System.nanoTime();
		ImageStack result = gpu.filter3D(imp.getStack(), filter, (float)rx, (float)ry, (float)rz);
		imp.setStack(result); // as Filters3D (Variance 3D: a 32-bit stack)
		if(result.getBitDepth() != 8 && result.getBitDepth() != 24)
			imp.resetDisplayRange();
		status(name, t, gpu);
	}

	private void morphology3D(GPU gpu, ImagePlus imp, String op) {

		String name = switch(op) {
			case "open3d" -> "Open 3D";
			case "close3d" -> "Close 3D";
			default -> "Top Hat 3D";
		};
		GenericDialog gd = new GenericDialog("GPU " + name);
		gd.addNumericField("X radius", rx, 1);
		gd.addNumericField("Y radius", ry, 1);
		gd.addNumericField("Z radius", rz, 1);
		if(op.equals("tophat3d"))
			gd.addCheckbox("Light background", lightBackground);
		gd.addMessage("The ellipsoid of Minimum 3D and Maximum 3D. GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		rx = gd.getNextNumber();
		ry = gd.getNextNumber();
		rz = gd.getNextNumber();
		if(op.equals("tophat3d"))
			lightBackground = gd.getNextBoolean();
		long t = System.nanoTime();
		ImageStack result = switch(op) {
			case "open3d" -> gpu.open3D(imp.getStack(), (float)rx, (float)ry, (float)rz);
			case "close3d" -> gpu.close3D(imp.getStack(), (float)rx, (float)ry, (float)rz);
			default -> gpu.topHat3D(imp.getStack(), (float)rx, (float)ry, (float)rz, lightBackground);
		};
		imp.setStack(result);
		if(result.getBitDepth() != 8 && result.getBitDepth() != 24)
			imp.resetDisplayRange();
		status(name, t, gpu);
	}

	private void convolve3D(GPU gpu, ImagePlus imp) {

		GenericDialog gd = new GenericDialog("GPU Convolve 3D");
		gd.addTextAreas(kernel3D, null, 12, 30);
		gd.addCheckbox("Normalize kernel", normalize3D);
		gd.addMessage("The slices of the kernel separated by an empty line (odd sizes). GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		kernel3D = gd.getNextText();
		normalize3D = gd.getNextBoolean();
		String[] slices = kernel3D.trim().split("\\n\\s*\\n");
		int kd = slices.length, kh = slices[0].trim().split("\\s*\\n\\s*").length;
		float[] k = GPU.parseKernel(kernel3D);
		int kw = k.length / (kd * kh);
		if(kw * kh * kd != k.length)
			throw new GPUException("The slices of the kernel need the same number of rows and columns");
		long t = System.nanoTime();
		ImageStack result = gpu.convolve3D(imp.getStack(), k, kw, kh, kd, normalize3D);
		imp.setStack(result);
		if(result.getBitDepth() != 8 && result.getBitDepth() != 24)
			imp.resetDisplayRange();
		status("Convolve 3D", t, gpu);
	}

	private static void status(String name, long t, GPU gpu) {

		IJ.showStatus(name + " on the GPU: " + String.format("%.1f", (System.nanoTime() - t) / 1e6) + " ms (" + gpu.getName() + ")");
	}
}
