package ijgpu;

/* The 2D commands of Plugins > GPU (Filters, Noise, Morphology, Math): ImageJ operations on the GPU
   with the same results as ImageJ (float images to rounding differences of float, 8-bit, 16-bit and
   RGB images to at most 1). For 8-bit, 16-bit, 32-bit and RGB images, stacks, Undo, selections and
   the macro recorder, e.g. run("GPU Median...", "radius=3").

   The argument (plugins.config) is the operation. A selection: the image is computed as a whole (the
   same edges as ImageJ) and only the selection is changed.
*/
import java.awt.Rectangle;

import ij.IJ;
import ij.ImagePlus;
import ij.gui.GenericDialog;
import ij.plugin.filter.PlugInFilter;
import ij.process.ByteProcessor;
import ij.process.ImageProcessor;

public class GPU_Filter implements PlugInFilter {

	/* The last values of the dialogs */
	private static double sigma = 2, radius = 2, weight = 0.6, threshold = 50;
	private static boolean bright = true, lightBackground = false, dontSubtract = false, normalize = true;
	private static int segments = 12, kuwaharaRadius = 3, iterations = 20;
	private static double sigmaSpatial = 3, sigmaRange = 30, kappa = 20, lambda = 0.2;
	private static boolean exponential = true;
	private static boolean equalize = true;
	private static double addValue = 25, mulValue = 1.25, minValue = 0, maxValue = 255, gammaValue = 0.5;
	private static String formula = "255 - v";
	private static String kernelText = "-1 -1 -1 -1 -1\n-1 -1 -1 -1 -1\n-1 -1 24 -1 -1\n-1 -1 -1 -1 -1\n-1 -1 -1 -1 -1";

	private String op;
	private double value;
	private GPU gpu;
	private long nanos;
	private int slices;

	public int setup(String arg, ImagePlus imp) {

		if(arg.equals("final")) {
			IJ.showStatus(op + " on the GPU: " + String.format("%.1f", nanos / 1e6) + " ms (" + slices + " slice(s), " + gpu.getName() + ")");
			return DONE;
		}
		op = arg;
		if(imp == null) {
			IJ.noImage();
			return DONE;
		}
		try {
			gpu = GPU.get();
		} catch(GPUException e) {
			IJ.error("GPU", "No GPU:\n" + e.getMessage());
			return DONE;
		}
		if(!dialog(imp))
			return DONE;
		int flags = DOES_ALL | SUPPORTS_MASKING | FINAL_PROCESSING;
		if(op.equals("reciprocal"))
			flags = DOES_32 | SUPPORTS_MASKING | FINAL_PROCESSING;
		return IJ.setupDialog(imp, flags);
	}

	/* The dialog of the operation (none for operations without parameters) */
	private boolean dialog(ImagePlus imp) {

		GenericDialog gd = new GenericDialog("GPU " + title());
		switch(op) {
			case "gaussian", "unsharp" -> gd.addNumericField("Sigma (radius)", sigma, 2, 6, "pixels");
			case "mean", "minimum", "maximum", "median", "variance", "outliers", "open", "close", "tophat" ->
				gd.addNumericField("Radius", radius, 1, 6, "pixels");
			case "add", "subtract" -> gd.addNumericField("Value", addValue, 2);
			case "multiply", "divide" -> gd.addNumericField("Value", mulValue, 3);
			case "min" -> gd.addNumericField("Value", minValue, 2);
			case "max" -> gd.addNumericField("Value", maxValue, 2);
			case "gamma" -> gd.addNumericField("Value (0.05 - 5)", gammaValue, 2);
			case "formula" -> {
				gd.addStringField("Formula", formula, 30);
				gd.addMessage("OpenCL C: v the value; x, y, width, height. E.g. v * 1.5f, sqrt(v) * 16, v > 128 ? 255 : 0");
			}
			case "convolve" -> {
				gd.addTextAreas(kernelText, null, 8, 30);
				gd.addCheckbox("Normalize kernel", normalize);
			}
			case "kuwahara" -> {
				gd.addNumericField("Radius", kuwaharaRadius, 0, 6, "pixels");
				gd.addMessage("The mean of the quarter of the (2 r + 1)^2 window with the smallest variance");
			}
			case "bilateral" -> {
				gd.addNumericField("Spatial sigma", sigmaSpatial, 2, 6, "pixels");
				gd.addNumericField("Range sigma", sigmaRange, 2, 6, "gray values");
			}
			case "diffusion" -> {
				gd.addNumericField("Iterations", iterations, 0);
				gd.addNumericField("Kappa (edge threshold)", kappa, 2, 6, "gray values");
				gd.addNumericField("Lambda (time step, max 0.25)", lambda, 3);
				gd.addChoice("Conduction", new String[] {"Exponential (sharp edges)", "Quadratic (wide regions)"},
						exponential ? "Exponential (sharp edges)" : "Quadratic (wide regions)");
			}
			default -> {
				return true; // no parameters
			}
		}
		switch(op) {
			case "unsharp" -> gd.addNumericField("Mask weight (0.1 - 0.9)", weight, 2);
			case "polish" -> {
				gd.addMessage("Subtracts the median of each column, then the local median of each row\n(segments along the row) in the selection (its bounding rectangle).");
				gd.addNumericField("Segments along the rows", segments, 0);
				gd.addCheckbox("Equalize noisy columns", equalize);
			}
			case "outliers" -> {
				gd.addNumericField("Threshold", threshold, 1);
				gd.addChoice("Which outliers", new String[] {"Bright", "Dark"}, bright ? "Bright" : "Dark");
			}
			case "tophat" -> {
				gd.addCheckbox("Light background", lightBackground);
				gd.addCheckbox("Don't subtract (grayscale open)", dontSubtract);
			}
			default -> {
			}
		}
		gd.addMessage("GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return false;
		switch(op) {
			case "gaussian", "unsharp" -> sigma = gd.getNextNumber();
			case "mean", "minimum", "maximum", "median", "variance", "outliers", "open", "close", "tophat" -> radius = gd.getNextNumber();
			case "add", "subtract" -> value = addValue = gd.getNextNumber();
			case "multiply", "divide" -> value = mulValue = gd.getNextNumber();
			case "min" -> value = minValue = gd.getNextNumber();
			case "max" -> value = maxValue = gd.getNextNumber();
			case "gamma" -> value = gammaValue = gd.getNextNumber();
			case "formula" -> formula = gd.getNextString();
			case "convolve" -> {
				kernelText = gd.getNextText();
				normalize = gd.getNextBoolean();
			}
			case "kuwahara" -> kuwaharaRadius = (int)Math.max(1, gd.getNextNumber());
			case "bilateral" -> {
				sigmaSpatial = gd.getNextNumber();
				sigmaRange = gd.getNextNumber();
			}
			case "diffusion" -> {
				iterations = (int)Math.max(1, gd.getNextNumber());
				kappa = gd.getNextNumber();
				lambda = gd.getNextNumber();
				exponential = gd.getNextChoiceIndex() == 0;
			}
			default -> {
			}
		}
		switch(op) {
			case "unsharp" -> weight = gd.getNextNumber();
			case "polish" -> {
				segments = (int)Math.max(1, gd.getNextNumber());
				equalize = gd.getNextBoolean();
			}
			case "outliers" -> {
				threshold = gd.getNextNumber();
				bright = gd.getNextChoice().equals("Bright");
			}
			case "tophat" -> {
				lightBackground = gd.getNextBoolean();
				dontSubtract = gd.getNextBoolean();
			}
			default -> {
			}
		}
		if(gd.invalidNumber()) {
			IJ.error("GPU", "Invalid number");
			return false;
		}
		if(op.equals("gamma") && (value < 0.05 || value > 5)) {
			IJ.error("GPU", "Gamma must be between 0.05 and 5");
			return false;
		}
		return true;
	}

	private String title() {

		return switch(op) {
			case "gaussian" -> "Gaussian Blur";
			case "unsharp" -> "Unsharp Mask";
			case "findedges" -> "Find Edges";
			case "outliers" -> "Remove Outliers";
			case "tophat" -> "Top Hat";
			case "polish" -> "Median Polish";
			case "bilateral" -> "Bilateral Filter";
			case "diffusion" -> "Anisotropic Diffusion";
			case "sqrt" -> "Square Root";
			default -> Character.toUpperCase(op.charAt(0)) + op.substring(1);
		};
	}

	public void run(ImageProcessor ip) {

		Rectangle r = ip.getRoi();
		if(op.equals("polish")) { // works on the rectangle itself
			long t = System.nanoTime();
			try {
				gpu.medianPolish(ip, r, segments, equalize);
			} catch(GPUException e) {
				IJ.error("GPU", e.getMessage());
				return;
			}
			nanos += System.nanoTime() - t;
			slices++;
			ip.resetMinAndMax();
			return;
		}
		boolean whole = r.width == ip.getWidth() && r.height == ip.getHeight();
		/* With a selection: the whole image computed (a copy), then the selection inserted */
		ImageProcessor target = whole ? ip : ip.duplicate();
		long t = System.nanoTime();
		try {
			apply(target);
		} catch(GPUException e) {
			IJ.error("GPU", e.getMessage());
			return;
		}
		nanos += System.nanoTime() - t;
		slices++;
		if(!whole) {
			target.setRoi(r);
			ip.insert(target.crop(), r.x, r.y);
		}
		if(!(ip instanceof ByteProcessor) && isMath())
			ip.resetMinAndMax();
	}

	private boolean isMath() {

		return java.util.Arrays.asList(GPU.MATH).contains(op) || op.equals("formula");
	}

	private void apply(ImageProcessor ip) {

		switch(op) {
			case "gaussian" -> gpu.gaussianBlur(ip, sigma);
			case "mean" -> gpu.mean(ip, radius);
			case "minimum" -> gpu.minimum(ip, radius);
			case "maximum" -> gpu.maximum(ip, radius);
			case "median" -> gpu.median(ip, radius);
			case "variance" -> gpu.variance(ip, radius);
			case "unsharp" -> gpu.unsharpMask(ip, sigma, weight);
			case "convolve" -> {
				float[] k = GPU.parseKernel(kernelText);
				int kh = kernelText.trim().split("\\s*\\n\\s*").length, kw = k.length / kh;
				if(kw * kh != k.length || kw % 2 == 0 || kh % 2 == 0)
					throw new GPUException("The kernel needs an odd number of rows and columns of the same length");
				gpu.convolve(ip, k, kw, kh, normalize);
			}
			case "smooth" -> gpu.smooth(ip);
			case "sharpen" -> gpu.sharpen(ip);
			case "findedges" -> gpu.findEdges(ip);
			case "despeckle" -> gpu.despeckle(ip);
			case "outliers" -> gpu.removeOutliers(ip, radius, threshold, bright);
			case "open" -> gpu.open(ip, radius);
			case "close" -> gpu.close(ip, radius);
			case "tophat" -> gpu.topHat(ip, radius, lightBackground, dontSubtract);
			case "formula" -> gpu.map(ip, formula);
			case "kuwahara" -> gpu.kuwahara(ip, kuwaharaRadius);
			case "bilateral" -> gpu.bilateral(ip, sigmaSpatial, sigmaRange);
			case "diffusion" -> gpu.anisotropicDiffusion(ip, iterations, kappa, lambda, exponential);
			default -> gpu.math(ip, op, value);
		}
	}
}
