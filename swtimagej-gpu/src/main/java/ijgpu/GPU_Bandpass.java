package ijgpu;

/* Plugins > GPU > FFT > GPU Bandpass Filter: Process > FFT > Bandpass Filter of ImageJ with the FFT on the
   GPU (the same filter, padding and scaling). The dialog has the fields of ImageJ: the same macro
   options, e.g. run("GPU Bandpass Filter...", "filter_large=40 filter_small=3 suppress=None
   tolerance=5 autoscale saturate").
*/
import ij.IJ;
import ij.ImagePlus;
import ij.gui.GenericDialog;
import ij.plugin.filter.PlugInFilter;
import ij.process.FHT;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;

public class GPU_Bandpass implements PlugInFilter {

	private static final String[] CHOICES = {"None", "Horizontal", "Vertical"};
	private static double filterLarge = 40, filterSmall = 3, tolerance = 5;
	private static int stripes;
	private static boolean autoscale = true, saturate = true, displayFilter, processStack;

	private GPU gpu;
	private int slice;
	private long nanos;

	public int setup(String arg, ImagePlus imp) {

		if(arg.equals("final")) {
			IJ.showStatus("Bandpass Filter on the GPU: " + String.format("%.1f", nanos / 1e6) + " ms (" + slice + " slice(s), " + gpu.getName()
					+ ")");
			return DONE;
		}
		if(imp == null) {
			IJ.noImage();
			return DONE;
		}
		if(imp.getProperty("FHT") != null) {
			IJ.error("GPU Bandpass Filter", "Spatial domain image required");
			return DONE;
		}
		try {
			gpu = GPU.get();
		} catch(GPUException e) {
			IJ.error("GPU", "No GPU:\n" + e.getMessage());
			return DONE;
		}
		int stackSize = imp.getStackSize();
		if(imp.getCompositeMode() == IJ.COMPOSITE)
			processStack = true;
		GenericDialog gd = new GenericDialog("GPU FFT Bandpass Filter");
		gd.addNumericField("Filter_large structures down to", filterLarge, 0, 4, "pixels");
		gd.addNumericField("Filter_small structures up to", filterSmall, 0, 4, "pixels");
		gd.addChoice("Suppress stripes:", CHOICES, CHOICES[stripes]);
		gd.addNumericField("Tolerance of direction:", tolerance, 0, 2, "%");
		gd.addCheckbox("Autoscale after filtering", autoscale);
		gd.addCheckbox("Saturate image when autoscaling", saturate);
		gd.addCheckbox("Display filter", displayFilter);
		if(stackSize > 1)
			gd.addCheckbox("Process entire stack", processStack);
		gd.addMessage("GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return DONE;
		filterLarge = gd.getNextNumber();
		filterSmall = gd.getNextNumber();
		stripes = gd.getNextChoiceIndex();
		tolerance = gd.getNextNumber();
		autoscale = gd.getNextBoolean();
		saturate = gd.getNextBoolean();
		displayFilter = gd.getNextBoolean();
		if(stackSize > 1)
			processStack = gd.getNextBoolean();
		if(gd.invalidNumber()) {
			IJ.error("GPU", "Invalid number");
			return DONE;
		}
		return (processStack ? DOES_ALL | DOES_STACKS : DOES_ALL) | FINAL_PROCESSING;
	}

	public void run(ImageProcessor ip) {

		slice++;
		ip.snapshot();
		long t = System.nanoTime();
		float[] filter;
		try {
			filter = new Fourier(gpu).bandpass(ip, filterLarge, filterSmall, stripes, tolerance, autoscale, saturate, displayFilter && slice == 1);
		} catch(GPUException e) {
			IJ.error("GPU", e.getMessage());
			return;
		}
		nanos += System.nanoTime() - t;
		if(filter != null) {
			int n = (int)Math.round(Math.sqrt(filter.length));
			FHT f = new FHT(new FloatProcessor(n, n, filter, null));
			f.swapQuadrants();
			new ImagePlus("Filter", f).show();
		}
	}
}
