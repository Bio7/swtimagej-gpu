package ijgpu;

/* Plugins > GPU > GPU Find Maxima: Process > Find Maxima of ImageJ with the GPU (the same maxima). The
   dialog has the fields of ImageJ: the same macro options, e.g.
   run("GPU Find Maxima...", "prominence=10 strict exclude output=Count"). Segmented Particles (a
   watershed on the CPU) uses the Find Maxima of ImageJ.
*/
import java.awt.Polygon;

import ij.IJ;
import ij.ImagePlus;
import ij.ImageStack;
import ij.Macro;
import ij.Prefs;
import ij.WindowManager;
import ij.gui.GenericDialog;
import ij.gui.PointRoi;
import ij.gui.Roi;
import ij.measure.Calibration;
import ij.measure.Measurements;
import ij.measure.ResultsTable;
import ij.plugin.filter.Analyzer;
import ij.plugin.filter.MaximumFinder;
import ij.plugin.filter.PlugInFilter;
import ij.process.ByteProcessor;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;

public class GPU_Maxima implements PlugInFilter {

	private static final String[] OUTPUTS = {"Single Points", "Maxima Within Tolerance", "Segmented Particles", "Point Selection", "List",
			"Count"};
	private static double prominence = 10;
	private static boolean strict, excludeOnEdges, useMinThreshold, lightBackground;
	private static int outputType = Maxima.POINT_SELECTION;

	private ImagePlus imp;
	private GPU gpu;

	public int setup(String arg, ImagePlus imp) {

		if(imp == null) {
			IJ.noImage();
			return DONE;
		}
		this.imp = imp;
		try {
			gpu = GPU.get();
		} catch(GPUException e) {
			IJ.error("GPU", "No GPU:\n" + e.getMessage());
			return DONE;
		}
		ImageProcessor ip = imp.getProcessor();
		ip.resetBinaryThreshold();
		boolean thresholded = ip.isThreshold();
		String options = Macro.getOptions();
		if(options != null && options.contains("noise="))
			Macro.setOptions(options.replaceAll("noise=", "prominence="));
		GenericDialog gd = new GenericDialog("GPU Find Maxima");
		String unit = imp.getCalibration().getValueUnit();
		int digits = ip instanceof FloatProcessor || !unit.equals("Gray Value") ? 2 : 0;
		gd.addNumericField("Prominence >", prominence, digits, 6, unit.equals("Gray Value") ? null : unit);
		gd.addCheckbox("Strict", strict);
		gd.addCheckbox("Exclude edge maxima", excludeOnEdges);
		if(thresholded)
			gd.addCheckbox("Above lower threshold", useMinThreshold);
		gd.addCheckbox("Light background", lightBackground);
		gd.addChoice("Output type:", OUTPUTS, OUTPUTS[outputType]);
		gd.addMessage("GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return DONE;
		prominence = Math.max(0, gd.getNextNumber());
		strict = gd.getNextBoolean();
		excludeOnEdges = gd.getNextBoolean();
		useMinThreshold = thresholded && gd.getNextBoolean();
		lightBackground = gd.getNextBoolean();
		outputType = gd.getNextChoiceIndex();
		if(gd.invalidNumber()) {
			IJ.error("GPU", "Invalid number");
			return DONE;
		}
		boolean invert = imp.isInvertedLut() != lightBackground;
		if(useMinThreshold && invert) {
			IJ.error("GPU Find Maxima", "\"Above Lower Threshold\" option cannot be used\nwhen finding minima (image with light background\n"
					+ "or image with dark background and inverting LUT).");
			useMinThreshold = false;
		}
		return DOES_ALL | NO_CHANGES | NO_UNDO;
	}

	public void run(ImageProcessor ip) {

		Roi roi = imp.getRoi();
		if(outputType == Maxima.POINT_SELECTION)
			imp.saveRoi();
		if(roi != null && (!roi.isArea() || outputType == Maxima.SEGMENTED)) {
			imp.deleteRoi();
			roi = null;
		}
		double threshold = useMinThreshold ? ip.getMinThreshold() : ImageProcessor.NO_THRESHOLD;
		if(imp.isInvertedLut() != lightBackground) { // minima: the maxima of the inverted image
			threshold = ImageProcessor.NO_THRESHOLD;
			float[] cTable = ip.getCalibrationTable();
			ip = ip.duplicate();
			if(cTable == null)
				ip.invert();
			else {
				float[] inverted = new float[cTable.length];
				for(int i = cTable.length - 1; i >= 0; i--)
					inverted[i] = -cTable[i];
				ip.setCalibrationTable(inverted);
			}
			ip.setRoi(roi);
		}
		long t = System.nanoTime();
		ByteProcessor out;
		Polygon points = null;
		String how;
		if(outputType == Maxima.SEGMENTED) {
			out = new MaximumFinder().findMaxima(ip, prominence, strict, threshold, outputType, excludeOnEdges, false);
			how = "ImageJ (segmented)";
		} else {
			Maxima.Result result;
			try {
				result = new Maxima(gpu).find(ip, prominence, strict, threshold, outputType, excludeOnEdges, roi);
			} catch(GPUException e) {
				IJ.error("GPU", e.getMessage());
				return;
			}
			out = result.image();
			points = result.points();
			how = "GPU: " + result.candidates() + " local maxima, " + result.analyzed() + " analyzed";
		}
		IJ.showStatus("Find Maxima " + String.format("%.1f", (System.nanoTime() - t) / 1e6) + " ms (" + how + ")");
		if(points != null) {
			show(points, roi);
			return;
		}
		if(out == null)
			return;
		if(!Prefs.blackBackground)
			out.invertLut();
		String name = imp.getTitle();
		if(imp.getNSlices() > 1)
			name += "(" + imp.getCurrentSlice() + ")";
		name += outputType == Maxima.SEGMENTED ? " Segmented" : " Maxima";
		if(WindowManager.getImage(name) != null)
			name = WindowManager.getUniqueName(name);
		ImagePlus maxImp = new ImagePlus(name, out);
		Calibration cal = imp.getCalibration().copy();
		cal.disableDensityCalibration();
		maxImp.setCalibration(cal);
		maxImp.show();
	}

	/* Point Selection, List or Count as ImageJ */
	private void show(Polygon points, Roi roi) {

		int n = points.npoints;
		if(outputType == Maxima.POINT_SELECTION) {
			if(n > 0) {
				PointRoi p = new PointRoi(points);
				if(n < 15 && p.getSize() < 3)
					p.setSize(3);
				if(n == 1)
					p.setSize(4);
				imp.setRoi(p);
			}
		} else if(outputType == Maxima.LIST) {
			Analyzer.resetCounter();
			ResultsTable rt = ResultsTable.getResultsTable();
			for(int i = 0; i < n; i++) {
				rt.incrementCounter();
				rt.addValue("X", points.xpoints[i]);
				rt.addValue("Y", points.ypoints[i]);
			}
			rt.show("Results");
		} else {
			ResultsTable rt = ResultsTable.getResultsTable();
			if(!IJ.isResultsWindow())
				rt = new ResultsTable();
			rt.incrementCounter();
			rt.setValue("Count", rt.size() - 1, n);
			if((Analyzer.getMeasurements() & Measurements.LABELS) != 0) {
				String s = imp.getTitle();
				String roiName = roi != null ? roi.getName() : null;
				if(roiName != null)
					s += ":" + roiName;
				if(imp.getStackSize() > 1) {
					ImageStack stack = imp.getStack();
					String label = stack.getShortSliceLabel(imp.getCurrentSlice());
					String colon = s.equals("") ? "" : ":";
					s += colon + (label != null && !label.equals("") ? label : String.valueOf(imp.getCurrentSlice()));
				}
				rt.setLabel(s, rt.size() - 1);
			}
			rt.show("Results");
		}
	}
}
