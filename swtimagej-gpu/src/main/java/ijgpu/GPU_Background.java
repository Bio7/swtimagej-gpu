package ijgpu;

/* Plugins > GPU > Background > GPU Subtract Background: Process > Subtract Background of ImageJ on the
   GPU (rolling ball or sliding paraboloid, the same results). The dialog has the fields of ImageJ:
   the same macro options, e.g. run("GPU Subtract Background...", "rolling=50 light sliding disable").
*/
import ij.IJ;
import ij.ImagePlus;
import ij.Macro;
import ij.Prefs;
import ij.gui.GenericDialog;
import ij.plugin.filter.PlugInFilter;
import ij.process.ColorProcessor;
import ij.process.FloatProcessor;
import ij.process.ImageProcessor;
import ij.process.ShortProcessor;

public class GPU_Background implements PlugInFilter {

	private static double staticRadius = 50;
	private static boolean staticLight = Prefs.get("bs.background", true), staticSeparate, staticCreate, staticParaboloid,
			staticPresmooth = true;

	private double radius;
	private boolean light, separate, create, paraboloid, presmooth;
	private GPU gpu;
	private ImagePlus imp;
	private long nanos;
	private int slices;

	public int setup(String arg, ImagePlus imp) {

		if(arg.equals("final")) {
			imp.getProcessor().resetMinAndMax();
			imp.updateAndDraw();
			IJ.showStatus("Subtract Background on the GPU: " + String.format("%.1f", nanos / 1e6) + " ms (" + slices + " slice(s), "
					+ gpu.getName() + ")");
			return DONE;
		}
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
		if(!dialog(imp))
			return DONE;
		return IJ.setupDialog(imp, DOES_ALL | FINAL_PROCESSING);
	}

	private boolean dialog(ImagePlus imp) {

		boolean rgb = imp.getProcessor() instanceof ColorProcessor;
		String options = Macro.getOptions();
		radius = staticRadius;
		light = staticLight;
		separate = staticSeparate;
		create = staticCreate;
		paraboloid = staticParaboloid;
		presmooth = staticPresmooth;
		if(options != null) { // a macro: the defaults of ImageJ
			Macro.setOptions(options.replaceAll("white", "light"));
			radius = 50;
			light = separate = create = paraboloid = false;
			presmooth = true;
		}
		GenericDialog gd = new GenericDialog("GPU Subtract Background");
		gd.addNumericField("Rolling ball radius:", radius, 1, 6, "pixels");
		gd.addCheckbox("Light background", light);
		if(rgb)
			gd.addCheckbox("Separate colors", separate);
		gd.addCheckbox("Create background (don't subtract)", create);
		gd.addCheckbox("Sliding paraboloid", paraboloid);
		gd.addCheckbox("Disable smoothing", !presmooth);
		gd.addMessage("GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return false;
		radius = gd.getNextNumber();
		light = gd.getNextBoolean();
		if(rgb)
			separate = gd.getNextBoolean();
		create = gd.getNextBoolean();
		paraboloid = gd.getNextBoolean();
		presmooth = !gd.getNextBoolean();
		if(gd.invalidNumber() || radius <= 0.0001) {
			IJ.error("GPU", "Invalid radius");
			return false;
		}
		if(options == null) {
			staticRadius = radius;
			staticLight = light;
			staticSeparate = separate;
			staticCreate = create;
			staticParaboloid = paraboloid;
			staticPresmooth = presmooth;
			Prefs.set("bs.background", light);
		}
		return true;
	}

	public void run(ImageProcessor ip) {

		long t = System.nanoTime();
		try {
			gpu.subtractBackground(ip, radius, light, create, paraboloid, presmooth, separate);
		} catch(GPUException e) {
			IJ.error("GPU", e.getMessage());
			return;
		}
		nanos += System.nanoTime() - t;
		slices++;
		if(ip instanceof FloatProcessor || ip instanceof ShortProcessor)
			ip.resetMinAndMax();
	}
}
