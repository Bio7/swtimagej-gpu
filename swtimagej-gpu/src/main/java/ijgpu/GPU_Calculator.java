package ijgpu;

/* Plugins > GPU > Image Calculator: image1 = image1 op image2 on the GPU with the rules of
   Process > Image Calculator (8-bit, 16-bit and RGB: integers, clipped; 32-bit result: both images
   as float). Stacks: each slice of image1 with the same slice of image2 (or with its only image).
*/
import ij.IJ;
import ij.ImagePlus;
import ij.ImageStack;
import ij.Undo;
import ij.WindowManager;
import ij.gui.GenericDialog;
import ij.plugin.PlugIn;
import ij.process.ImageProcessor;

public class GPU_Calculator implements PlugIn {

	private static final String[] OPERATIONS = {"Add", "Subtract", "Multiply", "Divide", "AND", "OR", "XOR", "Min", "Max",
			"Average", "Difference", "Copy"};

	/* The last values of the dialog */
	private static int operation = 0;
	private static boolean createWindow = true, floatResult = false;
	private static String title1 = "", title2 = "";

	public void run(String arg) {

		int[] ids = WindowManager.getIDList();
		if(ids == null) {
			IJ.noImage();
			return;
		}
		GPU gpu;
		try {
			gpu = GPU.get();
		} catch(GPUException e) {
			IJ.error("GPU", "No GPU:\n" + e.getMessage());
			return;
		}
		GenericDialog gd = new GenericDialog("GPU Image Calculator");
		gd.addImageChoice("Image1", title1);
		gd.addChoice("Operation", OPERATIONS, OPERATIONS[operation]);
		gd.addImageChoice("Image2", title2);
		gd.addCheckbox("Create new window", createWindow);
		gd.addCheckbox("32-bit (float) result", floatResult);
		gd.addMessage("GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		ImagePlus imp1 = gd.getNextImage();
		operation = gd.getNextChoiceIndex();
		ImagePlus imp2 = gd.getNextImage();
		createWindow = gd.getNextBoolean();
		floatResult = gd.getNextBoolean();
		title1 = imp1.getTitle();
		title2 = imp2.getTitle();
		if(imp1.getWidth() != imp2.getWidth() || imp1.getHeight() != imp2.getHeight()) {
			IJ.error("GPU", "The images need the same size");
			return;
		}
		boolean toFloat = floatResult || imp1.getBitDepth() != imp2.getBitDepth();
		if(toFloat && (imp1.getBitDepth() == 24 || imp2.getBitDepth() == 24)) {
			IJ.error("GPU", "RGB images need the same type (no 32-bit result)");
			return;
		}
		String op = GPU.CALCULATOR[operation];
		long t = System.nanoTime();
		try {
			ImageStack s1 = imp1.getStack(), s2 = imp2.getStack();
			boolean newImage = createWindow || toFloat;
			ImageStack result = new ImageStack(imp1.getWidth(), imp1.getHeight());
			if(!newImage && s1.size() == 1)
				Undo.setup(Undo.FILTER, imp1);
			for(int z = 1; z <= s1.size(); z++) {
				ImageProcessor ip1 = s1.getProcessor(z);
				ImageProcessor ip2 = s2.getProcessor(Math.min(z, s2.size()));
				if(newImage)
					ip1 = toFloat ? ip1.convertToFloat() : ip1.duplicate();
				else if(s1.size() == 1)
					ip1.snapshot();
				if(toFloat)
					ip2 = ip2.convertToFloat();
				gpu.calculate(ip1, ip2, op);
				result.addSlice(s1.getSliceLabel(z), ip1);
			}
			if(newImage) {
				ImagePlus imp = new ImagePlus("Result of " + imp1.getShortTitle(), result);
				imp.setCalibration(imp1.getCalibration());
				if(imp.getBitDepth() != 8 && imp.getBitDepth() != 24)
					imp.resetDisplayRange();
				imp.show();
			} else
				imp1.updateAndDraw();
		} catch(GPUException e) {
			IJ.error("GPU", e.getMessage());
			return;
		}
		IJ.showStatus("Image Calculator on the GPU: " + String.format("%.1f", (System.nanoTime() - t) / 1e6) + " ms (" + gpu.getName() + ")");
	}
}
