package ijgpu;

/* Plugins > GPU > Deconvolution: Richardson-Lucy deconvolution (2D slice by slice, or 3D) with a
   measured or computed point spread function, and the command which computes one. Macros:
   run("GPU PSF...", "type=Widefield numerical=1.4 refractive=1.515 emission=520 excitation=488 pixel=65 z_step=200 size=65 slices=33");
   run("GPU Richardson-Lucy Deconvolution...", "psf=PSF iterations=20 regularization=0 background=0 3d");
*/
import java.util.ArrayList;
import java.util.List;

import ij.IJ;
import ij.ImagePlus;
import ij.ImageStack;
import ij.WindowManager;
import ij.gui.GenericDialog;
import ij.measure.Calibration;
import ij.plugin.PlugIn;

public class GPU_Deconvolution implements PlugIn {

	private static final String GAUSSIAN = "Gaussian (sigmas below)";
	private static final String[] TYPES = {"Widefield", "Confocal"};
	/* The last values of the dialogs */
	private static String psfTitle = "PSF";
	private static double sigmaXY = 2, sigmaZ = 3, lambda, background;
	private static int iterations = 20;
	private static boolean volume = true, centre = true;
	private static int type;
	private static double na = 1.4, index = 1.515, emission = 520, excitation = 488;
	private static int size = 65, slices = 33;

	public void run(String arg) {

		try {
			if(arg.equals("psf"))
				psf();
			else
				deconvolve();
		} catch(GPUException e) {
			IJ.error("GPU", e.getMessage());
		} finally {
			IJ.showProgress(1);
		}
	}

	private static void psf() {

		ImagePlus imp = WindowManager.getCurrentImage();
		double pixel = 65, step = 200;
		if(imp != null) {
			Calibration cal = imp.getCalibration();
			double unit = switch(cal.getUnit()) {
				case "nm" -> 1;
				case "micron", "um", "\u00B5m", "\u03BCm" -> 1000;
				default -> 0;
			};
			if(unit > 0) {
				pixel = cal.pixelWidth * unit;
				step = cal.pixelDepth * unit;
			}
		}
		GenericDialog gd = new GenericDialog("GPU PSF");
		gd.addChoice("Type:", TYPES, TYPES[type]);
		gd.addNumericField("Numerical aperture", na, 2);
		gd.addNumericField("Refractive index (immersion)", index, 3);
		gd.addNumericField("Emission wavelength", emission, 0, 6, "nm");
		gd.addNumericField("Excitation wavelength", excitation, 0, 6, "nm (confocal)");
		gd.addNumericField("Pixel size", pixel, 1, 6, "nm");
		gd.addNumericField("Z_step", step, 1, 6, "nm");
		gd.addNumericField("Size (x and y)", size, 0, 6, "pixels");
		gd.addNumericField("Slices", slices, 0, 6, "");
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		type = gd.getNextChoiceIndex();
		na = gd.getNextNumber();
		index = gd.getNextNumber();
		emission = gd.getNextNumber();
		excitation = gd.getNextNumber();
		pixel = gd.getNextNumber();
		step = gd.getNextNumber();
		size = (int)gd.getNextNumber();
		slices = (int)gd.getNextNumber();
		if(gd.invalidNumber())
			throw new GPUException("Invalid number");
		ImagePlus psf = new ImagePlus("PSF", Deconvolution.microscope(na, index, emission, type == 1 ? excitation : 0, pixel, step, size, slices));
		psf.getCalibration().setUnit("nm");
		psf.getCalibration().pixelWidth = psf.getCalibration().pixelHeight = pixel;
		psf.getCalibration().pixelDepth = step;
		psf.setSlice(slices / 2 + 1);
		psf.resetDisplayRange();
		psf.show();
	}

	private static void deconvolve() {

		ImagePlus imp = WindowManager.getCurrentImage();
		if(imp == null) {
			IJ.noImage();
			return;
		}
		if(imp.getBitDepth() == 24)
			throw new GPUException("RGB images are not supported: split the channels first (Image > Color)");
		GPU gpu;
		try {
			gpu = GPU.get();
		} catch(GPUException e) {
			throw new GPUException("No GPU:\n" + e.getMessage());
		}
		List<String> titles = new ArrayList<>();
		titles.add(GAUSSIAN);
		int[] ids = WindowManager.getIDList();
		if(ids != null)
			for(int id : ids) {
				ImagePlus i = WindowManager.getImage(id);
				if(i != null && i != imp && i.getBitDepth() != 24)
					titles.add(i.getTitle());
			}
		boolean stack = imp.getNSlices() > 1;
		GenericDialog gd = new GenericDialog("GPU Richardson-Lucy Deconvolution");
		gd.addChoice("PSF:", titles.toArray(new String[0]), titles.contains(psfTitle) ? psfTitle : GAUSSIAN);
		gd.addNumericField("Gaussian sigma x, y", sigmaXY, 2, 6, "pixels");
		gd.addNumericField("Sigma_z", sigmaZ, 2, 6, "slices (3D)");
		gd.addNumericField("Iterations", iterations, 0);
		gd.addNumericField("Regularization (noise; 0: none)", lambda, 4);
		gd.addNumericField("Background (camera offset)", background, 1);
		gd.addCheckbox("Centre the PSF at its maximum", centre);
		if(stack)
			gd.addCheckbox("3D (off: slice by slice)", volume);
		gd.addMessage("The result is a new 32-bit image. GPU: " + gpu.getName());
		gd.showDialog();
		if(gd.wasCanceled())
			return;
		psfTitle = gd.getNextChoice();
		sigmaXY = gd.getNextNumber();
		sigmaZ = gd.getNextNumber();
		iterations = (int)gd.getNextNumber();
		lambda = gd.getNextNumber();
		background = gd.getNextNumber();
		centre = gd.getNextBoolean();
		if(stack)
			volume = gd.getNextBoolean();
		if(gd.invalidNumber() || iterations < 1 || lambda < 0)
			throw new GPUException("Invalid number");
		boolean threeD = stack && volume;
		ImageStack psf;
		if(psfTitle.equals(GAUSSIAN)) {
			if(!(sigmaXY > 0) || sigmaZ < 0)
				throw new GPUException("The sigma of the PSF must be larger than 0");
			psf = Deconvolution.gaussian(sigmaXY, sigmaXY, threeD ? sigmaZ : 0);
		} else {
			ImagePlus p = WindowManager.getImage(psfTitle);
			if(p == null)
				throw new GPUException("The image " + psfTitle + " is not open");
			psf = p.getStack();
		}
		IJ.resetEscape();
		long t = System.nanoTime();
		ImageStack result = gpu.deconvolve(imp.getStack(), volumes(imp, threeD), psf, centre, iterations, lambda, background, p -> {
			IJ.showStatus("Deconvolution " + Math.round(p * 100) + "% (Esc: cancel)");
			IJ.showProgress(p);
			return !IJ.escapePressed();
		});
		if(result == null) {
			IJ.showStatus("Deconvolution cancelled");
			return;
		}
		ImagePlus out = new ImagePlus("Deconvolved " + imp.getTitle(), result);
		out.setDimensions(imp.getNChannels(), imp.getNSlices(), imp.getNFrames());
		out.setOpenAsHyperStack(imp.isHyperStack());
		Calibration cal = imp.getCalibration().copy();
		cal.disableDensityCalibration();
		out.setCalibration(cal);
		out.setPosition(imp.getC(), imp.getZ(), imp.getT());
		out.resetDisplayRange();
		out.show();
		IJ.showStatus("Deconvolution on the GPU: " + String.format("%.1f", (System.nanoTime() - t) / 1e9) + " s (" + gpu.getName() + ")");
	}

	/* The slices of each volume (of each channel and frame), or each slice alone */
	private static int[][] volumes(ImagePlus imp, boolean threeD) {

		int nc = imp.getNChannels(), nz = imp.getNSlices(), nt = imp.getNFrames();
		if(!threeD) {
			int[][] v = new int[imp.getStackSize()][1];
			for(int i = 0; i < v.length; i++)
				v[i][0] = i + 1;
			return v;
		}
		int[][] v = new int[nc * nt][nz];
		for(int t = 0; t < nt; t++)
			for(int c = 0; c < nc; c++)
				for(int z = 0; z < nz; z++)
					v[t * nc + c][z] = imp.getStackIndex(c + 1, z + 1, t + 1);
		return v;
	}
}
