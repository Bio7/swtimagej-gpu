package ijgpu;

/* The Game of Life on the GPU (Plugins > GPU > Game of Life) with the class GPU (OpenCL with
   the Foreign Function & Memory API of Java). A grid of 10000 x 10000 cells (100 million) on a torus.

   The GPU in three steps:
     1. GPU.get() and gpu.buffer(pixels): the grid in the memory of the GPU (two buffers:
        this generation and the next one, which swap their roles after each step)
     2. gpu.kernel(source, "life"): a small C function which runs once for EACH cell at the same time
     3. kernel.run2D(width, height, arguments...) and buffer.read(pixels): the result into the image

   The rules (J. H. Conway): a dead cell with 3 living neighbors is born, a living cell with 2 or 3
   living neighbors survives, all other cells die or stay dead.

   Press Esc or close the image to stop.
*/
import ij.IJ;
import ij.ImagePlus;
import ij.gui.ImageCanvas;
import ij.plugin.PlugIn;
import ij.process.ByteProcessor;
import java.util.SplittableRandom;
import java.util.stream.IntStream;

public class GameOfLife_GPU implements PlugIn {

    int WIDTH = 10000, HEIGHT = 10000, n = 10000; // the grid and the number of generations
    double DENSITY = 0.3;                          // the part of the living cells at the start

    /* One call for each cell (x, y): 0 dead, 255 alive (white) */
    static final String KERNEL =
          "__kernel void life(__global const uchar *in, __global uchar *out, int w, int h) {\n"
        + "    int x = get_global_id(0), y = get_global_id(1);\n"
        + "    int l = (x + w - 1) % w, r = (x + 1) % w, u = (y + h - 1) % h, d = (y + 1) % h; /* torus */\n"
        + "    int n = (in[u * w + l] != 0) + (in[u * w + x] != 0) + (in[u * w + r] != 0)\n"
        + "          + (in[y * w + l] != 0)                          + (in[y * w + r] != 0)\n"
        + "          + (in[d * w + l] != 0) + (in[d * w + x] != 0) + (in[d * w + r] != 0);\n"
        + "    uchar alive = in[y * w + x] != 0;\n"
        + "    out[y * w + x] = (n == 3 || (alive && n == 2)) ? 255 : 0;\n"
        + "}\n";

    public void run(String arg) {
        GPU gpu;
        try {
            gpu = GPU.get();
        } catch (GPUException e) {
            IJ.error("Game of Life (GPU)", e.getMessage());
            return;
        }

        /* A random start in an 8-bit image */
        ByteProcessor ip = new ByteProcessor(WIDTH, HEIGHT);
        byte[] pixels = (byte[]) ip.getPixels();
        fillRandom(pixels, WIDTH, HEIGHT, DENSITY);
        ImagePlus imp = new ImagePlus("Game of Life (GPU) " + WIDTH + " x " + HEIGHT, ip);

        /* The viewport of SWTImageJ: only the visible region is drawn (a preference: restored at
           the end). ImageJ with AWT has no viewport: then NaN, nothing changes. */
        double viewportBefore = viewport(Double.NaN);
        viewport(4);
        imp.show();

        /* 1. Two buffers on the GPU, 2. the kernel */
        GPUBuffer current = gpu.buffer(pixels);
        GPUBuffer next = gpu.buffer((long) WIDTH * HEIGHT);
        GPUKernel life = gpu.kernel(KERNEL, "life");
        try {
            long start = System.nanoTime();
            for (int it = 1; it <= n; it++) {
                if (IJ.escapePressed() || imp.getWindow() == null) break;

                /* 3. One generation for all cells, then the buffers swap */
                life.run2D(WIDTH, HEIGHT, current, next, WIDTH, HEIGHT);
                GPUBuffer swap = current;
                current = next;
                next = swap;

                current.read(pixels); // waits for the GPU, the generation into the image
                imp.updateAndDraw();
                double seconds = (System.nanoTime() - start) / 1e9;
                IJ.showStatus("Generation " + it + " | " + String.format("%.1f", it / seconds) + " generations/s | " + gpu.getName());
            }
        } catch (GPUException e) {
            IJ.error("Game of Life (GPU)", e.getMessage());
        } finally {
            current.close(); // frees the memory of the GPU
            next.close();
            viewport(viewportBefore);
        }
    }

    /* Sets the viewport megapixels of SWTImageJ (not NaN): the value before, NaN without a viewport */
    private static double viewport(double megapixels) {
        try {
            double before = (double) ImageCanvas.class.getMethod("getViewportMegapixels").invoke(null);
            if (!Double.isNaN(megapixels)) ImageCanvas.class.getMethod("setViewportMegapixels", double.class).invoke(null, megapixels);
            return before;
        } catch (ReflectiveOperationException e) {
            return Double.NaN;
        }
    }

    /** Living cells with the given density, the rows in parallel (one random generator per row). */
    static void fillRandom(byte[] pixels, int width, int height, double density) {
        long seed = new SplittableRandom().nextLong();
        IntStream.range(0, height).parallel().forEach(y -> {
            SplittableRandom random = new SplittableRandom(mix(seed + y * 0x9E3779B97F4A7C15L));
            int offset = y * width;
            for (int x = 0; x < width; x++) pixels[offset + x] = random.nextDouble() < density ? (byte) 255 : 0;
        });
    }

    /** SplitMix64 finalizer: spreads the row seeds over the whole range. */
    static long mix(long z) {
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }
}
