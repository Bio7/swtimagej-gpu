package ijgpu;

import java.io.IOException;
import java.net.URL;
import java.net.URLClassLoader;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

/**
 * Starts {@link CompareWithImageJ} with SWTImageJ and the bundles it needs (SWT, Eclipse), without
 * Eclipse: the arguments are jars, class folders and folders with jars, e.g. the bundles which the
 * Tycho build of SWTImageJ downloads (~/.m2/repository/p2/osgi/bundle). Of each bundle the newest
 * version is used, of SWT only the fragment of this system.
 *
 * <pre>
 * java --enable-native-access=ALL-UNNAMED -cp target/test-classes ijgpu.ImageJLauncher \
 *     target/classes target/test-classes lib/org.eclipse.swt.imagej.jar ~/.m2/repository/p2/osgi/bundle
 * </pre>
 *
 * (macOS: also -XstartOnFirstThread; Linux without a display: xvfb-run.)
 */
public class ImageJLauncher {

	public static void main(String[] args) throws Exception {

		String swt = swtFragment();
		List<URL> urls = new ArrayList<>();
		Map<String, Path> bundles = new LinkedHashMap<>(); // the newest jar of each bundle
		for(String arg : args) {
			Path path = Path.of(arg);
			if(Files.isDirectory(path) && !hasClasses(path)) {
				try (Stream<Path> files = Files.walk(path)) {
					files.filter(f -> f.toString().endsWith(".jar")).forEach(f -> {
						String id = bundleId(f);
						if(id.endsWith(".source") || id.startsWith("com.eco.") || id.equals("org.eclipse.swt.imagej"))
							return;
						if(id.startsWith("org.eclipse.swt.") && !id.equals(swt))
							return; // the SWT of other systems
						bundles.merge(id, f, (a, b) -> VERSIONS.compare(a, b) >= 0 ? a : b);
					});
				}
			} else
				urls.add(path.toUri().toURL());
		}
		for(Path jar : bundles.values()) {
			urls.add(jar.toUri().toURL());
		}
		System.out.println("Classpath: " + urls.size() + " entries, SWT: " + (bundles.containsKey(swt) ? bundles.get(swt).getFileName() : "NOT FOUND (" + swt + ")"));
		/* Not the class path of this launcher: the classes come from the loader (with ImageJ) */
		ClassLoader loader = new URLClassLoader(urls.toArray(URL[]::new), ClassLoader.getPlatformClassLoader());
		Thread.currentThread().setContextClassLoader(loader);
		loader.loadClass("ijgpu.CompareWithImageJ").getMethod("main", String[].class).invoke(null, (Object)new String[0]);
	}

	/* The SWT fragment of this system, e.g. org.eclipse.swt.gtk.linux.x86_64 */
	private static String swtFragment() {

		String os = System.getProperty("os.name").toLowerCase(), arch = System.getProperty("os.arch").toLowerCase();
		String a = arch.equals("amd64") || arch.equals("x86_64") ? "x86_64" : "aarch64";
		if(os.contains("win"))
			return "org.eclipse.swt.win32.win32." + a;
		if(os.contains("mac"))
			return "org.eclipse.swt.cocoa.macosx." + a;
		return "org.eclipse.swt.gtk.linux." + a;
	}

	/* A class folder (else a folder with jars) */
	private static boolean hasClasses(Path dir) throws IOException {

		try (Stream<Path> files = Files.walk(dir)) {
			return files.noneMatch(f -> f.toString().endsWith(".jar"));
		}
	}

	/* p2 cache: .../bundle/<id>/<version>/<id>-<version>.jar; else the file name up to the version */
	private static String bundleId(Path jar) {

		Path version = jar.getParent(), id = version == null ? null : version.getParent();
		if(id != null && id.getParent() != null && id.getParent().getFileName().toString().equals("bundle"))
			return id.getFileName().toString();
		String name = jar.getFileName().toString().replaceAll("\\.jar$", "");
		return name.replaceAll("[_-]\\d.*$", "");
	}

	/* Newer versions last: the numbers compared as numbers */
	private static final Comparator<Path> VERSIONS = (a, b) -> {
		String[] x = a.getFileName().toString().split("[^0-9]+"), y = b.getFileName().toString().split("[^0-9]+");
		for(int i = 0; i < Math.min(x.length, y.length); i++) {
			if(x[i].isEmpty() || y[i].isEmpty())
				continue;
			int c = x[i].length() > 9 || y[i].length() > 9 ? x[i].compareTo(y[i]) : Integer.compare(Integer.parseInt(x[i]), Integer.parseInt(y[i]));
			if(c != 0)
				return c;
		}
		return Integer.compare(x.length, y.length);
	};
}
