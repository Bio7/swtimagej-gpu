# Building GPU_Plugins.jar

Requirements: a JDK 22 or later and Maven.

1. Put the SWTImageJ bundle jar into `lib/org.eclipse.swt.imagej.jar` (see `lib/README.txt`),
   or pass its location with `-Dswtimagej.jar=/path/to/org.eclipse.swt.imagej_x.y.z.jar`.
2. Build:

       mvn package

   The jar is `target/GPU_Plugins.jar`. To copy it into SWTImageJ at the same time:

       mvn package -Dswtimagej.plugins=/path/to/SWTImageJ/plugins

3. Restart SWTImageJ: the plugins are in the menu Plugins > GPU (`src/main/resources/plugins.config`).

Eclipse: File > Import > Maven > Existing Maven Projects, then Run As > Maven build... with the
goal `package`.
