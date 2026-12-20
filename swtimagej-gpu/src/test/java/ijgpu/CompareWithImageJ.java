package ijgpu;

/*
 * Compares the GPU operations with ImageJ (all operations, 8-bit, 16-bit, 32-bit and RGB images and
 * stacks): once normally, once with tiny limits which split the work into many kernel runs and
 * stack parts. Exit code 1 if a result differs by more than 1 (8-bit, 16-bit, RGB) or 0.01 (32-bit).
 * Started by ImageJLauncher (the SWT display on the main thread).
 */
import ij.*;
import ij.process.*;
import ij.plugin.*;
import ij.plugin.filter.*;
import java.util.*;
import org.eclipse.swt.widgets.Display;

public class CompareWithImageJ {
  static int depth = 21;

  public static void main(String[] args) throws Exception {
    Display display = new Display();
    Class.forName("ij.IJ"); // ImageJ initialized on the thread of the display
    int[] code = {-1};
    Thread test = new Thread(() -> {
      try {
        System.out.println("Devices: " + GPU.devices() + "\nIn use: " + GPU.get() + " (" + GPU.get().getAPI() + ")");
        compare("normal");
        GPU.maxWork = 1_000_000;
        GPU.maxStackBuffer = 1_200_000;
        depth = 60;
        compare("in parts (maxWork 1e6, stack buffers 1.2 MB, 60 slices)");
        code[0] = bad.isEmpty() ? 0 : 1;
      } catch(Throwable e) {
        e.printStackTrace();
        code[0] = 2;
      }
      display.wake();
    });
    test.start();
    while(code[0] < 0) {
      if(!display.readAndDispatch())
        display.sleep();
    }
    System.out.println(code[0] == 0 ? "PASSED" : "FAILED");
    System.exit(code[0]);
  }

  interface Op { void run(ImageProcessor ip); }
  static double diff(ImageProcessor a, ImageProcessor b){ double m=0;
    if(a instanceof ColorProcessor){ int[] p=(int[])a.getPixels(), q=(int[])b.getPixels(); for(int i=0;i<p.length;i++) for(int s=0;s<24;s+=8) m=Math.max(m,Math.abs(((p[i]>>s)&255)-((q[i]>>s)&255))); return m; }
    for(int i=0;i<a.getPixelCount();i++){ float x=a.getf(i), y=b.getf(i); if(Float.isNaN(x)&&Float.isNaN(y)) continue; if(Float.isInfinite(x)&&x==y) continue; m=Math.max(m, Float.isNaN(x)||Float.isNaN(y)?1e9:Math.abs(x-y)/(Math.abs(x)>1000?Math.abs(x)/1000:1)); } return m; }
  static ImageProcessor[] imgs; static String[] names={"8-bit","16-bit","32-bit","RGB"};
  static List<String> bad=new ArrayList<>();
  static void t(String name, Op cpu, Op gpu, boolean... skip){
    StringBuilder sb=new StringBuilder(String.format("%-26s",name));
    for(int k=0;k<4;k++){ if(skip.length>k&&skip[k]){ sb.append(String.format("%10s","-")); continue; }
      ImageProcessor a=imgs[k].duplicate(), b=imgs[k].duplicate(); a.setMinAndMax(imgs[k].getMin(),imgs[k].getMax()); b.setMinAndMax(imgs[k].getMin(),imgs[k].getMax());
      String r; try{ cpu.run(a); gpu.run(b); double d=diff(a,b); r=d==0?"0":String.format(k==2?"%.4g":"%.0f",d); if((k!=2&&d>1)||(k==2&&d>0.01)) bad.add(name+" "+names[k]+" "+r);}catch(Exception e){ r="ERR"; bad.add(name+" "+names[k]+": "+e); }
      sb.append(String.format("%10s",r)); }
    System.out.println(sb);
  }
  static void bandpassImageJ(ImageProcessor ip, Object[] c) {
    try {
      FFTFilter f=new FFTFilter();
      String[] names={"filterLargeDia","filterSmallDia","choiceIndex","toleranceDia","doScalingDia","saturateDia"};
      for(int i=0;i<names.length;i++){ java.lang.reflect.Field fd=FFTFilter.class.getDeclaredField(names[i]); fd.setAccessible(true); fd.set(null,c[i]); }
      java.lang.reflect.Field fi=FFTFilter.class.getDeclaredField("imp"); fi.setAccessible(true); fi.set(f,new ImagePlus("x",ip));
      java.lang.reflect.Method m=FFTFilter.class.getDeclaredMethod("filter",ImageProcessor.class); m.setAccessible(true); m.invoke(f,ip);
    } catch(Exception e){ throw new RuntimeException(e); }
  }

  interface ChannelOp { float[] run(float[] f, int w, int h); }
  static void perChannel(ImageProcessor ip, ChannelOp op){ for(int c=0;c<ip.getNChannels();c++){ FloatProcessor f=ip.toFloat(c,null); f.setPixels(op.run((float[])f.getPixels(),ip.getWidth(),ip.getHeight())); ip.setPixels(c,f);} }
  static float at(float[] f,int w,int h,int x,int y){ return f[Math.max(0,Math.min(h-1,y))*w+Math.max(0,Math.min(w-1,x))]; }
  static float[] kuwaharaRef(float[] f,int w,int h,int r){ float[] o=new float[w*h]; float n=(float)((r+1)*(r+1));
    for(int y=0;y<h;y++) for(int x=0;x<w;x++){ float bm=0, bv=0;
      for(int q=0;q<4;q++){ int x0=(q&1)!=0?x:x-r, y0=(q&2)!=0?y:y-r; float sum=0; for(int j=0;j<=r;j++) for(int i=0;i<=r;i++) sum+=at(f,w,h,x0+i,y0+j);
        float mean=sum/n, sq=0; for(int j=0;j<=r;j++) for(int i=0;i<=r;i++){ float d=at(f,w,h,x0+i,y0+j)-mean; sq+=d*d; } float v=sq/n; if(q==0||v<bv){ bv=v; bm=mean; } }
      o[y*w+x]=bm; } return o; }
  static float[] bilateralRef(float[] f,int w,int h,double ss,double sr){ int r=(int)Math.ceil(2.5*ss); float[] sp=Filters.spatial(ss,r); float rf=(float)(1/(2*sr*sr)); float[] o=new float[w*h];
    for(int y=0;y<h;y++) for(int x=0;x<w;x++){ float v=f[y*w+x], sum=0, ws=0;
      for(int dy=-r;dy<=r;dy++){ int yy=y+dy; if(yy<0||yy>=h) continue; for(int dx=-r;dx<=r;dx++){ int xx=x+dx; if(xx<0||xx>=w) continue; float u=f[yy*w+xx], d=u-v; float wt=sp[(dy+r)*(2*r+1)+dx+r]*(float)Math.exp(-d*d*rf); sum+=wt*u; ws+=wt; } }
      o[y*w+x]=sum/ws; } return o; }
  static float cond(float d,float k,boolean ex){ float g=d/k; return ex?(float)Math.exp(-g*g):1f/(1f+g*g); }
  static float[] diffusionRef(float[] f,int w,int h,int it,double kappa,double lambda,boolean ex){ float k=(float)kappa, l=(float)lambda; float[] a=f.clone(), b=new float[w*h];
    for(int n=0;n<it;n++){ for(int y=0;y<h;y++) for(int x=0;x<w;x++){ int i=y*w+x; float v=a[i], fl=0, d;
        if(y>0){ d=a[i-w]-v; fl+=cond(d,k,ex)*d; } if(y<h-1){ d=a[i+w]-v; fl+=cond(d,k,ex)*d; } if(x>0){ d=a[i-1]-v; fl+=cond(d,k,ex)*d; } if(x<w-1){ d=a[i+1]-v; fl+=cond(d,k,ex)*d; }
        b[i]=v+l*fl; } float[] t=a; a=b; b=t; } return a; }
  static ImageStack convolve3DRef(ImageStack st,float[] k,int kw,int kh,int kd,boolean norm){ int w=st.getWidth(),h=st.getHeight(),d=st.size(); double sum=0; for(float v:k) sum+=v; float scale=norm&&sum!=0?(float)(1/sum):1f;
    ImageStack out=ImageStack.create(w,h,d,st.getBitDepth()); int nc=st.getProcessor(1).getNChannels();
    for(int c=0;c<nc;c++){ float[][] in=new float[d][]; for(int z=0;z<d;z++) in[z]=(float[])st.getProcessor(z+1).toFloat(c,null).getPixels();
      for(int z=0;z<d;z++){ float[] o=new float[w*h]; for(int y=0;y<h;y++) for(int x=0;x<w;x++){ float s=0;
          for(int cz=0;cz<kd;cz++){ int zz=Math.max(0,Math.min(d-1,z+cz-kd/2)); for(int b=0;b<kh;b++){ int yy=Math.max(0,Math.min(h-1,y+b-kh/2)); for(int a=0;a<kw;a++){ int xx=Math.max(0,Math.min(w-1,x+a-kw/2)); s+=k[(cz*kh+b)*kw+a]*in[zz][yy*w+xx]; } } }
          o[y*w+x]=s*scale; } ImageProcessor p=out.getProcessor(z+1); p.setPixels(c,new FloatProcessor(w,h,o)); out.setProcessor(p,z+1); } }
    return out; }

  static void maxima(GPU g, Random rnd) {
    int S=300;
    FloatProcessor base=new FloatProcessor(S,S);
    for(int i=0;i<S*S;i++) base.setf(i,(float)(rnd.nextGaussian()*8));
    new GaussianBlur().blurGaussian(base,1.5);
    for(int k=0;k<60;k++){ int x=rnd.nextInt(S), y=rnd.nextInt(S); double a=20+rnd.nextInt(100), sg=2+rnd.nextInt(6);
      for(int yy=0;yy<S;yy++) for(int xx=0;xx<S;xx++) base.setf(xx,yy,base.getf(xx,yy)+(float)(a*Math.exp(-((xx-x)*(xx-x)+(yy-y)*(yy-y))/(2*sg*sg)))); }
    base.resetMinAndMax();
    ImageProcessor b8=base.duplicate(); b8.resetMinAndMax(); b8=b8.convertToByte(true);
    ImageProcessor b16=base.duplicate(); b16.add(40); b16.multiply(100); b16=b16.convertToShort(false);
    ImageProcessor coarse=base.duplicate(); coarse.resetMinAndMax(); coarse=coarse.convertToByte(true); coarse.multiply(0.1); // plateaus
    FloatProcessor nan=(FloatProcessor)base.duplicate(); for(int k=0;k<200;k++) nan.setf(rnd.nextInt(S*S),Float.NaN);
    ImageProcessor flat=new ByteProcessor(S,S); flat.setColor(7); flat.fill();
    ImageProcessor[] ips={b8,b16,base,coarse,nan,flat}; String[] nm={"8-bit","16-bit","32-bit","8-bit plateaus","32-bit NaN","flat"};
    int cases=0, wrong=0, points=0;
    for(int k=0;k<ips.length;k++) for(double tol: new double[]{0,1,10,40}) for(int o=0;o<8;o++){
      boolean strict=(o&1)!=0, exclude=(o&2)!=0, roi=(o&4)!=0;
      ImageProcessor ip=ips[k].duplicate(); if(roi) ip.setRoi(40,25,200,230);
      double thr = (o==5 && k<3) ? ip.getMax()*0.3+ip.getMin()*0.7 : ImageProcessor.NO_THRESHOLD;
      java.awt.Polygon a=new MaximumFinder().getMaxima(ip,tol,strict,exclude), b=g.getMaxima(ip,tol,strict,exclude);
      boolean same=a.npoints==b.npoints; for(int i=0;same&&i<a.npoints;i++) same=a.xpoints[i]==b.xpoints[i]&&a.ypoints[i]==b.ypoints[i];
      for(int type=0;type<2;type++){ ByteProcessor x=new MaximumFinder().findMaxima(ip,tol,strict,thr,type,exclude,false), y=g.findMaxima(ip,tol,strict,thr,type,exclude);
        same&=java.util.Arrays.equals((byte[])x.getPixels(),(byte[])y.getPixels()); }
      cases++; points+=a.npoints; if(!same){ wrong++; bad.add("Find Maxima "+nm[k]+" prominence "+tol+" strict "+strict+" exclude "+exclude+" roi "+roi+": ImageJ "+a.npoints+" GPU "+b.npoints); }
    }
    System.out.println("Find Maxima: "+cases+" cases ("+points+" maxima), "+wrong+" different");
  }

  static int mirror(int i, int n){ int u=Math.floorMod(i,2*n); return u<n?u:2*n-1-u; }
  /* The definition in Deconvolution.java: the padded periodic volume, all sums in double */
  static ImageStack deconvolveRef(ImageStack st, int[][] vol, ImageStack ps, int[] c, int iterations, double lam, double bg){
    int w=st.getWidth(),h=st.getHeight(),d=vol[0].length,pw=ps.getWidth(),ph=ps.getHeight(),pd=ps.size();
    int nx=Deconvolution.length(w+2*pw),ny=Deconvolution.length(h+2*ph),nz=pd==1?Deconvolution.length(d):Deconvolution.length(d+2*pd),ox=(nx-w)/2,oy=(ny-h)/2,oz=(nz-d)/2;
    double sum=0; double[] p=new double[pw*ph*pd]; for(int i=0;i<p.length;i++) sum+=p[i]=ps.getProcessor(i/(pw*ph)+1).getf(i%(pw*ph)); for(int i=0;i<p.length;i++) p[i]/=sum;
    ImageStack out=new ImageStack(w,h); for(int z=0;z<st.size();z++) out.addSlice(new FloatProcessor(w,h));
    for(int[] v: vol){ double[] data=new double[nx*ny*nz]; double max=0;
      for(int z=0;z<nz;z++) for(int y=0;y<ny;y++) for(int x=0;x<nx;x++) max=Math.max(max,data[(z*ny+y)*nx+x]=Math.max(0,st.getProcessor(v[mirror(z-oz,d)]).getf(mirror(x-ox,w),mirror(y-oy,h))-bg));
      for(int i=0;i<data.length;i++) data[i]/=max;
      double[] e=convolveRef(data,nx,ny,nz,p,pw,ph,pd,c,1);
      for(int k=0;k<iterations;k++){ double[] r=convolveRef(e,nx,ny,nz,p,pw,ph,pd,c,1); for(int i=0;i<r.length;i++) r[i]=data[i]/Math.max(r[i],1e-6); r=convolveRef(r,nx,ny,nz,p,pw,ph,pd,c,-1);
        double[] next=new double[r.length]; for(int z=0;z<nz;z++) for(int y=0;y<ny;y++) for(int x=0;x<nx;x++){ int i=(z*ny+y)*nx+x; double div=0;
          if(lam>0) div=dirRef(e,x,y,z,nx,ny,nz,0)-dirRef(e,x-1,y,z,nx,ny,nz,0)+dirRef(e,x,y,z,nx,ny,nz,1)-dirRef(e,x,y-1,z,nx,ny,nz,1)+dirRef(e,x,y,z,nx,ny,nz,2)-dirRef(e,x,y,z-1,nx,ny,nz,2);
          next[i]=Math.max(0,e[i]*r[i]/Math.max(0.1,1-lam*div)); } e=next; }
      for(int z=0;z<d;z++) for(int y=0;y<h;y++) for(int x=0;x<w;x++) out.getProcessor(v[z]).setf(x,y,(float)(e[((z+oz)*ny+y+oy)*nx+x+ox]*max)); }
    return out; }
  static double dirRef(double[] e,int x,int y,int z,int nx,int ny,int nz,int axis){ x=Math.floorMod(x,nx); y=Math.floorMod(y,ny); z=Math.floorMod(z,nz); double v=e[(z*ny+y)*nx+x];
    double[] g={e[(z*ny+y)*nx+(x+1)%nx]-v,e[(z*ny+(y+1)%ny)*nx+x]-v,e[((z+1)%nz*ny+y)*nx+x]-v}; return g[axis]/Math.sqrt(g[0]*g[0]+g[1]*g[1]+g[2]*g[2]+1e-12); }
  static double[] convolveRef(double[] a,int nx,int ny,int nz,double[] p,int pw,int ph,int pd,int[] c,int sign){ double[] r=new double[a.length];
    java.util.stream.IntStream.range(0,r.length).parallel().forEach(i->{ int x=i%nx,y=i/nx%ny,z=i/(nx*ny); double s=0; for(int k=0;k<p.length;k++){ int u=Math.floorMod(x-sign*(k%pw-c[0]),nx),v=Math.floorMod(y-sign*(k/pw%ph-c[1]),ny),t=Math.floorMod(z-sign*(k/(pw*ph)-c[2]),nz); s+=p[k]*a[(t*ny+v)*nx+u]; } r[i]=s; });
    return r; }

  static void compare(String pass) throws Exception {
    System.out.println("\n=== " + pass);
    GPU g=GPU.get(); Random rnd=new Random(3); int S=512;
    ByteProcessor bp=new ByteProcessor(S,S); ShortProcessor sp=new ShortProcessor(S,S); FloatProcessor fp=new FloatProcessor(S,S); ColorProcessor cp=new ColorProcessor(S,S);
    for(int i=0;i<S*S;i++){ double v=128+40*rnd.nextGaussian()+30*Math.sin(i%S/25.0); bp.set(i,(int)Math.max(0,Math.min(255,v))); sp.set(i,(int)Math.max(0,Math.min(65535,v*150))); fp.setf(i,(float)(v-60)); cp.set(i,rnd.nextInt(1<<24)); }
    sp.resetMinAndMax(); sp.setMinAndMax(3000, 30000); fp.resetMinAndMax();
    imgs=new ImageProcessor[]{bp,sp,fp,cp};
    System.out.printf("%-26s%10s%10s%10s%10s%n","operation (512^2)","8-bit","16-bit","32-bit","RGB");
    t("Gaussian Blur 2", ip->new GaussianBlur().blurGaussian(ip,2,2,(ip instanceof ByteProcessor||ip instanceof ColorProcessor)?0.002:0.0002), ip->g.gaussianBlur(ip,2));
    for(double r: new double[]{1,2.5,4}){ final double rr=r;
      t("Mean r"+r, ip->new RankFilters().rank(ip,rr,RankFilters.MEAN), ip->g.mean(ip,rr));
      t("Median r"+r, ip->new RankFilters().rank(ip,rr,RankFilters.MEDIAN), ip->g.median(ip,rr));
      t("Variance r"+r, ip->new RankFilters().rank(ip,rr,RankFilters.VARIANCE), ip->g.variance(ip,rr));
      t("Open r"+r, ip->new RankFilters().rank(ip,rr,RankFilters.OPEN), ip->g.open(ip,rr));
      t("Close r"+r, ip->new RankFilters().rank(ip,rr,RankFilters.CLOSE), ip->g.close(ip,rr));
    }
    t("Minimum r3", ip->new RankFilters().rank(ip,3,RankFilters.MIN), ip->g.minimum(ip,3));
    t("Maximum r3", ip->new RankFilters().rank(ip,3,RankFilters.MAX), ip->g.maximum(ip,3));
    t("Despeckle", ip->new RankFilters().rank(ip,1,RankFilters.MEDIAN), ip->g.despeckle(ip));
    for(boolean br: new boolean[]{true,false}) t("Outliers r2 t20 "+(br?"bright":"dark"), ip->new RankFilters().rank(ip,2,RankFilters.OUTLIERS,br?RankFilters.BRIGHT_OUTLIERS:RankFilters.DARK_OUTLIERS,20f), ip->g.removeOutliers(ip,2,20,br));
    for(boolean lb: new boolean[]{false,true}) for(boolean ds: new boolean[]{false,true})
      t("Top Hat r3 light="+lb+" ds="+ds, ip->{ ip.snapshot(); new RankFilters().rank(ip,3,RankFilters.TOP_HAT,0,0f,lb,ds);}, ip->g.topHat(ip,3,lb,ds));
    t("Smooth", ImageProcessor::smooth, ip->g.smooth(ip));
    t("Find Edges", ImageProcessor::findEdges, ip->g.findEdges(ip));
    t("Unsharp 2 0.6", ip->{ for(int c=0;c<ip.getNChannels();c++){ FloatProcessor f=ip.toFloat(c,null); f.snapshot(); new UnsharpMask().sharpenFloat(f,2,0.6f); ip.setPixels(c,f);} }, ip->g.unsharpMask(ip,2,0.6));
    t("Add 25.7", ip->ip.add(25.7), ip->g.math(ip,"add",25.7));
    t("Subtract 30", ip->ip.subtract(30), ip->g.math(ip,"subtract",30));
    t("Multiply 1.37", ip->ip.multiply(1.37), ip->g.math(ip,"multiply",1.37));
    t("Divide 3", ip->ip.multiply(1/3.0), ip->g.math(ip,"divide",3));
    t("Min 100", ip->ip.min(100), ip->g.math(ip,"min",100));
    t("Max 150", ip->ip.max(150), ip->g.math(ip,"max",150));
    t("Gamma 0.5", ip->ip.gamma(0.5), ip->g.math(ip,"gamma",0.5));
    t("Gamma 2.2", ip->ip.gamma(2.2), ip->g.math(ip,"gamma",2.2));
    t("Log", ImageProcessor::log, ip->g.math(ip,"log",0));
    t("Exp", ImageProcessor::exp, ip->g.math(ip,"exp",0), false, false, true, false);
    t("Square", ImageProcessor::sqr, ip->g.math(ip,"square",0));
    t("Square Root", ImageProcessor::sqrt, ip->g.math(ip,"sqrt",0));
    t("Abs", ImageProcessor::abs, ip->g.math(ip,"abs",0));
    t("Reciprocal", ip->{ for(int i=0;i<ip.getPixelCount();i++){ float v=ip.getf(i); ip.setf(i, v==0f?Float.NaN:1f/v);} }, ip->g.math(ip,"reciprocal",0), true, true, false, true);
    t("Invert", ImageProcessor::invert, ip->g.math(ip,"invert",0));
    // background (Process > Subtract Background)
    for(double r: new double[]{3, 20, 50, 120}) for(int o=0;o<6;o++){ final double rr=r; final boolean light=o==1||o==4, create=o==2, para=o>=3, smooth=o!=5;
      t("Background r"+(int)r+(para?" para":" ball")+(light?" light":"")+(create?" create":"")+(smooth?"":" nosmooth"),
        ip->new BackgroundSubtracter().rollingBallBackground(ip,rr,create,light,para,smooth,true), ip->g.subtractBackground(ip,rr,light,create,para,smooth,true)); }
    t("Background RGB brightness", ip->{ if(ip instanceof ColorProcessor c) new BackgroundSubtracter().rollingBallBrightnessBackground(c,30,false,false,false,true,true); },
      ip->{ if(ip instanceof ColorProcessor) g.subtractBackground(ip,30,false,false,false,true,false); }, true, true, true, false);
    // FFT bandpass filter (ImageJ FFTFilter, its settings set by reflection)
    for(int n: new int[]{64,1024}) for(int st=0;st<3;st++){ float[] full=Fourier.filter(n,2.0*40/n,2.0*3/n,st,0.95), q=Fourier.full(Fourier.quarter(n,2.0*40/n,2.0*3/n,st,0.95),n);
      if(!java.util.Arrays.equals(full,q)) bad.add("Bandpass filter quarter "+n+" stripes "+st+" differs"); }
    Object[][] bands={{40.0,3.0,0,5.0,true,true,false},{20.0,2.0,1,5.0,true,false,false},{60.0,0.0,2,10.0,false,false,false},{30.0,4.0,0,5.0,true,true,true}};
    for(Object[] c: bands){ String nm="Bandpass "+c[0]+"/"+c[1]+" stripes "+c[2]+(((Boolean)c[4])?" scale":"")+(((Boolean)c[5])?" sat":"")+(((Boolean)c[6])?" roi":"");
      t(nm, ip->{ if((Boolean)c[6]) ip.setRoi(30,50,300,200); bandpassImageJ(ip,c); }, ip->{ if((Boolean)c[6]) ip.setRoi(30,50,300,200); g.bandpassFilter(ip,(Double)c[0],(Double)c[1],(Integer)c[2],(Double)c[3],(Boolean)c[4],(Boolean)c[5]); }); }
    // edge-preserving filters (Java implementations of the definitions)
    for(int r: new int[]{1,3,6}) t("Kuwahara r"+r, ip->perChannel(ip,(f,w,h)->kuwaharaRef(f,w,h,r)), ip->g.kuwahara(ip,r));
    for(double[] b: new double[][]{{2,20},{4,60}}) t("Bilateral "+b[0]+"/"+b[1], ip->perChannel(ip,(f,w,h)->bilateralRef(f,w,h,b[0],b[1])), ip->g.bilateral(ip,b[0],b[1]));
    for(boolean ex: new boolean[]{true,false}) t("Anisotropic diffusion "+(ex?"exp":"quad"), ip->perChannel(ip,(f,w,h)->diffusionRef(f,w,h,15,20,0.2,ex)), ip->g.anisotropicDiffusion(ip,15,20,0.2,ex));
    // find maxima (points in the same order, single points and areas as images)
    maxima(g, rnd);
    // calculator
    ImageProcessor[] second=new ImageProcessor[4]; for(int k=0;k<4;k++){ second[k]=imgs[k].duplicate(); second[k].flipHorizontal(); }
    String[] ops=GPU.CALCULATOR; int[] modes={Blitter.ADD,Blitter.SUBTRACT,Blitter.MULTIPLY,Blitter.DIVIDE,Blitter.AND,Blitter.OR,Blitter.XOR,Blitter.MIN,Blitter.MAX,Blitter.AVERAGE,Blitter.DIFFERENCE,Blitter.COPY};
    for(int o=0;o<ops.length;o++){ final int oo=o; ImageProcessor[] keep=imgs; 
      final ImageProcessor[] sec=second;
      StringBuilder sb=new StringBuilder(String.format("%-26s","Calc "+ops[o]));
      for(int k=0;k<4;k++){ ImageProcessor x=imgs[k].duplicate(), y=imgs[k].duplicate(); x.copyBits(sec[k],0,0,modes[oo]); g.calculate(y,sec[k],ops[oo]); double d=diff(x,y); if((k!=2&&d>1)||(k==2&&d>0.01)) bad.add("Calc "+ops[oo]+" "+names[k]+" "+d); sb.append(String.format("%10s",d==0?"0":String.format("%.3g",d))); }
      System.out.println(sb);
    }
    // stacks
    int W=128,H=96,D=depth;
    for(int bd: new int[]{8,16,32,24}){
      ImageStack st=ImageStack.create(W,H,D,bd); for(int z=1;z<=D;z++){ ImageProcessor ip=st.getProcessor(z); for(int i=0;i<W*H;i++){ if(bd==24) ip.set(i,rnd.nextInt(1<<24)); else ip.setf(i,(float)Math.max(0,(bd==16?100:1)*(100+50*rnd.nextGaussian()))); } }
      StringBuilder sb=new StringBuilder(bd+"-bit stack: ");
      for(int m=0;m<6;m++){ if(bd==24&&(m==0||m==3||m==4)) continue; ImagePlus imp=new ImagePlus("s",st.duplicate()); ImagePlus cpu=ZProjector.run(imp,GPU.PROJECTIONS[m]); ImageProcessor gp=g.zProject(st,GPU.PROJECTIONS[m]); boolean typeOk=cpu.getProcessor().getClass()==gp.getClass(); double d=diff(cpu.getProcessor(),gp); sb.append("zp-"+GPU.PROJECTIONS[m]+"="+(d==0?"0":String.format("%.3g",d))+(typeOk?"":"(TYPE "+gp.getClass().getSimpleName()+")")+" "); if(!typeOk||d>(bd==32?0.01:1)) bad.add(bd+" zproject "+GPU.PROJECTIONS[m]+" "+d+" "+typeOk); }
      int[] f3={Filters3D.MEAN,Filters3D.MIN,Filters3D.MAX,Filters3D.VAR,Filters3D.MEDIAN};
      for(int f=0;f<5;f++){ if(bd==24&&f==3) continue; ImageStack c=Filters3D.filter(st.duplicate(),f3[f],2f,2f,1.5f); ImageStack gs=g.filter3D(st,GPU.FILTERS_3D[f],2f,2f,1.5f); double d=0; for(int z=1;z<=D;z++) d=Math.max(d,diff(c.getProcessor(z),gs.getProcessor(z))); boolean typeOk=c.getBitDepth()==gs.getBitDepth(); sb.append("3d-"+GPU.FILTERS_3D[f]+"="+(d==0?"0":String.format("%.3g",d))+(typeOk?"":"(TYPE)")+" "); if(!typeOk||d>((bd==32||f==3)?0.01:1)) bad.add(bd+" filter3D "+GPU.FILTERS_3D[f]+" "+d); }
      { float[] k3=new float[5*3*3]; for(int i=0;i<k3.length;i++) k3[i]=(i%7)-2; ImageStack c=convolve3DRef(st,k3,5,3,3,true), gs=g.convolve3D(st,k3,5,3,3,true); double d=0; for(int z=1;z<=D;z++) d=Math.max(d,diff(c.getProcessor(z),gs.getProcessor(z))); sb.append("conv3d="+(d==0?"0":String.format("%.3g",d))+" "); if(d>(bd==32?0.01:1)) bad.add(bd+" convolve3D "+d); }
      for(int m=0;m<4;m++){ ImageStack mn=Filters3D.filter(st.duplicate(),Filters3D.MIN,2f,2f,1.5f), mx=Filters3D.filter(st.duplicate(),Filters3D.MAX,2f,2f,1.5f);
        ImageStack c = m==0 ? Filters3D.filter(mn,Filters3D.MAX,2f,2f,1.5f) : Filters3D.filter(mx,Filters3D.MIN,2f,2f,1.5f);
        if(m>=2){ ImageStack o=c; c=st.duplicate(); for(int z=1;z<=D;z++) c.getProcessor(z).copyBits(o.getProcessor(z),0,0,Blitter.DIFFERENCE); }
        ImageStack gs = m==0 ? g.open3D(st,2f,2f,1.5f) : m==1 ? g.close3D(st,2f,2f,1.5f) : g.topHat3D(st,2f,2f,1.5f,m==3);
        if(m==2){ c=st.duplicate(); ImageStack o=Filters3D.filter(mn,Filters3D.MAX,2f,2f,1.5f); for(int z=1;z<=D;z++) c.getProcessor(z).copyBits(o.getProcessor(z),0,0,Blitter.DIFFERENCE); }
        double d=0; for(int z=1;z<=D;z++) d=Math.max(d,diff(c.getProcessor(z),gs.getProcessor(z))); String nm=new String[]{"open3d","close3d","tophat3d","tophat3d-light"}[m]; sb.append(nm+"="+(d==0?"0":String.format("%.3g",d))+" "); if(d>(bd==32?0.01:1)) bad.add(bd+" "+nm+" "+d); }
      ImagePlus i1=new ImagePlus("a",st.duplicate()); GaussianBlur3D.blur(i1,1.5,1.5,2); ImageStack s2=st.duplicate(); g.gaussianBlur3D(s2,1.5,1.5,2); double d=0; for(int z=1;z<=D;z++) d=Math.max(d,diff(i1.getStack().getProcessor(z),s2.getProcessor(z))); sb.append("gauss3d="+String.format("%.3g",d)); if(d>(bd==32?0.01:1)) bad.add(bd+" gauss3d "+d);
      System.out.println(sb);
    }
    // Richardson-Lucy deconvolution (a Java implementation with direct sums), a PSF which is not symmetric
    for(int[] q: new int[][]{{31,27,1,5,7,1},{20,17,9,5,3,3}}) for(double lam: new double[]{0,0.01}){
      ImageStack st=new ImageStack(q[0],q[1]), ps=new ImageStack(q[3],q[4]); int[][] vol=new int[3][q[2]];
      for(int i=0;i<3*q[2];i++){ FloatProcessor f=new FloatProcessor(q[0],q[1]); for(int k=0;k<q[0]*q[1];k++) f.setf(k,20+rnd.nextInt(30)+(rnd.nextInt(40)==0?900:0)); st.addSlice(f); vol[i/q[2]][i%q[2]]=i+1; }
      for(int i=0;i<q[5];i++){ FloatProcessor f=new FloatProcessor(q[3],q[4]); for(int k=0;k<q[3]*q[4];k++) f.setf(k,rnd.nextFloat()); if(i==q[5]/2) f.setf(q[3]/2+1,q[4]/2,5f); ps.addSlice(f); }
      ImageStack c=deconvolveRef(st,vol,ps,new int[]{q[3]/2+1,q[4]/2,q[5]/2},6,lam,10), gs=g.deconvolve(st,vol,ps,true,6,lam,10,null); double d=0; for(int z=1;z<=st.size();z++) d=Math.max(d,diff(c.getProcessor(z),gs.getProcessor(z)));
      String nm="Deconvolution "+(q[2]>1?"3D":"2D")+" regularization "+lam; System.out.printf("%-40s%10.5f%n",nm,d); if(d>0.1) bad.add(nm+" "+d); }
    System.out.println(bad.isEmpty()?"ALL WITHIN TOLERANCE":"PROBLEMS:\n  "+String.join("\n  ",bad));
  }
}
