import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;
import java.nio.file.*;
import java.nio.charset.StandardCharsets;
import java.util.*;

// Instantiated as FacetBEM.java in each immutable job directory.
public class FacetBEM {
  private static final String OUTPUT = @OUTPUT@;
  private static double seconds(long start) { return (System.nanoTime()-start)*1e-9; }
  private static double[][] coordinates(String file) throws Exception {
    List<String> lines = Files.readAllLines(Paths.get(file), StandardCharsets.US_ASCII);
    double[][] points = new double[3][lines.size()];
    for (int j=0; j<lines.size(); j++) {
      String[] fields = lines.get(j).split(",");
      for (int k=0; k<3; k++) points[k][j] = Double.parseDouble(fields[k]);
    }
    return points;
  }
  private static void export(Model model, String tag, String expression,
      String coordinates, String filename) throws Exception {
    double[][] points = coordinates(coordinates);
    String[] expressions = new String[points[0].length+1];
    for (int p=0; p<points[0].length; p++) {
      expressions[p] = "comp1.at3_spatial("+points[0][p]+"[m],"+points[1][p]+"[m],"+
        points[2][p]+"[m],comp1."+expression+",'minc')";
    }
    expressions[points[0].length] = "freq";
    model.result().numerical().create(tag, "EvalGlobal");
    model.result().numerical(tag).set("data", "rf_solution");
    model.result().numerical(tag).set("expr", expressions);
    double[][] real = model.result().numerical(tag).getReal();
    double[][] imag = model.result().numerical(tag).getImag();
    if (real.length != expressions.length || real[0].length == 0) {
      throw new IllegalStateException("COMSOL returned an empty interpolation dataset");
    }
    try (PrintWriter out = new PrintWriter(new File(OUTPUT, filename), "UTF-8")) {
      out.println("frequency,point,real,imag");
      for (int f=0; f<real[0].length; f++) {
        for (int p=0; p<points[0].length; p++) {
          out.println(real[points[0].length][f]+","+p+","+real[p][f]+","+imag[p][f]);
        }
      }
    }
  }
  public static Model run() throws Exception {
    long total = System.nanoTime();
    Model model = ModelUtil.create("FacetValidation");
    model.label("Facet v2 rigid RF reference");
    model.component().create("comp1", true);
    model.component("comp1").geom().create("geom1", 3);
    model.component("comp1").geom("geom1").geomRep("comsol");
    model.param().set("c0", "@C0@[m/s]");
    model.param().set("rho0", "@RHO@[kg/m^3]");
    if (@SPHERE@) {
      model.component("comp1").geom("geom1").create("target", "Sphere");
      model.component("comp1").geom("geom1").feature("target").set("r", @RADIUS@);
      model.component("comp1").geom("geom1").feature("target").set("pos", new double[]{@CENTER@});
      model.component("comp1").geom("geom1").feature("target").set("type", "surface");
    } else {
      model.modelNode().create("mcomp1", "MeshComponent");
      model.geom().create("mgeom1", 3);
      model.mesh().create("mpart1", "mgeom1");
      model.mesh("mpart1").create("import1", "Import");
      model.mesh("mpart1").feature("import1").set("source", "native");
      model.mesh("mpart1").feature("import1").set("filename", @PARTITIONED@);
      model.mesh("mpart1").run();
      model.component("comp1").geom("geom1").create("target", "Import");
      model.component("comp1").geom("geom1").feature("target").set("type", "mesh");
      model.component("comp1").geom("geom1").feature("target").set("mesh", "mpart1");
      model.component("comp1").geom("geom1").feature("target").set("simplifymesh", false);
    }
    model.component("comp1").geom("geom1").run();
    model.component("comp1").mesh().create("mesh1");
    model.component("comp1").mesh("mesh1").create("ftri1", "FreeTri");
    model.component("comp1").mesh("mesh1").feature("ftri1").selection().all();
    model.component("comp1").mesh("mesh1").feature("size").set("custom", true);
    model.component("comp1").mesh("mesh1").feature("size").set("hmax", @HMAX@);
    model.component("comp1").mesh("mesh1").feature("size").set("hmin", @HMAX@/8);
    model.component("comp1").mesh("mesh1").run();
    model.component("comp1").mesh("mesh1").export(OUTPUT+"/bem-mesh.mphtxt");
    model.component("comp1").physics().create("pabe", "PressureAcousticsBoundaryElements", "geom1");
    model.component("comp1").physics("pabe").selection().set(0);
    model.component("comp1").physics("pabe").feature("bpam1").set("c_mat", "userdef");
    model.component("comp1").physics("pabe").feature("bpam1").set("c", "c0");
    model.component("comp1").physics("pabe").feature("bpam1").set("rho_mat", "userdef");
    model.component("comp1").physics("pabe").feature("bpam1").set("rho", "rho0");
    model.component("comp1").physics("pabe").prop("Infinity").set("InfinityCondition", "OutgoingWave");
    model.component("comp1").physics("pabe").prop("FarField").set("bemFarFieldApprox", @FARFIELD@);
    model.component("comp1").physics("pabe").prop("FarField").set("bemFarFieldTol", @ACA_TOL@);
    model.component("comp1").physics("pabe").prop("Quadrature").set("method", "manual");
    String[] quadrature = {"bemIorderFar", "bemIorderClose", "bemIorderVClose",
      "bemIorderVertex", "bemIorderEdge", "bemIorderSame", "bemIorderWeak"};
    int[] orders = {2, 4, 8, 4, 4, 4, 4};
    for (int j=0; j<quadrature.length; j++) {
      model.component("comp1").physics("pabe").prop("Quadrature").set(quadrature[j], orders[j]+@QUADRATURE_EXTRA@);
    }
    // The interface's default SoundHard feature remains active on every target face.
    model.component("comp1").physics("pabe").create("bpf1", "BackgroundPressureField", 3);
    model.component("comp1").physics("pabe").feature("bpf1").set("PressureFieldType", "UserDefined");
    String incident = Files.readString(Paths.get(@SOURCE@), StandardCharsets.US_ASCII);
    model.component("comp1").physics("pabe").feature("bpf1").set("p", incident);
    model.study().create("std1");
    model.study("std1").create("freq", "Frequency");
    model.study("std1").feature("freq").set("plist", @FREQUENCIES@);
    model.study("std1").feature("freq").set("usestol", true);
    model.study("std1").feature("freq").set("stol", @RTOL@);
    model.study("std1").setGenPlots(false);
    model.study("std1").createAutoSequences("all");
    model.sol("sol1").feature("s1").set("stol", @RTOL@);
    double preparation = seconds(total);
    long solve = System.nanoTime();
    model.sol("sol1").runAll();
    double solveSeconds = seconds(solve);
    model.result().dataset().create("rf_solution", "Solution");
    model.result().dataset("rf_solution").set("solution", "sol1");
    long sample = System.nanoTime();
    export(model, "receivers", "pabe.p", @RECEIVERS@, "receiver-samples.csv");
    export(model, "sourcecheck", "pabe.p_b", @PROBES@, "source-probe-samples.csv");
    double sampleSeconds = seconds(sample);
    long save = System.nanoTime();
    model.save(OUTPUT+"/model.mph");
    try (PrintWriter out = new PrintWriter(new File(OUTPUT, "solver-timing.json"), "UTF-8")) {
      out.println("{\"version\":\""+model.getComsolVersion()+"\",\"model_setup_seconds\":"+
        preparation+",\"solve_seconds\":"+solveSeconds+",\"sample_seconds\":"+sampleSeconds+
        ",\"model_save_seconds\":"+seconds(save)+",\"mesh_triangles\":"+
        model.component("comp1").mesh("mesh1").getNumElem("tri")+",\"mesh_vertices\":"+
        model.component("comp1").mesh("mesh1").getNumVertex()+"}");
    }
    return model;
  }
  public static void main(String[] args) throws Exception { run(); }
}
