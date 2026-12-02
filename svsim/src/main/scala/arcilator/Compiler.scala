// SPDX-License-Identifier: Apache-2.0

package svsim.arcilator

import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.{Files, Path, Paths}
import scala.collection.mutable.ArrayBuffer
import scala.sys.process._

/** The Makefile entry point for compiling an arcilator simulation.
  *
  * Keeping the orchestration in Scala lets both initial compilation and `make
  * replay` use the same code, without requiring an additional scripting runtime.
  *
  * By default the model is linked into a native executable. With `--jit`, the
  * model and bridge are left as LLVM IR and `--output` becomes a launcher script
  * that runs them with `lli` (ORC JIT) at simulation startup.
  */
object Compiler {
  private def read(path:  Path):                   String = new String(Files.readAllBytes(path), UTF_8)
  private def write(path: Path, contents: String): Unit = { Files.write(path, contents.getBytes(UTF_8)); () }

  private def run(arguments: Seq[String]): Unit = {
    val status =
      Process(arguments).!(ProcessLogger(line => Console.out.println(line), line => Console.err.println(line)))
    require(status == 0, s"Command failed with exit code $status: ${arguments.mkString(" ")}")
  }

  def main(arguments: Array[String]): Unit = {
    val options = ArrayBuffer.empty[(String, String)]
    var index = 0
    while (index < arguments.length) {
      val argument = arguments(index)
      if (argument == "--vcd" || argument == "--jit") options += argument -> "true"
      else if (argument.contains("=")) {
        val parts = argument.split("=", 2)
        options += parts(0) -> parts(1)
      } else {
        require(index + 1 < arguments.length, s"Missing value for $argument")
        index += 1
        options += argument -> arguments(index)
      }
      index += 1
    }
    def all(name:      String): Seq[String] = options.collect { case (`name`, value) => value }.toSeq
    def required(name: String): String = all(name).headOption.getOrElse(sys.error(s"Missing $name"))

    val tools = Paths.get(required("--tools"))
    val generated = Paths.get("../generated-sources")
    val manifest = read(generated.resolve("arcilator-ports.txt")).linesIterator.toSeq
    val top = manifest.head
    val ports = manifest.tail.map { line =>
      val fields = line.split("\t")
      svsim.ModuleInfo.Port(fields(0), isSettable = fields(1).toBoolean, isGettable = fields(2).toBoolean)
    }
    val frontendOptions = all("--frontend-option").map(_.replace("svsimTestbench.", top + "."))
    val randomizeRegisters = frontendOptions.contains("-DRANDOMIZE_REG_INIT")
    val randomizeMemories = frontendOptions.contains("-DRANDOMIZE_MEM_INIT")
    // Initialize native storage instead of importing firtool's delayed initial blocks.
    val frontend = frontendOptions.filterNot { option =>
      option.startsWith("-DRANDOMIZE") || option.startsWith("-DRANDOM=") ||
      (option.startsWith("-Dlayer$") && option.contains("$Temporal"))
    }
    val sources = read(Paths.get(required("-F"))).linesIterator.filter { line =>
      (line.endsWith(".sv") || line.endsWith(".v")) &&
      Paths.get(line).toAbsolutePath.normalize != generated.resolve("testbench.sv").toAbsolutePath.normalize
    }.toSeq
    run(
      Seq(tools.resolve("circt-verilog").toString, "--ir-hw", s"--top=$top", "--single-unit") ++
        frontend ++ sources ++ Seq("-o", "model.mlir")
    )
    // Hoist hierarchical probes, including extracted Chisel verification layers,
    // before arcilator converts LLHD processes to arcs.
    run(
      Seq(
        tools.resolve("circt-opt").toString,
        "model.mlir",
        "--hw-flatten-modules=hw-inline-public",
        "--llhd-sig2reg",
        "--llhd-hoist-signals",
        "--canonicalize",
        "-o",
        "model.mlir"
      )
    )
    lowerTermination(Paths.get("model.mlir"))
    val enableVcd = all("--vcd").nonEmpty
    val jit = all("--jit").nonEmpty
    run(
      Seq(
        tools.resolve("arcilator").toString,
        "model.mlir",
        "--emit-llvm",
        "--observe-ports",
        "--no-generate-driver",
        "--state-file=model.json"
      ) ++
        Option.when(enableVcd || randomizeRegisters)("--observe-registers") ++
        Option.when(randomizeMemories)("--observe-memories") ++ all("--arc-option") ++ Seq("-o", "model.ll")
    )
    val model = ujson
      .read(read(Paths.get("model.json")))
      .arr
      .find(_("name").str == top)
      .getOrElse(sys.error(s"Arcilator did not emit model $top"))
    val timescale = frontend.find(_.startsWith("--timescale=")).map(_.split("/", 2)(1)).getOrElse("1ns")
    write(
      Paths.get("arcilator-bridge.cpp"),
      Bridge.generate(model, ports, enableVcd, timescale, randomizeRegisters, randomizeMemories)
    )
    val optimization = all("--optimization").headOption.getOrElse("-O3")
    val output = required("--output")
    val linkLibraries = all("--link-library")
    if (jit) jitLaunch(tools, generated, optimization, output, linkLibraries)
    else nativeLink(tools, generated, optimization, output, linkLibraries)
  }

  /** Link the model into a native executable (`llc` + `clang++`). */
  private def nativeLink(
    tools:         Path,
    generated:     Path,
    optimization:  String,
    output:        String,
    linkLibraries: Seq[String]
  ): Unit = {
    // System clang may not understand the LLVM IR emitted by this arcilator release.
    run(
      Seq(
        tools.resolve("llc").toString,
        "model.ll",
        "-filetype=obj",
        "-relocation-model=pic",
        optimization,
        "-o",
        "model.o"
      )
    )
    run(
      Seq(
        sys.env.getOrElse("CXX", "clang++"),
        "-std=c++17",
        optimization,
        "-DSVSIM_ENABLE_ARCILATOR_SUPPORT",
        "-I" + tools.getParent.resolve("include"),
        generated.resolve("simulation-driver.cpp").toString,
        "arcilator-bridge.cpp",
        "model.o",
        tools.getParent.resolve("lib/libCIRCTArcRuntime.a").toString,
        "-L" + tools.getParent.resolve("lib")
      ) ++
        llvmSystemLibraries(tools) ++ linkLibraries ++ Seq("-o", output)
    )
  }

  /** Compile the model, bridge, and driver to LLVM IR and write `output` as a launcher for `lli`. */
  private def jitLaunch(
    tools:         Path,
    generated:     Path,
    optimization:  String,
    output:        String,
    linkLibraries: Seq[String]
  ): Unit = {
    val lib = tools.getParent.resolve("lib")
    val clang = sys.env.getOrElse("CXX", "clang++")
    val include = "-I" + tools.getParent.resolve("include")
    run(
      Seq(clang, "-std=c++17", "-S", "-emit-llvm", optimization, "-DSVSIM_ENABLE_ARCILATOR_SUPPORT", include) ++
        Seq(generated.resolve("simulation-driver.cpp").toString, "-o", "simulation-driver.ll")
    )
    run(
      Seq(clang, "-std=c++17", "-S", "-emit-llvm", optimization, include) ++
        Seq("arcilator-bridge.cpp", "-o", "arcilator-bridge.ll")
    )
    // Apple clang emits `probe-stack="__chkstk_darwin"`, which this LLVM release cannot lower under ORC.
    // Each module's `target datalayout` must also match the JIT's host layout, which `lli` checks
    // when linking modules, so drop it and let `lli` apply the host layout to every module.
    Seq("model.ll", "arcilator-bridge.ll", "simulation-driver.ll").foreach { name =>
      val path = Paths.get(name)
      val text = read(path)
        .replaceAll(" \"probe-stack\"=\"[^\"]*\"", "")
        .replaceAll("(?m)^target datalayout = .*\n", "")
      write(path, text)
    }

    // `lli` cannot link static archives, so the arc runtime is loaded as a shared library.
    val runtimeName = if (isMac) "libCIRCTArcRuntime.dylib" else "libCIRCTArcRuntime.so"
    run(
      Seq(clang, "-std=c++17", "-shared", "-o", runtimeName) ++
        wholeArchive(lib.resolve("libCIRCTArcRuntime.a").toString) ++
        Seq("-L" + lib.toString) ++ llvmSystemLibraries(tools) ++ linkLibraries
    )

    // The launcher resolves artifacts relative to its own location, since `svsim`
    // may run it from a different working directory.
    val launcher = Seq(
      "#!/bin/sh",
      "set -e",
      "dir=\"$(cd \"$(dirname \"$0\")\" && pwd)\"",
      Seq(
        shellQuote(tools.resolve("lli").toString),
        optimization,
        "--dlopen=\"$dir/" + runtimeName + "\"",
        "--extra-module=\"$dir/arcilator-bridge.ll\"",
        "--extra-module=\"$dir/model.ll\"",
        "\"$dir/simulation-driver.ll\"",
        "\"$@\""
      ).mkString(" ")
    ).mkString("", "\n", "\n")
    val path = Paths.get(output)
    write(path, launcher)
    path.toFile.setExecutable(true)
  }

  private def isMac: Boolean = sys.props("os.name").toLowerCase.contains("mac")

  // Static archives must be whole-loaded so that the runtime's unreferenced symbols
  // are kept when building a shared library.
  private def wholeArchive(archive: String): Seq[String] =
    if (isMac) Seq("-Wl,-force_load," + archive)
    else Seq("-Wl,--whole-archive", archive, "-Wl,--no-whole-archive")

  private def llvmSystemLibraries(tools: Path): Seq[String] =
    Process(
      Seq(tools.resolve("llvm-config").toString, "--link-static", "--libs", "support", "--system-libs")
    ).!!.trim.split("\\s+").filter(_.nonEmpty).toSeq

  private def shellQuote(text: String): String = "'" + text.replace("'", "'\\''") + "'"

  private def lowerTermination(path: Path): Unit = {
    // This release cannot lower sim.terminate in an LLHD process. Use a native
    // callback to preserve successful finish and fatal failure semantics.
    val termination = "(?m)^([ \\t]*)sim\\.terminate (failure|success)(?:, quiet)?[ \\t]*$".r
    val ir = read(path)
    val lowered = termination.replaceAllIn(
      ir,
      m => {
        val status = if (m.group(2) == "failure") 1 else 0
        s"${m.group(1)}%svsim_exit_${m.start} = arith.constant $status : i32\n" +
          s"${m.group(1)}func.call @svsim_arc_exit(%svsim_exit_${m.start}) : (i32) -> ()"
      }
    )
    write(
      path,
      if (lowered == ir) ir
      else
        lowered.replaceFirst("module \\{", "module {\n  func.func private @svsim_arc_exit(i32)")
    )
  }
}
