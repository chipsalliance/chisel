// RUN: scala-cli --server=false --java-home=%JAVAHOME --extra-jars=%RUNCLASSPATH --scala-version=%SCALAVERSION --scala-option="-Xplugin:%SCALAPLUGINJARS" %s
// XFAIL: *
// TODO: Remove XFAIL once the bundled firtool supports reference equality and list_contains.

import chisel3._
import chisel3.domains.ResetDomain

class DerivedResetChild extends RawModule {
  val parent = IO(Input(ResetDomain.Type()))
  val derived = IO(Output(ResetDomain.Type()))
  domain.define(derived, ResetDomain.derived("child", parent))
}

class ResetDomainTop extends RawModule {
  val cold = ResetDomain("cold", synchronous = false)
  val hot = ResetDomain.derived("hot", cold)
  val watchdog = ResetDomain("watchdog", synchronous = false)
  val combined = ResetDomain.derived("combined", watchdog, hot)
  val sync = ResetDomain("sync", synchronous = true)

  ResetDomain.assertCanCross(cold, hot)
  ResetDomain.assertCanCross(cold, combined)
  ResetDomain.assertCanCross(watchdog, combined)
  ResetDomain.assertCanCross(hot, hot)
  ResetDomain.assertCanCross(sync, cold)

  val otherCold = ResetDomain("cold", synchronous = false)
  (!ResetDomain.canCross(hot, cold)).assert("child must not cross to parent")
  (!ResetDomain.canCross(cold, otherCold)).assert("distinct domains with same name must not cross")
  (!ResetDomain.canCross(cold, sync)).assert("async source must not cross to sync destination")
  (!ResetDomain.resets(sync, cold)).assert("sync source does not reset unrelated destination")

  val child = Module(new DerivedResetChild)
  domain.define(child.parent, hot)
  ResetDomain.assertCanCross(cold, child.derived)

  val alias = IO(Output(ResetDomain.Type()))
  domain.define(alias, cold)
  ResetDomain.assertCanCross(alias, cold)
}

def compile(module: => RawModule): Unit = {
  circt.stage.ChiselStage.emitSystemVerilog(
    module,
    firtoolOpts = Array("--domain-mode=infer-all", "--strip-domain=false", "--output-final-mlir", "/dev/null")
  )
}

compile(new ResetDomainTop)

val result = scala.util.Try(compile(new RawModule {
  val cold = ResetDomain("cold", synchronous = false)
  ResetDomain.assertCanCross(ResetDomain.derived("hot", cold), cold)
}))
assert(result.isFailure, "The crossing from hot to cold must fail")
assert(
  result.failed.get.getMessage.contains(
    "Crossing from reset domain 'hot' to 'cold' needs reset synchronization: the source reset is asynchronous and does not also asynchronously reset the destination."
  )
)
