// RUN: scala-cli --server=false --java-home=%JAVAHOME --extra-jars=%RUNCLASSPATH --scala-version=%SCALAVERSION --scala-option="-Xplugin:%SCALAPLUGINJARS" %s
// XFAIL: *
// TODO: Remove XFAIL once the bundled firtool supports property options.

import chisel3._
import chisel3.domain.{Domain, Field}
import chisel3.properties.{AnyClassType, ClassType, Property}

object TestDomain extends Domain {
  override def fields = Seq("source" -> Field.Option(Field.AnyRef))
  def apply(source: Property[_]): domain.Type = super.apply(source)
}

class DomainOptionTop extends RawModule {
  val noSource = Property[Option[AnyClassType]](None)
  val sourceRef = TestDomain(noSource).asAnyClassType
  val derived = TestDomain(Property(Option(sourceRef)))
  val derivedRef = derived.asAnyClassType
  val actualSource = derived.field.source.asInstanceOf[Property[Option[ClassType]]].getOrElse(derivedRef)
  (actualSource === sourceRef).assert("Some must return its source")
  (noSource.getOrElse(derivedRef) === derivedRef).assert("None must return the default")
  (!(sourceRef === derivedRef)).assert("distinct domains must have distinct identities")
}

circt.stage.ChiselStage.emitSystemVerilog(
  new DomainOptionTop,
  firtoolOpts = Array("--domain-mode=infer-all", "--strip-domain=false", "--output-final-mlir", "/dev/null")
)
