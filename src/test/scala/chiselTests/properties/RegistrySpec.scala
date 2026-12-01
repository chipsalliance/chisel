// SPDX-License-Identifier: Apache-2.0

package chiselTests.properties

import chisel3._
import chisel3.domain.{Domain, Field}
import chisel3.experimental.hierarchy.Definition
import chisel3.properties.{Class, Path, Property, Registry}
import chisel3.testing.scalatest.FileCheck
import circt.stage.ChiselStage
import org.scalatest.flatspec.AnyFlatSpec

class RegistrySpec extends AnyFlatSpec with FileCheck {
  behavior.of("Registry")

  it should "work in a RawModule and as a domain field" in {
    object TaggedDomain extends Domain {
      override def fields = Seq("tags" -> Field.Registry(Field.String))
    }

    class RegistryModule extends RawModule {
      val result = IO(Output(Property[Registry[Int]]()))
      val in = IO(Input(TaggedDomain.Type()))

      val local = Registry[Int]()
      local.insert(Property(1))
      result := local
      in.field.tags.asInstanceOf[Property[Registry[String]]].insert(Property("tag"))
    }

    ChiselStage.emitCHIRRTL(new RegistryModule).fileCheck() {
      """|CHECK:      output result : Registry<Integer>
         |CHECK:      registry local : Registry<Integer>
         |CHECK-NEXT: registry_insert local, Integer(1)
         |CHECK-NEXT: propassign result, local
         |CHECK-NEXT: registry_insert in.tags, String("tag")
         |""".stripMargin
    }
    ChiselStage.emitSystemVerilog(new RegistryModule)
  }

  it should "hold paths to instances" in {
    class ClockGate extends RawModule
    class Top extends RawModule {
      val gate = Module(new ClockGate)
      val result = IO(Output(Property[Registry[Path]]()))
      val local = Registry[Path]()
      local.insert(Property(Path(gate)))
      result := local
    }
    val chirrtl = ChiselStage.emitCHIRRTL(new Top)

    chirrtl.fileCheck() {
      """|CHECK:      output result : Registry<Path>
         |CHECK:      registry local : Registry<Path>
         |CHECK-NEXT: registry_insert local, path("OMInstanceTarget:~|Top/gate:ClockGate")
         |CHECK-NEXT: propassign result, local
         |""".stripMargin
    }
  }

  it should "work in a Class" in {
    class RegistryClassModule extends RawModule {
      Definition(new Class {
        override def desiredName = "Inserter"
        val value = IO(Input(Property[Int]()))
        val result = IO(Output(Property[Registry[Int]]()))
        val local = Registry[Int]()
        local.insert(value)
        result := local
      })
    }

    ChiselStage.emitCHIRRTL(new RegistryClassModule).fileCheck() {
      """|CHECK:      class Inserter :
         |CHECK-NEXT:   input value : Integer
         |CHECK-NEXT:   output result : Registry<Integer>
         |CHECK:        registry local : Registry<Integer>
         |CHECK-NEXT:   registry_insert local, value
         |CHECK-NEXT:   propassign result, local
         |""".stripMargin
    }
    ChiselStage.emitSystemVerilog(new RegistryClassModule)
  }
}
