// SPDX-License-Identifier: Apache-2.0

package chiselTests.util.crossings

import circt.stage.ChiselStage
import chisel3._
import chisel3.domains.ClockDomain
import chisel3.util.crossings.{DirectCrossing, LevelSynchronizer}
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class ClockDomainCrossingSpec extends AnyFlatSpec with Matchers {
  private object DomainCase {
    sealed trait Type {
      def description:                         String
      def destinationFor(source: domain.Type): domain.Type
    }

    object SameDomain extends Type {
      override val description = "within one clock domain"
      override def destinationFor(source: domain.Type): domain.Type = source
    }

    object Synchronous extends Type {
      override val description = "to a synchronous domain derived from the source"
      override def destinationFor(source: domain.Type): domain.Type = ClockDomain.synchronous(source, "_div2")
    }

    object Rational extends Type {
      override val description = "to a rationally related domain"
      override def destinationFor(source: domain.Type): domain.Type = ClockDomain.rational(source, "_2to3")
    }

    object Asynchronous extends Type {
      override val description = "to an unrelated clock domain"
      override def destinationFor(source: domain.Type): domain.Type = ClockDomain("destination")
    }
  }

  private object Result {
    sealed trait Type {
      def expectation: String
    }

    object Pass extends Type {
      override val expectation = "compile"
    }

    object Fail extends Type {
      override val expectation = "fail to compile"
    }
  }

  import DomainCase.{Asynchronous, Rational, SameDomain, Synchronous}
  import Result.{Fail, Pass}

  private class CrossingHarness(destinationFor: domain.Type => domain.Type, cross: (Bool, Clock) => Bool)
      extends RawModule {
    // Use domain ports for the I/O associations, but define both domains here.
    val sourceDomain, destinationDomain = IO(Output(ClockDomain.Type()))
    val sourceClock, destinationClock = IO(Input(Clock()))
    val in = IO(Input(Bool()))
    val out = IO(Output(Bool()))

    val rootDomain = ClockDomain("source")
    domain.define(sourceDomain, rootDomain)
    domain.define(destinationDomain, destinationFor(rootDomain))
    associate(Seq(sourceClock, in), sourceDomain)
    associate(Seq(destinationClock, out), destinationDomain)

    // Leave the register unannotated so firtool has to infer its domain.
    val source = withClock(sourceClock) { RegNext(in) }
    out :<= cross(source, destinationClock)
  }

  private def testCrossing(domainCase: DomainCase.Type, expected: Result.Type)(cross: (Bool, Clock) => Bool): Unit = {
    it should s"${expected.expectation} a crossing ${domainCase.description}" in {
      // Request final MLIR so firtool evaluates any property assertions.
      def compileToFinalMLIR(): String = ChiselStage.emitSystemVerilog(
        new CrossingHarness(domainCase.destinationFor, cross),
        firtoolOpts = Array("--domain-mode=infer-all", "--strip-domain=false", "--output-final-mlir", "/dev/null")
      )

      expected match {
        case Pass => compileToFinalMLIR()
        case Fail =>
          intercept[RuntimeException](compileToFinalMLIR()).getMessage should include(
            "are not synchronously related to each other"
          )
      }
    }
  }

  behavior of "LevelSynchronizer"

  for (
    (domainCase, expected) <- Seq(
      (SameDomain -> Pass),
      (Synchronous -> Pass),
      (Rational -> Pass),
      (Asynchronous -> Pass)
    )
  ) {
    testCrossing(domainCase, expected)((in, clock) => LevelSynchronizer(in, clock))
  }

  behavior of "DirectCrossing"

  for (
    (domainCase, expected) <- Seq(
      (SameDomain -> Pass),
      (Synchronous -> Pass),
      (Rational -> Fail),
      (Asynchronous -> Fail)
    )
  ) {
    testCrossing(domainCase, expected)((in, clock) => DirectCrossing(in, clock))
  }
}
