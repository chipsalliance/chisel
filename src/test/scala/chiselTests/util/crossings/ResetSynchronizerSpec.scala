// SPDX-License-Identifier: Apache-2.0

package chiselTests.util.crossings

import _root_.circt.stage.ChiselStage
import chisel3._
import chisel3.domains.{ClockDomain, ResetDomain}
import chisel3.simulator.scalatest.ChiselSim
import chisel3.util.crossings.ResetSynchronizer
import org.scalatest.flatspec.AnyFlatSpec

class ResetSynchronizerSpec extends AnyFlatSpec with ChiselSim {
  private val firtoolOpts = Array("--domain-mode=infer-all")

  private class ResetHarness(synchronize: (AsyncReset, Clock, domain.Type) => AsyncReset) extends RawModule {
    val resetDomain = IO(Input(ResetDomain.Type()))
    val clock = IO(Input(Clock()))
    val in = IO(Input(AsyncReset()))
    val out = IO(Output(AsyncReset()))
    out :<= synchronize(in, clock, resetDomain)
  }

  behavior of "ResetSynchronizer"

  for (
    (cycles, factory) <- Seq[(Int, (AsyncReset, Clock, domain.Type) => AsyncReset)](
      (2, ResetSynchronizer.twoStages),
      (3, ResetSynchronizer.threeStages)
    )
  ) {
    it should s"assert asynchronously and release after $cycles destination clock edges" in {
      simulateRaw(new ResetHarness(factory), firtoolOpts = firtoolOpts) { dut =>
        dut.in.poke(false)
        dut.clock.step(cycles)
        dut.out.expect(0)

        // The entire input reset pulse occurs without a destination clock edge.
        dut.in.poke(true)
        dut.out.expect(1)
        dut.in.poke(false)
        dut.out.expect(1)
        for (_ <- 1 until cycles) {
          dut.clock.step()
          dut.out.expect(1)
        }
        dut.clock.step()
        dut.out.expect(0)
      }
    }
  }

  it should "share a destination clock across different reset domains" in {
    ChiselStage.emitSystemVerilog(
      new RawModule {
        val sourceClockDomain, destinationClockDomain = IO(Input(ClockDomain.Type()))
        val sourceResetA, sourceResetB, destinationResetA, destinationResetB = IO(Input(ResetDomain.Type()))
        val clockResetDomain = IO(Input(ResetDomain.Type()))
        val clock = IO(Input(Clock()))
        val inA, inB = IO(Input(AsyncReset()))
        val outA, outB = IO(Output(AsyncReset()))

        associate(clock, destinationClockDomain, clockResetDomain)
        for (
          (in, out, source, destination) <- Seq(
            (inA, outA, sourceResetA, destinationResetA),
            (inB, outB, sourceResetB, destinationResetB)
          )
        ) {
          associate(in, sourceClockDomain, source)
          associate(out, destinationClockDomain, destination)
          out :<= ResetSynchronizer(in, clock, destination)
        }
      },
      firtoolOpts = firtoolOpts
    )
  }
}
