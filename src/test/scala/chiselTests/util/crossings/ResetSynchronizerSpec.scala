// SPDX-License-Identifier: Apache-2.0

package chiselTests.util.domains

import _root_.circt.stage.ChiselStage
import chisel3._
import chisel3.domains.{ClockDomain, ResetDomain}
import chisel3.simulator.scalatest.ChiselSim
import chisel3.util.domains.{LevelSynchronizer, ResetSynchronizer}
import org.scalatest.flatspec.AnyFlatSpec

class ResetSynchronizerSpec extends AnyFlatSpec with ChiselSim {
  private val firtoolOpts = Array("--domain-mode=infer-all")

  behavior of "ResetSynchronizer"

  for ((stages, cycles) <- Seq(LevelSynchronizer.Two -> 2, LevelSynchronizer.Three -> 3)) {
    it should s"assert asynchronously and release after $cycles destination clock edges" in {
      simulateRaw(new ResetSynchronizer(stages), firtoolOpts = firtoolOpts) { dut =>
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

          val sync = Module(new ResetSynchronizer)
          domain.define(sync.ClockIn, sourceClockDomain)
          domain.define(sync.ClockOut, destinationClockDomain)
          domain.define(sync.ResetIn, source)
          domain.define(sync.ResetOut, destination)
          domain.define(sync.ResetX, clockResetDomain)
          sync.clock :<= clock
          sync.in :<= in
          out :<= sync.out
        }
      },
      firtoolOpts = Array("--domain-mode=check")
    )
  }
}
