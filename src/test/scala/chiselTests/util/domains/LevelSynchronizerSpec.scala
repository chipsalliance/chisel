// SPDX-License-Identifier: Apache-2.0

package chiselTests.util.domains

import chisel3._
import chisel3.domains.ClockDomain
import chisel3.simulator.scalatest.ChiselSim
import chisel3.util.domains.LevelSynchronizer
import org.scalatest.flatspec.AnyFlatSpec

class LevelSynchronizerSpec extends AnyFlatSpec with ChiselSim {
  private val firtoolOpts = Array("--domain-mode=infer-all")

  private class LevelHarness(stages: LevelSynchronizer.Stages) extends RawModule {
    val sourceDomain, destinationDomain = IO(Input(ClockDomain.Type()))
    val sourceClock, destinationClock = IO(Input(Clock()))
    val in = IO(Input(Bool()))
    val out = IO(Output(Bool()))

    associate(Seq(sourceClock, in), sourceDomain)
    associate(Seq(destinationClock, out), destinationDomain)

    private val sync = Module(new LevelSynchronizer(Bool(), stages))
    domain.define(sync.ClockIn, sourceDomain)
    domain.define(sync.ClockOut, destinationDomain)
    sync.clock :<= destinationClock
    sync.in :<= withClock(sourceClock) { RegNext(in) }
    out :<= sync.out
  }

  behavior of "LevelSynchronizer"

  for ((stages, cycles) <- Seq(LevelSynchronizer.Two -> 2, LevelSynchronizer.Three -> 3)) {
    it should s"transfer a level after $cycles destination clock edges" in {
      simulateRaw(new LevelHarness(stages), firtoolOpts = firtoolOpts) { dut =>
        // Fill the uninitialized pipeline before checking its output.
        dut.in.poke(false)
        dut.sourceClock.step()
        dut.destinationClock.step(cycles)
        dut.out.expect(false)

        dut.in.poke(true)
        dut.sourceClock.step(cycles)
        dut.out.expect(false)
        for (_ <- 1 until cycles) {
          dut.destinationClock.step()
          dut.out.expect(false)
        }
        dut.destinationClock.step()
        dut.out.expect(true)
      }
    }
  }
}
