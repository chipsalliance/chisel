// SPDX-License-Identifier: Apache-2.0

package chiselTests.util.crossings

import chisel3._
import chisel3.domains.ClockDomain
import chisel3.simulator.scalatest.ChiselSim
import chisel3.util.crossings.LevelSynchronizer
import org.scalatest.flatspec.AnyFlatSpec

class LevelSynchronizerSpec extends AnyFlatSpec with ChiselSim {
  private val firtoolOpts = Array("--domain-mode=infer-all")

  private class LevelHarness(synchronize: (Bool, Clock) => Bool) extends RawModule {
    val sourceDomain, destinationDomain = IO(Input(ClockDomain.Type()))
    val sourceClock, destinationClock = IO(Input(Clock()))
    val in = IO(Input(Bool()))
    val out = IO(Output(Bool()))

    associate(Seq(sourceClock, in), sourceDomain)
    associate(Seq(destinationClock, out), destinationDomain)

    val source = withClock(sourceClock) { RegNext(in) }
    out :<= synchronize(source, destinationClock)
  }

  behavior of "LevelSynchronizer"

  for (
    (cycles, factory) <- Seq[(Int, (Bool, Clock) => Bool)](
      (2, LevelSynchronizer.twoStages[Bool]),
      (3, LevelSynchronizer.threeStages[Bool])
    )
  ) {
    it should s"transfer a level after $cycles destination clock edges" in {
      simulateRaw(new LevelHarness(factory), firtoolOpts = firtoolOpts) { dut =>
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
