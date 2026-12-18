// SPDX-License-Identifier: Apache-2.0

package chisel3.util.crossings

import chisel3._
import chisel3.domain.domainOf
import chisel3.domains.ClockDomain
import chisel3.experimental.SourceInfo
import chisel3.util.ShiftRegister

object LevelSynchronizer {

  /** The depth of the synchronizer, in destination-clock registers. */
  sealed trait Stages {
    def count: Integer
  }

  /** Two stages, the default. */
  object Two extends Stages {
    override val count = 2
  }

  /** Three stages: one more cycle of latency, with more time for metastability to resolve. */
  object Three extends Stages {
    override val count = 3
  }

  /** Synchronize a stable level (not a pulse) to the destination clock. */
  def apply[T <: Data](in: T, clock: Clock, stages: Stages = Two)(implicit sourceInfo: SourceInfo): T = {
    val sync = Module(new LevelSynchronizer(chiselTypeOf(in), stages))
    domain.define(sync.ClockIn, domainOf(in, ClockDomain.Type()))
    domain.define(sync.ClockOut, domainOf(clock, ClockDomain.Type()))
    sync.in :<= in
    sync.clock :<= clock
    sync.out
  }

  /** Synchronize a level signal using two stages. */
  def twoStages[T <: Data](in: T, clock: Clock)(implicit sourceInfo: SourceInfo): T = apply(in, clock, Two)

  /** Synchronize a level signal using three stages. */
  def threeStages[T <: Data](in: T, clock: Clock)(implicit sourceInfo: SourceInfo): T = apply(in, clock, Three)
}

/** A flip-flop synchronizer for level signals, not pulses.
  *
  * Each bit crosses independently, so a multi-bit output can mix old and new
  * bits. Use a CDC protocol if the bits must arrive together.
  *
  * @param gen a Chisel type for the signal to synchronize
  * @param stages the number of destination-clock registers
  */
class LevelSynchronizer[T <: Data](gen: => T, stages: LevelSynchronizer.Stages = LevelSynchronizer.Two)
    extends RawModule {

  /** The input clock domain */
  val ClockIn = IO(Input(ClockDomain.Type()))

  /** The output clock domain */
  val ClockOut = IO(Input(ClockDomain.Type()))

  /** The destination clock */
  val clock = IO(Input(Clock()))

  /** The input data, on the input clock domain */
  val in = IO(Input(gen))

  /** The output data, synchronized to the output clock domain */
  val out = IO(Output(gen))

  associate(in, ClockIn)
  associate(Seq(clock, out), ClockOut)

  private val registers = withClock(clock) {
    ShiftRegister(domain.unsafeCast(in, ClockOut), stages.count)
  }
  out :<= registers
}
