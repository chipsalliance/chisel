// SPDX-License-Identifier: Apache-2.0

package chisel3.util.domains

import chisel3._
import chisel3.domains.ClockDomain
import chisel3.util.ShiftRegister

object LevelSynchronizer {
  sealed trait Stages {
    def count: Integer
  }
  object Two extends Stages {
    override val count = 2
  }
  object Three extends Stages {
    override val count = 3
  }
}

/** A synchronizer for crossing "level" (stable) signals into a new clock domain
  *
  * This is a standard 2- or 3-stage flip-flop synchronizer for level signals,
  * not pulses. Multi-bit inputs are synchronized bit by bit, so the output
  * can contain a mix of old and new bits after an input change. Use a CDC
  * protocol if the bits must arrive together.
  *
  * @param gen a generator of the type of [[Data]] that is being synchronized
  * @param stages the number of stages of D Flip Flop synchronization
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
