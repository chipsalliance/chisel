// SPDX-License-Identifier: Apache-2.0

package chisel3.util.domains

import chisel3._
import chisel3.domains.{ClockDomain, ResetDomain}
import chisel3.util.ShiftRegister

/** Synchronize an [[AsyncReset]] so it asserts asynchronously and deasserts
  * synchronously to the output clock.
  *
  * @param stages the number of destination clock edges required to release the reset
  */
class ResetSynchronizer(stages: LevelSynchronizer.Stages = LevelSynchronizer.Two) extends RawModule {

  /** The clock domain of the input */
  val ClockIn = IO(Input(ClockDomain.Type()))

  /** The clock domain of the output */
  val ClockOut = IO(Input(ClockDomain.Type()))

  /** The reset domain of the input */
  val ResetIn = IO(Input(ResetDomain.Type()))

  /** The reset domain of the output */
  val ResetOut = IO(Input(ResetDomain.Type()))

  /** The reset domain of the clock */
  val ResetX = IO(Input(ResetDomain.Type()))

  /** The clock (synchronized to the output clock domain and can be on _any_ reset domain) */
  val clock = IO(Input(Clock()))

  /** The input reset which may freely change at any time */
  val in = IO(Input(AsyncReset()))

  /** The async assert, synchronous deassert output reset */
  val out = IO(Output(AsyncReset()))

  associate(in, ClockIn, ResetIn)
  associate(clock, ClockOut, ResetX)
  associate(out, ClockOut, ResetOut)

  // The external clock can be shared by synchronizers in different reset
  // domains.  Or: the use of this clock by a ResetSynchronizer has no bearing
  // on it being in the reset domain of the output reset.
  private val synchronizedReset = withClockAndReset(
    domain.unsafeCast(clock, ResetOut),
    domain.unsafeCast(in, ClockOut, ResetOut)
  ) {
    // Assert every stage asynchronously, then shift in deassertion on clock edges.
    ShiftRegister(false.B, stages.count, true.B, true.B)
  }
  out :<= synchronizedReset.asAsyncReset
}
