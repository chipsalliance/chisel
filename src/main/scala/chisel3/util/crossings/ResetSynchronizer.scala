// SPDX-License-Identifier: Apache-2.0

package chisel3.util.crossings

import chisel3._
import chisel3.domain.domainOf
import chisel3.domains.{ClockDomain, ResetDomain}
import chisel3.experimental.SourceInfo
import chisel3.util.ShiftRegister

object ResetSynchronizer {
  import LevelSynchronizer.{Stages, Three, Two}

  /** Synchronize an asynchronous reset to the destination clock and return it in `resetDomain`.
    *
    * The destination reset domain is explicit: the clock can be shared by
    * synchronizers producing resets in different domains. The other domains
    * are inferred from `in` and `clock`. When checking domains, enable inference
    * (e.g. `--domain-mode=infer-all`).
    */
  def apply(in: AsyncReset, clock: Clock, resetDomain: domain.Type, stages: Stages = Two)(
    implicit sourceInfo: SourceInfo
  ): AsyncReset = {
    val sync = Module(new ResetSynchronizer(stages))
    domain.define(sync.ClockIn, domainOf(in, ClockDomain.Type()))
    domain.define(sync.ClockOut, domainOf(clock, ClockDomain.Type()))
    domain.define(sync.ResetIn, domainOf(in, ResetDomain.Type()))
    domain.define(sync.ResetOut, resetDomain)
    domain.define(sync.ResetX, domainOf(clock, ResetDomain.Type()))
    sync.in :<= in
    sync.clock :<= clock
    sync.out
  }

  /** Synchronize an asynchronous reset using two stages. */
  def twoStages(in: AsyncReset, clock: Clock, resetDomain: domain.Type)(implicit sourceInfo: SourceInfo): AsyncReset =
    apply(in, clock, resetDomain, Two)

  /** Synchronize an asynchronous reset using three stages. */
  def threeStages(in: AsyncReset, clock: Clock, resetDomain: domain.Type)(implicit sourceInfo: SourceInfo): AsyncReset =
    apply(in, clock, resetDomain, Three)
}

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
