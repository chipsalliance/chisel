// SPDX-License-Identifier: Apache-2.0

package chisel3.util.crossings

import chisel3._
import chisel3.domain.domainOf
import chisel3.domains.ClockDomain
import chisel3.experimental.SourceInfo

object DirectCrossing {

  /** Pass `in` into the domain of `clock` without adding registers.
    *
    * Both domains must be synchronous and have the same immediate source.
    * A root domain counts as its own source.
    *
    * To run the check in firtool, request `--output-final-mlir` with domain
    * inference enabled and domains retained.
    */
  def apply[T <: Data](in: T, clock: Clock)(implicit sourceInfo: SourceInfo): T = {
    val source = domainOf(in, ClockDomain.Type())
    val destination = domainOf(clock, ClockDomain.Type())
    ClockDomain.Relationship.assertSynchronous(source, destination)
    domain.unsafeCast(in, destination)
  }
}
