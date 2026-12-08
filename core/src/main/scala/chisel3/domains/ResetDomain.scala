// SPDX-License-Identifier: Apache-2.0

package chisel3.domains

import chisel3.domain
import chisel3.domain.{Domain, Field}
import chisel3.experimental.{SourceInfo, UnlocatableSourceInfo}
import chisel3.internal.Builder
import chisel3.properties.{AnyClassType, ClassType, Property}

/** A reset domain
  *
  * This is a domain that is used to associate signals that are all reset
  * together or combinationally drive (or are driven) by signals which are reset
  * together.  This is used to check for illegal reset domain crossings during
  * FIRRTL compilation.
  *
  * Reset domains are synchronous or asynchronous.  For asynchronous domains, a
  * list of _ancestor_ reset domains can also be provided.  Ancestor reset
  * domains are those that _also_ enable a descendant reset domain.
  *
  * E.g., consider the following simple reset scheme consisting of a "cold"
  * reset domain and a "hot" reset domain.  The "cold" reset domain resets
  * everything, including anything in the "hot" reset domain.  (This roughly
  * corresponds to the "reset button" that a user would physically push to
  * reboot a computer, e.g.)  However, the "hot" reset domain is asserted by
  * software to only reset parts of the system.  In this example, the "cold"
  * reset is an ancestor of the "hot" reset.  This can be realized using the
  * reset domain APIs as follows:
  *
  * {{{
  * import chisel3.domains.ResetDomain
  *
  * val cold = ResetDomain("cold", synchronous = false)
  * val hot = ResetDomain.derived("hot", cold)
  * ResetDomain.assertCanCross(cold, hot)
  * }}}
  */
object ResetDomain extends Domain()(sourceInfo = UnlocatableSourceInfo) {

  override def fields: Seq[(String, Field.Type)] = Seq(
    // A debugging name for this reset that can appear in diagnostic messages.
    // Two different reset domains may have the same name if a user desires.
    "name" -> Field.String,
    // Determines if the reset is synchronous or asynchronous.
    "synchronous" -> Field.Boolean,
    // Any _other_ reset domains which also cause this reset domain to be
    // asserted.  Formally, these are the "proper" ancestors of this reset domain.
    // Duplicate reset domains are allowed.
    "ancestors" -> Field.List(Field.AnyRef)
  )

  private def requireResetDomain(arg: domain.Type, role: String)(implicit sourceInfo: SourceInfo): Unit = {
    if (arg.domain != ResetDomain)
      Builder.exception(s"$role must be a ResetDomain, but got a ${arg.domain.name}")
  }

  /** Create a new, completely independent reset domain.
    *
    * @param name the name of the reset domain (which is only used for diagnostics)
    * @param synchronous true if the reset domain is synchronous, false if it is asynchronous
    */
  def apply(name: String, synchronous: Boolean)(implicit sourceInfo: SourceInfo): domain.Type =
    super.apply(Property(name), Property(synchronous), Property[Seq[AnyClassType]](Seq.empty))

  /** Create a new, asynchronous reset domain that is asserted when any of its
    * parents are asserted.
    *
    * This reset domain can assert independently of its parents.
    *
    * @param name the name of the new reset domain (which is only used for diagnostics)
    * @param parent a parent reset domain
    * @param extraParents additional parent reset domains
    */
  def derived(name: String, parent: domain.Type, extraParents: domain.Type*)(
    implicit sourceInfo: SourceInfo
  ): domain.Type = {
    val parents = parent +: extraParents
    parents.foreach(requireResetDomain(_, "parent"))
    val ancestors = parents.foldLeft(Property(parents.map(_.asAnyClassType))) { (acc, p) =>
      acc ++ p.field.ancestors.asInstanceOf[Property[Seq[ClassType]]]
    }
    super.apply(Property(name), Property(false), ancestors)
  }

  /** Check whether asserting reset in the `source` domain also asserts the reset
    * in the `destination` domain.
    *
    * This is true when `destination` is `source` or is derived from it.
    */
  def resets(source: domain.Type, destination: domain.Type)(implicit sourceInfo: SourceInfo): Property[Boolean] = {
    requireResetDomain(source, "source")
    requireResetDomain(destination, "destination")
    val ancestors = destination.field.ancestors.asInstanceOf[Property[Seq[ClassType]]]
    source.asAnyClassType === destination.asAnyClassType || ancestors.contains(source)
  }

  /** Check whether data can cross from the `source` reset domain to the
    * `destination` reset domain without reset synchronization.
    *
    * This is true when the `source` reset domain is synchronous or asserting
    * the `source` reset domain also asserts the `destination` reset domain.
    *
    * @note This is only a _reset_ domain check and does not check _clock_
    * domain legality.
    */
  def canCross(source: domain.Type, destination: domain.Type)(implicit sourceInfo: SourceInfo): Property[Boolean] = {
    val ancestry = resets(source, destination)
    source.field.synchronous.asInstanceOf[Property[Boolean]] || ancestry
  }

  /** Assert that data can cross from the `source` reset domain to the
    * `destination` reset domain without reset synchronization.
    */
  def assertCanCross(source: domain.Type, destination: domain.Type)(implicit sourceInfo: SourceInfo): Unit = {
    val condition = canCross(source, destination)
    val sourceName = source.field.name.asInstanceOf[Property[String]]
    val destinationName = destination.field.name.asInstanceOf[Property[String]]
    condition.assert(
      Property("Crossing from reset domain '") ++ sourceName ++ Property("' to '") ++ destinationName ++
        Property(
          "' needs reset synchronization: the source reset is asynchronous and does not also asynchronously reset the destination."
        )
    )
  }

}
