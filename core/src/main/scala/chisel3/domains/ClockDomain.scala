// SPDX-License-Identifier: Apache-2.0

package chisel3.domains

import chisel3.domain
import chisel3.domain.{Domain, Field}
import chisel3.experimental.UnlocatableSourceInfo
import chisel3.properties.{Path, Property, Registry}

/** A Clock Domain
  *
  * This represents a collection of signals that toggle together.  This does not
  * necessarily mean that signals associated with this domain share a clock or
  * will toggle in a predictable way.  I.e., this domain can be used to describe
  * asynchronous signals or static signals (like strap pins).
  *
  * The `clockGate` field is a registry of paths to clock-gate instances associated
  * with this domain. Each newly created domain has its own initially empty registry.
  * For example, given a clock domain `clkDomain` and a clock-gate module instance
  * `gate`, add the instance with:
  * {{{
  * clkDomain.field.clockGate.asInstanceOf[Property[Registry[Path]]].insert(Property(Path(gate)))
  * }}}
  */
object ClockDomain extends Domain()(sourceInfo = UnlocatableSourceInfo) {

  /** Types of clock relationships */
  object Relationship {

    /** A clock relationship */
    sealed trait Type {
      override final def toString: String = this.getClass.getSimpleName.stripSuffix("$").toLowerCase

      final def toProperty: Property[String] = Property(toString)
    }

    /** A synchronous relationship
      *
      * This indicates that two clocks have a deterministic phase relationship
      * and an integer frequency ratio, e.g., `1:1`, `2:1`, or `1:4`.  Both
      * clocks must be derived from the same source via integer multiplication
      * or division, e.g., using a clock divider.
      */
    object Synchronous extends Type

    /** A rational relationship
      *
      * This indicates that two clocks have a deterministic phase relationship
      * and a non-integer rational frequency ratio, e.g., `2:3`.  Both clocks
      * must be derived from a common source clock, e.g., with a
      * phase-locked-loop (PLL).
      */
    object Rational extends Type

    /** Return a boilerplate prelude string for assertions involving two domains.
      */
    private def assertPrelude(A: domain.Type, B: domain.Type): Property[String] = {
      val A_name = A.field.name.asInstanceOf[Property[String]]
      val A_source = A.field.source.asInstanceOf[Property[String]]
      val A_relationship = A.field.relationship.asInstanceOf[Property[String]]
      val B_name = B.field.name.asInstanceOf[Property[String]]
      val B_source = B.field.source.asInstanceOf[Property[String]]
      val B_relationship = B.field.relationship.asInstanceOf[Property[String]]
      Property("Clock domain '") ++ A_name ++ Property(
        "' (with relationship '"
      ) ++ A_relationship ++ Property("' to clock domain '") ++ A_source ++ Property(
        "') and clock domain '"
      ) ++ B_name ++ Property(
        "' (with relationship '"
      ) ++ B_relationship ++ Property("' to clock domain '") ++ B_source ++ Property(
        "')"
      )
    }

    /** Generate an assertion that two domains have a synchronous relationship.
      *
      * This is a building block of writing safe clock domain synchronizers.
      *
      * @param A the first domain
      * @param B the second domain
      */
    def assertSynchronous(A: domain.Type, B: domain.Type): Unit = {
      val A_source = A.field.source.asInstanceOf[Property[String]]
      val A_relationship = A.field.relationship.asInstanceOf[Property[String]]
      val B_source = B.field.source.asInstanceOf[Property[String]]
      val B_relationship = B.field.relationship.asInstanceOf[Property[String]]
      val sync = Property(ClockDomain.Relationship.Synchronous.toString)
      (A_source === B_source && A_relationship === sync && B_relationship === sync)
        .assert(
          assertPrelude(A, B) ++ Property(
            " are not synchronously related to each other.  They must have the same clock domain source and a synchronous relationship."
          )
        )
    }

    /** Generate an assertion that two domains have a rational or synchronous relationship.
      *
      * This is a building block of writing safe clock domain synchronizers.
      *
      * @param A the first domain
      * @param B the second domain
      */
    def assertRational(A: domain.Type, B: domain.Type): Unit = {
      val A_source = A.field.source.asInstanceOf[Property[String]]
      val A_relationship = A.field.relationship.asInstanceOf[Property[String]]
      val B_source = B.field.source.asInstanceOf[Property[String]]
      val B_relationship = B.field.relationship.asInstanceOf[Property[String]]
      val sync = Property(ClockDomain.Relationship.Synchronous.toString)
      val rational = Property(ClockDomain.Relationship.Rational.toString)
      (A_source === B_source && (A_relationship === sync || A_relationship === rational) && (B_relationship === sync || B_relationship === rational))
        .assert(
          assertPrelude(A, B) ++ Property(
            " are not synchronously or rationally related to each other.  They must have the same clock domain source and a synchronous or rational relationship."
          )
        )
    }

  }

  override def fields: Seq[(String, Field.Type)] = Seq(
    "name" -> Field.String,
    "source" -> Field.String,
    "relationship" -> Field.String,
    "clockGate" -> Field.Registry(Field.Path)
  )

  /** Create a new clock domain that is asynchronous to all other domains.
    *
    *
    * @param name the name of this domain
    */
  def apply(name: String): chisel3.domain.Type =
    ClockDomain(Property(name), Property(name), Relationship.Synchronous.toProperty, Registry[Path]())

  /** Create a derived clock domain.
    *
    * @param synchronousTo the source domain from which this clock domain is derived
    * @param suffix a naming suffix to apply to this domain
    * @see [[synchronous]]
    */
  @deprecated(
    message = "use the more exact `synchronous` or `rational` to create a derived clock",
    since = "Chisel 7.12.0"
  )
  def derived(synchronousTo: chisel3.domain.Type, suffix: String): chisel3.domain.Type =
    synchronous(synchronousTo, suffix)

  /** Create a new clock domain with a synchronous relationship to another clock domain.
    *
    * @param source the domain with which the new domain has a synchronous relationship
    * @param suffix a naming suffix to apply to this domain
    */
  def synchronous(source: chisel3.domain.Type, suffix: String): chisel3.domain.Type =
    ClockDomain(
      Property.concat(source.field.name.asInstanceOf[Property[String]], Property(suffix)),
      source.field.name,
      Relationship.Synchronous.toProperty,
      Registry[Path]()
    )

  /** Create a new clock domain with a rational relationship to another clock domain.
    *
    * @param source the domain with which the new domain has a rational relationship
    * @param suffix a naming suffix to apply to this domain
    */
  def rational(source: chisel3.domain.Type, suffix: String): chisel3.domain.Type =
    ClockDomain(
      Property.concat(source.field.name.asInstanceOf[Property[String]], Property(suffix)),
      source.field.name,
      Relationship.Rational.toProperty,
      Registry[Path]()
    )

}
