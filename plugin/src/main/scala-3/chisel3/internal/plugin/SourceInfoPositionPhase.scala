// SPDX-License-Identifier: Apache-2.0

package chisel3.internal.plugin

import dotty.tools.dotc.ast.tpd.*
import dotty.tools.dotc.core.Contexts.*
import dotty.tools.dotc.core.Names.termName
import dotty.tools.dotc.core.Symbols.*
import dotty.tools.dotc.plugins.PluginPhase
import dotty.tools.dotc.transform.{Inlining, Pickler}
import dotty.tools.dotc.util.Spans.Span

/** Moves the position of `SourceInfo.materialize` references so that the
  * `SourceInfo` macro reports the same location as it does in Scala 2.
  *
  * When the Scala 3 typer infers an implicit argument, it gives the argument a zero-extent
  * position at the *end* of the application receiving it (`tree.span.endPos` in
  * `Typer.addImplicitArgs`). `Position.ofMacroExpansion` reports that position, so
  * for `def &&(that: Bool)(using SourceInfo)`, `a && b` is attributed to the end of `b`.
  *
  * Scala 2 instead positions inferred implicit arguments at the *point* (focus) of the
  * application (`fun.pos.focus`), e.g. the operator in `a && b` or the open paren in `f(x)`.
  *
  * This phase runs before `Inlining` (where macros are expanded). It moves inferred arguments
  * to the point of the application and explicit references to the point of the reference,
  * since the macro reads the start of the expansion span.
  */
class ChiselSourceInfoPositionPhase extends PluginPhase {
  val phaseName: String = "chiselSourceInfoPositionPhase"
  override val runsAfter = Set(Pickler.name)
  override val runsBefore = Set(Inlining.name)

  private var materializeSym: Symbol = NoSymbol

  override def prepareForUnit(tree: Tree)(using Context): Context = {
    val sourceInfoModule = getModuleIfDefined("chisel3.experimental.SourceInfo")
    materializeSym =
      if (sourceInfoModule.exists) sourceInfoModule.info.member(termName("materialize")).symbol
      else NoSymbol
    ctx
  }

  private def isMaterialize(tree: Tree)(using Context): Boolean =
    materializeSym.exists && tree.symbol == materializeSym

  private def focusMaterialize(tree: Tree)(using Context): Tree =
    if (isMaterialize(tree)) tree.withSpan(tree.span.focus) else tree

  override def transformIdent(tree: Ident)(using Context): Tree = focusMaterialize(tree)

  override def transformSelect(tree: Select)(using Context): Tree = focusMaterialize(tree)

  /** An argument that was inferred (rather than written) by the typer: a reference to
    * `SourceInfo.materialize` with a zero-extent span at the end of the function part.
    */
  private def isInferredMaterialize(arg: Tree, fun: Tree)(using Context): Boolean =
    isMaterialize(arg) &&
      arg.span.isZeroExtent &&
      fun.span.exists &&
      arg.span.start == fun.span.end

  /** The point of `fun` that Scala 2 would use for implicit arguments. */
  private def applicationPoint(fun: Tree)(using Context): Option[Span] = {
    // For `f(x)` the parser gives the Apply a source-derived span whose point is the open paren.
    // Desugared infix ops (`a && b`) get a synthetic Apply span, but the Select does carry the
    // operator as its point.
    val candidate =
      if (fun.span.exists && fun.span.isSourceDerived) fun.span
      else methPart(fun).span
    Option.when(candidate.exists)(Span(candidate.point))
  }

  override def transformApply(tree: Apply)(using Context): Tree = {
    if (!tree.args.exists(isInferredMaterialize(_, tree.fun))) tree
    else
      applicationPoint(tree.fun) match {
        case None => tree
        case Some(span) =>
          val args = tree.args.map { arg =>
            if (isInferredMaterialize(arg, tree.fun)) arg.withSpan(span) else arg
          }
          cpy.Apply(tree)(tree.fun, args)
      }
  }
}
