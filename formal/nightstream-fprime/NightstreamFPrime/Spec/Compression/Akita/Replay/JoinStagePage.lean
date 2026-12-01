import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinBound
import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDrawsGuard
import NightstreamFPrime.Spec.Compression.Akita.Replay.Resolve

/-! Two transcripts with the same answers have the same readings of their answers
(`Prefix.views_of_replies`), and `Tier.Agrees` holds on both (`Tier.Agrees.congr`; Akita revision
`d50f700`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix Packs Samples
  countDraws Address)
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)

open Replayer

section Congr

variable {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
  [Fintype Slot] {total : ℕ}

/-- Two transcripts with the same answers have the same readings of their answers. -/
theorem Prefix.views_of_replies {Reply β : Type} {point point' : Prefix Wire Reply total}
    (replies : ∀ k, point'.reply k = point.reply k) (h : Reply → β) :
    (point'.rest.map fun move => h move.1) = point.rest.map fun move => h move.1 := by
  refine List.ext_getElem? fun k => ?_
  have same : (point'.rest[k]?).map Prod.fst = (point.rest[k]?).map Prod.fst := replies k
  have step := congrArg (Option.map h) same
  rw [Option.map_map, Option.map_map] at step
  rw [List.getElem?_map, List.getElem?_map]
  exact step

omit [∀ b, Zero (Ring b)] in
/-- `Tier.Agrees` holds on a second transcript with the same answers and the same checks of the
level at its fold stage. -/
theorem Tier.Agrees.congr {T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source}
    {c : (b : Block) → Ring b} {path : List Move} {source : Source}
    {point point' : Prefix Wire (Option Coord → Slot) total}
    (replies : ∀ k, point'.reply k = point.reply k)
    (check : T.check (point'.wire T.start) = T.check (point.wire T.start))
    (agrees : Tier.Agrees T c path source point) : Tier.Agrees T c path source point' := by
  obtain ⟨⟨reply, answered, decoded⟩, samples⟩ := agrees
  refine ⟨⟨reply, (replies _).trans answered, decoded⟩, ?_⟩
  rw [check, List.map_drop, List.map_take, Prefix.views_of_replies replies view,
    ← List.map_take, ← List.map_drop]
  exact samples

end Congr

end NightstreamFPrime.Spec.Compression.Akita.Replay
