import PglScheduleChecks
import NightstreamFPrime.Spec.Compression.Akita.Replay.CausalTrace
import NightstreamFPrime.Spec.Compression.Akita.Replay.PlanBits

set_option autoImplicit false
set_option maxHeartbeats 3000000

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

/-- The key and the count of the field draw directly after the work of the stage `k`. -/
def fieldDraw20 (k : ℕ) : Option (Key × ℕ) :=
  (sk20[workIndices20.getD k 0 + 1]?).bind fun x =>
    match x.1 with
    | .challenge key count => some (key, count)
    | _ => none

/-- The level and the family of the group `g` of the fold draw of the stage `k`: the operation
`g` after the work, when it is one of the draws of the stage. -/
def foldDraw20 (k g : ℕ) : Option (ℕ × FoldGroup) :=
  (sk20[workIndices20.getD k 0 + 1 + g]?).bind fun x =>
    match x.1 with
    | .squeeze level group G => if group = g ∧ g < drawCount20 k then some (level, G) else none
    | _ => none

/-- The stage `k` has a field draw of one or more values exactly when it is not a fold stage. -/
def fieldFits20 (k : ℕ) : Bool :=
  match fieldDraw20 k with
  | some (_, count) => !starts20.contains k && decide (count ≠ 0)
  | none => starts20.contains k

/-- Each draw of the stage `k` is a group of a fold draw whose message has bytes exactly when the
stage is a fold stage. -/
def foldFits20 (k : ℕ) : Bool :=
  (List.range (drawCount20 k)).all fun g =>
    match foldDraw20 k g with
    | some (_, G) => starts20.contains k && decide (G.messageBytes ≠ 0)
    | none => !starts20.contains k

/-- Each stage of the skeleton of `layout20` that is not in `starts20` has a field draw of one or
more values, and no stage of `starts20` has one. -/
theorem skeleton20_fields : (List.range 473).all fieldFits20 = true := by checkAkitaStageRanges

/-- Each draw of a stage of `starts20` is a group of a fold draw whose message has bytes, and no
other stage has a fold draw. -/
theorem skeleton20_folds : (List.range 473).all foldFits20 = true := by checkAkitaStageRanges

/-- The fold draw of the stage 1 has three groups, and that of each other fold stage has one. -/
theorem drawCounts20 : starts20.map drawCount20 = [3, 1, 1, 1, 1, 1, 1] := by decide +kernel

/-- Each operation before the field draw of the stage `k` that writes its key is a field draw. -/
def offsetFits20 (k : ℕ) : Bool :=
  match fieldDraw20 k with
  | some (key, _) => (drawnCount key (sk20.take (workIndices20.getD k 0 + 1))).isSome
  | none => true

/-- No operation before the group `g` of the fold draw of the stage `k` is a squeeze of this
group of its level. -/
def freshFits20 (k : ℕ) : Bool :=
  (List.range (drawCount20 k)).all fun g =>
    match foldDraw20 k g with
    | some (level, _) =>
        (squeezeOf level g (sk20.take (workIndices20.getD k 0 + 1 + g))).isNone
    | none => true

/-- In the skeleton of `layout20`, only field draws write the key of a field draw before it. -/
theorem skeleton20_offsets : (List.range 473).all offsetFits20 = true := by checkAkitaStageRanges

/-- In the skeleton of `layout20`, each group of a level has one squeeze. -/
theorem skeleton20_fresh : (List.range 473).all freshFits20 = true := by checkAkitaStageRanges

end NightstreamFPrime.Spec.Compression.Akita.Replay
