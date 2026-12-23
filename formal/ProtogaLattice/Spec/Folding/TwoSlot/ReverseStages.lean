import Mathlib.Probability.ProbabilityMassFunction.Constructions

/-!
# Reverse-walk visits and stage failure events

Adapted from SuperNeo at `96fddfbc`,
`formal/nightstream-fprime/NightstreamFPrime/Spec/HyperNova/ReverseStages.lean` (Apache-2.0; see
`NOTICE`). Only the visits and the stage failure event are kept. The one-fold adversary, its
extractor and HyperNova Assumption 1 are `Protocols.IVC.NifsAdversary`, `NifsExtractor` and
`Assumption1` of `Spec/IVC/Scheme/Construction2.lean`.
-/

namespace ProtogaLattice.Protocols.TwoSlot.ReverseStages

open scoped BigOperators ENNReal

variable {Visit Attempt Answer : Type}

theorem event_ne_top {Sample : Type} (distribution : PMF Sample) (event : Set Sample) :
    distribution.toOuterMeasure event ≠ ∞ := by
  rw [PMF.toOuterMeasure_apply]
  exact distribution.tsum_coe_indicator_ne_top event

variable (attemptOf : Visit → Option Attempt) (back : Visit → Answer → Visit)
  (Succeeds : Attempt → Prop) (Extracted : Attempt → Answer → Prop)

/-- The visit after the answers `results`, one step back per answer. -/
def visitAfter (input : Visit) (results : List Answer) : Visit :=
  results.foldl back input

/-- Stage `j` fails: its visit has an attempt that succeeds, and its answer does not extract. -/
def StageFails (input : Visit) (results : List Answer) (j : Nat) : Prop :=
  ∃ attempt answer, attemptOf (visitAfter back input (results.take j)) = some attempt ∧
    results[j]? = some answer ∧ Succeeds attempt ∧ ¬ Extracted attempt answer

theorem visitAfter_cons (input : Visit) (answer : Answer) (rest : List Answer) (j : Nat) :
    visitAfter back input ((answer :: rest).take (j + 1)) =
      visitAfter back (back input answer) (rest.take j) := by
  simp [visitAfter, List.take_succ_cons]

end ProtogaLattice.Protocols.TwoSlot.ReverseStages
