import Mathlib.Probability.ProbabilityMassFunction.Constructions

/-! # One-fold experiments and failure events from SuperNeo -/

/- Adapted from LFDT-Nightstream/SuperNeo-deprecated at 96fddfbc260ae200ef2796ad1af672c6315b38c1,
formal/nightstream-fprime/NightstreamFPrime/Spec/HyperNova/ReverseStages.lean (Apache-2.0).
Only the one-fold experiment and failure events are used here. -/
namespace ProtogaLattice.Research.TwoAccumulator.ReverseStages

open scoped BigOperators ENNReal

variable {Visit Attempt Answer : Type}

theorem event_ne_top {Sample : Type} (distribution : PMF Sample) (event : Set Sample) :
    distribution.toOuterMeasure event ≠ ∞ := by
  rw [PMF.toOuterMeasure_apply]
  exact distribution.tsum_coe_indicator_ne_top event

/-- HyperNova Definition 7 adversary for one fold. -/
structure NifsAdversary (Attempt : Type) where
  Tape : Type
  tape : PMF Tape
  run : Tape → Option Attempt

structure NifsExtractor (Answer : Type) (adversary : NifsAdversary Attempt) where
  Coins : Type
  coins : PMF Coins
  run : adversary.Tape → Coins → Answer

noncomputable def NifsExtractor.law {adversary : NifsAdversary Attempt}
    (extractor : NifsExtractor Answer adversary) : PMF (adversary.Tape × extractor.Coins) :=
  adversary.tape.bind fun tape => extractor.coins.map (tape, ·)

variable (attemptOf : Visit → Option Attempt) (back : Visit → Answer → Visit)
  (Succeeds : Attempt → Prop) (Extracted : Attempt → Answer → Prop)

def ExtractionFails (adversary : NifsAdversary Attempt) (extractor : NifsExtractor Answer adversary)
    (draw : adversary.Tape × extractor.Coins) : Prop :=
  ∃ attempt, adversary.run draw.1 = some attempt ∧ Succeeds attempt ∧
    ¬ Extracted attempt (extractor.run draw.1 draw.2)

/-- HyperNova errata Assumption 1 in Definition 7 form. -/
def Assumption1 (Admitted : NifsAdversary Attempt → Prop)
    (Efficient : (adversary : NifsAdversary Attempt) → NifsExtractor Answer adversary → Prop)
    (error : NifsAdversary Attempt → ℝ) : Prop :=
  ∀ adversary, Admitted adversary → ∃ extractor : NifsExtractor Answer adversary,
    Efficient adversary extractor ∧
      (extractor.law.toOuterMeasure
        {draw | ExtractionFails Succeeds Extracted adversary extractor draw}).toReal ≤
        error adversary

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

end ProtogaLattice.Research.TwoAccumulator.ReverseStages
