import ProtogaLattice.Proofs.Folding.Lane.Extraction.Singleton.Extraction
import ProtogaLattice.Proofs.IVC.Scheme.WitnessKnowledge

/-!
# Reachable terminal extraction from admitted singleton folds
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ReachableTerminal

open Protocols.IVC Circuit

attribute [local instance] fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)

def Openings : Prop :=
  ∀ f : FoldClaim (a.lane seed).types, f.folds < 64 → f.Accepted (a.scheme seed) (a.relation seed) →
    ∃ o, f.Extracted (a.relation seed) o

theorem circuit : (a.scheme seed).CircuitSound (a.relation seed) :=
  (a.lane seed).circuitSound (v1LaneLayout a.room seed a.block a.spans) v1LaneGamma 1 Params.v1.chainMSIS
    (laneFprime_v1_sound a.room seed a.block a.spans a.fits)

theorem finish (openings : Openings a seed)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness) (k : ℕ) (cap : k ≤ 64)
    (p : Pending (a.lane seed).types) (reached : Reached a seed c p)
    (good : p.Good (a.scheme seed) (a.relation seed) k c) :
    ∃ result, Reached a seed c (.done result) ∧ result.Valid (a.scheme seed) (a.relation seed) c := by
  induction k generalizing p with
  | zero =>
    cases p with
    | done e => exact ⟨e,reached,good⟩
    | fold i _ _ _ _ =>
      have lo := good.1
      have hi := good.2.1
      omega
  | succ k ih =>
    cases p with
    | done e => exact ⟨e,reached,good⟩
    | fold i z0 zi ws f =>
      have hi := good.2.1
      have index := good.2.2.2.1
      obtain ⟨o,found⟩ := openings f (by omega) good.2.2.2.2.1
      have step : ∀ j x y w g, (Pending.fold i z0 zi ws f) = .fold j x y w g → g.Extracted (a.relation seed) o := by
        rintro _ _ _ _ _ h; cases h; exact found
      exact ih (by omega) _ (.advance reached step) (Pending.good_advance (circuit a seed) good step)

theorem accepted (openings : Openings a seed)
    (c : Claim (a.lane seed).types (a.lane seed).types.RunningWitness)
    (cap : c.steps ≤ 64) (accepts : clearAccepts a seed c) :
    ∃ result, Reached a seed c (.done result) ∧ result.Valid (a.scheme seed) (a.relation seed) c := by
  have clear := ((a.lane seed).verifyAccepts c.steps c.z0 c.zn c.proof).mp accepts
  apply finish a seed openings c c.steps cap _ .start
  apply Pending.good_start _ (le_refl _)
  exact (a.scheme seed).accepts_mono (fun _ _ _ h =>
    (a.lane seed).finalCheck_relaxes v1LaneGamma (v1LaneGamma_ge a.room seed a.block a.spans) h) clear

theorem of_stage (wire : StageWire (a.lane seed).types) (foldCost extractCost : MachineProfile) {ε : ℝ}
    (a1 : Assumption1 (a.scheme seed) (a.relation seed) (foldAdmitted foldCost wire) (extractorEfficient extractCost wire) ε)
    (loss : ε < 1)
    (space : ∀ f : FoldClaim (a.lane seed).types, f.folds < 64 → f.Accepted (a.scheme seed) (a.relation seed) →
      (wire.fold.encode (some f)).length + 14 ≤ foldCost.control)
    (time : ∀ n, n+2 ≤ foldCost.time.eval n) : Openings a seed :=
  fun f cap valid => SingletonFoldExtraction.extracted_within _ _ wire foldCost extractCost a1 loss f valid (space f cap valid) time

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.ReachableTerminal
