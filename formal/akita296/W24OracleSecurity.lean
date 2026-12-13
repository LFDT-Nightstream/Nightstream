import W24OracleProgram

/-! DR-034 Small in the independent full-prefix oracle model.
Akita Theorem 10.45 bounds joint acceptance and failure of recovery. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal

open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open Starstream (Oracle Randomness)
open Starstream.AtSetup (matrixSuccess game)
open Starstream.Work (budget time)
open W24 (SetupVector Index)
open scoped BigOperators
attribute [local instance low] Classical.propDecidable

noncomputable section

section

variable {Id Seed : Type} (cfg : Protocol Id) {extra limit : ℕ} (a : Metered Id Seed extra limit) (s : SetupVector)

def Miss (sample : Randomness Id (Seed × Source Id)) : Prop :=
  let sub := (compiled a s sample.1).run sample.2.1
  Accepts cfg s sub (feed sample.1.2 sample.2.1) ∧
    ¬ Sealed.Extracted cfg.registry (compiled a) s sample.1 sample.2

theorem miss_sealed (pin : Sealed.Pinned s) (sample : Randomness Id (Seed × Source Id))
    (bad : Miss cfg a s sample) : Sealed.Miss cfg.registry (compiled a) s sample := by
  refine ⟨?_, bad.2⟩
  rw [path_frame]
  exact to_sealed cfg s _ pin _ _ bad.1

variable [Finite Id] [Fintype Seed]

def missedRecovery : ℝ :=
  𝔼 sample : Randomness Id (Seed × Source Id), if Miss cfg a s sample then (1 : ℝ) else 0

theorem marginal :
    falseAcceptance cfg a s =
      𝔼 sample : Randomness Id (Seed × Source Id),
        if Wrong cfg s ((compiled a s sample.1).run sample.2.1) (feed sample.1.2 sample.2.1)
          then (1 : ℝ) else 0 := by
  refine Eq.trans ?_ (Starstream.lift_probability (fun seed table =>
    if Wrong cfg s ((compiled a s seed).run table) (feed seed.2 table) then 1 else 0))
  unfold falseAcceptance
  rw [expect_pair]
  refine Finset.expect_congr rfl fun seed _ => ?_
  exact (adaptive a s seed (fun fs sub => if Wrong cfg s sub fs then (1 : ℝ) else 0)).symm

theorem false_le_miss (pin : Sealed.Pinned s) :
    falseAcceptance cfg a s ≤ missedRecovery cfg a s := by
  rw [marginal]
  refine Finset.expect_le_expect fun sample _ => ?_
  split
  · rename_i bad
    have h := wrong_original cfg a s pin sample.1.1 sample.1.2 sample.2.1 bad
    have m : Miss cfg a s sample :=
      ⟨bad.1, (Sealed.false_misses cfg.registry (compiled a) s sample h).2⟩
    exact (ite_eq_left m).symm.le
  · split <;> norm_num

theorem miss_le_sealed (pin : Sealed.Pinned s) :
    missedRecovery cfg a s ≤ Sealed.missedRecovery cfg.registry (compiled a) s := by
  refine Finset.expect_le_expect fun sample _ => ?_
  split
  · rename_i bad
    exact (ite_eq_left (miss_sealed cfg a s pin sample bad)).symm.le
  · split <;> norm_num

end

variable {Id Seed : Type} (cfg : Protocol Id) (a : Adversary Id Seed) (s : SetupVector)
  [Finite Id] [Fintype Seed] [Nonempty Seed] (streamFees : W24.Lazy.StreamFees) (fees : W24.SolverFees)

theorem ten_bit (pin : Sealed.Pinned s)
    (msis : ∀ i : Index, matrixSuccess cfg.registry (program (compiled a)) (budget streamFees) fees s i ≤
      1 / 2 ^ 18)
    (lane : game cfg.registry (program (compiled a)) (budget streamFees) s (Compact.lane cfg.registry) ≤
      1 / 2 ^ 13)
    (state : game cfg.registry (program (compiled a)) (budget streamFees) s (Compact.state cfg.registry) ≤
      1 / 2 ^ 13)
    (chain : game cfg.registry (program (compiled a)) (budget streamFees) s (Compact.chain cfg.registry) ≤
      1 / 2 ^ 13)
    (eta : game cfg.registry (program (compiled a)) (budget streamFees) s (Compact.eta cfg.registry) ≤
      1 / 2 ^ 13) :
    falseAcceptance cfg a s ≤ missedRecovery cfg a s ∧
    missedRecovery cfg a s ≤ 189 / 2 ^ 18 ∧
    falseAcceptance cfg a s < 1 / 2 ^ 10 :=
  Starstream.close_ten _ _ (false_le_miss cfg a s pin) ((miss_le_sealed cfg a s pin).trans
    (Sealed.ten_bit cfg.registry (compiled a) s streamFees fees (registered a) msis lane state chain eta).2.1)

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.miss_sealed
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.marginal
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.false_le_miss
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.miss_le_sealed
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.ten_bit

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal
