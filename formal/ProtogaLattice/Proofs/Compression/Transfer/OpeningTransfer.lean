import ProtogaLattice.Spec.Compression.Transfer.Lane
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening

/-!
# Transferring a verified run statement through coupled opening tapes (DR-028 §7)
-/

namespace ProtogaLattice.Exec.IVC.Lane

open Compression.Game Protocols.IVC Circuit
open scoped BigOperators

theorem chance_joint_le {R D : Type} [Fintype R] [Fintype D] [Nonempty R] [Nonempty D]
    (shuffle : Equiv.Perm (R × D)) (real : R → Prop) (ideal : D → Prop) (miss : R × D → Prop)
    (covers : ∀ t, real t.1 → ideal (shuffle t).2 ∨ miss t) :
    chance real ≤ chance ideal + chance miss := by
  classical
  have realLaw : chance (fun t : R × D => real t.1) = chance real := by
    unfold chance
    rw [← Finset.univ_product_univ, Finset.expect_product]
    apply Finset.expect_congr rfl
    intro r _
    exact Fintype.expect_const (ι := D) (if real r then (1 : ℝ) else 0)
  have idealLaw : chance (fun t : R × D => ideal (shuffle t).2) = chance ideal := by
    unfold chance
    apply Eq.trans (Fintype.expect_equiv shuffle _ (fun t => if ideal t.2 then (1 : ℝ) else 0)
      fun _ => rfl)
    rw [← Finset.univ_product_univ, Finset.expect_product]
    exact Fintype.expect_const (ι := R) (chance ideal)
  rw [← realLaw, ← idealLaw]
  unfold chance
  rw [← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro t _
  by_cases h : real t.1
  · rcases covers t h with hi | hm
    · simp [h, hi]
      positivity
    · simp [h, hm]
      positivity
  · simp only [h, ite_false]
    positivity

attribute [local instance] fact_nonSquare_v1

variable {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)

/-- A real acceptance misses when the ideal opening fails to recover its step count,
initial state and final state for the selected run. Rejected byte strings incur zero loss. -/
def openingMiss (verify : List Bool → Option (Runs (v1Runs h8 seed B spans))) (c : Fin k)
    (bytes : List Bool) (res : Result (v1Runs h8 seed B spans)) : Prop :=
  ∃ runs, verify bytes = some runs ∧ ¬ ∃ o, res = some (some o) ∧
    (runs c).steps = (o.1 c).steps ∧ (runs c).z0 = (o.1 c).z0 ∧ (runs c).zn = (o.1 c).zn

/-- Every permutation of the joint uniform tapes preserves each marginal. The only loss
needed for false-history transfer is failure to recover an accepted public statement. -/
theorem verified_history_le_opening_miss {R : Type} [Fintype R] [Nonempty R]
    (bytes : R → List Bool) (verify : List Bool → Option (Runs (v1Runs h8 seed B spans))) (c : Fin k)
    (S : CompressSetup (v1Runs h8 seed B spans)) (queries : ℕ) (st : Strategy (Result (v1Runs h8 seed B spans)))
    (shuffle : Equiv.Perm (R × Draws st (restore S.game queries []))) :
    chance (fun r => verifiedFalseHistory h8 seed B spans verify c (bytes r)) ≤
      prob st (restore S.game queries []) (FalseHistory c) +
        chance (fun t => openingMiss h8 seed B spans verify c (bytes t.1)
          (play st (restore S.game queries []) (shuffle t).2)) := by
  classical
  let g := restore S.game queries []
  have law : chance (fun d => FalseHistory c (play st g d)) = prob st g (FalseHistory c) := by
    rw [chance, Fintype.expect_eq_sum_div_card, Finset.sum_boole, card_filter_play]
    exact mul_div_cancel_right₀ _ (by exact_mod_cast Fintype.card_ne_zero)
  rw [← law]
  apply chance_joint_le shuffle
  intro t h
  obtain ⟨runs, accepted, absent⟩ := h
  by_cases matchRun : ∃ o, play st g (shuffle t).2 = some (some o) ∧
      (runs c).steps = (o.1 c).steps ∧ (runs c).z0 = (o.1 c).z0 ∧ (runs c).zn = (o.1 c).zn
  · obtain ⟨o, played, steps, start, finish⟩ := matchRun
    exact Or.inl ⟨o, played, by simpa only [steps, start, finish] using absent⟩
  · exact Or.inr ⟨runs, accepted, matchRun⟩

open AdaptiveFoldGame

/-- For each budgeted prover the opening extractor couples real and ideal draws. The bound
charges every accepted statement it fails to reproduce, including statements with a true history. -/
def OpeningRecovery {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (budget : MachineProfile) (queries : ℕ) (ε : ℝ) : Prop :=
  ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
    let x := seedBits (List.ofFn seed)
    ∃ (st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)))
      (shuffle : Equiv.Perm ((Fin (bits x.length) → Bool) × Draws st (restore S.game queries []))),
      chance (fun t => openingMiss h8 (List.ofFn seed) B spans verify c (A x t.1)
        (play st (restore S.game queries []) (shuffle t).2)) ≤ ε

theorem transfer_of_opening_recovery {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : Fin 32 → UInt8)
    (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
    (verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    (c : Fin k) (budget : MachineProfile) (queries : ℕ) (ε : ℝ)
    (recover : OpeningRecovery h8 seed B spans S verify c budget queries ε) :
    ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
      ∃ st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)),
        chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans verify c
          (A (seedBits (List.ofFn seed)) r)) ≤ prob st (restore S.game queries []) (FalseHistory c) + ε := by
  intro bits A efficient
  obtain ⟨st, shuffle, bound⟩ := recover bits A efficient
  exact ⟨st, (verified_history_le_opening_miss h8 _ B spans _ verify c S queries st shuffle).trans
    (add_le_add_right bound _)⟩

end ProtogaLattice.Exec.IVC.Lane
