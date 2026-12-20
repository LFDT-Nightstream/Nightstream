import NightstreamFPrime.Spec.Compression.Akita.Replay.Prefix
import W24SetupLaw
import W24CreateKernelFamily

set_option autoImplicit false
set_option maxRecDepth 16384
set_option exponentiation.threshold 5000
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24

open scoped BigOperators
attribute [local instance low] Classical.propDecidable

namespace Pages

open NightstreamFPrime.Spec.AjtaiSetupV1.Rejection
open NightstreamFPrime.Spec.Compression.Akita

noncomputable def abort : ℝ := 1 - success

theorem abort_eq :
    abort = 𝔼 b : Blocks, if Good b then (0 : ℝ) else 1 := by
  unfold abort success
  rw [← Finset.expect_const (Finset.univ_nonempty (α := Blocks)) (1 : ℝ),
    ← Finset.expect_sub_distrib]
  exact Finset.expect_congr rfl fun b _ => by split <;> norm_num

private theorem page_abort_le (j : Fin 256) :
    (𝔼 b : Blocks, if StreamFallback 4096 (b j) then (1 : ℝ) else 0) ≤ 1 / 2 ^ 2925 := by
  rw [Finset.expect_eq_sum_div_card, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul,
    mul_one, Finset.card_univ]
  refine (Replay.short_fraction (count := 4160) j).le.trans ?_
  have chance := streamFallback_chance_le (bound := wordCount) (count := 4160)
    (degree := Replay.Setup.pageSize) fieldModulus_le (by decide) (by decide)
  have cast := (Rat.cast_le (K := ℝ)).mpr chance
  simp only [Rat.cast_div, Rat.cast_mul, Rat.cast_pow, Rat.cast_natCast] at cast
  refine cast.trans ?_
  change ((Nat.choose 4160 65 : ℕ) : ℝ) * ((59 : ℕ) : ℝ) ^ 65 /
    (((2 ^ 64 : ℕ) : ℝ) ^ 65) ≤ _
  have count : (Nat.choose 4160 65 : ℝ) ≤ (4160 : ℝ) ^ 65 := by
    exact_mod_cast Nat.choose_le_pow 4160 65
  refine (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right count (by positivity))
    (by positivity)).trans ?_
  norm_num

/-- Akita (36) for independent pages with 64 spare words per page. -/
theorem abort_le : abort ≤ 1 / 2 ^ 2917 := by
  rw [abort_eq]
  calc
    _ ≤ 𝔼 b : Blocks, ∑ j, if StreamFallback 4096 (b j) then (1 : ℝ) else 0 := by
      refine Finset.expect_le_expect fun b _ => ?_
      split
      · exact Finset.sum_nonneg fun _ _ => by split <;> norm_num
      · rename_i bad
        obtain ⟨j, short⟩ := not_forall.mp bad
        refine le_trans ?_ (Finset.single_le_sum (f := fun k =>
          if StreamFallback 4096 (b k) then (1 : ℝ) else 0)
          (fun _ _ => by split <;> norm_num) (Finset.mem_univ j))
        exact (ite_eq_left (not_not.mp short)).symm.le
    _ ≤ ∑ _j : Fin 256, (1 : ℝ) / 2 ^ 2925 := by
      rw [Finset.expect_sum_comm]
      exact Finset.sum_le_sum fun j _ => page_abort_le j
    _ = _ := by rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; norm_num

theorem reject_le (score : Output → ℝ) (nonneg : ∀ s, 0 ≤ score s) :
    (𝔼 b : Blocks, if Good b then score (vector b) else 0) ≤ 𝔼 s, score s := by
  rw [law]
  exact mul_le_of_le_one_left (Finset.expect_nonneg fun s _ => nonneg s) success_range.2

theorem charge_abort_le (score : Output → ℝ) (nonneg : ∀ s, 0 ≤ score s) :
    (𝔼 b : Blocks, if Good b then score (vector b) else 1) ≤
      (𝔼 s, score s) + 1 / 2 ^ 2917 := by
  refine le_trans ?_ (add_le_add (reject_le score nonneg) abort_le)
  rw [abort_eq, ← Finset.expect_add_distrib]
  exact Finset.expect_le_expect fun b _ => by split <;> simp

end Pages

namespace Starstream.AtSetup

open W24 (SetupVector Index)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

variable {Id Seed A : Type} [SystemRows A]
  (registry : Id → A) (program : Program Id Seed) (prices : Budget) (fees : W24.SolverFees)
  [Fintype Seed]

theorem family_average :
    (𝔼 s : SetupVector, familySuccess registry program prices fees s) =
      ∑ i : Index, Starstream.matrixSuccess registry program prices fees i := by
  simp only [familySuccess_eq]
  rw [Finset.expect_sum_comm]
  exact Finset.sum_congr rfl fun i _ => kernel_average registry program prices fees i

theorem family_conditional :
    (𝔼 b : Pages.Blocks, if Pages.Good b then
        familySuccess registry program prices fees (Pages.vector b) else 0) / Pages.success =
      ∑ i : Index, Starstream.matrixSuccess registry program prices fees i :=
  (Pages.conditional_law (fun s => familySuccess registry program prices fees s)).trans
    (family_average registry program prices fees)

theorem family_reject_le :
    (𝔼 b : Pages.Blocks, if Pages.Good b then
        familySuccess registry program prices fees (Pages.vector b) else 0) ≤
      ∑ i : Index, Starstream.matrixSuccess registry program prices fees i := by
  rw [← family_average]
  apply Pages.reject_le (fun s => familySuccess registry program prices fees s)
  intro s
  unfold familySuccess
  exact Finset.expect_nonneg fun _ _ => by split <;> norm_num

end Starstream.AtSetup
end ProtogaLattice.Akita.Fresh24

#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.abort_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.abort_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.reject_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Pages.charge_abort_le
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.family_average
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.family_conditional
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.AtSetup.family_reject_le
