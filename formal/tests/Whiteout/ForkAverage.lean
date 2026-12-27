import tests.Whiteout.ForkTwo

/-! # Averaging the three-response bound over prover coins -/

namespace Whiteout.Forking
open ProtogaLattice.Compression.Game Finset
open scoped BigOperators Classical
noncomputable section

variable {S U V : Type} [Fintype S] [Fintype U] [Fintype V]

theorem joint_chance (a : S → U → Prop) :
    chance (fun p : S × U => a p.1 p.2) = 𝔼 s, chance (a s) := by
  unfold chance
  rw [← univ_product_univ,expect_product]

theorem average_cubic [Nonempty S] (a : S → U → Prop) (b : S → V → Prop)
    {Q μ e : ℝ} (pos : 0 < Q)
    (scaled : ∀ s τ, 0 ≤ τ → 3 * τ^2 * chance (a s) ≤ chance (b s) + Q * penalty μ τ)
    (he : 0 ≤ e) (win : e + Q * (2 * μ) ≤ chance (fun p : S × U => a p.1 p.2)) :
    e^3 / Q^2 ≤ chance (fun p : S × V => b p.1 p.2) := by
  rw [joint_chance] at win ⊢
  let τ := e / Q
  have ht : 0 ≤ τ := div_nonneg he pos.le
  have estimate := expect_le_expect (s := (univ : Finset S)) (fun s _ => scaled s τ ht)
  rw [← mul_expect,expect_add_distrib,Fintype.expect_const] at estimate
  have h := (mul_le_mul_of_nonneg_left win (by positivity : 0 ≤ 3 * τ^2)).trans estimate
  rw [← sub_le_iff_le_add] at h
  apply le_trans _ h
  apply le_of_eq
  unfold penalty τ
  field_simp
  ring

end
end Whiteout.Forking
