import ProtogaLattice.Proofs.History.Checkpoint.Sampling.SiteLaw

/-! # Uniform final words at a fixed permutation checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointUniformWords
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockFamily CheckpointBlockVisit
  CheckpointUnusedSampler CheckpointSiteLaw CheckpointNestedBlock CheckpointFinalBlock
  CheckpointPermutation CheckpointBlockChosen Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus

theorem restrict_score {A : Type} [Fintype A] (s : Finset A) (pos : 0 < s.card)
    (n : ℕ) (size : Fintype.card A - n ≤ s.card) (score : A → ℝ)
    (lo : ∀ a, 0 ≤ score a) (hi : ∀ a, score a ≤ 1) :
    |(𝔼 a : ↥s, score a.val) - (𝔼 a, score a)| ≤ n / (Fintype.card A : ℝ) := by
  have total := pos.trans_le s.card_le_univ
  let : Nonempty A := Fintype.card_pos_iff.mp total
  let : Nonempty ↥s := Fintype.card_pos_iff.mp (by rwa [Fintype.card_coe])
  have side (f : A → ℝ) (nonneg : ∀ a, 0 ≤ f a) (unit : ∀ a, f a ≤ 1) :
      (𝔼 a : ↥s, f a.val) - (𝔼 a, f a) ≤ n / (Fintype.card A : ℝ) := by
    let avg := 𝔼 a : ↥s, f a.val
    have small : avg ≤ 1 := expect_le univ_nonempty (fun a _ => unit a.val)
    have part : avg * s.card ≤ ∑ a, f a := by
      unfold avg
      rw [Fintype.expect_eq_sum_div_card, Fintype.card_coe, div_mul_cancel₀ _ (by exact_mod_cast pos.ne'),
        Finset.sum_coe_sort]
      exact sum_le_univ_sum_of_nonneg nonneg
    have gap : (Fintype.card A : ℝ) - s.card ≤ n := by
      rw [sub_le_iff_le_add]
      exact_mod_cast (show Fintype.card A ≤ n + s.card by omega)
    have cap := mul_le_mul_of_nonneg_right small (sub_nonneg.mpr
      (show (s.card : ℝ) ≤ Fintype.card A by exact_mod_cast s.card_le_univ))
    change avg - _ ≤ _
    have positive : (0:ℝ) < Fintype.card A := by exact_mod_cast total
    rw [Fintype.expect_eq_sum_div_card,le_div_iff₀ positive, sub_mul,div_mul_cancel₀ _ positive.ne']
    linarith only [cap,part,gap]
  refine abs_le.mpr ⟨?_,side score lo hi⟩
  have other := side (fun a => 1 - score a) (fun a => sub_nonneg.mpr (hi a))
    (fun a => sub_le_self _ (lo a))
  simp only [expect_sub_distrib,Fintype.expect_const] at other
  linarith only [other]

variable {α : Type} {h : CheckpointBlockVisits.History} (x : Block) (p : Completion h)
  (read : World → Option α)

noncomputable def replacement (y : Words) : World :=
  retryPerm (retryPerm p.val x (finalWords (key x h p))) x y

noncomputable def probe (y : Words) : Option (Option (World × α)) :=
  let q := replacement x p y
  (read q).map fun row =>
    if decide (CheckpointFinalEntry.decode y = CheckpointFinalEntry.decode (finalWords (p.val x)))
    then none else some (q,row)

variable (fresh : x ∉ h.map Prod.fst) (room : h.length < Q^5)

include fresh room in
theorem preserved (y : ↥(available (key x h p) h)) :
    RoK.Agrees (replacement x p y.val) h ∧ replacement x p y.val x = withFinal (p.val x) y.val := by
  let e := bins x (key x h p) h fresh (hub_free (p.val x) h room)
  refine ⟨(e ((e.symm (own x h p room)).1,y)).property.1,?_⟩
  rw [replacement,retry_output,retry_output,overwrite]

theorem transfer (slack : ℕ) (score : Option (Option (World × α)) → ℝ)
    (lo : ∀ v, 0 ≤ score v) (hi : ∀ v, score v ≤ 1) :
    |(𝔼 bits, score (proposal p fresh room read slack bits)) - (𝔼 y, score (probe x p read y))| ≤
      1/2^slack + h.length / (Q:ℝ)^5 := by
  let b := key x h p
  let f := fun y => score (probe x p read y)
  let g := fun y : ↥(available b h) => f y.val
  have pos : 0 < (available b h).card := lt_of_lt_of_le (Nat.sub_pos_of_lt room) (available_size b h)
  have size : Fintype.card Words - h.length ≤ (available b h).card := by
    simpa only [Fintype.card_fun,Fintype.card_fin] using available_size b h
  have restrict := restrict_score (available b h) pos h.length size f (fun _ => lo _) (fun _ => hi _)
  simp only [Fintype.card_fun,Fintype.card_fin,Nat.cast_pow] at restrict
  have bias := draw_bias b h room (padding b h slack) g (fun _ => lo _) (fun _ => hi _)
  exact (abs_sub_le _ (𝔼 y, g y) _).trans (add_le_add (bias.trans (padBias b h slack)) restrict)

end ProtogaLattice.Exec.IVC.CheckpointUniformWords
