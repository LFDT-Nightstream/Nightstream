import ProtogaLattice.Spec.Accumulation.Hash.Agreement
import ProtogaLattice.Proofs.Transcript.Code.AgreementThird
import ProtogaLattice.Proofs.Folding.Range.NC

/-!
# Mutual correlated agreement for the accumulation step's fold

Paper: ePrint 2025/753, Lemma 6.6 and Claim 6.8. The paper assumes mutual correlated agreement
for the pair generator `γ ↦ (1 − γ, γ)` and uses it once per round of the first sum-check, on the
`2^(λ − j)` pairs that round `j` folds. This file states the sum of those uses as one property of
the fold's own generator `foldGen`, the seed `γ ∈ K^λ` with coefficients `eq(γ, i)`.

* `sum_foldGen`, `agreementFails_foldGen_iff`: the combination by `foldGen γ` is `mlFold γ`, and
  `FoldFails` is `AgreementFails` at `foldGen`.
* `mlFold_cons_word`: the fold at `(c, γ)` is the fold at `γ` of the `2^λ` pair folds by
  `(1 − c, c)`.
* `FoldFails.cons`: the event for the fold at `(c, γ)` is the event for the pair folds at `γ`,
  or the pair event at `c` for one of the `2^λ` pairs.
* `card_foldFails_le`: so pair agreement at error `err` bounds the failing seeds by
  `(2^λ − 1) · err · |K|^λ`. Round `j` contributes `2^(λ − j) · err`, the term of Lemma 6.6.
* `mutualCorrelatedAgreement_foldGen`: mutual correlated agreement for `foldGen` at error
  `(2^λ − 1) · err`, from the pair generator's at `err`.
* `mutualCorrelatedAgreement_foldGen_of_three_mul_lt`: for every linear code of distance `d` and
  `3 e < d`, the fold has it at error `(2^λ − 1) (e + 1) / |K|`, with no hypothesis.
* `exists_agree_of_not_foldFails`: without the event, every word agrees with a codeword on the
  agreement set of the fold, the fact that Construction 9.5's extractor uses.
-/

namespace ProtogaLattice.RoK.Code

open Finset ProtogaLattice.Exec ProtogaLattice.Protocols ProtogaLattice.Protocols.HashAccumulation

variable {ι K : Type*} [Fintype ι] [DecidableEq ι] [Field K] {lam : ℕ} {e : ℕ}

omit [Fintype ι] [DecidableEq ι] in
theorem mlFold_word_apply (γ : Fin lam → K) (f : (Fin lam → Bool) → ι → K) (j : ι) :
    mlFold γ f j = ∑ b, eqVal (cube b) γ * f b j := by
  simp [mlFold, Finset.sum_apply]

omit [Fintype ι] [DecidableEq ι] in
/-- The combination by `foldGen γ` is the step's fold `mlFold γ`. -/
theorem sum_foldGen (γ : Fin lam → K) (f : Fin (2 ^ lam) → ι → K) (j : ι) :
    ∑ i, foldGen γ i * f i j = mlFold γ (fun b => f (binEquiv lam b)) j := by
  rw [mlFold_word_apply]
  exact (Fintype.sum_equiv (binEquiv lam) _ _ fun b => by simp [foldGen]).symm

/-- `FoldFails` is the event of Definition 3.15 at the generator `foldGen`. -/
theorem agreementFails_foldGen_iff (C : Set (ι → K)) (f : Fin (2 ^ lam) → ι → K) (e : ℕ)
    (γ : Fin lam → K) :
    AgreementFails C f e (foldGen γ) ↔ FoldFails C (fun b => f (binEquiv lam b)) e γ := by
  unfold AgreementFails FoldFails
  refine exists_congr fun S => and_congr_right fun _ => and_congr ?_ ?_
  · simp only [sum_foldGen]
  · exact ⟨fun ⟨i, hi⟩ => ⟨(binEquiv lam).symm i, by simpa using hi⟩,
      fun ⟨b, hb⟩ => ⟨binEquiv lam b, hb⟩⟩

omit [Fintype ι] [DecidableEq ι] in
theorem eqVal_cube_cons (x : Bool) (b : Fin lam → Bool) (c : K) (γ : Fin lam → K) :
    eqVal (cube (Fin.cons x b : Fin (lam + 1) → Bool)) (Fin.cons c γ : Fin (lam + 1) → K) =
      (if x then c else 1 - c) * eqVal (cube b) γ := by
  rw [eqVal_cube, eqVal_cube, Fin.prod_univ_succ]
  simp

omit [Fintype ι] [DecidableEq ι] in
/-- The fold at `(c, γ)` is the fold at `γ` of the pair folds by `(1 − c, c)`. -/
theorem mlFold_cons_word (c : K) (γ : Fin lam → K) (f : (Fin (lam + 1) → Bool) → ι → K)
    (j : ι) :
    mlFold (Fin.cons c γ : Fin (lam + 1) → K) f j =
      mlFold γ (fun b j => (1 - c) * f (Fin.cons false b) j + c * f (Fin.cons true b) j) j := by
  rw [mlFold_word_apply, mlFold_word_apply, ← (Fin.consEquiv fun _ => Bool).sum_comp,
    Fintype.sum_prod_type, Fintype.sum_bool, ← Finset.sum_add_distrib]
  refine sum_congr rfl fun b _ => ?_
  simp only [Fin.consEquiv_apply, eqVal_cube_cons]
  simp
  ring

/-- The event for the fold at `(c, γ)` is the event for the pair folds at `γ`, or the event of
one pair at `(1 − c, c)`. -/
theorem FoldFails.cons {C : Set (ι → K)} {f : (Fin (lam + 1) → Bool) → ι → K} {c : K}
    {γ : Fin lam → K} (h : FoldFails C f e (Fin.cons c γ)) :
    FoldFails C (fun b j => (1 - c) * f (Fin.cons false b) j + c * f (Fin.cons true b) j) e γ ∨
      ∃ b : Fin lam → Bool,
        AgreementFails C ![f (Fin.cons false b), f (Fin.cons true b)] e (pairGen c) := by
  obtain ⟨S, hS, ⟨u, hu, hon⟩, b, hb⟩ := h
  by_cases hall : ∃ b' : Fin lam → Bool, ∀ v ∈ C, ∃ j ∈ S,
      v j ≠ (1 - c) * f (Fin.cons false b') j + c * f (Fin.cons true b') j
  · exact Or.inl ⟨S, hS, ⟨u, hu, fun j hj => (hon j hj).trans (mlFold_cons_word c γ f j)⟩, hall⟩
  · right
    push Not at hall
    obtain ⟨v, hv, hvS⟩ := hall (Fin.tail b)
    refine ⟨Fin.tail b, S, hS, ⟨v, hv, fun j hj => ?_⟩, if b 0 then 1 else 0, fun w hw => ?_⟩
    · rw [sum_pairGen]
      exact hvS j hj
    · obtain ⟨j, hj, hne⟩ := hb w hw
      refine ⟨j, hj, ?_⟩
      have hb' : f b = f (Fin.cons (b 0) (Fin.tail b)) := by rw [Fin.cons_self_tail]
      rw [hb'] at hne
      cases h0 : b 0 <;> simpa [h0] using hne

open Classical in
/-- **The failing seeds of the fold.** With mutual correlated agreement for the pair generator
at error `err`, the seeds `γ ∈ K^λ` at which `2^λ` words have the event of Definition 3.15 for
their fold number at most `(2^λ − 1) · err · |K|^λ`. -/
theorem card_foldFails_le [Fintype K] {C : Set (ι → K)} {err : ℚ}
    (h : MutualCorrelatedAgreement C (pairGen (F := K)) e err) (lam : ℕ) :
    ∀ f : (Fin lam → Bool) → ι → K,
      (#{γ : Fin lam → K | FoldFails C f e γ} : ℚ) ≤
        (2 ^ lam - 1) * err * (Fintype.card K : ℚ) ^ lam := by
  induction lam with
  | zero =>
    intro f
    have hempty : ({γ : Fin 0 → K | FoldFails C f e γ} : Finset (Fin 0 → K)) = ∅ := by
      refine filter_eq_empty_iff.mpr fun γ _ ⟨S, hS, ⟨u, hu, hon⟩, b, hb⟩ => ?_
      obtain ⟨j, hj, hne⟩ := hb u hu
      refine hne ?_
      rw [hon j hj, mlFold_word_apply,
        Fintype.sum_eq_single b fun b' hb' => absurd (Subsingleton.elim b' b) hb']
      simp [eqVal]
    rw [hempty]
    simp
  | succ lam ih =>
    intro f
    have hpairs : (#{c : K | ∃ b : Fin lam → Bool,
        AgreementFails C ![f (Fin.cons false b), f (Fin.cons true b)] e (pairGen c)} : ℚ) ≤
        2 ^ lam * err * Fintype.card K := by
      have hfam := h.pairs_le (N := 2 ^ lam) fun i =>
        ![f (Fin.cons false ((binEquiv lam).symm i)), f (Fin.cons true ((binEquiv lam).symm i))]
      refine le_trans ?_ (by simpa using hfam)
      exact_mod_cast card_le_card fun c hc => by
        simp only [mem_filter, mem_univ, true_and] at hc ⊢
        obtain ⟨b, hb⟩ := hc
        exact ⟨binEquiv lam b, by simpa using hb⟩
    calc (#{γ : Fin (lam + 1) → K | FoldFails C f e γ} : ℚ)
        = ∑ γ : Fin (lam + 1) → K, if FoldFails C f e γ then (1 : ℚ) else 0 :=
          natCast_card_filter _ _
      _ = ∑ c : K, ∑ γ : Fin lam → K,
            if FoldFails C f e (Fin.cons c γ : Fin (lam + 1) → K) then (1 : ℚ) else 0 := by
          rw [← (Fin.consEquiv fun _ => K).sum_comp, Fintype.sum_prod_type]
          rfl
      _ ≤ ∑ c : K, ∑ γ : Fin lam → K,
            ((if FoldFails C (fun b j =>
                (1 - c) * f (Fin.cons false b) j + c * f (Fin.cons true b) j) e γ
              then (1 : ℚ) else 0) +
            if (∃ b : Fin lam → Bool,
                AgreementFails C ![f (Fin.cons false b), f (Fin.cons true b)] e (pairGen c))
              then (1 : ℚ) else 0) := by
          refine sum_le_sum fun c _ => sum_le_sum fun γ _ => ?_
          by_cases h0 : FoldFails C f e (Fin.cons c γ : Fin (lam + 1) → K)
          · rw [ite_eq_left h0]
            rcases h0.cons with h1 | h2
            · rw [ite_eq_left h1]
              split_ifs <;> norm_num
            · rw [ite_eq_left h2]
              split_ifs <;> norm_num
          · rw [ite_eq_right h0]
            split_ifs <;> norm_num
      _ = ∑ c : K, (#{γ : Fin lam → K | FoldFails C (fun b j =>
              (1 - c) * f (Fin.cons false b) j + c * f (Fin.cons true b) j) e γ} : ℚ) +
            #{c : K | ∃ b : Fin lam → Bool,
              AgreementFails C ![f (Fin.cons false b), f (Fin.cons true b)] e (pairGen c)} *
              (Fintype.card K : ℚ) ^ lam := by
          simp only [sum_add_distrib, natCast_card_filter, sum_const, card_univ,
            Fintype.card_pi_const, nsmul_eq_mul, Nat.cast_pow, sum_mul]
          congr 1
          exact sum_congr rfl fun c _ => mul_comm _ _
      _ ≤ ∑ _c : K, (2 ^ lam - 1) * err * (Fintype.card K : ℚ) ^ lam +
            2 ^ lam * err * Fintype.card K * (Fintype.card K : ℚ) ^ lam :=
          add_le_add (sum_le_sum fun c _ => ih _)
            (mul_le_mul_of_nonneg_right hpairs (by positivity))
      _ = (2 ^ (lam + 1) - 1) * err * (Fintype.card K : ℚ) ^ (lam + 1) := by
          simp only [sum_const, card_univ, nsmul_eq_mul]
          ring

/-- **Mutual correlated agreement for the step's fold**, from the pair generator's: if
`γ ↦ (1 − γ, γ)` has it at error `err`, the generator `foldGen` of `2^λ` words from a seed in
`K^λ` has it at error `(2^λ − 1) · err`. -/
theorem mutualCorrelatedAgreement_foldGen [Fintype K] {C : Set (ι → K)} {err : ℚ}
    (h : MutualCorrelatedAgreement C (pairGen (F := K)) e err) (lam : ℕ) :
    MutualCorrelatedAgreement C (foldGen (K := K) (lam := lam)) e ((2 ^ lam - 1) * err) := by
  classical
  intro f
  have hcard := card_foldFails_le h lam fun b => f (binEquiv lam b)
  simp only [agreementFails_foldGen_iff, Fintype.card_pi_const, Nat.cast_pow]
  exact hcard

/-- **The step's fold has mutual correlated agreement within a third of the distance**, for
every linear code of distance `d`: at `e` disagreements with `3 e < d`, the error of `foldGen`
is `(2^λ − 1) (e + 1) / |K|`. -/
theorem mutualCorrelatedAgreement_foldGen_of_three_mul_lt [Fintype K] [DecidableEq K]
    {C : Submodule K (ι → K)} {d : ℕ} (hC : HasDist (C : Set (ι → K)) d) (h3 : 3 * e < d)
    (lam : ℕ) :
    MutualCorrelatedAgreement (C : Set (ι → K)) (foldGen (K := K) (lam := lam)) e
      ((2 ^ lam - 1) * ((e + 1 : ℕ) / Fintype.card K)) :=
  mutualCorrelatedAgreement_foldGen (mutualCorrelatedAgreement_pairGen_of_three_mul_lt hC h3) lam

/-- Without the event at `γ`, every word agrees with a codeword on each set that misses at most
`e` positions and on which the fold agrees with a codeword (ePrint 2025/753,
Construction 9.5, steps 2 and 3). -/
theorem exists_agree_of_not_foldFails {C : Set (ι → K)} {f : (Fin lam → Bool) → ι → K}
    {γ : Fin lam → K} (h : ¬ FoldFails C f e γ) {S : Finset ι} (hS : #Sᶜ ≤ e) {u : ι → K}
    (hu : u ∈ C) (hon : ∀ j ∈ S, u j = mlFold γ f j) (b : Fin lam → Bool) :
    ∃ v ∈ C, ∀ j ∈ S, v j = f b j := by
  by_contra hb
  refine h ⟨S, hS, ⟨u, hu, hon⟩, b, fun v hv => ?_⟩
  by_contra hv'
  exact hb ⟨v, hv, fun j hj => by_contra fun hne => hv' ⟨j, hj, hne⟩⟩

end ProtogaLattice.RoK.Code
