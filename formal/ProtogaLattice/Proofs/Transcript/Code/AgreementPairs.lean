import ProtogaLattice.Proofs.Transcript.Code.Agreement
import ProtogaLattice.Proofs.Transcript.Code.Interleave

/-!
# Mutual correlated agreement for pairs of words and of interleaved words

Paper: ePrint 2025/753, Lemma 6.6. Round `j` of the first sum-check folds the `ℓ / 2^(j−1)` words
of the round before in pairs, each by `(1 − γ, γ)`. Claim 6.8 bounds the challenges `γ` at which
some pair has the event of Definition 3.15, and the proof's last case reads off, at any other
`γ`, codewords that agree with the two words of every pair on the agreement set of the fold.

* `MutualCorrelatedAgreement.families_le`, `MutualCorrelatedAgreement.pairs_le`: Claim 6.8's
  count, a union over `N` families of words.
* `exists_agree_of_not_agreementFails`, `not_agreementFails_pair`: without the event, each word
  agrees with a codeword on every set where the combination agrees with one.
* `eq_of_agree_of_card_compl_lt`: two codewords that agree on a set missing fewer than `d`
  positions are equal.
* `exists_pair_of_not_agreementFails`: the two together for a linear code. The codeword that the
  fold agrees with is the fold of the two codewords.
* `exists_interleave_of_not_agreementFails`, `exists_interleave_pair_of_not_agreementFails`: the
  same for two interleaved words with `N` rows, the pairs being the rows.
-/

namespace ProtogaLattice.RoK.Code

open Finset

variable {ι F : Type*} [Fintype ι] [DecidableEq ι] [Field F] {ℓ N : ℕ} {e : ℕ}

omit [Fintype ι] [DecidableEq ι] in
theorem sum_pairGen (γ : F) (f : Fin 2 → ι → F) (j : ι) :
    ∑ i, pairGen γ i * f i j = (1 - γ) * f 0 j + γ * f 1 j := by
  simp [Fin.sum_univ_two, pairGen]

open Classical in
/-- **A union over families of words** (ePrint 2025/753, Claim 6.8): with mutual correlated
agreement at error `err`, the seeds at which one of `N` families has the event of
Definition 3.15 are at most a share `N · err` of all seeds. -/
theorem MutualCorrelatedAgreement.families_le {C : Set (ι → F)} {Ω : Type*} [Fintype Ω]
    {gen : Ω → Fin ℓ → F} {err : ℚ} (h : MutualCorrelatedAgreement C gen e err)
    (f : Fin N → Fin ℓ → ι → F) :
    (#{α : Ω | ∃ i, AgreementFails C (f i) e (gen α)} : ℚ) ≤ N * err * Fintype.card Ω := by
  have hsub : ({α : Ω | ∃ i, AgreementFails C (f i) e (gen α)} : Finset Ω) ⊆
      (univ : Finset (Fin N)).biUnion fun i => {α : Ω | AgreementFails C (f i) e (gen α)} := by
    intro α hα
    simp only [mem_filter, mem_univ, true_and, mem_biUnion] at hα ⊢
    exact hα
  calc (#{α : Ω | ∃ i, AgreementFails C (f i) e (gen α)} : ℚ)
      ≤ ∑ i : Fin N, (#{α : Ω | AgreementFails C (f i) e (gen α)} : ℚ) := by
        exact_mod_cast (card_le_card hsub).trans card_biUnion_le
    _ ≤ ∑ _i : Fin N, err * Fintype.card Ω := sum_le_sum fun i _ => h (f i)
    _ = N * err * Fintype.card Ω := by simp [mul_assoc]

open Classical in
/-- Claim 6.8's count for the generator `γ ↦ (1 − γ, γ)`: the challenges at which one of `N`
pairs of words has the event of Definition 3.15 number at most `N · err · |F|`. -/
theorem MutualCorrelatedAgreement.pairs_le [Fintype F] {C : Set (ι → F)} {err : ℚ}
    (h : MutualCorrelatedAgreement C (pairGen (F := F)) e err) (f : Fin N → Fin 2 → ι → F) :
    (#{γ : F | ∃ i, AgreementFails C (f i) e (pairGen γ)} : ℚ) ≤ N * err * Fintype.card F :=
  h.families_le f

/-- Without the event of Definition 3.15 at `γ`, each word agrees with a codeword on every set
that misses at most `e` positions and on which the combination agrees with a codeword. -/
theorem exists_agree_of_not_agreementFails {C : Set (ι → F)} {f : Fin ℓ → ι → F} {γ : Fin ℓ → F}
    (h : ¬ AgreementFails C f e γ) {S : Finset ι} (hS : #Sᶜ ≤ e) {u : ι → F} (hu : u ∈ C)
    (hon : ∀ j ∈ S, u j = ∑ i, γ i * f i j) (i : Fin ℓ) : ∃ v ∈ C, ∀ j ∈ S, v j = f i j := by
  by_contra hi
  refine h ⟨S, hS, ⟨u, hu, hon⟩, i, fun v hv => ?_⟩
  by_contra hv'
  exact hi ⟨v, hv, fun j hj => by_contra fun hne => hv' ⟨j, hj, hne⟩⟩

/-- The pair case: without the event at `(1 − γ, γ)`, both words agree with codewords on every
set that misses at most `e` positions and on which their fold agrees with a codeword. -/
theorem not_agreementFails_pair {C : Set (ι → F)} {f : Fin 2 → ι → F} {γ : F}
    (h : ¬ AgreementFails C f e (pairGen γ)) {S : Finset ι} (hS : #Sᶜ ≤ e) {u : ι → F}
    (hu : u ∈ C) (hon : ∀ j ∈ S, u j = (1 - γ) * f 0 j + γ * f 1 j) (b : Fin 2) :
    ∃ v ∈ C, ∀ j ∈ S, v j = f b j :=
  exists_agree_of_not_agreementFails h hS hu (fun j hj => (hon j hj).trans (sum_pairGen γ f j).symm)
    b

/-- Two words of a code of distance `d` that agree on a set missing fewer than `d` positions are
equal. -/
theorem eq_of_agree_of_card_compl_lt {A : Type*} [DecidableEq A] {C : Set (ι → A)} {d : ℕ}
    (hC : HasDist C d) {u v : ι → A} (hu : u ∈ C) (hv : v ∈ C) {S : Finset ι} (hS : #Sᶜ < d)
    (hon : ∀ j ∈ S, u j = v j) : u = v := by
  by_contra huv
  refine absurd ((hC u hu v hv huv).trans (card_le_card fun j hj => ?_)) (not_le.mpr hS)
  rw [mem_compl]
  exact fun hjS => (mem_filter.mp hj).2 (hon j hjS)

/-- **The step of the round's extraction for one pair** (ePrint 2025/753, Lemma 6.6): for a
linear code of distance above `e`, without the event at `(1 − γ, γ)`, a codeword `u` that agrees
with the fold of two words on a set missing at most `e` positions is the fold of two codewords
that agree with the two words on that set. -/
theorem exists_pair_of_not_agreementFails [DecidableEq F] {C : Submodule F (ι → F)} {d : ℕ}
    (hC : HasDist (C : Set (ι → F)) d) (he : e < d) {f : Fin 2 → ι → F} {γ : F}
    (h : ¬ AgreementFails (C : Set (ι → F)) f e (pairGen γ)) {S : Finset ι} (hS : #Sᶜ ≤ e)
    {u : ι → F} (hu : u ∈ C) (hon : ∀ j ∈ S, u j = (1 - γ) * f 0 j + γ * f 1 j) :
    ∃ v₀ ∈ C, ∃ v₁ ∈ C, (∀ j ∈ S, v₀ j = f 0 j) ∧ (∀ j ∈ S, v₁ j = f 1 j) ∧
      u = (1 - γ) • v₀ + γ • v₁ := by
  obtain ⟨v₀, h₀, hv₀⟩ := not_agreementFails_pair h hS hu hon 0
  obtain ⟨v₁, h₁, hv₁⟩ := not_agreementFails_pair h hS hu hon 1
  refine ⟨v₀, h₀, v₁, h₁, hv₀, hv₁, ?_⟩
  refine eq_of_agree_of_card_compl_lt hC hu
    (C.add_mem (C.smul_mem _ h₀) (C.smul_mem _ h₁)) (hS.trans_lt he) fun j hj => ?_
  simp [hon j hj, hv₀ j hj, hv₁ j hj]

/-- The pair case for interleaved words: if no row has the event at `(1 − γ, γ)`, both
interleaved words agree with interleaved codewords on every set that misses at most `e`
positions and on which their fold agrees with an interleaved codeword. -/
theorem exists_interleave_of_not_agreementFails {C : Set (ι → F)} {W : Fin 2 → ι → Fin N → F}
    {γ : F} (h : ∀ i, ¬ AgreementFails C (fun b j => W b j i) e (pairGen γ)) {S : Finset ι}
    (hS : #Sᶜ ≤ e) {U : ι → Fin N → F} (hU : U ∈ interleave C N)
    (hon : ∀ j ∈ S, U j = (1 - γ) • W 0 j + γ • W 1 j) (b : Fin 2) :
    ∃ V ∈ interleave C N, ∀ j ∈ S, V j = W b j := by
  have hrow : ∀ i, ∃ v ∈ C, ∀ j ∈ S, v j = W b j i := fun i =>
    not_agreementFails_pair (h i) hS (hU i) (fun j hj => by simp [hon j hj]) b
  choose v hv hvS using hrow
  exact ⟨fun j i => v i j, hv, fun j hj => funext fun i => hvS i j hj⟩

/-- **The step of the round's extraction** (ePrint 2025/753, Lemma 6.6) for two interleaved
words: for a linear code of distance above `e`, if no row has the event at `(1 − γ, γ)`, an
interleaved codeword `U` that agrees with the fold of the two on a set missing at most `e`
positions is the fold of two interleaved codewords that agree with them on that set. -/
theorem exists_interleave_pair_of_not_agreementFails [DecidableEq F] {C : Submodule F (ι → F)}
    {d : ℕ} (hC : HasDist (C : Set (ι → F)) d) (he : e < d) {W : Fin 2 → ι → Fin N → F} {γ : F}
    (h : ∀ i, ¬ AgreementFails (C : Set (ι → F)) (fun b j => W b j i) e (pairGen γ))
    {S : Finset ι} (hS : #Sᶜ ≤ e) {U : ι → Fin N → F}
    (hU : U ∈ interleave (C : Set (ι → F)) N)
    (hon : ∀ j ∈ S, U j = (1 - γ) • W 0 j + γ • W 1 j) :
    ∃ V₀ ∈ interleave (C : Set (ι → F)) N, ∃ V₁ ∈ interleave (C : Set (ι → F)) N,
      (∀ j ∈ S, V₀ j = W 0 j) ∧ (∀ j ∈ S, V₁ j = W 1 j) ∧
      ∀ j, U j = (1 - γ) • V₀ j + γ • V₁ j := by
  have hrow : ∀ i, ∃ v₀ ∈ C, ∃ v₁ ∈ C, (∀ j ∈ S, v₀ j = W 0 j i) ∧ (∀ j ∈ S, v₁ j = W 1 j i) ∧
      (fun j => U j i) = (1 - γ) • v₀ + γ • v₁ := fun i =>
    exists_pair_of_not_agreementFails hC he (h i) hS (hU i) fun j hj => by simp [hon j hj]
  choose v₀ h₀ v₁ h₁ hv₀ hv₁ hfold using hrow
  exact ⟨fun j i => v₀ i j, h₀, fun j i => v₁ i j, h₁, fun j hj => funext fun i => hv₀ i j hj,
    fun j hj => funext fun i => hv₁ i j hj, fun j => funext fun i => by
      simpa using congrFun (hfold i) j⟩

end ProtogaLattice.RoK.Code
