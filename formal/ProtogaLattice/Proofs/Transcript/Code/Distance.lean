import ProtogaLattice.Spec.Transcript.Code.Basic
import Mathlib.LinearAlgebra.FiniteDimensional.Defs
import Mathlib.LinearAlgebra.Dimension.Constructions
import Mathlib.LinearAlgebra.Dimension.Free
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-!
# Distance, unique decoding and erasure correction

Facts about the codes of `Spec.Transcript.Code.Basic`, for any code over any alphabet.

* `hasDist_minDist`, `le_minDist_of_hasDist`: `minDist C` is a distance of `C`, and the largest
  when `C` has two words. `distTo_le`, `exists_hammingDist_eq_distTo`: the distance to a code is
  attained and is the least.
* `eq_of_hammingDist_add_lt`, `eq_of_le_uniqueRadius`: at most one word of a code of distance
  `d` lies within the unique decoding radius of any word.
* `eq_of_consistent`: a word with fewer than `d` erasures has at most one consistent codeword.
  `isErasureCorrector_correct`: so every code of distance `d` has an erasure corrector
  (ePrint 2025/753, Definition 3.9 and Lemma 3.10, without the running time).
  `IsErasureCorrector.hasDist`: conversely a code with a corrector has that distance.
* `eq_of_card_disagree_add_lt`, `IsErasureCorrector.restrict_eq_some`,
  `IsErasureCorrector.of_restrict_eq_some`, `IsErasureCorrector.eq_none_of_error`: what a
  corrector returns on a word that is close to a codeword and not consistent with it.
* `hasDist_iff_weight`: a linear code has distance `d` when every nonzero word has weight at
  least `d`. `LinearCode.finrank_words`: its dimension is the message length.
-/

namespace ProtogaLattice.RoK.Code

open Finset

section Words

variable {ι A : Type*} [Fintype ι] [DecidableEq A] {C : Set (ι → A)} {d : ℕ}

theorem hasDist_minDist (C : Set (ι → A)) : HasDist C (minDist C) :=
  fun u hu v hv huv => Nat.sInf_le ⟨u, hu, v, hv, huv, rfl⟩

theorem le_minDist_of_hasDist (hC : HasDist C d) {u v : ι → A} (hu : u ∈ C) (hv : v ∈ C)
    (huv : u ≠ v) : d ≤ minDist C := by
  refine le_csInf ⟨_, u, hu, v, hv, huv, rfl⟩ ?_
  rintro _ ⟨u', hu', v', hv', huv', rfl⟩
  exact hC u' hu' v' hv' huv'

theorem HasDist.mono {d' : ℕ} (hC : HasDist C d) (h : d' ≤ d) : HasDist C d' :=
  fun u hu v hv huv => h.trans (hC u hu v hv huv)

theorem distTo_le {u : ι → A} (hu : u ∈ C) (w : ι → A) : distTo C w ≤ hammingDist w u :=
  Nat.sInf_le ⟨u, hu, rfl⟩

theorem exists_hammingDist_eq_distTo (hC : C.Nonempty) (w : ι → A) :
    ∃ u ∈ C, hammingDist w u = distTo C w := by
  obtain ⟨u, hu⟩ := hC
  exact Nat.sInf_mem (s := {d | ∃ u ∈ C, hammingDist w u = d}) ⟨_, u, hu, rfl⟩

/-- **Unique decoding.** Two words of a code of distance `d` whose distances to one word sum to
less than `d` are equal. -/
theorem eq_of_hammingDist_add_lt (hC : HasDist C d) {u v : ι → A} (hu : u ∈ C) (hv : v ∈ C)
    {w : ι → A} (h : hammingDist w u + hammingDist w v < d) : u = v := by
  by_contra huv
  have h₁ := hC u hu v hv huv
  have h₂ := hammingDist_triangle_left u v w
  omega

/-- At most one word of a code of distance `d` lies within the unique decoding radius of `w`. -/
theorem eq_of_le_uniqueRadius (hC : HasDist C d) {u v : ι → A} (hu : u ∈ C) (hv : v ∈ C)
    {w : ι → A} (h₁ : hammingDist w u ≤ uniqueRadius d) (h₂ : hammingDist w v ≤ uniqueRadius d) :
    u = v := by
  rcases Nat.eq_zero_or_pos d with rfl | hd
  · simp only [uniqueRadius, Nat.zero_sub, Nat.zero_div, Nat.le_zero, hammingDist_eq_zero]
      at h₁ h₂
    exact h₁.symm.trans h₂
  · refine eq_of_hammingDist_add_lt hC hu hv (w := w) ?_
    unfold uniqueRadius at h₁ h₂
    omega

theorem erasures_subset_disagree (f : ι → Option A) (u : ι → A) : erasures f ⊆ disagree f u := by
  intro j
  simp only [erasures, disagree, mem_filter, mem_univ, true_and]
  intro h
  simp [h]

theorem consistent_iff_disagree_eq {f : ι → Option A} {u : ι → A} :
    Consistent f u ↔ disagree f u = erasures f := by
  constructor
  · intro h
    refine (erasures_subset_disagree f u).antisymm' fun j => ?_
    simp only [erasures, disagree, mem_filter, mem_univ, true_and]
    exact fun hj => (h j).resolve_right hj
  · intro h j
    by_contra hj
    rw [not_or] at hj
    have : j ∈ erasures f := h ▸ (by simp [disagree, hj.2])
    simp [erasures, hj.1] at this

/-- Two words differ only where a word with erasures disagrees with one of them. -/
theorem hammingDist_le_card_disagree (f : ι → Option A) (u v : ι → A) :
    hammingDist u v ≤ #(disagree f u) + #(disagree f v) := by
  classical
  refine (card_le_card fun j => ?_).trans (card_union_le _ _)
  simp only [disagree, mem_filter, mem_univ, true_and, mem_union]
  intro huv
  by_contra h
  rw [not_or, not_not, not_not] at h
  exact huv (Option.some.inj (h.1.symm.trans h.2))

/-- Two words of a code of distance `d` that a word with erasures disagrees with on fewer than
`d` positions in all are equal. -/
theorem eq_of_card_disagree_add_lt (hC : HasDist C d) {u v : ι → A} (hu : u ∈ C) (hv : v ∈ C)
    {f : ι → Option A} (h : #(disagree f u) + #(disagree f v) < d) : u = v := by
  by_contra huv
  have := hC u hu v hv huv
  have := hammingDist_le_card_disagree f u v
  omega

/-- Two consistent words differ only at erased positions. -/
theorem hammingDist_le_card_erasures {f : ι → Option A} {u v : ι → A} (hu : Consistent f u)
    (hv : Consistent f v) : hammingDist u v ≤ #(erasures f) := by
  refine card_le_card fun j => ?_
  simp only [erasures, mem_filter, mem_univ, true_and]
  intro huv
  rcases hu j with h | h
  · exact h
  · rcases hv j with h' | h'
    · exact h'
    · exact absurd (Option.some.inj (h.symm.trans h')) huv

/-- A word with fewer than `d` erasures has at most one consistent word of a code of distance
`d` (ePrint 2025/753, Definition 3.9, "such a codeword is unique"). -/
theorem eq_of_consistent (hC : HasDist C d) {u v : ι → A} (hu : u ∈ C) (hv : v ∈ C)
    {f : ι → Option A} (hf : #(erasures f) < d) (hcu : Consistent f u) (hcv : Consistent f v) :
    u = v := by
  by_contra huv
  have := hC u hu v hv huv
  have := hammingDist_le_card_erasures hcu hcv
  omega

/-- **Every code has an erasure corrector** up to its distance. -/
theorem isErasureCorrector_correct (hC : HasDist C d) : IsErasureCorrector C d (correct C d) := by
  intro f u
  unfold correct
  split_ifs with h
  · have hch := h.2.choose_spec
    constructor
    · intro hu
      obtain rfl := Option.some.inj hu
      exact ⟨h.1, hch⟩
    · rintro ⟨_, hu, hcu⟩
      exact congrArg some (eq_of_consistent hC hch.1 hu h.1 hch.2 hcu)
  · constructor
    · intro hu
      exact absurd hu (by simp)
    · rintro ⟨hf, hu, hcu⟩
      exact absurd ⟨hf, u, hu, hcu⟩ h

variable {ec : (ι → Option A) → Option (ι → A)}

/-- A code with an erasure corrector up to `d` has distance `d`. -/
theorem IsErasureCorrector.hasDist (hec : IsErasureCorrector C d ec) : HasDist C d := by
  intro u hu v hv huv
  by_contra hlt
  rw [not_le] at hlt
  let f : ι → Option A := fun j => if u j = v j then some (u j) else none
  have hf : #(erasures f) < d := by
    refine lt_of_le_of_lt (card_le_card fun j => ?_) hlt
    simp only [erasures, mem_filter, mem_univ, true_and, f]
    intro hj h
    simp [h] at hj
  have hcu : Consistent f u := fun j => by by_cases h : u j = v j <;> simp [f, h]
  have hcv : Consistent f v := fun j => by by_cases h : u j = v j <;> simp [f, h]
  exact huv (Option.some.inj (((hec f u).mpr ⟨hf, hu, hcu⟩).symm.trans
    ((hec f v).mpr ⟨hf, hv, hcv⟩)))

/-- A consistent word differs from `u` only where `f` disagrees with `u`. -/
theorem hammingDist_le_card_disagree_of_consistent {f : ι → Option A} {u v : ι → A}
    (hv : Consistent f v) : hammingDist v u ≤ #(disagree f u) := by
  refine card_le_card fun j => ?_
  simp only [disagree, mem_filter, mem_univ, true_and]
  intro hvu hfu
  rcases hv j with h | h
  · simp [hfu] at h
  · exact hvu (Option.some.inj (h.symm.trans hfu))

/-- **A close word with an error is rejected.** If `f` disagrees with the codeword `U` on fewer
than `d` positions, and at one of them `f` keeps another symbol, the corrector returns `none` on
`f`: no codeword has every symbol `f` keeps. -/
theorem IsErasureCorrector.eq_none_of_error (hec : IsErasureCorrector C d ec) {U : ι → A}
    (hU : U ∈ C) {f : ι → Option A} (hclose : #(disagree f U) < d) {j : ι} {a : A}
    (hj : f j = some a) (ha : a ≠ U j) : ec f = none := by
  rw [Option.eq_none_iff_forall_ne_some]
  intro V hV
  obtain ⟨-, hVC, hc⟩ := (hec f V).mp hV
  have hVU : V = U := by
    by_contra hne
    have := hec.hasDist V hVC U hU hne
    have := hammingDist_le_card_disagree_of_consistent (u := U) hc
    omega
  subst hVU
  rcases hc j with h | h
  · simp [hj] at h
  · exact ha (Option.some.inj (hj.symm.trans h))

variable [DecidableEq ι]

omit [DecidableEq A] in
theorem erasures_restrict (S : Finset ι) (f : ι → Option A) :
    erasures (restrict S f) = Sᶜ ∪ erasures f := by
  ext j
  by_cases hj : j ∈ S <;> simp [erasures, restrict, hj]

/-- **Correction on an agreement set.** If `U` is a codeword, `f` has `U`'s symbol at every
position of `S`, and fewer than `d` positions lie outside `S`, the corrector returns `U` on `f`
restricted to `S`. -/
theorem IsErasureCorrector.restrict_eq_some (hec : IsErasureCorrector C d ec) {U : ι → A}
    (hU : U ∈ C) {f : ι → Option A} {S : Finset ι} (hS : Disjoint S (disagree f U))
    (hd : #Sᶜ < d) : ec (restrict S f) = some U := by
  have hon : ∀ j ∈ S, f j = some (U j) := fun j hj => by
    by_contra h
    exact disjoint_left.mp hS hj (by simp [disagree, h])
  refine (hec _ U).mpr ⟨?_, hU, fun j => ?_⟩
  · refine lt_of_le_of_lt (card_le_card fun j => ?_) hd
    rw [erasures_restrict, mem_union, mem_compl]
    rintro (hj | hj)
    · exact hj
    · intro hjS
      simp [erasures, hon j hjS] at hj
  · by_cases hj : j ∈ S
    · exact Or.inr (by simp [restrict, hj, hon j hj])
    · exact Or.inl (by simp [restrict, hj])

omit [DecidableEq A] in
/-- **What a corrector returns.** A word returned on `f` restricted to `S` is a codeword that
has every symbol `f` keeps in `S`, and fewer than `d` positions lie outside `S` or are erased. -/
theorem IsErasureCorrector.of_restrict_eq_some (hec : IsErasureCorrector C d ec) {U : ι → A}
    {f : ι → Option A} {S : Finset ι} (h : ec (restrict S f) = some U) :
    U ∈ C ∧ #(Sᶜ ∪ erasures f) < d ∧ ∀ j ∈ S, ∀ a, f j = some a → U j = a := by
  obtain ⟨hf, hU, hc⟩ := (hec _ U).mp h
  refine ⟨hU, erasures_restrict S f ▸ hf, fun j hj a ha => ?_⟩
  have := hc j
  simp only [restrict, hj, ite_true, ha] at this
  exact (by simpa using this : a = U j).symm

end Words

section Linear

variable {ι F : Type*} [Fintype ι] [Field F] [DecidableEq F]

/-- A linear code has distance `d` exactly when every nonzero codeword has weight at least
`d`. -/
theorem hasDist_iff_weight (C : Submodule F (ι → F)) (d : ℕ) :
    HasDist (C : Set (ι → F)) d ↔ ∀ u ∈ C, u ≠ 0 → d ≤ hammingNorm u := by
  constructor
  · intro h u hu hu0
    simpa using h u hu 0 C.zero_mem hu0
  · intro h u hu v hv huv
    rw [hammingDist_eq_hammingNorm]
    exact h _ (C.add_mem (C.neg_mem hu) hv) fun h0 => huv (neg_add_eq_zero.mp h0)

namespace LinearCode

variable {k n : ℕ} (C : LinearCode F k n)

omit [DecidableEq F] in
theorem enc_injective : Function.Injective C.enc :=
  Function.LeftInverse.injective C.dec_enc

omit [DecidableEq F] in
theorem enc_mem_words (m : Fin k → F) : C.enc m ∈ C.words := ⟨m, rfl⟩

omit [DecidableEq F] in
/-- The codewords form a subspace of dimension `k`. -/
theorem finrank_words : Module.finrank F C.words = k := by
  rw [words, LinearMap.finrank_range_of_inj C.enc_injective]
  simp

end LinearCode

end Linear

end ProtogaLattice.RoK.Code
