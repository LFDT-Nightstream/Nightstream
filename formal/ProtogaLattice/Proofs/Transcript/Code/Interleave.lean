import ProtogaLattice.Proofs.Transcript.Code.Distance
import ProtogaLattice.Spec.Transcript.Code.Interleave

/-!
# Interleaved codes keep the distance and correct erasures by rows

For the `m`-interleaving of a code (`Spec.Transcript.Code.Interleave`; ePrint 2025/753,
Definition 3.12), with distance counted in positions:

* `hasDist_interleave`, `minDist_interleave`: the interleaved code has the distance of the code,
  and for `0 < m` the same minimum distance.
* `isErasureCorrector_correctRows`: correcting each row corrects the interleaved code, for
  `0 < m`.
* `LinearCode.encodeRows_mem`, `decodeRows_encodeRows`, `mem_interleave_words`: the interleaved
  codewords of a linear code are the encodings of `m` messages, which decoding returns.
-/

namespace ProtogaLattice.RoK.Code

open Finset

section Words

variable {ι A : Type*} [Fintype ι] [DecidableEq A] {C : Set (ι → A)} {d m : ℕ}

theorem minDist_eq_zero (h : ∀ u ∈ C, ∀ v ∈ C, u = v) : minDist C = 0 := by
  have : {d | ∃ u ∈ C, ∃ v ∈ C, u ≠ v ∧ hammingDist u v = d} = ∅ := by
    ext d
    simp only [Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
    rintro ⟨u, hu, v, hv, huv, -⟩
    exact huv (h u hu v hv)
  rw [minDist, this, Nat.sInf_empty]

theorem exists_hammingDist_eq_minDist {u v : ι → A} (hu : u ∈ C) (hv : v ∈ C) (huv : u ≠ v) :
    ∃ u ∈ C, ∃ v ∈ C, u ≠ v ∧ hammingDist u v = minDist C :=
  Nat.sInf_mem (s := {d | ∃ u ∈ C, ∃ v ∈ C, u ≠ v ∧ hammingDist u v = d})
    ⟨_, u, hu, v, hv, huv, rfl⟩

/-- Two interleaved words differ wherever two of their rows differ. -/
theorem hammingDist_row_le (U V : ι → Fin m → A) (i : Fin m) :
    hammingDist (fun j => U j i) (fun j => V j i) ≤ hammingDist U V := by
  unfold hammingDist
  refine card_le_card fun j => ?_
  simp only [mem_filter, mem_univ, true_and, ne_eq]
  exact fun hj h => hj (congrFun h i)

theorem exists_row_ne {U V : ι → Fin m → A} (h : U ≠ V) :
    ∃ i, (fun j => U j i) ≠ fun j => V j i := by
  by_contra hall
  rw [not_exists] at hall
  exact h (funext fun j => funext fun i => congrFun (not_not.mp (hall i)) j)

/-- **The interleaved code has the code's distance.** -/
theorem hasDist_interleave (hC : HasDist C d) (m : ℕ) : HasDist (interleave C m) d := by
  intro U hU V hV hUV
  obtain ⟨i, hi⟩ := exists_row_ne hUV
  exact (hC _ (hU i) _ (hV i) hi).trans (hammingDist_row_le U V i)

/-- **The interleaved code has the code's minimum distance**, for at least one row. -/
theorem minDist_interleave (C : Set (ι → A)) (hm : 0 < m) :
    minDist (interleave C m) = minDist C := by
  have hconst : ∀ u v : ι → A,
      hammingDist (fun j (_ : Fin m) => u j) (fun j _ => v j) = hammingDist u v := by
    intro u v
    unfold hammingDist
    congr 1
    ext j
    simp only [mem_filter, mem_univ, true_and, ne_eq]
    exact not_congr ⟨fun h => congrFun h ⟨0, hm⟩, fun h => funext fun _ => h⟩
  by_cases hne : ∃ u ∈ C, ∃ v ∈ C, u ≠ v
  · obtain ⟨u, hu, v, hv, huv⟩ := hne
    have hcne : (fun j (_ : Fin m) => u j) ≠ fun j _ => v j := by
      rw [← hammingDist_pos, hconst, hammingDist_pos]
      exact huv
    refine le_antisymm ?_ ?_
    · obtain ⟨u', hu', v', hv', huv', hd⟩ := exists_hammingDist_eq_minDist hu hv huv
      rw [← hd, ← hconst u' v']
      refine hasDist_minDist (interleave C m) _ (fun _ => hu') _ (fun _ => hv') ?_
      rw [← hammingDist_pos, hconst, hammingDist_pos]
      exact huv'
    · obtain ⟨U, hU, V, hV, hUV, hd⟩ :=
        exists_hammingDist_eq_minDist (C := interleave C m) (fun _ => hu) (fun _ => hv) hcne
      obtain ⟨i, hi⟩ := exists_row_ne hUV
      rw [← hd]
      exact (hasDist_minDist C _ (hU i) _ (hV i) hi).trans (hammingDist_row_le U V i)
  · have hsub : ∀ u ∈ C, ∀ v ∈ C, u = v := fun u hu v hv => by
      by_contra huv
      exact hne ⟨u, hu, v, hv, huv⟩
    rw [minDist_eq_zero hsub, minDist_eq_zero]
    intro U hU V hV
    exact funext fun j => funext fun i => congrFun (hsub _ (hU i) _ (hV i)) j

omit [DecidableEq A] in
theorem erasures_eraseRow (f : ι → Option (Fin m → A)) (i : Fin m) :
    erasures (eraseRow f i) = erasures f := by
  ext j
  simp [erasures, eraseRow]

omit [Fintype ι] [DecidableEq A] in
theorem consistent_iff_rows {f : ι → Option (Fin m → A)} {W : ι → Fin m → A} :
    Consistent f W ↔ ∀ i, Consistent (eraseRow f i) fun j => W j i := by
  constructor
  · intro h i j
    rcases h j with hj | hj
    · exact Or.inl (by simp [eraseRow, hj])
    · exact Or.inr (by simp [eraseRow, hj])
  · intro h j
    cases hf : f j with
    | none => exact Or.inl rfl
    | some a =>
      refine Or.inr (congrArg some (funext fun i => ?_))
      have := h i j
      simpa [eraseRow, hf] using this

omit [DecidableEq A] in
/-- **Erasure correction by rows.** If `ec` corrects fewer than `d` erasures of `C`, then
`correctRows ec` corrects fewer than `d` erased positions of the interleaved code. -/
theorem isErasureCorrector_correctRows {ec : (ι → Option A) → Option (ι → A)}
    (hec : IsErasureCorrector C d ec) (hm : 0 < m) :
    IsErasureCorrector (interleave C m) d (correctRows ec) := by
  intro f W
  constructor
  · intro h
    unfold correctRows at h
    split_ifs at h with hall
    have hrow : ∀ i, ec (eraseRow f i) = some fun j => W j i := fun i => by
      rw [← Option.some_get (hall i)]
      exact congrArg some (funext fun j => congrFun (congrFun (Option.some.inj h) j) i)
    refine ⟨?_, fun i => ((hec _ _).mp (hrow i)).2.1,
      consistent_iff_rows.mpr fun i => ((hec _ _).mp (hrow i)).2.2⟩
    rw [← erasures_eraseRow f ⟨0, hm⟩]
    exact ((hec _ _).mp (hrow ⟨0, hm⟩)).1
  · rintro ⟨hf, hW, hcon⟩
    have hrow : ∀ i, ec (eraseRow f i) = some fun j => W j i := fun i =>
      (hec _ _).mpr ⟨by rw [erasures_eraseRow]; exact hf, hW i, consistent_iff_rows.mp hcon i⟩
    have hall : ∀ i, (ec (eraseRow f i)).isSome := fun i => by simp [hrow i]
    unfold correctRows
    rw [dite_eq_left hall]
    refine congrArg some (funext fun j => funext fun i => ?_)
    have : (ec (eraseRow f i)).get (hall i) = fun j => W j i :=
      Option.some.inj (by rw [Option.some_get]; exact hrow i)
    exact congrFun this j

end Words

namespace LinearCode

variable {F : Type*} [Field F] {k n m : ℕ} (C : LinearCode F k n)

theorem encodeRows_mem (msgs : Fin m → Fin k → F) :
    C.encodeRows msgs ∈ interleave (C.words : Set (Fin n → F)) m :=
  fun i => C.enc_mem_words (msgs i)

theorem decodeRows_encodeRows (msgs : Fin m → Fin k → F) :
    C.decodeRows (C.encodeRows msgs) = msgs :=
  funext fun i => C.dec_enc (msgs i)

theorem encodeRows_injective : Function.Injective (C.encodeRows (m := m)) :=
  Function.LeftInverse.injective C.decodeRows_encodeRows

/-- The interleaved codewords are the encodings of `m` messages. -/
theorem mem_interleave_words {W : Fin n → Fin m → F} :
    W ∈ interleave (C.words : Set (Fin n → F)) m ↔ ∃ msgs, C.encodeRows msgs = W := by
  constructor
  · intro h
    choose msgs hmsgs using h
    exact ⟨msgs, funext fun j => funext fun i => congrFun (hmsgs i) j⟩
  · rintro ⟨msgs, rfl⟩
    exact C.encodeRows_mem msgs

end LinearCode

end ProtogaLattice.RoK.Code
