import ProtogaLattice.Proofs.Transcript.Code.Extension

/-!
# The base-word lemma for the extension code

Paper: ePrint 2025/753, Appendix D.2. The fresh words of an accumulation are words over the base
field `F`, and the argument reads them over the extension `K`. Appendix D.2 says that this "is
sound since `C_K(ψ(v)) = ψ(C_F(v))`" and states no more. The extractor needs the converse within
the distance of the code, which the paper omits: a codeword of the extension code that is close
to a lifted base word is itself a lifted base codeword. Without it the extracted witness of a
fresh instance is a message over `K`.

* `exists_algebraMap_leftInverse`: an `F`-linear functional of `K` that is the identity on `F`.
* `LinearCode.eq_liftWord_of_hammingDist_lt`: the lemma.
* `LinearCode.exists_msg_of_hammingDist_lt`: the corollary that the extractor uses. The codeword
  is the extension code's word of a lifted message over `F`, the decoder returns that lift, and
  the base codeword of the message is as close to the base word as the codeword is to its lift.
* `LinearCode.liftWord_msg_injective`: the message is unique.
-/

namespace ProtogaLattice.RoK.Code

open Finset

variable {F : Type*} [Field F] {K : Type*} [Field K] [Algebra F K] {k n : ℕ}

variable (F K) in
theorem exists_algebraMap_leftInverse : ∃ lam : K →ₗ[F] F, ∀ a, lam (algebraMap F K a) = a := by
  obtain ⟨g, hg⟩ := (Algebra.linearMap F K).exists_leftInverse_of_injective
    (LinearMap.ker_eq_bot.mpr (algebraMap F K).injective)
  exact ⟨g, fun a => LinearMap.congr_fun hg a⟩

theorem hammingDist_liftWord [DecidableEq F] [DecidableEq K] {ι : Type*} [Fintype ι]
    (v f : ι → F) : hammingDist (liftWord K v) (liftWord K f) = hammingDist v f :=
  hammingDist_comp (fun _ => algebraMap F K) fun _ => (algebraMap F K).injective

namespace LinearCode

variable [DecidableEq F] [DecidableEq K] (C : LinearCode F k n)

/-- **The base-word lemma**, which ePrint 2025/753, Appendix D.2, omits. For a base code of
distance `d`, a codeword `u` of the extension code within distance less than `d` of the lift of
a word `f` over `F` is the lift of a codeword of the base code. -/
theorem eq_liftWord_of_hammingDist_lt {d : ℕ} (hC : HasDist (C.words : Set (Fin n → F)) d)
    {u : Fin n → K} (hu : u ∈ (C.extend K).words) {f : Fin n → F}
    (h : hammingDist u (liftWord K f) < d) : ∃ v ∈ C.words, u = liftWord K v := by
  obtain ⟨lam, hlam⟩ := exists_algebraMap_leftInverse F K
  have hv := C.apply_mem_words lam hu
  refine ⟨fun j => lam (u j), hv, ?_⟩
  by_contra hne
  have hd := (C.hasDist_extend d).mpr hC u hu _ (C.liftWord_mem_extend_words hv) hne
  refine absurd (hd.trans (card_le_card fun j hj => ?_)) (not_le.mpr h)
  simp only [mem_filter, mem_univ, true_and] at hj ⊢
  intro huf
  exact hj (by rw [liftWord, huf, liftWord, hlam])

/-- **The extracted fresh witness is over the base field.** For a base code of distance `d`, a
codeword `u` of the extension code within distance less than `d` of the lift of a word `f` over
`F` is the extension code's word of a lifted message `w` over `F`. The extension code's decoder
returns the lift of `w`, and the base codeword of `w` is as close to `f` as `u` is to its
lift. -/
theorem exists_msg_of_hammingDist_lt {d : ℕ} (hC : HasDist (C.words : Set (Fin n → F)) d)
    {u : Fin n → K} (hu : u ∈ (C.extend K).words) {f : Fin n → F}
    (h : hammingDist u (liftWord K f) < d) :
    ∃ w : Fin k → F, u = liftWord K (C.enc w) ∧ (C.extend K).enc (liftWord K w) = u ∧
      (C.extend K).dec u = liftWord K w ∧
      hammingDist (C.enc w) f = hammingDist u (liftWord K f) := by
  obtain ⟨_, ⟨w, rfl⟩, rfl⟩ := C.eq_liftWord_of_hammingDist_lt hC hu h
  refine ⟨w, rfl, C.extend_enc_liftWord w, ?_, (hammingDist_liftWord _ _).symm⟩
  rw [← C.extend_enc_liftWord w, (C.extend K).dec_enc]

omit [DecidableEq F] [DecidableEq K] in
/-- Distinct messages over `F` have distinct lifted codewords. -/
theorem liftWord_msg_injective :
    Function.Injective fun w : Fin k → F => liftWord K (C.enc w) :=
  fun _ _ h => Function.LeftInverse.injective C.dec_enc (liftWord_injective h)

end LinearCode

end ProtogaLattice.RoK.Code
