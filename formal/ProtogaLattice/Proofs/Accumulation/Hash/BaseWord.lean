import ProtogaLattice.Proofs.Accumulation.Hash.Fields
import ProtogaLattice.Proofs.Transcript.Code.BaseWord

/-!
# The base-word lemma on the cube

Paper: ePrint 2025/753, Appendix D.2 and Lemma 5.11. Lemma 5.11's extractor decodes a codeword
`u` near the fresh word. With two fields the codeword is over `K` and the witness must be over
`F`. `exists_freshWord_of_hammingDist_lt` is `LinearCode.exists_msg_of_hammingDist_lt`
(`Proofs.Transcript.Code.BaseWord`) for the accumulation relation's code, whose words are read on
the cube: a codeword of the relation's code within the distance of the base code of a lifted
word over `F` is `freshWord` of a witness over `F`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code

variable {F K : Type*} [Field F] [Field K] [Algebra F K] [DecidableEq F] [DecidableEq K]
  {k ν : ℕ}

/-- **The extracted fresh witness is over the base field**, on the cube. For a base code `C` of
distance `d`, a codeword `u` of the relation's code over `K` within distance less than `d` of
the lift of a word `f` over `F` is the fresh word of a witness `w` over `F`, and the base
codeword of `w` is as close to `f` as `u` is to its lift. -/
theorem exists_freshWord_of_hammingDist_lt (C : Code.LinearCode F k (2 ^ ν)) {d : ℕ}
    (hC : HasDist (C.words : Set (Fin (2 ^ ν) → F)) d) {u : (Fin ν → Bool) → K}
    (hu : u ∈ Set.range (C.extend K).onCube.encode) {f : (Fin ν → Bool) → F}
    (h : hammingDist u (liftWord K f) < d) :
    ∃ w : Fin k → F, u = freshWord (C.extend K).onCube w ∧
      hammingDist (cubeWord ν (C.enc w)) f = hammingDist u (liftWord K f) := by
  have hu' := (LinearCode.mem_range_onCube_encode (C.extend K)).mp hu
  have hdist : hammingDist ((cubeWord ν).symm u) (liftWord K ((cubeWord ν).symm f)) =
      hammingDist u (liftWord K f) :=
    (hammingDist_cubeWord ((cubeWord ν).symm u) (liftWord K ((cubeWord ν).symm f))).symm.trans
      (by
        rw [Equiv.apply_symm_apply]
        congr 1
        funext b
        simp [cubeWord_apply, cubeWord_symm_apply, liftWord])
  obtain ⟨w, hw, -, -, hwf⟩ := C.exists_msg_of_hammingDist_lt hC hu' (hdist.symm ▸ h)
  refine ⟨w, ?_, ?_⟩
  · rw [freshWord_extend, ← (cubeWord ν).apply_symm_apply u, hw]
    rfl
  · rw [← hdist, ← hwf, ← hammingDist_cubeWord (C.enc w), Equiv.apply_symm_apply]

omit [DecidableEq F] [DecidableEq K] in
/-- The witness over `F` of a fresh word is unique. -/
theorem freshWord_extend_injective (C : Code.LinearCode F k (2 ^ ν)) :
    Function.Injective (freshWord (F := F) (C.extend K).onCube) := fun w w' h => by
  rw [freshWord_extend, freshWord_extend] at h
  exact Function.LeftInverse.injective C.dec_enc
    ((cubeWord ν).injective (liftWord_injective h))

end ProtogaLattice.Protocols.HashAccumulation
