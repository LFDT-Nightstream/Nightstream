import ProtogaLattice.Spec.Accumulation.Hash.Fields
import ProtogaLattice.Proofs.Accumulation.Hash.Instance

/-!
# The two-field accumulation relation and the base code

Paper: ePrint 2025/753, Appendix D. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 2, "Two fields".

`Spec.Accumulation.Hash.Relation` takes a code over the challenge field `K` and encodes the
lifted witness. With that code the extension of a code `C` over `F`:

* `freshWord_extend`: the relation's fresh word is the base codeword `C(w)`, lifted. So the word
  that `freshCommit` commits over `F` and the word that the relation reads over `K` are one word
  under the embedding, which is Appendix D.2's `C_K(ψ(v)) = ψ(C_F(v))`.
* `freshWord_extend_row`: fresh word `i` on the positions is row `i` of the committed fresh
  leaves, lifted.
* `fieldsAccRelation_iff`: the relation unfolded, with the extension encoder.
* `fieldsAccRelation_rows_mem`: the leaves under an accumulator's root are an interleaved
  codeword of the base code, `T.width` words of `C` over `F`. `encode_extend_rows_iff` is the
  equivalence for any word. This is the code that the commitment's extractor corrects
  (`Proofs.Transcript.Code.Extract`, with `correctRows`).
* `Code.LinearCode.extendOnCube`, `Code.LinearCode.extendOnCube_eq`: the relation's code of the
  extension, built from the extension encoder alone. It is `(C.extend K).onCube` and holds no
  decoder, so its value picks no inverse.
* `minDist_extend_onCube`: the relation's code has the minimum distance of `C`.
* `fieldsAccRelation_reedSolomon_iff`: at the Reed-Solomon code on the points `x` over `F`, the
  two-field relation is `rsAccRelation` on the same points viewed in `K`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {r c m κ k ν : ℕ}

/-- The extension code of `C` over `K` read on the cube, from the extension encoder alone: the
value holds no decoder. It is `(C.extend K).onCube` (`Code.LinearCode.extendOnCube_eq`). -/
def _root_.ProtogaLattice.RoK.Code.LinearCode.extendOnCube (K : Type*) [Field K] [Algebra F K]
    (C : Code.LinearCode F k (2 ^ ν)) : LinearCode K k ν where
  encode := (LinearEquiv.funCongrLeft K K (ProtogaLattice.Exec.binEquiv ν)).toLinearMap ∘ₗ
    extendEnc K C.enc
  injective := fun _ _ h => extendEnc_injective (Function.LeftInverse.injective C.dec_enc)
    ((LinearEquiv.funCongrLeft K K (ProtogaLattice.Exec.binEquiv ν)).injective h)

/-- The code built from the extension encoder alone is the extension code read on the cube. -/
theorem _root_.ProtogaLattice.RoK.Code.LinearCode.extendOnCube_eq
    (C : Code.LinearCode F k (2 ^ ν)) : C.extendOnCube K = (C.extend K).onCube :=
  rfl

/-- **The fresh word is the lifted base codeword**: the code over `K` on the lifted witness is
the base code's word of the witness, embedded in `K` (ePrint 2025/753, Appendix D.2). -/
theorem freshWord_extend (C : Code.LinearCode F k (2 ^ ν)) (w : Fin k → F) :
    freshWord (C.extend K).onCube w = liftWord K (cubeWord ν (C.enc w)) := by
  rw [freshWord, LinearCode.onCube_encode]
  exact congrArg (cubeWord ν) (C.extend_enc_liftWord w)

/-- Fresh word `i`, on the positions, is row `i` of the leaves of `freshCommit`, lifted. -/
theorem freshWord_extend_row {l : ℕ} (C : Code.LinearCode F k (2 ^ ν)) (ws : Fin l → Fin k → F)
    (i : Fin l) :
    (cubeWord ν).symm (freshWord (C.extend K).onCube (ws i)) =
      liftWord K fun j => C.encodeRows ws j i := by
  rw [freshWord_extend, Equiv.symm_apply_eq]
  rfl

variable (T : SpongeTree F c) (O : Block F r c → Block F r c) (h : ℕ) (φ : K ≃ₗ[F] T.Leaf)
  (C : Code.LinearCode F k (2 ^ ν)) (S : EquationSystem F m κ k)
  (a : AccInstance T.Digest K m κ ν) (W : AccWitness K k ν)

/-- The two-field relation in the two layers' terms: the root commits to the coordinates of the
word's symbols, the word on the positions is the extension code's word of the message, and the
two claims hold. -/
theorem fieldsAccRelation_iff :
    fieldsAccRelation T O h φ C S a W ↔
      a.root = accCommit T O h φ W.word ∧
      (cubeWord ν).symm W.word = extendEnc K C.enc W.msg ∧
      mleVal W.word a.claim.α = a.claim.μ ∧ S.bundle a.claim.τ a.claim.x W.msg = a.claim.η :=
  treeAccRelation_iff T O h φ S a W (C.extend K)

/-- A word on the cube is a codeword of the relation's code exactly when the rows of its
coordinates are an interleaved codeword of the base code. -/
theorem encode_extend_rows_iff (u : (Fin ν → Bool) → K) :
    u ∈ Set.range (C.extend K).onCube.encode ↔
      (fun j => φ ((cubeWord ν).symm u j)) ∈
        interleave (C.words : Set (Fin (2 ^ ν) → F)) T.width := by
  rw [LinearCode.mem_range_onCube_encode, C.mem_extend_words_iff φ]

/-- The leaves under an accumulator's root are an interleaved codeword of the base code. -/
theorem fieldsAccRelation_rows_mem (hR : fieldsAccRelation T O h φ C S a W) :
    (fun j => φ ((cubeWord ν).symm W.word j)) ∈
      interleave (C.words : Set (Fin (2 ^ ν) → F)) T.width :=
  (encode_extend_rows_iff T φ C W.word).mp ⟨W.msg, hR.2.1⟩

/-- The relation's code over `K` has the minimum distance of the base code. -/
theorem minDist_extend_onCube [DecidableEq F] [DecidableEq K] :
    minDist (Set.range (C.extend K).onCube.encode) =
      minDist (C.words : Set (Fin (2 ^ ν) → F)) := by
  rw [LinearCode.minDist_onCube, LinearCode.minDist_extend]

/-- At the Reed-Solomon code on the points `x` over `F`, the two-field relation is the relation
at the Reed-Solomon code on the same points viewed in `K`. -/
theorem fieldsAccRelation_reedSolomon_iff (x : Fin (2 ^ ν) → F) (hx : Function.Injective x)
    (hk : k ≤ 2 ^ ν) :
    fieldsAccRelation T O h φ (ReedSolomon.code x hx hk) S a W ↔
      rsAccRelation T O h φ (liftWord K x) (ReedSolomon.liftWord_points_injective hx) hk S a W := by
  rw [fieldsAccRelation_iff, rsAccRelation_iff]
  have he : extendEnc K (ReedSolomon.code x hx hk).enc = ReedSolomon.encode (liftWord K x) hk :=
    ReedSolomon.extendEnc_encode hk
  rw [he]
  rfl

end ProtogaLattice.Protocols.HashAccumulation
