import ProtogaLattice.Spec.Accumulation.Hash.Instance
import ProtogaLattice.Proofs.Accumulation.Hash.Code
import ProtogaLattice.Proofs.Accumulation.Hash.Decider
import ProtogaLattice.Proofs.Transcript.Code.Extract

/-!
# The instantiated accumulation relation, unfolded

Paper: ePrint 2025/753, Construction 10.4 and Definition 5.7.

* `treeAccRelation_iff`: an accumulator is in the relation exactly when its root is the tree's
  commitment to the rows of its word, the word on the positions is the code's encoding of the
  message, the word's multilinear extension has the claimed value at `α`, and `P̂(β, w) = η`.
* `rsAccRelation_iff`: the same with the Reed-Solomon encoder, and `rsAccRelation_mem_words`: the
  word is then the evaluations of a polynomial of degree below `k`.
* `treeDecider_iff`: the decider accepts exactly the relation.
* `verifiesOn_openAt_of_treeAccRelation`: every symbol of an accumulator's word has an opening
  that verifies against the accumulator's root, the completeness of
  `Proofs.Transcript.Code.Extract`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

variable {F K : Type*} [Field F] [Field K] [Algebra F K] {r c m κ k ν : ℕ}
  (T : SpongeTree F c) (O : Block F r c → Block F r c) (h : ℕ) (sym : K → T.Leaf)
  (S : EquationSystem F m κ k) (a : AccInstance T.Digest K m κ ν) (W : AccWitness K k ν)

/-- The instantiated relation in the two layers' terms: the root commits to the rows of the word,
the word on the positions is the encoding of the message, and the two claims hold. -/
theorem treeAccRelation_iff (C : Code.LinearCode K k (2 ^ ν)) :
    treeAccRelation T O h sym C S a W ↔
      a.root = T.commit O h (fun j => sym (W.word ((ProtogaLattice.Exec.binEquiv ν).symm j))) ∧
      (cubeWord ν).symm W.word = C.enc W.msg ∧
      mleVal W.word a.claim.α = a.claim.μ ∧ S.bundle a.claim.τ a.claim.x W.msg = a.claim.η := by
  unfold treeAccRelation AccRelation
  refine and_congr Iff.rfl ⟨?_, ?_⟩
  · rintro ⟨hw, hc⟩
    rw [← hw] at hc
    obtain ⟨hμ, hη⟩ := (Claim.holds_encode_iff _ S _ _).mp hc
    rw [hw] at hμ
    exact ⟨((C.onCube_encode_eq_iff _ _).mp hw).symm, hμ, hη⟩
  · rintro ⟨hw, hμ, hη⟩
    have hw' := (C.onCube_encode_eq_iff _ _).mpr hw.symm
    refine ⟨hw', ?_⟩
    rw [← hw'] at hμ ⊢
    exact (Claim.holds_encode_iff _ S _ _).mpr ⟨hμ, hη⟩

/-- The relation at the Reed-Solomon code: the word on the positions is the systematic encoding
of the message on the points `x`. -/
theorem rsAccRelation_iff (x : Fin (2 ^ ν) → K) (hx : Function.Injective x) (hk : k ≤ 2 ^ ν) :
    rsAccRelation T O h sym x hx hk S a W ↔
      a.root = T.commit O h (fun j => sym (W.word ((ProtogaLattice.Exec.binEquiv ν).symm j))) ∧
      (cubeWord ν).symm W.word = ReedSolomon.encode x hk W.msg ∧
      mleVal W.word a.claim.α = a.claim.μ ∧ S.bundle a.claim.τ a.claim.x W.msg = a.claim.η :=
  treeAccRelation_iff T O h sym S a W (ReedSolomon.code x hx hk)

/-- An accumulator's word is a Reed-Solomon codeword: the evaluations at `x` of a polynomial of
degree below `k`. -/
theorem rsAccRelation_mem_words {x : Fin (2 ^ ν) → K} {hx : Function.Injective x}
    {hk : k ≤ 2 ^ ν} (hR : rsAccRelation T O h sym x hx hk S a W) :
    (cubeWord ν).symm W.word ∈ ReedSolomon.words x k := by
  rw [((rsAccRelation_iff T O h sym S a W x hx hk).mp hR).2.1, ← ReedSolomon.range_encode hx hk]
  exact ⟨W.msg, rfl⟩

/-- The decider accepts exactly the instantiated relation. -/
theorem treeDecider_iff [DecidableEq F] [DecidableEq K] (C : Code.LinearCode K k (2 ^ ν)) :
    treeDecider T O h sym C S a W = true ↔ treeAccRelation T O h sym C S a W :=
  decider_iff _ _ S a W

/-- Every symbol of an accumulator's word opens against the accumulator's root: in a tree of at
least `2^ν` leaves, the honest opening at position `j` verifies for the row of that symbol. -/
theorem verifiesOn_openAt_of_treeAccRelation {C : Code.LinearCode K k (2 ^ ν)}
    (hR : treeAccRelation T O h sym C S a W) (hn : 2 ^ ν ≤ T.arity ^ h) (j : Fin (2 ^ ν)) :
    T.VerifiesOn O a.root (sym ((cubeWord ν).symm W.word j))
      (T.openAt O h (fun j => sym ((cubeWord ν).symm W.word j)) j) := by
  rw [hR.1]
  exact T.verifiesOn_openAt O hn _ j

end ProtogaLattice.Protocols.HashAccumulation
