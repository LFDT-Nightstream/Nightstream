import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-!
# Constraint counts, default instance, and proof size for the uniform lane

HyperNova Definitions 12 and 29 (ePrint 2023/573).
-/

namespace ProtogaLattice.Exec.IVC

open Circuit Protocols.IVC

attribute [local instance] fact_nonSquare_v1

/-- Number of occupied rows, including the public links, the augmented verifier, and the block. -/
def occupiedRows {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B : Block Params.v1Modulus 4) (spans : List Span) : ℕ :=
  4 + 4 + (laneFprimeRowsOf (v1LaneBase h8 seed B spans) h8 6 v1_hk).length + B.rows.length

theorem occupiedRows_mono {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B C : Block Params.v1Modulus 4) (s t : List Span) (h : B.rows.length ≤ C.rows.length) :
    occupiedRows h8 seed B s ≤ occupiedRows h8 seed C t := by
  simpa only [occupiedRows, v1_laneFirstRow] using Nat.add_le_add_left h v1LaneFirstRow

namespace LaneIVC

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ}
  (X : LaneIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t)

/-- Component encodings of the final verifier's typed proof, including its clear decider witness. -/
def clearProofBytes (p : FinalProof X.types X.types.RunningWitness) : List UInt8 :=
  laneAccBytes p.running ++ RqC.encodeVec p.fresh.1 ++
    encodeFn (fun x : Fin q => wordBytes 8 x.val) _ p.fresh.2 ++ encodeStackProof p.proof ++
      RqC.encodeVec p.decider

theorem clearProofBytes_fixed (p p' : FinalProof X.types X.types.RunningWitness) :
    (X.clearProofBytes p).length = (X.clearProofBytes p').length := by
  simp only [clearProofBytes, laneAccBytes, List.length_append, RqC.length_encode,
    RqC.length_encodeVec, length_encodeStackProof, length_encodeFq2,
    length_encodeFn _ _ length_encodeFq2,
    length_encodeFn _ _ (fun x => length_encodeFn _ _ length_encodeFq2 _ x),
    length_encodeFn _ 8 (fun x : Fin q => length_wordBytes 8 x.val)]

theorem default_accepts [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] :
    X.finalCheck 0 laneInitAcc 0 := by
  exact ⟨Nat.zero_le _, by simpa only [Nat.zero_mul] using
    (laneDecide_init (r := r) (t := t) X.lay X.idx X.bits X.dk.cs X.key)⟩

end LaneIVC

end ProtogaLattice.Exec.IVC
