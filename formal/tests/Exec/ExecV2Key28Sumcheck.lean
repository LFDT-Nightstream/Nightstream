import ProtogaLattice.Proofs.Folding.Lane.RadixSumcheck
import ProtogaLattice.Proofs.Folding.Lane.FourPoint
import ProtogaLattice.Proofs.Folding.Pair
import tests.Meta.AxiomAudit

/-! # Four-point and pair-fold executions of the rank-16 prover -/

namespace ProtogaLattice.Tests.ExecV2Key28Sumcheck

open Exec Exec.IVC Exec.Circuit

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

def fourPoint {m n : ℕ} (X : Circuit.Key28.Shape 16 m n) (ht : X.dk.cs.terms = LaneRounds.gateTerms Q) :
    Key28.Line X :=
  LaneRounds.fourPoint (ℓ₀ := 6) (ℓ₁ := m) (ℓz := n) (by decide) X.b X.dk.cs ht

/-- Four-point interpolation with either fold preserves the proof, causal advice and all 5856 bytes. -/
def Key28LaneExecution : Prop :=
  ∀ {n : ℕ} (X : Key28Shape n), Circuit.Key28.ValidProfile X →
    ∀ (ht : X.dk.cs.terms = LaneRounds.gateTerms Q) (x : Circuit.Key28.Statement X)
      (W w : X.types.RunningWitness),
      let same := fun L : Key28.Line X =>
        let π := Key28.proofWith X x W w (Key28.LaneRounds.ofLine X x W w L)
        let ref := Key28.proof X x W w
        let a := Key28.adviceOf (Key28.chooseNonces X x π)
        let original := Key28.adviceOf (Key28.chooseNonces X x ref)
        π = ref ∧ a = original ∧ Circuit.Key28.encode X π a = Circuit.Key28.encode X ref original ∧
          (Circuit.Key28.encode X π a).length = 5856
      same (fourPoint X ht) ∧ same (fun γ => (fourPoint X ht γ).withPair)

theorem key28LaneExecution : Key28LaneExecution := by
  intro n X hp ht x W w same
  have agree (L : Key28.Line X) : same L :=
    ⟨Key28.proofWith_eq X x W w _, Key28.proofWith_wire X x W w _ hp⟩
  exact ⟨agree _, agree _⟩

private def small : Circuit.Key28.Shape 16 0 4 where
  sponge := Duplex.v1
  params := (Circuit.Key28.profile 0).words
  dk := ⟨[], compile 64 16 4 [], by decide⟩
  lay := spanLayoutC 4 1 64 23 1 []
  layWords := spanWords 1 []
  b := 4
  L := 64
  T := 27
  idx := binEquiv 6
  bits := Protocols.binBits (by decide : 4 + 2 ≤ 2 ^ 3)
  zw := 4
  app := ⟨0, []⟩

private def sameWire : Bool :=
  let x : Circuit.Key28.Statement small := ⟨[], 0, laneInitAcc, 0, 0⟩
  let wire := fun π => Circuit.Key28.encode small π (Key28.adviceOf (Key28.chooseNonces small x π))
  let ref := wire (Key28.proof small x 0 0)
  let run := fun L => wire (Key28.proofWith small x 0 0 (Key28.LaneRounds.ofLine small x 0 0 L))
  let L := fourPoint small rfl
  run L == ref && run (fun γ => (L γ).withPair) == ref &&
    (v2Key28FsVerify small x ref).isSome && (v2Key28FsVerify small x (ref.dropLast)).isNone

#guard sameWire

end ProtogaLattice.Tests.ExecV2Key28Sumcheck

#audit_axioms ProtogaLattice.Exec.IVC.Key28.stored
#audit_axioms ProtogaLattice.Exec.IVC.Key28.proofWith_eq
#audit_axioms ProtogaLattice.Exec.IVC.Key28.encode_length
#audit_axioms ProtogaLattice.Exec.IVC.Key28.proofWith_wire
#audit_axioms ProtogaLattice.Exec.IVC.Key28.fold_complete_with
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Sumcheck.key28LaneExecution
