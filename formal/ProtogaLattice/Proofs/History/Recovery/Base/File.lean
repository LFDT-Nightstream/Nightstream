import ProtogaLattice.Proofs.History.Recovery.Base.Circuit
import ProtogaLattice.Implementation.IVC.Verifier.ClearFile.Submission

/-! # Single-step extraction from kind-14 bytes and the caller's endpoints -/

namespace ProtogaLattice.Exec.IVC.CheckpointBaseFile
open Protocols.IVC AdaptiveFoldGame LaneCost Kind14Verifier
attribute [local instance] Circuit.fact_nonSquare_v1
variable (key : KeyInput) (start finish : List (Fin Params.v1Modulus)) (bytes : List UInt8)
local notation "seed" => List.ofFn key.seed

def decode : Option (Claim key.lane.types key.lane.types.RunningWitness) :=
  Kind14History.Submission.read ⟨key.app,1,start,finish,some bytes⟩ key.seed

def read := (decode key start finish bytes).bind (CheckpointBaseCircuit.read key.app seed)

theorem decoded (accepted : verifyV1 key 1 start finish (some bytes) = some ()) :
    ∃ claim, decode key start finish bytes = some claim ∧ claim.steps = 1 ∧
      List.ofFn claim.z0 = start ∧ List.ofFn claim.zn = finish ∧ clearAccepts key.app seed claim := by
  obtain ⟨z0,zn,p,h0,hn,wire,ok⟩ := (acceptsV1 ..).mp accepted
  cases p with
  | none => exact False.elim wire
  | some p =>
    refine ⟨⟨1,z0,zn,some p⟩,?_,rfl,h0,hn,(key.lane.verifyAccepts ..).mpr ok⟩
    exact (Kind14History.read_iff _ _ _).2 ⟨rfl,h0,hn,wire⟩

theorem result (accepted : verifyV1 key 1 start finish (some bytes) = some ()) :
    ∃ claim, decode key start finish bytes = some claim ∧ List.ofFn claim.z0 = start ∧ List.ofFn claim.zn = finish ∧
      ((read key start finish bytes).isSome = true ↔
        ∃ p, claim.proof = some p ∧ CheckpointBaseCircuit.satisfies key.app seed p = true) ∧
      (∀ e, read key start finish bytes = some e →
        e.Valid key.lane.scheme (key.app.relation seed) claim ∧ counterSafe (.done e)) ∧
      (∀ x y, read key start finish bytes = some (.collision x y) →
        (spongePair key.lane x y).AtDomainWidth ∧ (spongePair key.lane x y).Wins) := by
  obtain ⟨claim,wire,one,startEq,finishEq,ok⟩ := decoded key start finish bytes accepted
  have eqn : read key start finish bytes = CheckpointBaseCircuit.read key.app seed claim := by
    rw [read,wire,Option.bind_some]
  rw [eqn]
  exact ⟨claim,wire,startEq,finishEq,CheckpointBaseCircuit.returned key.app seed claim one,
    CheckpointBaseCircuit.checked key.app seed claim ok,CheckpointBaseCircuit.collision key.app seed claim ok⟩

end ProtogaLattice.Exec.IVC.CheckpointBaseFile
