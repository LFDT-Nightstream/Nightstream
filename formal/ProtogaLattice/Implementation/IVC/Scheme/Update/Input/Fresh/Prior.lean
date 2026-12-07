import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Snapshot

/-!
# Canonical components of the prior clear proof
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh

open Protocols.IVC Circuit CompilerModel CompilerCCS
abbrev ProofAt (c : Configuration) := FinalProof c.lane.types c.lane.types.RunningWitness

structure ProofData where
  acc : VerifierCompact.Acc
  fresh : (Fin 17 → RqC Params.v1Modulus 64) × (Fin 8 → F)
  msg : StackProof Params.v1Modulus 2 64 6 19 8 8 6 1
  witness : Fin (2^19) → RqC Params.v1Modulus 64

def toData (c : Configuration) (p : ProofAt c) : ProofData :=
  ⟨p.running,p.fresh,p.proof,p.decider⟩

def fromData (c : Configuration) (d : ProofData) : ProofAt c :=
  ⟨d.acc,d.fresh,d.msg,d.witness⟩

def dataBytes (d : ProofData) := laneAccBytes d.acc ++ RqC.encodeVec d.fresh.1 ++
  encodeFn (fun x : F => wordBytes 8 x.val) 8 d.fresh.2 ++ encodeStackProof d.msg ++ RqC.encodeVec d.witness

theorem to_bytes (c : Configuration) (p : ProofAt c) : dataBytes (toData c p) = c.lane.clearProofBytes p := rfl
theorem from_bytes (c : Configuration) (d : ProofData) : c.lane.clearProofBytes (fromData c d) = dataBytes d := rfl
theorem data_roundtrip (c : Configuration) (d : ProofData) : toData c (fromData c d) = d := rfl

theorem decoded_data (c : Configuration) (d : Option ProofData) :
    (ClearProofCodec.tagged c.lane (by decide) (optionalBytes dataBytes d)).map (Option.map (toData c)) = some d := by
  have eq : optionalBytes c.lane.clearProofBytes (d.map (fromData c)) = optionalBytes dataBytes d := by
    cases d with
    | none => rfl
    | some d => exact congrArg (List.cons 1) (from_bytes c d)
  rw [(ClearProofCodec.update c _ _).mpr eq]
  cases d with
  | none => rfl
  | some d => exact congrArg (fun z => some (some z)) (data_roundtrip c d)

def priorData (u : Update) := u.2.prior.map (toData u.1)

theorem prior_bytes (u : Update) : optionalBytes dataBytes (priorData u) = prior u := by
  unfold priorData prior
  cases u.2.prior with
  | none => rfl
  | some p => exact congrArg (List.cons 1) (to_bytes u.1 p)

theorem prior_agrees {a b : Update} (agrees : Snapshot.Agrees a b) : priorData a = priorData b := by
  have eq := (prior_bytes a).trans (agrees.prior.trans (prior_bytes b).symm)
  have decoded := congrArg (fun bs => (ClearProofCodec.tagged a.1.lane (by decide) bs).map (Option.map (toData a.1))) eq
  rw [decoded_data,decoded_data] at decoded
  exact Option.some.inj decoded

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh
