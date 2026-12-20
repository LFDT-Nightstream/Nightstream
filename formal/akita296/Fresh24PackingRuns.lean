import Fresh24RootRun
import Fresh24Accepted
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinNote

/-! W24 packing reductions from SuperNeo #296 `Replay.FinalGame` at `68b0b0d`
(Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable def batchChallenge {n : ℕ} (B : Batch (Fin n)) (s : Replayer) (level : ℕ) : B.Challenge :=
  fun g i => Poly.toRq _ ((drawnCarrier B s level ((groupOrder n).symm g)).getD i
    (Poly.zero (B.carrierDegree g)))

private abbrev firstSource := batchSource (groupOrder 2) (rowLevel schedule 1) false

private theorem firstNumbers (k : Fin 2) :
    (batchGroup offload (fun _ => []) (fun _ => []) (fun _ => []) (fun _ => Ext.one) k).Fits 22 := by
  fin_cases k <;> exact ⟨⟨7, rfl⟩, ⟨9, rfl⟩, ⟨7, rfl⟩, ⟨7, rfl⟩, ⟨6, rfl⟩, ⟨5, rfl⟩, ⟨6, rfl⟩, ⟨5, rfl⟩,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide⟩

private theorem secondNumbers :
    PackGroup.Fits ⟨packing.shape, packing.opening, packing.fold, [], [], [], Ext.one⟩ 20 := by
  exact ⟨⟨6, rfl⟩, ⟨7, rfl⟩, ⟨7, rfl⟩, ⟨7, rfl⟩, ⟨6, rfl⟩, ⟨5, rfl⟩, ⟨6, rfl⟩, ⟨5, rfl⟩,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide⟩

noncomputable def packingChallenge (s : Replayer) (i : Fin packing.shape.blocks) :
    Rq packing.opening.carrierDegree :=
  Poly.toRq _ (((drawnIn s 2 0).map fun c => Poly.ofSparse packing.opening.carrierDegree
    (c.map fun x => (x.1 / (packing.shape.innerDegree / packing.opening.carrierDegree), x.2))).getD i
      (Poly.zero packing.opening.carrierDegree))

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

def rootPassed (pub : Public) (s : Replayer) (setup : Array Fq) (w flat : Table) : Prop :=
  let F := fold24 0
  let st := batchStatementFor root setup (claimPointIn s 0) (dataIn pub s 0)
    (fun k => .root (groupOrder 1 k).val) (rowsIn s 0 F) (claimsIn s 0 F)
  let β := fun _ : Fin 1 => basis20 E
  let c := batchChallenge root s 0
  have cells : root.cells ≤ 2 ^ 24 := by decide
  have room : root.quotientRoom 22 ≤ 2 ^ 24 := by decide
  have rows : root.rowCount + 1 ≤ 2 ^ 4 := by decide
  ∃ o, stage3In s 0 rootPlan = some o ∧
    (offloadCheck (Batch.liftedReduction β (st.over fun p : Fin (2 ^ 20) => flat p)
        c F.vars cells 8 22 room F.batch rows) 8
        (root.gaps 22).support root.compressed w 20 flat
        (Batch.codeScan (B := root) β st c F.vars cells 8 22 room F.batch rows 20 flat F.low
          (by decide : root.Blocked (fold24 0).low) (by decide : (fold24 0).low ≤ (fold24 0).vars))).Runs
      (offloadPathIn E pub s 0 F setup F.vars F.batch)
      (some (((recordedIn s ⟨0, "fused.point", none⟩).toList.map Ext.into,
        (firstIn s ⟨0, "witness_evaluation", none⟩).into), (o.1.map Ext.into, o.2.into)))

def firstPassed (pub : Public) (s : Replayer) (setup : Array Fq) (w : Table) : Prop :=
  let F := fold24 1
  let st := batchStatementFor offload setup (claimPointIn s 1) (dataIn pub s 1)
    firstSource (rowsIn s 1 F) (claimsIn s 1 F)
  (foldCheck (Batch.liftedReduction (fun _ => basis20 E) st (batchChallenge offload s 1)
      F.vars (by decide) 16 16 (by decide) F.batch (by decide)) 16 (offload.gaps 16).support
      offload.compressed w).Runs (foldPathIn E pub s 1 F setup F.vars F.batch)
    (some ((recordedIn s ⟨1, "fused.point", none⟩).toList.map Ext.into,
      (firstIn s ⟨1, "witness_evaluation", none⟩).into))

def secondPassed (pub : Public) (s : Replayer) (setup : Array Fq) (w : Table) : Prop :=
  let F := fold24 2
  let st := packStatementFor packing.opening setup (claimPointIn s 2 0)
    (dataIn pub s 2) .witness (rowsIn s 2 F) (claimsIn s 2 F)
  (foldCheck (liftedReduction (fold := packing.fold) (basis20 E) st (packingChallenge s) F.vars (by decide) 16
      (by decide) F.batch (by decide)) packing.shape.certifiedBase
      (packing.opening.gaps packing.fold 16).support (packing.opening.compressed packing.fold) w).Runs
    (foldPathIn E pub s 2 F setup F.vars F.batch)
    (some ((recordedIn s ⟨2, "fused.point", none⟩).toList.map Ext.into,
      (firstIn s ⟨2, "witness_evaluation", none⟩).into))

theorem packingAccepted {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice) (accepted : verifyProof pub proof = .verdict .accept)
    {full : Array Fq} (terminalSetup : pub.sealed.setupFor pub.layout.terminal.setupCount = some full) :
    ∃ messages, decode pub.ops proof = .ok (messages, 0) ∧
      let s := fun level => stateBefore pub.sealed proof messages pub.ops (fusedIndex pub.layout level)
      (∃ setup, pub.sealed.setupFor (fold24 0).setupCount = some setup ∧
        ∀ w flat, rootPassed E pub.sealed (s 0) setup w flat) ∧
      (∃ setup, pub.sealed.setupFor (fold24 1).setupCount = some setup ∧
        ∀ w, firstPassed E pub.sealed (s 1) setup w) ∧
      (∃ setup, pub.sealed.setupFor (fold24 2).setupCount = some setup ∧
        ∀ w, secondPassed E pub.sealed (s 2) setup w) := by
  obtain ⟨_, ran⟩ := (verifyProof_accept_iff pub proof).mp accepted
  have scripted := verifyProof_scripted ran
  obtain ⟨ends, _, _, _, levels⟩ := script24 (layout ▸ scripted)
  rw [← layout] at levels
  obtain ⟨messages, decoded, _⟩ := verifyProof_replay pub.sealed proof scripted ends terminalSetup ran
  have expanded := fun (level : Fin 6) => verifyProof_setupFor pub.sealed proof scripted ends terminalSetup
    ran decoded (levels level).1.at_
  obtain ⟨zero, hzero⟩ := expanded 0
  obtain ⟨one, hone⟩ := expanded 1
  obtain ⟨two, htwo⟩ := expanded 2
  refine ⟨messages, decoded, ⟨zero, hzero, ?_⟩, ⟨one, hone, ?_⟩, ⟨two, htwo, ?_⟩⟩
  · intro w flat
    exact rootRuns pub.sealed proof layout ran terminalSetup decoded rfl hzero (fun _ => basis20 E)
      (fun _ t => basis20_apply t) (batchChallenge root _ _)
      (fun k i => by simp only [batchChallenge, Equiv.symm_apply_apply]; rfl) w flat
  · intro w
    obtain ⟨at_, ⟨r, a, e, shape⟩, game, drawn⟩ := (levels 1).1
    let G : Fin 2 → FoldGroup := fun g =>
      ⟨(offload.shape g).blocks, (offload.shape g).innerDegree, offload.carrierDegree g, 31, 0, false⟩
    exact verifyProof_batch_game pub.sealed proof scripted ends terminalSetup ran decoded at_ shape game drawn
      rfl rfl rfl hone firstSource rfl 16 rfl rfl (fun _ => basis20 E) (fun _ t => basis20_apply t)
      (batchChallenge offload _ _) (fun k i => by simp only [batchChallenge, Equiv.symm_apply_apply]; rfl)
      _ _ _ w rfl rfl rfl rfl rfl rfl rfl firstNumbers G rfl (fun _ => rfl) (fun _ => rfl) 0
  · intro w
    obtain ⟨at_, ⟨r, a, e, shape⟩, game, drawn⟩ := (levels 2).1
    exact verifyProof_pack_game pub.sealed proof scripted ends terminalSetup ran decoded at_ shape game drawn
      rfl rfl rfl htwo (S := packing.shape) (O := packing.opening) (fold := packing.fold)
      rfl (by decide) rfl (basis20 E) basis20_apply (packingChallenge _) (fun _ => rfl)
      _ _ _ w rfl rfl rfl rfl rfl rfl rfl secondNumbers
      ⟨packing.shape.blocks, packing.shape.innerDegree, packing.opening.carrierDegree, 31, 10, false⟩ rfl rfl rfl

#audit_axioms ProtogaLattice.Akita.Fresh24.packingAccepted

end ProtogaLattice.Akita.Fresh24
