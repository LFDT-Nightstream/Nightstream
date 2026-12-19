import Fresh24Replay
import NightstreamFPrime.Spec.Compression.Akita.Replay.FinalGame

/-! The W24 root of the byte verifier and its typed offloaded reduction. Adapted from
`Replay.FinalKey30.verifyProof_key30_root` at SuperNeo #296, `68b0b0d` (Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 500000
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression (Game)
open Replayer

private theorem numbers (k : Fin 1) :
    (batchGroup root (fun _ => []) (fun _ => []) (fun _ => []) (fun _ => Ext.one) k).Fits 24 := by
  fin_cases k
  exact ⟨⟨7, rfl⟩, ⟨10, rfl⟩, ⟨7, rfl⟩, ⟨7, rfl⟩, ⟨6, rfl⟩, ⟨5, rfl⟩, ⟨6, rfl⟩, ⟨5, rfl⟩,
    by decide, by decide, by decide, by decide, by decide, by decide, by decide, by decide,
    by decide, by decide, by decide⟩

private theorem fits : root.cells ≤ 2 ^ (fold24 0).vars := by decide
private theorem room : root.quotientRoom 22 ≤ 2 ^ (fold24 0).vars := by decide
private theorem rowsFit : root.rowCount + 1 ≤ 2 ^ (fold24 0).batch := by decide
private theorem blocked : root.Blocked (fold24 0).low := by decide
private theorem lowShort : (fold24 0).low ≤ (fold24 0).vars := by decide

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

theorem rootRuns {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : runProof pub proof = .verdict .accept) {full : Array Fq}
    (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest))
    {s : Replayer} (state : stateBefore pub proof messages pub.ops (fusedIndex pub.layout 0) = s)
    {setup : Array Fq} (expanded : pub.setupFor (fold24 0).setupCount = some setup)
    (β : ∀ g, Module.Basis (Fin (root.planes g)) Zq E)
    (basis : ∀ g t, β g t = (extBasis.getD t Ext.zero).into) (challenge : root.Challenge)
    (challenged : ∀ k i, challenge (groupOrder 1 k) i = Poly.toRq _
      ((drawnCarrier root s 0 k).getD i (Poly.zero (root.carrierDegree (groupOrder 1 k)))))
    (w flat : Table) :
    let F := fold24 0
    let st := batchStatementFor root setup (claimPointIn s 0) (dataIn pub s 0)
      (fun k => .root (groupOrder 1 k).val) (rowsIn s 0 F) (claimsIn s 0 F)
    ∃ o, stage3In s 0 rootPlan = some o ∧
      (offloadCheck (Batch.liftedReduction β (st.over fun p : Fin (2 ^ 20) => flat p)
          challenge F.vars fits 8 22 room F.batch rowsFit) 8
          (root.gaps 22).support root.compressed w 20 flat
          (Batch.codeScan β st challenge F.vars fits 8 22 room F.batch rowsFit 20 flat F.low
            blocked lowShort)).Runs
        (offloadPathIn E pub s 0 F setup F.vars F.batch)
        (some (((recordedIn s ⟨0, "fused.point", none⟩).toList.map Ext.into,
          (firstIn s ⟨0, "witness_evaluation", none⟩).into), (o.1.map Ext.into, o.2.into))) := by
  have scripted := verifyProof_scripted accepted
  obtain ⟨ends, _, _, off, levels⟩ := script24 (layout ▸ scripted)
  rw [← layout] at off levels
  obtain ⟨⟨r, a, e, b, t, shape⟩, setupShape⟩ := off
  obtain ⟨at_, _, game, drawShape⟩ := (levels 0).1
  let G : Fin 1 → FoldGroup := fun g =>
    ⟨(root.shape g).blocks, (root.shape g).innerDegree, root.carrierDegree g, 31, 0, false⟩
  exact verifyProof_offload_game pub proof scripted ends terminalSetup accepted decoded at_
    rootPlan shape game setupShape drawShape state rfl rfl expanded (fun k => .root (groupOrder 1 k).val)
    rfl 8 rfl rfl β basis challenge challenged fits room rowsFit w flat rfl rfl rfl rfl rfl rfl rfl
    numbers G rfl (fun _ => rfl) (fun _ => rfl) 0 (by decide) lowShort blocked rfl (by decide)
    (by decide) (by decide) (by decide) (by decide) (by decide) (by decide)

#audit_axioms ProtogaLattice.Akita.Fresh24.rootRuns

end ProtogaLattice.Akita.Fresh24
