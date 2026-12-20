import RootClaim
import Fresh24Sealed
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinShape

/-! The public W24 opening at the root, using the absorb and frame lemmas from
SuperNeo #296, `Replay.LinkRoot` and `Replay.JoinShape` at 68b0b0d (Apache-2.0). -/

set_option maxRecDepth 8192
set_option maxHeartbeats 1500000
namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

private abbrev pointKey : Replay.Key := ⟨0, "root.point.0", none⟩
private abbrev valuesKey : Replay.Key := ⟨0, "openings", none⟩
private abbrev ops24 := skeleton (layout24 0 0)
private abbrev c24 := fusedIndex (layout24 0 0) 0

private theorem frame :
    ((ops24[1]?).any (isAbsorbPoint pointKey 0) &&
      (ops24[2]?).any (isAbsorbValues valuesKey) &&
      frees (ops24.zipIdx.take 1) [pointKey] [] &&
      frees (ops24.zipIdx.take 2) [valuesKey] [] &&
      frees ((ops24.zipIdx.take c24).drop 2) [pointKey] [] &&
      frees ((ops24.zipIdx.take c24).drop 3) [valuesKey] []) = true := by decide +kernel

theorem rootAbsorbs {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest)) :
    let s := stateBefore pub.sealed proof messages pub.ops (fusedIndex pub.layout 0)
    claimPointIn s 0 0 = ((pub.groups[0]?.map (·.point)).getD #[]).toList ∧
      claimsIn s 0 (fold24 0) = pub.groups.flatMap (·.value) ∧ rowsIn s 0 (fold24 0) = #[Ext.one] := by
  obtain ⟨_, setup⟩ := terminalSetupOfAccept pub proof layout accepted
  have ran := ((verifyProof_accept_iff pub proof).mp accepted).2
  have scripted : script pub.layout pub.plan = .ok pub.ops := verifyProof_scripted (pub := pub.sealed) ran
  have erased : pub.ops.toList.map Op.erase = ops24 := by rw [script_erase scripted, layout]; rfl
  obtain ⟨ends, _, _, _, levels⟩ := script24 (layout ▸ scripted)
  rw [← layout] at levels
  have before := (replay_step_ok pub.sealed proof messages
    (replay_of_decoded pub.sealed proof scripted ends setup ran decoded).2 (levels 0).1.at_).1
  have idx : fusedIndex pub.layout 0 = c24 := by rw [layout]; rfl
  change (runFrom pub.sealed proof messages (pub.ops.zipIdx.toList.take (fusedIndex pub.layout 0)) (channelStart pub.sealed)).1 = .ok () at before
  rw [idx] at before ⊢
  have shape := frame
  simp only [Bool.and_eq_true] at shape
  obtain ⟨⟨⟨⟨⟨point, values⟩, firstP⟩, firstV⟩, lastP⟩, lastV⟩ := shape
  have pointAt := erased_absorb erased (erased_matched (fun _ h => isAbsorbPoint_sound h) point)
  have valueAt := erased_absorb erased (erased_matched (fun _ h => isAbsorbValues_sound h) values)
  have afterP : 1 + 1 ≤ c24 := by decide
  have afterV : 2 + 1 ≤ c24 := by decide
  have pointEq := recorded_before pub.sealed proof pointAt (before_le pub.sealed proof messages afterP before)
    (fun _ => (pub.sealed.groups[0]?.map (·.point)).getD #[])
    (fun s => step_absorb_point pub.sealed proof messages 1 _ 0 s)
    (joined_frees_take erased _ _ _ firstP) afterP (joined_frees erased _ _ _ _ lastP)
  have valueEq := recorded_before pub.sealed proof valueAt (before_le pub.sealed proof messages afterV before)
    (fun _ => pub.sealed.groups.flatMap (·.value)) (fun s => step_absorb_values pub.sealed proof messages 2 _ s)
    (joined_frees_take erased _ _ _ firstV) afterV (joined_frees erased _ _ _ _ lastV)
  exact ⟨congrArg Array.toList pointEq, valueEq, rfl⟩

open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "PglField" => Fq2 Memory.fieldModulus 2
local instance : Algebra Zq PglField := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) PglField)
local instance : Degree2 PglField := challengeDegreeTwo

private abbrev rootRun (i : Fin 1) := groupRun (fun k => root.shape (groupOrder 1 k)) root.openRank
  root.chain (fun k => .root (groupOrder 1 k).val) ((groupOrder 1).symm i)

private theorem rootData (pub : Public) (s : Replayer) (g : Replay.Statement)
    (group : pub.groups = #[g]) (i : Fin 1) :
    dataIn pub s 0 (rootRun i) = commitmentRows g.commitment (payloadCoefficients (root.shape i)) := by
  have source : (rootRun i).source = .root i.val := batchRun_source root i
  have count : (rootRun i).degree * (rootRun i).count = payloadCoefficients (root.shape i) := by
    fin_cases i; decide
  simp only [dataIn, source, group, count]
  obtain rfl : i = 0 := Subsingleton.elim _ _
  rfl

theorem rootStatement {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice)
    (accepted : verifyProof pub proof = .verdict .accept)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest))
    {g : Replay.Statement} (group : pub.groups = #[g]) (setup : Array Fq) :
    let s := stateBefore pub.sealed proof messages pub.ops (fusedIndex pub.layout 0)
    let st := batchStatementFor (E := PglField) root setup (claimPointIn s 0) (dataIn pub.sealed s 0)
      (fun k => .root (groupOrder 1 k).val) (rowsIn s 0 (fold24 0)) (claimsIn s 0 (fold24 0))
    st = (groupClaim g ((s.fields.get? ⟨0, "opening_payload", none⟩).getD #[])).statement st.key st.openKey := by
  let s := stateBefore pub.sealed proof messages pub.ops (fusedIndex pub.layout 0)
  obtain ⟨point, values, weight⟩ := rootAbsorbs pub proof layout accepted decoded
  change claimPointIn s 0 0 = _ at point
  change claimsIn s 0 (fold24 0) = _ at values
  change rowsIn s 0 (fold24 0) = _ at weight
  rw [group] at point values
  have point' : claimPointIn s 0 0 = g.point.toList := by simpa using point
  have values' : claimsIn s 0 (fold24 0) = g.value := by simpa using values
  have dataEq := rootData pub.sealed s g group
  have openEq : dataIn pub.sealed s 0 (openRun (fun k : Fin 1 => root.shape (groupOrder 1 k))
      root.openRank root.openDegree root.chain) = (s.fields.get? ⟨0, "opening_payload", none⟩).getD #[] :=
    dataIn_payload pub.sealed s 0 (pathRun_source _ _ _ _ _ _ )
  dsimp only
  change batchStatementFor (E := PglField) root setup (claimPointIn s 0) (dataIn pub.sealed s 0)
      _ (rowsIn s 0 (fold24 0)) (claimsIn s 0 (fold24 0)) = _
  unfold batchStatementFor groupClaim Batch.Claim.statement
  simp only [weight, values', dataEq, openEq]
  congr 1
  · funext i
    fin_cases i
    rw [point']
    simp only [pointOf, List.map_drop, List.map_take]
    rfl
  · funext i
    fin_cases i
    exact Ext.into_one

theorem acceptedRootScalar {zMax rice : ℕ} (pub : Public) (proof : ByteArray)
    (layout : pub.layout = layout24 zMax rice) (row : pub.root = #[groupShape])
    (accepted : verifyProof pub proof = .verdict .accept)
    {messages : Array Message} {rest : ℕ} (decoded : decode pub.ops proof = .ok (messages, rest))
    {commitment : ByteArray} {rho : List PglField} {v : PglField}
    (group : pub.groups = #[openingGroup commitment rho v]) (setup : Array Fq)
    {β : ∀ i, Module.Basis (Fin (root.planes i)) Zq PglField}
    {ω : root.Weak} {factorBound sourceBound : Fin 1 → ℕ}
    (opened : let s := stateBefore pub.sealed proof messages pub.ops (fusedIndex pub.layout 0)
      ω.Opens β factorBound sourceBound (batchStatementFor (E := PglField) root setup
        (claimPointIn s 0) (dataIn pub.sealed s 0) (fun k => .root (groupOrder 1 k).val)
        (rowsIn s 0 (fold24 0)) (claimsIn s 0 (fold24 0)))
        (fun i => (root.shape i).decode (ω.certified i).source)) :
    ProtogaLattice.Compression.Lib.mle rho (fun cell => algebraMap (ZMod Memory.fieldModulus)
      PglField ((root.shape 0).decode (ω.certified 0).source cell)) = v := by
  have eq := rootStatement pub proof layout accepted decoded group setup
  dsimp only at opened eq
  rw [eq] at opened
  exact openingGroup_scalar commitment rho v (acceptedOpeningGroup row group accepted).1 _ _ _ opened

#audit_axioms ProtogaLattice.Akita.Fresh24.acceptedRootScalar
#audit_axioms ProtogaLattice.Akita.Fresh24.rootStatement
#audit_axioms ProtogaLattice.Akita.Fresh24.rootAbsorbs

end ProtogaLattice.Akita.Fresh24
