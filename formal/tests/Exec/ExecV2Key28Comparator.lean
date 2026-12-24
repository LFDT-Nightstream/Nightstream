import Solution.V2Key28
import ProtogaLattice.Proofs.Compression.Files.Key28Stock
import tests.Meta.AxiomAudit

/-! # Agreement with the frozen rank-16 verifier, whole-L2 witness and multi-run file -/

namespace ProtogaLattice.Tests.ExecV2Key28Comparator

open Exec Exec.Circuit Exec.IVC Exec.IVC.AdaptiveFoldGame Exec.IVC.Lane CompressedArgument CompressionKey Key28File

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 20000

/-- Acceptance is equivalent to a canonical 5856-byte proof with four valid nonces and the exact replay output. -/
def Key28PinnedStepAcceptance : Prop :=
  ∀ {n : ℕ} (X : Key28Shape n) (x : Circuit.Key28.Statement X) (bs : List UInt8)
    (U : X.types.Running), v2Key28FsVerify X x bs = some U ↔
    X.params = [Q, 64, 16, 2 ^ 18, 8, 1, 1, 2, 64, 3, 2, 27] ∧
    X.b = 4 ∧ X.L = 64 ∧ X.dk.cs.degree = 7 ∧ bs.length = 5856 ∧
    ∃ (π : X.types.Proof) (a : Circuit.Key28.Advice),
      bs = encodeStackProof π ++ (RqC.ofFn fun i => a i 0).encode ∧
      let outs := SamplerContract.requestsWith X a x π
      let ch := v2SamplerT27B8.replay (ℓ₁ := 18) a outs
      v2SamplerT27B8.HonestRequests 28 outs a ∧ x.index < 64 ∧
      laneHolds X.idx X.bits 4 X.dk.cs x.state x.acc ch.α ch.βlo ch.γ ch.ρ ch.lam
        π.msgs π.v1 π.v0 π.Y1 π.Y0 = true ∧
      laneOut X.idx X.bits x ch π = U

theorem pinnedStepAcceptance : Key28PinnedStepAcceptance := FrozenV2Key28.pinned_step_acceptance

/-- The relation's break predicate on decoded bits agrees with the seeded rank-16 equation and the squared Euclidean bound. -/
def Key28SeededWitnessAgreement : Prop :=
  ∀ {n : ℕ} (h8 : 4 + 4 < 2 ^ n) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (out : List Bool),
    (∃ v : WitnessVector (2 ^ 18), (readOctets out).bind (RqC.decodeVec (2 ^ 18)) = some v ∧
      (v2Key28LaneRelations h8 seed B spans).breaks v) ↔ FrozenV2Key28.SeededWitness seed out

theorem seededWitnessAgreement : Key28SeededWitnessAgreement := FrozenV2Key28.seeded_witness

/-- Kind-15 acceptance uses the first fitting row, the pinned key and seed, and a bound of 384 per prior step. -/
def Key28PinnedMultiRunFileAcceptance : Prop := FrozenV2Key28.PinnedMultiRunFileAcceptance

theorem pinnedMultiRunFileAcceptance : Key28PinnedMultiRunFileAcceptance := FrozenV2Key28.pinned_multi_run_file_acceptance

section

variable {k e : ℕ} (st : Fin k → Key28File.Statement) (key : Key28File.Key)
    (ranks : Fin k → ℕ) (h8 : 4 + 4 < 2^e) (seed : Bytes) (B : Block Q 4) (spans : List Span)
    (S : RadixCompressSetup 7 (Exec.IVC.Key28.lanes (v2Key28LaneIVC h8 seed B spans) k))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      Key28Schedule.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (verifyOpening : VerifyOpening) (raw : List Bool)

theorem rejectsChangedKey
    (changed : encodeVK2 key.record ≠ Key28Transcript.key28Bytes) :
    verifyStockRegisteredBits st key.commitment key.setupPrefixes h8 B spans verifyOpening raw = none := by
  apply Option.eq_none_iff_forall_not_mem.mpr
  intro runs ok
  exact changed ((pinnedMultiRunFileAcceptance st _ _ h8 B spans verifyOpening raw runs).mp ok).1.symm

theorem rejectsMissingRow
    (missing : Key28Schedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ st)) = none) :
    verifyStockRegisteredBits st key.commitment key.setupPrefixes h8 B spans verifyOpening raw = none := by
  rw [verifyStockRegisteredBits, missing]
  rfl

theorem rejectsWrongCommitmentBytes
    (changed : key.commitmentBytes ≠ 471) :
    verifyRegisteredBits st key Key28Transcript.key28Bytes ranks h8 seed B spans S four span verifyOpening raw = none := by
  apply Option.eq_none_iff_forall_not_mem.mpr
  intro runs ok
  obtain ⟨_, _, parsed⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_, checkedFile, _⟩ := Option.bind_eq_some_iff.mp parsed
  have good := (Option.filter_eq_some_iff.mp checkedFile).2
  simp only [Key28File.accepted, Bool.and_eq_true, beq_iff_eq] at good
  exact changed good.1.1.1.1.2

end

private def statements (i : Fin 2) : Key28File.Statement := ⟨i.val + 1, 0, 0⟩

private def initial (n : ℕ) : Prior n := by
  unfold Prior
  split
  · exact ()
  · exact laneInitAcc

private def testKey : Key28File.Key := ⟨[3], [4], 2, 26⟩
private def testBlob : Blob := ⟨2, ⟨[8,9],rfl⟩⟩

private def sample : File statements where
  parts i := ⟨initial _, 0, fun _ => if i = 0 then 3 else 7⟩
  fresh := 0
  named := 0
  witness := testBlob
  inverse := testBlob
  main := ⟨26,0⟩
  witnessValue := 0
  inverseValues := 0
  keyPart := 0
  keyRounds := ⟨24,0⟩
  keyValue := 0
  opening := testBlob

#guard
  let bs := Key28File.encode sample
  let vk := encodeVK2 testKey.record
  let ranks := fun _ : Fin 2 => 16
  let parse := Key28File.read statements testKey vk ranks 0
  bs.length == 5 + 2 * (16 * 64 + 4) * 8 + 1912 * 8 +
    (2 * 24 * 9 + 3 * 5 * 64 + 26 * 4 + 1 + 4 + 1 + 24 * 3 + 1) * 16 + 2 * 8 + 3 * 10 &&
    bs[5 + 16 * 64 * 8]? == some 3 &&
    bs[5 + (2 * 16 * 64 + 4 + 1912) * 8]? == some 7 &&
    (parse bs).any (fun f => Key28File.encode f == bs) &&
    (parse (bs.set 3 16)).isNone && (parse (bs.set 4 2)).isNone &&
    (parse (bs.take 5 ++ List.replicate 8 255 ++ bs.drop 13)).isNone &&
    (parse (bs ++ [0])).isNone && (parse bs.dropLast).isNone &&
    (parse (bs.take 5 ++ wordBytes 8 vk.length ++ vk ++ bs.drop 5)).isNone &&
    (parse (Key28File.encode { sample with keyRounds := ⟨23,0⟩ })).isNone &&
    (Key28File.read statements { testKey with commitmentBytes := 3 } vk ranks 0 bs).isNone &&
    (Key28File.read statements testKey (vk ++ [0]) ranks 0 bs).isNone &&
    (Key28File.read statements testKey vk (fun i => 16 + i.val) 0 bs).isNone &&
    (Key28File.read statements { testKey with mainRounds := 27 } vk ranks 0 bs).isNone

#guard
  let vk := Key28Transcript.key28Bytes
  vk.length == 1575 && (decodeVK2 vk).any fun record =>
    let key : Key28File.Key := ⟨record.commitment, record.setupPrefixes, 2, 26⟩
    let replay := Key28File.replayRead statements key vk (fun _ => 16) 0
    let bs := Key28File.encode sample
    let tag := "ProtogaLattice/v1/compress/akita".toUTF8.data.toList
    (replay bs).any (fun rf => rf.row == (26, 27) &&
      (rf.draws.sessionBytes.dropPrefix? tag).any (·.length == 32)) &&
      (replay (bs ++ [0])).isNone

end ProtogaLattice.Tests.ExecV2Key28Comparator

#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.pinnedStepAcceptance
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.seededWitnessAgreement

#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.canonical
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.read_gate
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.read_encode
#audit_axioms ProtogaLattice.FrozenV2Key28.passes_valid
#audit_axioms ProtogaLattice.FrozenV2Key28.prior_encode
#audit_axioms ProtogaLattice.FrozenV2Key28.parts_encode
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.pinnedMultiRunFileAcceptance
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.rejectsChangedKey
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.rejectsWrongCommitmentBytes
#audit_axioms ProtogaLattice.FrozenV2Key28.read_iff
#audit_axioms ProtogaLattice.FrozenV2Key28.pinned_step_acceptance
#audit_axioms ProtogaLattice.FrozenV2Key28.seeded_witness
#audit_axioms ProtogaLattice.FrozenV2Key28.pinned_multi_run_file_acceptance
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.rejectsMissingRow
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.verifyStockRegisteredBits_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.verifyStockRegisteredBits_witnesses
