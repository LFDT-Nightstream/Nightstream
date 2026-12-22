import ProtogaLattice.Proofs.Compression.Transcript.Key28SendFile
import Trusted.V2Key28
import ProtogaLattice.Proofs.Folding.Lane.RadixSumcheck
import tests.Meta.AxiomAudit

/-! # Agreement with the frozen rank-16 verifier, whole-L2 witness and multi-run file -/

namespace ProtogaLattice.Tests.ExecV2Key28Comparator

open Exec Exec.Circuit Exec.Circuit.Key28 Exec.IVC.AdaptiveFoldGame Math
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 20000

/-- Acceptance is equivalent to a canonical 5856-byte proof with four valid nonces and the exact replay output. -/
def Key28PinnedStepAcceptance : Prop := FrozenV2Key28.PinnedStepAcceptance

theorem pinnedStepAcceptance : Key28PinnedStepAcceptance := by
  intro n X x bs U
  constructor
  · intro verified
    obtain ⟨hp, π, a, hd, hon, _⟩ := v2Key28FsVerify_bound X x verified
    have enc := (decode_eq_some_iff X bs π a).mp hd
    subst bs
    refine ⟨hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2,
      Exec.IVC.Key28.encode_length X hp π a, π, a, rfl, hon, ?_⟩
    simp only [v2Key28FsVerify, v2Key28FsCheck, hp, ↓reduceIte, decode_encode,
      Option.bind_some, check, (passes_iff _ _ _).mpr hon, true_and, replay_eq] at verified
    split at verified
    · rename_i ok
      exact ⟨ok.1.trans_eq hp.2.2.2.1, by simpa only [hp.2.2.1] using ok.2, Option.some.inj verified⟩
    contradiction
  · rintro ⟨params, hb, hl, deg, _, π, a, enc, hon, hi, holds, out⟩
    have hp : ValidProfile X := ⟨rfl, params, hb, hl, deg⟩
    change bs = encode X π a at enc
    subst bs
    simp only [v2Key28FsVerify, v2Key28FsCheck, hp, ↓reduceIte, decode_encode,
      Option.bind_some, check, (passes_iff _ _ _).mpr hon, true_and, replay_eq]
    rw [ite_eq_left ⟨by rw [hl]; exact hi, by simpa only [hb] using holds⟩, out]

/-- The relation's break predicate on decoded bits agrees with the seeded rank-16 equation and the squared Euclidean bound. -/
def Key28SeededWitnessAgreement : Prop := FrozenV2Key28.SeededWitnessAgreement

theorem seededWitnessAgreement : Key28SeededWitnessAgreement := by
  intro n h8 seed B spans out
  apply exists_congr
  intro v
  apply and_congr
  · constructor
    · intro h
      obtain ⟨bs, read, decoded⟩ := Option.bind_eq_some_iff.mp h
      rw [(RqC.decodeVec_eq_some_iff modulus_le_pow64 bs v).mp decoded, seedBits_readOctets read]
    · rintro rfl
      rw [readOctets_seedBits, Option.bind_some, RqC.decodeVec_encodeVec modulus_le_pow64]
  · let z := fun j => RqC.toRq (v j)
    apply and_congr_right
    intro _
    apply and_congr_right
    intro _
    change Real.sqrt (wholeVecL2Sq z) ≤ (↑(19747307520 : ℕ) : ℝ) ↔
      wholeVecL2Sq z ≤ (19747307520 : ℝ) ^ 2
    rw [Nat.cast_ofNat, Real.sqrt_le_iff]
    exact and_iff_right (by norm_num)

open Exec.IVC.Lane CompressedArgument CompressionKey Key28File

theorem prior_encode {n : ℕ} (p : Part n) :
    (priorCodec n).encode p.prior = if n = 1 then [] else laneAccBytes p.running := by
  match n with
  | 0 | 1 | _ + 2 => rfl

theorem parts_encode {k : ℕ} (st : Fin k → Key28File.Statement)
    (parts : (i : Fin k) → Part (st i).steps) :
    (sequence (fun i => partCodec (st i).steps)).encode parts =
      (List.ofFn fun i => FrozenV2Key28.partBytes (parts i)).flatten := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change (partCodec (st 0).steps).encode (parts 0) ++
      (sequence (fun i : Fin k => partCodec (st i.succ).steps)).encode (fun i => parts i.succ) = _
    rw [ih (fun i => st i.succ), List.ofFn_succ, List.flatten_cons]
    congr 1
    simp only [partCodec, FrozenV2Key28.partBytes, Codec.transport, fixed, LaneAccCodec.Fixed.pair,
      LaneAccCodec.Fixed.vector, LaneAccCodec.ringWord, RqC.encodeVec, List.append_assoc, ← prior_encode]
    rfl

/-- The kind-15 reader accepts exactly the pinned multi-run byte layout, recursive VK2 and matching public parameters. -/
def Key28PinnedMultiRunFileAcceptance : Prop := FrozenV2Key28.PinnedMultiRunFileAcceptance

theorem pinnedMultiRunFileAcceptance : Key28PinnedMultiRunFileAcceptance := by
  intro k st key pp bs f
  have enc : Key28File.encode f = FrozenV2Key28.fileBytes f := by
    unfold FrozenV2Key28.fileBytes
    rw [← parts_encode st]
    simp only [List.flatten_cons, List.flatten_nil, List.append_nil]
    rfl
  rw [Key28File.canonical, enc, File.WellFormed, checkKappa_eq_true_iff]
  simp only [File.ranks, List.mem_ofFn, forall_exists_index, forall_apply_eq_imp_iff]
  rfl

private def statements (i : Fin 2) : Key28File.Statement := ⟨i.val + 1, 0, 0⟩

private def initial (n : ℕ) : Prior n := by
  unfold Prior
  split
  · exact ()
  · exact laneInitAcc

private def testKey : Key28File.Key := ⟨[3], [4], 2, 26⟩
private def testBlob : Blob := ⟨2, ⟨[8,9],rfl⟩⟩

private def sample : File statements where
  vk := ⟨51, ⟨encodeVK2 testKey.record, by decide⟩⟩
  parts i := ⟨16, 0, initial _, 0, 0⟩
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
  let parse := Key28File.read statements testKey 0
  (parse bs).any (fun f => Key28File.encode f == bs) &&
    (parse (bs.set 3 16)).isNone && (parse (bs.set 13 0)).isNone &&
    (parse (bs.set 37 17)).isNone && (parse (bs.set 64 17)).isNone &&
    (parse (bs ++ [0])).isNone && (parse bs.dropLast).isNone &&
    (Key28File.read statements testKey (fun _ _ => 1) bs).isNone

end ProtogaLattice.Tests.ExecV2Key28Comparator

#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.pinnedStepAcceptance
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.seededWitnessAgreement

#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.canonical
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.read_gate
#audit_axioms ProtogaLattice.Exec.IVC.Lane.Key28File.read_encode
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.prior_encode
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.parts_encode
#audit_axioms ProtogaLattice.Tests.ExecV2Key28Comparator.pinnedMultiRunFileAcceptance
