import ProtogaLattice.Proofs.Compression.Transcript.Key28SendFile
import Trusted.V2Key28
import ProtogaLattice.Proofs.Folding.Lane.RadixSumcheck

/-! # Proofs for the frozen rank-16 verifier -/

namespace ProtogaLattice.FrozenV2Key28

open Exec Exec.Circuit Exec.Circuit.Key28 Exec.IVC.AdaptiveFoldGame Math
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
set_option maxRecDepth 20000

theorem passes_valid (outs : List (List (Fin Params.v1Modulus))) (a : Advice) :
    passes 28 outs a = true ↔ NoncesValid outs a := by
  simp only [passes, List.all_eq_true, List.mem_finRange, true_implies, pass, Bool.and_eq_true,
    decide_eq_true_eq, q15Passes_iff]
  rfl

theorem pinned_step_acceptance : PinnedStepAcceptance := by
  intro n X x bs U
  constructor
  · intro verified
    unfold v2Key28FsVerify v2Key28FsCheck at verified
    split at verified
    · rename_i hp
      obtain ⟨⟨π, a⟩, hd, hv⟩ := Option.bind_eq_some_iff.mp verified
      dsimp only [check] at hv
      split at hv
      · rename_i ok
        have enc := (decode_eq_some_iff X bs π a).mp hd
        subst bs
        refine ⟨hp.2.1, hp.2.2.1, hp.2.2.2.1, hp.2.2.2.2,
          Exec.IVC.Key28.encode_length X hp π a, π, a, rfl, (passes_valid _ _).mp ok.1,
          ok.2.1.trans_eq hp.2.2.2.1, ?_, Option.some.inj hv⟩
        simpa only [hp.2.2.1] using! ok.2.2
      contradiction
    contradiction
  · rintro ⟨params, hb, hl, deg, _, π, a, enc, hon, hi, holds, out⟩
    have hp : ValidProfile X := ⟨rfl, params, hb, hl, deg⟩
    change bs = encode X π a at enc
    subst bs
    simp only [v2Key28FsVerify, v2Key28FsCheck, hp, ↓reduceIte, decode_encode, Option.bind_some, check]
    rw [ite_eq_left ⟨(passes_valid _ _).mpr hon, by rw [hl]; exact hi, by simpa only [hb] using! holds⟩]
    exact congrArg some out

theorem seeded_witness : SeededWitnessAgreement := by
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

theorem read_iff :
  ∀ {k : ℕ} (st : Fin k → Key28File.Statement) (key : Key28File.Key)
    (vkBytes : Bytes) (ranks : Fin k → ℕ) (pp : Fin k → Key28File.State) (bs : Bytes) (f : Key28File.File st),
    Key28File.read st key vkBytes ranks pp bs = some f ↔
      bs = fileBytes f ∧ 1 ≤ k ∧ k ≤ 64 ∧
      (∀ i, 1 ≤ (st i).steps ∧ (st i).steps ≤ 64) ∧
      key.record.Fits ∧ vkBytes = encodeVK2 ⟨2^18,16,.recursive,key.commitment,key.setupPrefixes⟩ ∧
      (∀ i, ranks i = 16) ∧
      f.witness.2.val.length = key.commitmentBytes ∧ f.inverse.2.val.length = key.commitmentBytes ∧
      f.main.1.val = key.mainRounds ∧ f.keyRounds.1.val = 24 := by
  intro k st key vkBytes ranks pp bs f
  have enc : Key28File.encode f = FrozenV2Key28.fileBytes f := by
    unfold FrozenV2Key28.fileBytes
    rw [← parts_encode st]
    simp only [List.flatten_cons, List.flatten_nil, List.append_nil]
    rfl
  rw [Key28File.canonical, enc, File.WellFormed, checkKappa_eq_true_iff]
  simp only [List.mem_ofFn, forall_exists_index, forall_apply_eq_imp_iff]
  rfl

set_option maxHeartbeats 1000000 in
theorem pinned_multi_run_file_acceptance : PinnedMultiRunFileAcceptance := by
  intro k e st commitment prefixes h8 B spans verifyOpening raw runs
  simp only [verifyStockRegisteredBits, verifyRegisteredBits, Option.bind_eq_bind, Option.bind_eq_some_iff,
    Key28File.checked, Option.filter_eq_some_iff, replayRead_iff, read_iff, Key28File.accepted,
    Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Option.pure_def, Option.some.injEq, and_assoc]
  constructor
  · rintro ⟨row, selected, bs, octets, rf, enc, lo, hi, steps, fits, vk, _, w, v, main, rounds,
      pick, _, replayed, _, _, _, _, _, passing, opened, result⟩
    have same := Option.some.inj (selected.symm.trans pick)
    subst row
    exact ⟨vk, bs, rf, octets, enc, lo, hi, steps, fits, w, v, main, rounds, pick,
      replayed, passing, opened, result⟩
  · rintro ⟨vk, bs, rf, octets, enc, lo, hi, steps, fits, w, v, main, rounds, pick,
      replayed, passing, opened, result⟩
    exact ⟨rf.row, pick, bs, octets, rf, enc, lo, hi, steps, fits, vk, fun _ => trivial, w, v, main, rounds,
      pick, rfl, replayed, trivial, trivial, trivial, rfl, rfl, passing, opened, result⟩

end ProtogaLattice.FrozenV2Key28
