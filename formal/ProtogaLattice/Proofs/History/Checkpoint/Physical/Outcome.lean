import ProtogaLattice.Proofs.History.Checkpoint.Physical.Pair
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Report
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Yield
import ProtogaLattice.Proofs.Security.Evidence.Lane

/-! # Recovery probability split between original openings and checked wire reports -/

namespace ProtogaLattice.Exec.IVC.CheckpointPhysicalOutcome
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork
  CheckpointBlockExposure CheckpointPermutation CheckpointPhysicalReport CheckpointNestedBlock
  Finset Fintype
open scoped BigOperators
local notation "Q" => Params.v1Modulus

variable (a : Application) (seed : List UInt8)

def Digest (wire : Option (List UInt8)) : Prop :=
  ∃ bytes x y, wire = some bytes ∧ decode bytes = some (.digest x y) ∧ checkBytes a seed bytes = true

def MSIS (wire : Option (List UInt8)) : Prop :=
  ∃ bytes v, wire = some bytes ∧ decode bytes = some (.msis v) ∧ checkBytes a seed bytes = true

private theorem checked_of_decode {bytes : List UInt8} {r : Report}
    (parsed : decode bytes = some r) (ok : checkBytes a seed bytes = true) : checked a seed r = true := by
  simpa only [checkBytes,parsed,Option.any_some] using ok

theorem digest_sound {wire : Option (List UInt8)} (h : Digest a seed wire) :
    ∃ x y : Acc, x ≠ y ∧ Circuit.laneAccDigest 2 Params.v1.words x = Circuit.laneAccDigest 2 Params.v1.words y := by
  obtain ⟨bytes,x,y,_,parsed,ok⟩ := h
  have passed := checked_of_decode a seed parsed ok
  obtain ⟨distinct,equal⟩ := (digest_iff a seed x y).mp passed
  rw [digest_deployed a seed x,digest_deployed a seed y] at equal
  refine ⟨x,y,distinct,?_⟩
  have eq := congrArg (Duplex.elemsOfBytes (q := Q)) equal
  simpa only [Circuit.elemsOfBytes_bytesOfElems (by decide : Q ≤ 2^64)] using eq

theorem msis_sound {wire : Option (List UInt8)} (h : MSIS a seed wire) :
    ∃ v : Kernel, (a.relation seed).breaks v := by
  obtain ⟨bytes,v,_,parsed,ok⟩ := h
  have passed := checked_of_decode a seed parsed ok
  exact ⟨v,(msis_iff a seed v).mp passed⟩

def msisVectorOutput (wire : Option (List UInt8)) : List Bool :=
  match wire.bind decode with
  | some (.msis v) => seedBits (RqC.encodeVec v)
  | _ => []

theorem msis_wins {wire : Option (List UInt8)} (h : MSIS a seed wire) :
    let I := Params.v1.msis .chain
    keySolutionWins I.κ I.m I.β seed (msisVectorOutput wire) := by
  obtain ⟨bytes,v,rfl,parsed,ok⟩ := h
  have passed := checked_of_decode a seed parsed ok
  change keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (msisVectorOutput (some bytes))
  unfold keySolutionWins
  refine ⟨v,?_,Eq.mp (v1Break_eq a seed v) ((msis_iff a seed v).mp passed)⟩
  simpa only [msisVectorOutput,Option.bind_some,parsed] using vectorRoundtrip (by decide : Q ≤ 2^64) v

theorem reported_find (p : World) (out : Output a seed)
    (h : CheckpointPhysicalPair.Reported a seed out.1.1 out.1.2 out.2.1 out.2.2 p) :
    ∃ v, fromOutput a seed p out = some v := by
  let root := out.1.1
  let alts := out.1.2
  let q := out.2.1
  let alt := out.2.2
  have groups : ∃ g, CheckpointLambdaPair.Break a seed
      (probeWorld a seed p root alts q g) (probeEight a seed root alts alt g) := by
    rcases h with h | ⟨j,h⟩ | h
    · exact ⟨.lambda,h⟩
    · exact ⟨.round j,h⟩
    · exact ⟨.initial,h⟩
  obtain ⟨g,h⟩ := groups
  cases result : fromOutput a seed p out with
  | some v => exact ⟨v,rfl⟩
  | none =>
    exfalso
    change (probes.findSome? fun g => searchPair a seed
      (probeWorld a seed p root alts q g) (probeEight a seed root alts alt g)) = none at result
    have no := List.findSome?_eq_none_iff.mp result g (mem_probes g)
    obtain ⟨v,yes⟩ := searchPair_exists a seed _ _ h
    exact Option.some_ne_none v (yes.symm.trans no)

noncomputable def wire (p : World) (output : Option (Output a seed)) : Option (List UInt8) :=
  output.bind fun out => (fromOutput a seed p out).map encode

theorem wire_checked (p : World) (output : Option (Output a seed)) (bs : List UInt8)
    (got : wire a seed p output = some bs) : checkBytes a seed bs = true := by
  obtain ⟨out,_,mapped⟩ := Option.bind_eq_some_iff.mp got
  obtain ⟨r,reported,rfl⟩ := Option.map_eq_some_iff.mp mapped
  exact fromOutput_checked a seed p out r reported

theorem wire_report (p : World) (out : Output a seed)
    (br : CheckpointPhysicalPair.Reported a seed out.1.1 out.1.2 out.2.1 out.2.2 p) :
    Digest a seed (wire a seed p (some out)) ∨ MSIS a seed (wire a seed p (some out)) := by
  obtain ⟨r,found⟩ := reported_find a seed p out br
  have checkedWire := fromOutput_checked a seed p out r found
  have exactWire : wire a seed p (some out) = some (encode r) := by simp [wire,found]
  cases r with
  | digest x y => exact Or.inl ⟨_,x,y,exactWire,decode_encode _,checkedWire⟩
  | msis v => exact Or.inr ⟨_,v,exactWire,decode_encode _,checkedWire⟩

variable (A : Producer a seed) (slack n m k u z cap : ℕ)
  (inner : Retry.Tape (Coin slack) n) (middle : Retry.Tape (Coin slack) m)
  (sigma : Retry.Tape (Coin slack) k) (lambda : Retry.Tape (CheckpointLambdaTrial.Coin slack) u)
  (rounds : Retry.Tape (CheckpointLambdaTrial.Coin slack) z)
  (bits : Retry.Tape (CheckpointWalkTrial.Coin slack) cap) (p : World)

local notation "Full" => CheckpointPhysicalFold.run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p

noncomputable def run := wire a seed p Full.1

open scoped Classical in
theorem point :
    win Full.1 ≤ (if CheckpointPhysicalPair.Succeeded a seed A slack n inner p then 1 else 0) +
      (if Digest a seed (run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p) then 1 else 0) +
      (if MSIS a seed (run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p) then 1 else 0) := by
  classical
  have bound := CheckpointPhysicalPair.project_success a seed A slack n m k u z cap inner middle sigma lambda rounds bits p
  apply bound.trans
  simp only [add_assoc,add_le_add_iff_left]
  by_cases br : CheckpointPhysicalPair.FoundBreak a seed A slack n m k u z cap inner middle sigma lambda rounds bits p
  · rw [ite_eq_left br]
    obtain ⟨root,alts,q,alt,hit,reported⟩ := br
    have result := wire_report a seed p ((root,alts),q,alt) reported
    rw [show run a seed A slack n m k u z cap inner middle sigma lambda rounds bits p =
      wire a seed p (some ((root,alts),q,alt)) from congrArg (wire a seed p) hit]
    rcases result with h | h <;> rw [ite_eq_left h] <;> split <;> norm_num
  · rw [ite_eq_right br]
    split <;> split <;> norm_num

open scoped Classical in
theorem from_original (N : ℕ)
    (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Q^5) :
    (𝔼 p : World, CheckpointBlockYield.accepted a seed A p) ≤
      (𝔼 p : World, 𝔼 inner : Retry.Tape (Coin slack) n,
        if CheckpointPhysicalPair.Succeeded a seed A slack n inner p then 1 else 0) +
      (𝔼 p : World, 𝔼 i, 𝔼 m', 𝔼 s, 𝔼 l, 𝔼 r, 𝔼 b,
        if Digest a seed (run a seed A slack n m k u z cap i m' s l r b p) then 1 else 0) +
      (𝔼 p : World, 𝔼 i, 𝔼 m', 𝔼 s, 𝔼 l, 𝔼 r, 𝔼 b,
        if MSIS a seed (run a seed A slack n m k u z cap i m' s l r b p) then 1 else 0) +
      CheckpointPhysicalYield.totalLoss N n m k u z cap slack := by
  have lo := CheckpointPhysicalYield.from_original a seed A N n m k u z cap slack budget room
  refine sub_le_iff_le_add.mp (lo.trans ?_)
  calc
    _ ≤ (𝔼 p : World, 𝔼 i, 𝔼 m', 𝔼 s, 𝔼 l, 𝔼 r, 𝔼 b,
        ((if CheckpointPhysicalPair.Succeeded a seed A slack n i p then (1:ℝ) else 0) +
          (if Digest a seed (run a seed A slack n m k u z cap i m' s l r b p) then 1 else 0) +
          (if MSIS a seed (run a seed A slack n m k u z cap i m' s l r b p) then 1 else 0))) := by
      apply expect_le_expect
      intro p _
      apply expect_le_expect
      intro i _
      apply expect_le_expect
      intro m' _
      apply expect_le_expect
      intro s _
      apply expect_le_expect
      intro l _
      apply expect_le_expect
      intro r _
      exact expect_le_expect fun b _ => point a seed A slack n m k u z cap i m' s l r b p
    _ = _ := by simp only [expect_add_distrib,Fintype.expect_const]

end ProtogaLattice.Exec.IVC.CheckpointPhysicalOutcome
