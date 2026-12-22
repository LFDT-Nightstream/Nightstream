import ProtogaLattice.Implementation.Compression.Files.Key28VerifiedFile
import ProtogaLattice.Proofs.IVC.Scheme.Key28Scheme
import ProtogaLattice.Implementation.IVC.Scheme.Update.Encoding.OpeningBytes

/-! # Frozen rank-16 step, seeded whole-witness relation and multi-run file -/

namespace ProtogaLattice.FrozenV2Key28

open Exec Exec.Circuit Exec.IVC Exec.IVC.AdaptiveFoldGame Math Matrix

attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

def NoncesValid (outs : List (List (Fin Q))) (a : Circuit.Key28.Advice) : Prop :=
  ∀ i : Fin 4, (a i 0).val < 256 ∧
    drawDigits (boundedNonceDraw (drawBytes (outs.getD (28 + i.val) [])) (a i 0)) ∈ boxQ15Accept 27

def Replay (outs : List (List (Fin Q))) (a : Circuit.Key28.Advice) : StackChallenges Q 2 64 6 24 3 :=
  let draw := fun i : Fin 4 =>
    challengeOfDraw (N := 64) (boundedNonceDraw (drawBytes (outs.getD (28 + i.val) [])) (a i 0))
  { stackChallengesOf (N := 64) 6 24 3 outs with σ := draw 0, δ := draw 1, αF := draw 2, c := draw 3 }

def PinnedStepAcceptance : Prop :=
  ∀ {n : ℕ} (X : Key28Shape n) (x : Circuit.Key28.Statement X) (bs : List UInt8)
    (U : X.types.Running), v2Key28FsVerify X x bs = some U ↔
    X.params = [Q, 64, 16, 2 ^ 18, 8, 1, 1, 2, 64, 3, 2, 27] ∧
    X.b = 4 ∧ X.L = 64 ∧ X.dk.cs.degree = 7 ∧ bs.length = 5856 ∧
    ∃ (π : X.types.Proof) (a : Circuit.Key28.Advice),
      bs = encodeStackProof π ++ (RqC.ofFn fun i => a i 0).encode ∧
      let outs := SamplerContract.requestsWith X a x π
      let ch := Replay outs a
      NoncesValid outs a ∧ x.index < 64 ∧
      laneHolds X.idx X.bits 4 X.dk.cs x.state x.acc ch.α ch.βlo ch.γ ch.ρ ch.lam
        π.msgs π.v1 π.v0 π.Y1 π.Y0 = true ∧
      laneOut X.idx X.bits x ch π = U

def SeededWitness (seed : List UInt8) (out : List Bool) : Prop :=
  ∃ v : WitnessVector (2 ^ 18), seedBits (RqC.encodeVec v) = out ∧
    let z := fun j => RqC.toRq (v j)
    let A := Matrix.map (deriveKey Q 64 16 (2 ^ 18) seed) RqC.toRq
    z ≠ 0 ∧ A *ᵥ z = 0 ∧
      (∑ j : Fin (2 ^ 18), ∑ k : Fin 64, ((Nega.cf (ZMod Q) 64 (z j) k).valMinAbs : ℝ) ^ 2) ≤
        (19747307520 : ℝ) ^ 2

def SeededWitnessAgreement : Prop :=
  ∀ {n : ℕ} (h8 : 4 + 4 < 2 ^ n) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (out : List Bool),
    (∃ v : WitnessVector (2 ^ 18), (readOctets out).bind (RqC.decodeVec (2 ^ 18)) = some v ∧
      IsWholeL2MSISSolution ((v2Key28LaneBase h8 seed B spans).key.map RqC.toRq)
        Params.v2Key28.wholeL2MSIS.β (fun j => RqC.toRq (v j))) ↔ SeededWitness seed out

open Exec.IVC.Lane CompressedArgument CompressionKey

def partBytes {n : ℕ} (p : Key28File.Part n) : Bytes :=
  (if n = 1 then [] else laneAccBytes p.running) ++ RqC.encodeVec p.commitment ++
    (word.vector 4).encode p.input

def fileBytes {k : ℕ} {st : Fin k → Key28File.Statement} (f : Key28File.File st) : Bytes :=
  [[80,71,76,15,1],
    (List.ofFn fun i => partBytes (f.parts i)).flatten,
    (((element.vector 9).vector 24).vector k).encode f.fresh,
    (((element.vector 64).vector 5).vector (claimCount (fun i => (st i).steps))).encode f.named,
    blob.encode f.witness, blob.encode f.inverse, (roundList 4).encode f.main,
    element.encode f.witnessValue, (element.vector 4).encode f.inverseValues,
    element.encode f.keyPart, (roundList 3).encode f.keyRounds, element.encode f.keyValue,
    blob.encode f.opening].flatten

set_option maxRecDepth 20000 in
def PinnedMultiRunFileAcceptance : Prop :=
  ∀ {k e : ℕ} (st : Fin k → Key28File.Statement) (key : Key28File.Key)
    (vkBytes : Bytes) (ranks : Fin k → ℕ) (h8 : 4 + 4 < 2^e) (seed : Bytes)
    (B : Block Q 4) (spans : List Span)
    (S : RadixCompressSetup 7 (Exec.IVC.Key28.lanes (v2Key28LaneIVC h8 seed B spans) k))
    (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      Key28Schedule.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (verifyOpening : Key28File.VerifyOpening) (raw : List Bool)
    (runs : Runs (Exec.IVC.Key28.lanes (v2Key28LaneIVC h8 seed B spans) k)),
    Key28File.verifyRegisteredBits st key vkBytes ranks h8 seed B spans S four span verifyOpening raw = some runs ↔
      vkBytes = Key28Transcript.key28Bytes ∧ seed = List.ofFn (fun i : Fin 32 => UInt8.ofNat i.val) ∧
      key.commitmentBytes = 471 ∧ ∃ (bs : Bytes) (rf : Key28File.ReplayedFile st),
        readOctets raw = some bs ∧ bs = fileBytes rf.file ∧
        1 ≤ k ∧ k ≤ 64 ∧ (∀ i, 1 ≤ (st i).steps ∧ (st i).steps ≤ 64) ∧
        key.record.Fits ∧ vkBytes = encodeVK2 ⟨2^18, 16, .recursive, key.commitment, key.setupPrefixes⟩ ∧
        (∀ i, ranks i = 16) ∧ rf.file.witness.2.val.length = key.commitmentBytes ∧
        rf.file.inverse.2.val.length = key.commitmentBytes ∧ rf.file.main.1.val = key.mainRounds ∧
        rf.file.keyRounds.1.val = 24 ∧
        Key28Schedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ st)) = some rf.row ∧
        rf.row.1 = key.mainRounds ∧
        Key28Transcript.replay key (rf.file.runWords (fun _ => (v2Key28LaneIVC h8 seed B spans).ppElems))
          rf.row rf.file = some rf.draws ∧
        S.rowVars = 4 ∧ (S.vf (CompressedPrefix.Statement.steps ∘ st)).zeros =
          rf.row.2 - Key28Schedule.tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)) - 2 ∧
        Key28File.Passing h8 seed B spans S rf.file (rf.path st h8 seed B spans S four span) four ∧
        verifyOpening key rf.row rf.draws.sessionBytes (rf.requests st key h8 seed B spans S four span)
          rf.file.opening.2.val = true ∧
        rf.runs st h8 seed B spans = runs

end ProtogaLattice.FrozenV2Key28
