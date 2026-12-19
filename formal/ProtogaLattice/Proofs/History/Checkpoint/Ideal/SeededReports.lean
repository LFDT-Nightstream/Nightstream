import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ReportProfile
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.WitnessSeed

/-! # Bit-level success games for the two machines on the same sampled run -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open SeededRecursiveUpdate (Seed)
open KeyedAccumulatorBreak (unkeyedAccumulatorBranch)
local notation "pack" => CheckpointPhysicalReport.encode
attribute [local irreducible] Duplex.hash Circuit.laneAccDigest digestBits result singleTape

def DigestWin {a : Application} {seed : List UInt8} (row : Option (Submission a seed)) (out : List Bool) : Prop :=
  ∃ r y, row = some r ∧ r.1.running ≠ y ∧
    Circuit.laneAccDigest 2 Params.v1.words r.1.running = Circuit.laneAccDigest 2 Params.v1.words y ∧
    out = digestBits a seed (some (pack (.digest r.1.running y))) ∧ unkeyedAccumulatorBranch seed out

theorem digest_output {a : Application} {seed : List UInt8} (row : Option (Submission a seed))
    (e : Option (ReturnProof a seed)) (valid : FromRow row e) :
    Collides row (reportBytes e) ↔ DigestWin row (digestBits a seed (reportBytes e)) := by
  constructor
  · rintro ⟨r,eq,y,wire,ne,same,win⟩
    exact ⟨r,y,eq,ne,same,congrArg (digestBits a seed) wire,win⟩
  · rintro ⟨r,y,eq,_,_,bits,_⟩
    have len := (congrArg List.length bits).trans (digest_size a seed r.1.running y)
    cases e with
    | none => simp [reportBytes,digestBits] at len
    | some e =>
      obtain ⟨s,hit,ok⟩ := valid e rfl
      cases e with
      | inl o =>
        cases o with
        | inl => simp [reportBytes,digestBits] at len
        | inr z =>
          simp only [reportBytes,digestBits,Option.bind_some,decode_encode,List.length_nil] at len
          contradiction
      | inr files => exact ⟨s,hit,digest_at a seed files.1 files.2 s.1 ok⟩

variable {b : ℕ} (F : Family b) (slack m n N k cap : ℕ)

abbrev Trial (b cap : ℕ) := Seed × Word b × World × Word cap

noncomputable def record (x : Trial b cap) : Entry :=
  let A := F x.1 x.2.1
  ⟨A.1,List.ofFn x.1,delivered A.1 (List.ofFn x.1) A.2 slack m n N k cap x.2.2.1 x.2.2.2⟩

noncomputable def scoreBits (out : Trial b cap → List Bool)
    (win : ∀ {a seed}, Option (Submission a seed) → List Bool → Prop) : ℝ :=
  𝔼 z, 𝔼 t, 𝔼 p, 𝔼 u, indicator (win (result (F z t).2 (environment (F z t).1 (List.ofFn z) p))
    (out (z,t,p,u)))

def VectorWin {a : Application} {seed : List UInt8} (_ : Option (Submission a seed)) (out : List Bool) :=
  keySolutionWins 17 (2^19) Params.v1.chainMSIS seed out

local notation "records" => record F slack m n N k cap

theorem kernel_score : seedKernel F slack m n N k cap = scoreBits F cap (vector ∘ records) VectorWin := rfl

theorem digest_score : seedDigest F slack m n N k cap = scoreBits F cap (digest ∘ records) DigestWin := by
  unfold seedDigest average digestMass scoreBits
  refine expect_congr rfl fun z _ => expect_congr rfl fun t _ =>
    expect_congr rfl fun p _ => expect_congr rfl fun u _ => ?_
  exact congrArg indicator (propext (digest_output _ _ (delivered_valid (F z t).1 (List.ofFn z)
    (F z t).2 slack m n N k cap p u)))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
