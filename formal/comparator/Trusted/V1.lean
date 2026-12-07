import ProtogaLattice.Proofs.Compression.Akita.Registered.Join
import ProtogaLattice.Proofs.Security.StateHash.KeyedAccumulatorBreak
import ProtogaLattice.Proofs.History.Recovery.Keyed

namespace ProtogaLattice.FrozenV1

open Math Relations Protocols Protocols.IVC Compression Compression.Game Compression.Verifier
open Exec Exec.Compress Exec.Compress.Lane Exec.Circuit Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame
open Matrix CompressedArgument CompressedTranscript CompressedVerifiedFile
open SeededCheckpointTransfer FramedStateHash FoldProjectionMachine CompactKeyedHistory
open KeyedAccumulatorBreak TerminalReduction

attribute [local instance] fact_nonSquare_v1

def PinnedAcceptance : Prop :=
  ∀ {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4 + 4 < 2 ^ e)
    (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)
    (S : CompressSetup (v1Runs h8 seed B spans)) (four : S.lookups = 4)
    (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars =
      tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
    (key : CompressedTranscript.Key) (invalid : Bool) (plan : List AkitaTerminalReplay.Run)
    (offset budget : ℕ) (raw : List Bool) (runs : Runs (v1Runs h8 seed B spans)),
    AkitaRegisteredJoin.verifyRegisteredBits st h8 seed B spans S four span key invalid plan offset budget raw =
      some runs ↔ key.bytes = key30Bytes ∧ seed = List.ofFn (fun i : Fin 32 => UInt8.ofNat i.val) ∧
      ∃ bs f, readOctets raw = some bs ∧
        CompressedVerifiedFile.read st key (fun c => (v1Runs h8 seed B spans c).ppElems) bs = some f ∧
        S.rowVars = 5 ∧ (S.vf (CompressedPrefix.Statement.steps ∘ st)).zeros =
          f.row.2 - tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)) - 2 ∧
        Passing h8 seed B spans S (f.runs st h8 seed B spans) f.arg (f.path st h8 seed B spans S four span) four ∧
        AkitaRegisteredCubic.verify invalid plan offset budget key f.row f.draws.sessionBytes
          (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val = true ∧
        f.runs st h8 seed B spans = runs

def TerminalWitness : Prop :=
  ∀ b : AkitaKey30Break, b.IsMsis ↔ ∃ w : TerminalMsisWitness, b = .terminalMsis w ∧
    AkitaTerminalCheck.loadMatrixPages 4 w.budget = some w.A ∧ w.v ≠ 0 ∧
    (∀ i : Fin 8, (∑ j : Fin 256, w.A i j * w.v j) = 0) ∧
    (∑ j : Fin 256, ∑ k : Fin 64, ((w.v j).zcoeff k).valMinAbs.natAbs ^ 2) ≤ 61877599001600

def SeededWitness (seed : List UInt8) (out : List Bool) : Prop :=
  ∃ v : WitnessVector (2^19), (readOctets out).bind (RqC.decodeVec (2^19)) = some v ∧
    let z := fun j => RqC.toRq (v j)
    let A := Matrix.map (deriveKey Params.v1Modulus 64 17 (2^19) seed) RqC.toRq
    z ≠ 0 ∧ A *ᵥ z = 0 ∧ (negaNorm Params.v1Modulus 64).vecNorm z ≤ 2^24

def SeededWitnessAgreement : Prop :=
  ∀ seed out, keySolutionWins 17 (2^19) Params.v1.chainMSIS seed out ↔ SeededWitness seed out

def ReachedAccumulator (wire : Wire) (depth : ℕ) : Event := fun seed raw out =>
  ∃ (a : Application) (c : ClaimAt a seed) (x y : HashInput (a.lane seed).types),
    (wire.statement seed).decode raw = some ⟨a,c⟩ ∧ c.steps ≤ depth ∧
    (a.lane seed).verify c.steps c.z0 c.zn c.proof = .ok () ∧
    Reached a seed c (.done (.collision x y)) ∧
    (x ≠ y ∧ (a.scheme seed).hash x = (a.scheme seed).hash y) ∧
    out = (wire.collision seed).encode ⟨a,x,y⟩ ∧ unkeyedAccumulatorBranch seed (project out)

def HistoryRecovery : Prop :=
  ∀ (depth : ℕ) (base : Wire) (app : Encoding Application) (header : Encoding Header)
    (attack ext : MachineProfile) (ε δstate δacc δsis : ℚ),
    let wire := evidenceWire base app header
    let reporter := CompactReporter.Repack.profile ext 257 (attack.tape.eval 256)
    let primitive := profileWithTape reporter reporter.tape
    (∀ (a : ℕ → ℕ) (A : Run a), attack.Admits a A →
      ∃ (e : ℕ → ℕ) (E : Run e), ext.Admits e E ∧
        advantage 32 (missingReport wire depth) A E ≤ ε ∧
        advantage 32 (ReachedAccumulator wire depth) A E ≤ δacc) →
    BoundedSuccess keyedStateBranchCollision primitive δstate →
    BoundedSuccess SeededWitness primitive δsis →
    ∀ (a : ℕ → ℕ) (A : Run a), attack.Admits a A →
      ∃ (e : ℕ → ℕ) (E : Run e), ext.Admits e E ∧
        advantage 32 (missingHistory wire depth) A E ≤ ε + δstate + δacc + δsis

end ProtogaLattice.FrozenV1
