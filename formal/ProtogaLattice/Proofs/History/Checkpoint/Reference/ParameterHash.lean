import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.ParameterDigest
import ProtogaLattice.Proofs.History.Checkpoint.Output.SeedBinding

/-! # Hashing reference messages under the original setup's parameter tag -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterHash
open AdaptiveFoldGame Kind14History LaneCost Protocols.IVC BytePipeline LaneCost.ByteTime
local notation "F" => Fin Params.v1Modulus

abbrev Input := KeyInput × {xs : List F // xs ≠ []}

def prepared (a : Input) : KeyDigestHash.Prepared := ⟨KeyDigestInput.tag a.1,a.2.val⟩
def raw (a : Input) := Duplex.bytesOfElems a.2.val
def counts (a : Input) := KeyTagFrames.src a.1
def src (a : Input) := counts a ++ raw a
def blocks (a : Input) := (KeyDigestChunks.blocks a.2.val).flatMap KeyFieldProgram.encode

theorem prepare : Timed 9000 (fun a => 9*((raw a).length + KeyDigestWire.pad (raw a).length)+4)
    src (fun a => counts a ++ blocks a) := by
  refine ⟨⟨KeyDigestWire.program⟩,KeyDigestWire.cost,fun a => ?_⟩
  have h := KeyDigestWire.time (counts a) (raw a) (by simp [counts,KeyTagFrames.src,length_wordBytes])
  have e : (raw a).flatMap KeyDigestWire.bits ++ KeyDigestWire.fill (raw a) = blocks a := KeyDigestWords.field_payload a.2.val a.2.property
  rw [e] at h
  exact h

set_option maxRecDepth 4096 in
theorem root : Timed 3044295 (fun _ => 74) (fun a => counts a ++ blocks a)
    (fun a => (prepared a).input) := by
  have bound := FixedPrefix.feasible (KeyTagRoot.root.reindex (fun a : Input => a.1)) (w:=16) (z:=1024)
    (fun a => by simp [KeyTagFrames.src,length_wordBytes]) (fun _ => List.length_ofFn) blocks
  have h := constant bound
  simpa only [counts,prepared,KeyDigestHash.Prepared.input,KeyDigestChunks.initial,blocks,Function.comp_def] using h

noncomputable def control := 9000 + (3044295 + KeyDigestHash.control + 6) + 6

theorem hash : Timed control (fun a => 22*(src a).length+3200) src
    (fun a => (prepared a).digest) := by
  have finish : Timed KeyDigestHash.control (fun a => (KeyDigestChunks.blocks a.2.val).length*1188+6)
      (fun a => (prepared a).input) (fun a => (prepared a).digest) := by
    obtain ⟨p,cost,run⟩ := KeyDigestHash.prepared_time
    exact ⟨p,cost,fun a => run (prepared a)⟩
  have joined := prepare.thenRun (root.thenRun finish)
  have bound : ∀ a : Input, 9*((raw a).length + KeyDigestWire.pad (raw a).length)+4 +
      (74 + ((KeyDigestChunks.blocks a.2.val).length*1188+6) + 2) + 2 ≤ 22*(src a).length+3200 := by
    intro a
    have pad := Nat.mod_lt (96-(raw a).length%96) (by decide : 0<96)
    change KeyDigestWire.pad (raw a).length < 96 at pad
    have len : (raw a).length = 8 * a.2.val.length := Circuit.length_bytesOfElems _
    simp only [src,List.length_append,counts,KeyTagFrames.src,length_wordBytes,KeyDigestHash.block_count]
    omega
  exact joined.enlarge bound

structure Pair where
  original : Submission
  reference : Submission
  originalSeed : Seed
  referenceSeed : Seed

def selected (p : Pair) : Input :=
  ⟨p.original.key p.originalSeed,CheckpointSeedBinding.input p.reference p.referenceSeed,by
    intro empty
    have size := congrArg List.length empty
    change ((KeyDigestInput.words (p.reference.key p.referenceSeed)).map (Fin.ofNat Params.v1Modulus)).length = 0 at size
    simp [KeyDigestInput.words,KeyDigestInput.setup] at size⟩

theorem reference_hash : Timed control
    (fun p => 22*(src (selected p)).length+3200)
    (fun p => KeyTagFrames.src (p.original.key p.originalSeed) ++ Duplex.bytesOfElems (CheckpointSeedBinding.input p.reference p.referenceSeed))
    (fun p => Duplex.bytesOfElems (Duplex.hash Duplex.v1 (CheckpointSeedBinding.tag p.original p.originalSeed)
      (CheckpointSeedBinding.input p.reference p.referenceSeed) 4)) := by
  obtain ⟨routine,cost,exec⟩ := hash
  exact ⟨routine,cost,fun p => exec (selected p)⟩

end ProtogaLattice.Exec.IVC.CheckpointParameterHash
