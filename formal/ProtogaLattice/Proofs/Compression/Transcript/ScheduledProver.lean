import ProtogaLattice.Proofs.Compression.Transcript.RegisteredProver
import ProtogaLattice.Proofs.Compression.Argument.ScheduledLayout

/-! # Kind-15 sum-checks from registered runs to the scheduled file verifier -/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered

open Circuit Compression.Verifier CompressedTranscript Online CompressedVerifiedFile
open ScheduledFile (pinnedSeed)
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey
local notation "q" => ProtogaLattice.Params.v1Modulus

/-- The public inputs and opaque commitments needed by the sum-check producer.
The scheduled profiles determine the lengths before the first challenge is drawn. -/
structure Inputs (e k : ℕ) where
  size : 4+4 < 2^e
  blocks : Fin k → Block q 4
  spans : Fin k → List Span
  st : Fin k → CompressedPrefix.Statement
  parts : Fin k → CompressedPrefix.Part
  legal : ∀ i, 0 < (st i).steps ∧ (st i).steps ≤ 64 ∧
    ((st i).steps = 1 → (parts i).running = laneInitAcc)
  key : Key
  row : ℕ × ℕ
  selected : CompressedSchedule.pick (List.ofFn (CompressedPrefix.Statement.steps ∘ st)) = some row
  witness : Fin 32 → Word
  inverse : (Fin 4 → Word) → Fin 32 → Word
  opening : (Fin 4 → Word) → Blob

namespace Inputs

def blobOf (p : CompressedProfile.Profile) (words : Fin 32 → Word) :
    CommitmentBlob (fun _ => true) :=
  ⟨⟨⟨471,by decide⟩,⟨CompressedProfile.encode p words,CompressedProfile.encoded_size _ _⟩⟩,rfl⟩

variable {e k : ℕ} (x : Inputs e k)

def profiles := (CompressedProfile.catalog.lookup x.row).get (CompressedSchedule.has_profiles _ _ x.selected)

def blobs : Blobs (fun _ => true) where
  witness := blobOf x.profiles.1 x.witness
  inverse t := blobOf x.profiles.2 (x.inverse t)
  size t := (CompressedProfile.encoded_size x.profiles.2 (x.inverse t)).trans
    (CompressedProfile.encoded_size x.profiles.2 (x.inverse 0)).symm
  opening := x.opening

def steps := CompressedPrefix.Statement.steps ∘ x.st

abbrev setup := CompressedSchedule.setup x.size pinnedSeed x.blocks x.spans x.row

local notation "X" => v1Runs x.size pinnedSeed x.blocks x.spans

noncomputable def runs : Runs X :=
  fun i => CompressedPrefix.run x.size pinnedSeed x.blocks x.spans i (x.st i) (x.parts i)

noncomputable def pp := fun i => (X i).ppElems

theorem fits : x.row.1 < q := (CompressedSchedule.row_bounds _ _ x.selected).2

variable (wr wf : Fin k → Fin (2^19) → RqC q 64)

noncomputable def prover : Prover k (claimCount x.steps) (tableSpan (List.ofFn x.steps)) x.row.1 25 :=
  online x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf rfl

noncomputable def transcript : Draws k (claimCount x.steps) (tableSpan (List.ofFn x.steps)) x.row.1 25 :=
  (x.prover wr wf).transcript x.blobs x.fits (by decide) x.key.bytes (Prover.words x.st x.parts x.pp)

noncomputable def file : File x.st :=
  Prover.file x.blobs x.fits (by decide) x.key x.row x.st x.parts x.pp (x.prover wr wf) rfl

noncomputable def bytes (p : Prover k (claimCount x.steps) (tableSpan (List.ofFn x.steps)) x.row.1 25) :=
  Prover.encode x.blobs x.fits (by decide) x.key x.st x.parts x.pp p

theorem bytes_eq (replace : (x.prover wr wf).Change) :
    x.bytes ((x.prover wr wf).replace replace) = x.bytes (x.prover wr wf) :=
  Prover.encode_eq _ _ _ _ _ _ _ _ replace

theorem decoded :
    CompressedVerifiedFile.read x.st x.key x.pp (x.bytes (x.prover wr wf)) = some (x.file wr wf) := by
  apply Prover.read_encode x.blobs x.fits (by decide) x.key x.row x.st x.parts x.pp
    (x.prover wr wf) rfl x.legal x.selected rfl rfl
  exact (CompressedProfile.check_iff ..).mpr
    ⟨x.profiles.1,x.profiles.2,x.witness,x.inverse (x.transcript wr wf).tau,(Option.some_get (CompressedSchedule.has_profiles _ _ x.selected)).symm,rfl,rfl⟩

structure Honest : Prop where
  running : ∀ i, laneDecide (X i).lay (X i).idx (X i).bits (X i).dk.cs (X i).key
    (runBound X x.steps i) (x.runs i).running (wr i) = true
  fresh : ∀ i, FreshOK (X i) (x.runs i).fresh (wf i)

structure Regular : Prop where
  lookup : ∀ c, ((x.setup.argParams x.steps).shape c).lookup = true → ∀ j,
    ∀ v < 2 * ((x.setup.argParams x.steps).shape c).bound + 1,
      tau (x.setup.argParams x.steps) rfl (x.transcript wr wf) j ≠
        tableValue ((x.setup.argParams x.steps).shape c).bound v
  row : ∀ i < 5, 1 + (x.transcript wr wf).omega ^ 2 ^ i ≠ 0

def Passes (f : File x.st) : Prop :=
  Passing x.size pinnedSeed x.blocks x.spans x.setup (f.runs x.st x.size pinnedSeed x.blocks x.spans)
    f.arg (f.path x.st x.size pinnedSeed x.blocks x.spans x.setup rfl rfl) rfl

private theorem transfer (a : Argument x.steps (fun _ => true))
    (d : Draws k (claimCount x.steps) (tableSpan (List.ofFn x.steps)) a.rounds.1.val a.keyRounds.1.val)
    (h : PassingAt x.size pinnedSeed x.blocks x.spans x.setup x.runs rfl a d) :
    x.Passes ⟨x.parts,a,x.row,atSpan d rfl⟩ := by
  cases d
  exact h

theorem passes (ok : x.Honest wr wf) (regular : x.Regular wr wf) : x.Passes (x.file wr wf) := by
  apply x.transfer ((x.prover wr wf).argument x.blobs x.fits (by decide) (x.transcript wr wf))
    (x.transcript wr wf)
  exact online_passing x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf rfl
    x.blobs x.fits (show 25 < q by decide) (x.transcript wr wf) ok.running ok.fresh
    (CompressedSchedule.packed x.size pinnedSeed x.blocks x.spans x.steps x.row x.selected)
    (CompressedSchedule.row_bounds _ _ x.selected).1 (show 17 ≤ 2 ^ 5 by decide) le_rfl regular.lookup regular.row

theorem read_passing (replace : (x.prover wr wf).Change)
    (ok : x.Honest wr wf) (regular : x.Regular wr wf) :
    CompressedVerifiedFile.read x.st x.key x.pp (x.bytes ((x.prover wr wf).replace replace)) =
      some (x.file wr wf) ∧ x.Passes (x.file wr wf) := by
  rw [bytes_eq]
  exact ⟨x.decoded wr wf,x.passes wr wf ok regular⟩

/-- The opening check is the verifier's own callback on the three requests and session
derived from this file. -/
theorem checked (replace : (x.prover wr wf).Change)
    (ok : x.Honest wr wf) (regular : x.Regular wr wf)
    (verify : VerifyOpening)
    (openingOK : let f := x.file wr wf
      verify x.key x.row f.draws.sessionBytes
        (f.requests x.st x.size pinnedSeed x.blocks x.spans x.setup rfl rfl x.key)
        f.arg.opening.2.val = true) :
    CompressedVerifiedFile.checked x.st x.size pinnedSeed x.blocks x.spans x.setup rfl rfl x.key verify
      (x.bytes ((x.prover wr wf).replace replace)) = some (x.file wr wf) := by
  obtain ⟨parsed,pass⟩ := x.read_passing wr wf replace ok regular
  have accepted : CompressedVerifiedFile.accepted x.st x.size pinnedSeed x.blocks x.spans x.setup
      rfl rfl x.key verify (x.file wr wf) = true := by
    simp only [CompressedVerifiedFile.accepted,Bool.and_eq_true,beq_self_eq_true,decide_eq_true_eq]
    exact ⟨⟨⟨⟨trivial,rfl⟩,rfl⟩,pass⟩,openingOK⟩
  unfold CompressedVerifiedFile.checked
  erw [parsed]
  simp only [Option.filter,accepted,ite_true]

end Inputs
end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered
