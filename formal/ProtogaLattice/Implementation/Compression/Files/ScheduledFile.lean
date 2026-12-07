import ProtogaLattice.Spec.Compression.Profile
import ProtogaLattice.Proofs.Compression.Akita.Setup.ScheduleCapacity

/-!
# Kind-15 files under the registered v1 key30 schedule

The row fixes both round counts (`compress/verifier.rs::verify`) and the serialized Akita
profiles (`compress/akita/verifier.rs::Verifier::verify`).
The caller supplies the Akita commitment decoder and the verifier for the typed argument.
-/

namespace ProtogaLattice.Exec.IVC.Lane.ScheduledFile

open Circuit CompressedPrefix CompressedArgument
attribute [local instance] fact_nonSquare_v1

variable {e k : ℕ} (h8 : 4+4<2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (st : Fin k → Statement) (valid : Bytes → Bool)

local notation "X" => v1Runs h8 seed B spans
local notation "ns" => (Statement.steps ∘ st)
local notation "Proof" => Argument ns valid

def roundCounts (row : ℕ × ℕ) (arg : Proof) : Bool :=
  arg.rounds.1.val == row.1 && arg.keyRounds.1.val == 25

def pinnedSeedByte (i : Fin 32) : UInt8 := UInt8.ofNat i.val

def pinnedSeed := List.ofFn pinnedSeedByte

def gate (verify : (ℕ × ℕ) → Runs X → Proof → Bool) (runs : Runs X) (arg : Proof) : Bool :=
  seed == pinnedSeed && (CompressedSchedule.pick (List.ofFn ns)).any fun row => roundCounts st valid row arg && CompressedProfile.check row arg && verify row runs arg

noncomputable def checked (verify : (ℕ × ℕ) → Runs X → Proof → Bool) (bs : Bytes) : Option (Runs X) :=
  CompressedArgument.checked h8 seed B spans st valid (gate h8 seed B spans st valid verify) bs

theorem accepted_file (verify : (ℕ × ℕ) → Runs X → Proof → Bool) (bs : Bytes) (runs : Runs X)
    (ok : checked h8 seed B spans st valid verify bs = some runs) :
    (∀ c, (runs c).steps=(st c).steps ∧ (runs c).z0=(st c).z0 ∧ (runs c).zn=(st c).zn ∧ (runs c).Pre) ∧
    ∃ (parts : Fin k → Part) (a : Proof) (row : ℕ × ℕ),
      bs=header ++ bytes k ns parts ++ (argumentCodec ns valid).encode a ∧
      runs=(fun c => run h8 seed B spans c (st c) (parts c)) ∧ CompressedSchedule.pick (List.ofFn ns)=some row ∧
      seed=pinnedSeed ∧ a.rounds.1.val=row.1 ∧ a.keyRounds.1.val=25 ∧ CompressedProfile.check row a=true ∧ verify row runs a=true := by
  obtain ⟨same,parts,a,encoded,reconstructed,good⟩ :=
    checked_file h8 seed B spans st valid (gate h8 seed B spans st valid verify) bs runs ok
  unfold gate at good
  obtain ⟨trusted,good⟩ := Bool.and_eq_true_iff.mp good
  cases hit : CompressedSchedule.pick (List.ofFn ns) with
  | none => simp only [hit,Option.any_none,Bool.false_eq_true] at good
  | some row =>
    simp only [hit,Option.any_some,roundCounts,Bool.and_eq_true,beq_iff_eq] at good
    exact ⟨same,parts,a,row,encoded,reconstructed,rfl,beq_iff_eq.mp trusted,good.1.1.1,good.1.1.2,good.1.2,good.2⟩

end ProtogaLattice.Exec.IVC.Lane.ScheduledFile
