import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ConfirmGamma
import ProtogaLattice.Proofs.History.Extraction.Adaptive.ChildStage

/-! # Comparison, forward replay and output allowances for a confirmed gamma return -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointPermutation
  CheckpointBlockExposure CheckpointBlockWork
open CheckpointBlockChosen (World Producer escape)
open CheckpointGamma (E)
open Lazy.Delivery (accWidth rawReport reportBytes report_bound digestBits digest_size)
open CheckpointPhysicalOutcome (msisVectorOutput)
open CheckpointPhysicalReport (decode_encode)
open PhysicalOpeningParts (vec_length)
open AdaptiveChildStage (maxOpeningBits opening_bits_le)
open Lazy.Clock (beforeSampler)
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

noncomputable def evidenceBits {a : Application} {seed : List UInt8} (e : ReturnProof a seed) : List Bool :=
  match e with
  | .inl (.inl pair) => false :: openingEncoding.encode (.inl pair)
  | _ =>
    let bs := reportBytes (some e)
    true :: (rawReport bs ++ msisVectorOutput bs ++ digestBits a seed bs)

theorem evidence_length {a : Application} {seed : List UInt8} (e : ReturnProof a seed) :
    (evidenceBits e).length ≤ maxOpeningBits + 1 := by
  have h := report_bound (some e)
  rcases e with (pair|v)|files
  · exact Nat.succ_le_succ (opening_bits_le (.inl pair))
  · have size : (msisVectorOutput (reportBytes (some (.inl (.inr v) : ReturnProof a seed)))).length = 2^31 := by
      rw [reportBytes,msisVectorOutput,Option.bind_some,decode_encode]
      exact vec_length v
    have empty : digestBits a seed (reportBytes (some (.inl (.inr v) : ReturnProof a seed))) = [] := by
      rw [reportBytes,digestBits,Option.bind_some,decode_encode]
    simp only [evidenceBits,List.length_cons,List.length_append,size,empty,List.length_nil,maxOpeningBits]
    omega
  · obtain ⟨r,z⟩ := files
    have size : (digestBits a seed (reportBytes (some (.inr (r,z) : ReturnProof a seed)))).length = 254848 :=
      digest_size a seed _ _
    have empty : msisVectorOutput (reportBytes (some (.inr (r,z) : ReturnProof a seed))) = [] := by
      rw [reportBytes,msisVectorOutput,Option.bind_some,decode_encode]
    simp only [evidenceBits,List.length_cons,List.length_append,size,empty,List.length_nil,maxOpeningBits]
    omega

def confirmLimit (N : ℕ) := 2 * accWidth + (N + (6 + N)) + (128 + (maxOpeningBits + 1))

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (g : E) (e : ReturnProof a seed)
  (p : World)

noncomputable def emit (g : E) (e : Option (ReturnProof a seed)) : ℕ → Option (E × ReturnProof a seed) :=
  match e with
  | none => fun _ => none
  | some out => pay (128 + (evidenceBits out).length) (fun _ => some (g,out))

noncomputable def confirmClock : ℕ → Option (E × ReturnProof a seed) :=
  pay (2 * accWidth) (beforeSampler p (emit a seed g) (confirm a seed A g e))

variable (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem confirm_clock :
    confirmClock a seed A g e p (confirmLimit N) =
      ((confirm a seed A g e).run p).map (g,·) := by
  have bound := confirm_queries a seed A g e p N budget
  rw [confirmClock,pay_queries,pay_add,confirmLimit,pay,ite_eq_left (by omega)]
  cases (confirm a seed A g e).run p with
  | none => rfl
  | some out =>
    have len := evidence_length out
    rw [emit,pay,ite_eq_left (by omega)]
    rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Restoration
