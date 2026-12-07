import ProtogaLattice.Proofs.History.Extraction.DeterministicHistory
import ProtogaLattice.Proofs.Compression.Transfer.OneStep.Transfer
import ProtogaLattice.Proofs.Compression.Transfer.Support

/-!
# Deterministic applications in the registered kind-15 history game

DR-028 §7 fixes the application and both endpoints at registration. HyperNova
Definition 29 asks whether the accepted endpoint has a valid history.
-/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredDeterministic

open Circuit Protocols.IVC Compression.Game AdaptiveFoldGame CompressedOneStepLoss
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

abbrev State := Fin 4 → Fin Params.v1Modulus

variable {e k : ℕ} (K : Registry e k) (c : Fin k) (F : State → State)
    (A : AppCircuit Params.v1Modulus 4 F) (same : K.blocks c = A.block)

include A same in
theorem real_event (raw : List Bool) :
    verifiedFalseHistory K.h8 K.seed K.blocks K.spans K.verify c raw ↔
      (K.verify raw).isSome ∧ (K.statements c).zn ≠ F^[(K.statements c).steps] (K.statements c).z0 := by
  rw [K.false_history_iff]
  exact and_congr_right fun _ => not_congr
    (DeterministicHistory.lane_iff K.h8 K.seed (K.blocks c) (K.spans c) A same _ _ _)

include A same in
theorem transfer (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (right : (K.statements c).zn = F^[(K.statements c).steps] (K.statements c).z0)
    (budget : MachineProfile) (queries : ℕ) :
    CompressedOpeningTransfer K.h8 seed K.blocks K.spans (CompressedOneStepTransfer.setupAt K registered)
      (CompressedOneStepTransfer.verifyAt K registered) c budget queries 0 := by
  unfold CompressedOpeningTransfer
  generalize hx : List.ofFn seed = bytes at registered ⊢
  cases registered
  intro bits attacker _
  let st : Strategy (Result (v1Runs K.h8 K.seed K.blocks K.spans)) := fun _ _ _ => Classical.choice inferInstance
  refine ⟨st,?_⟩
  simp only [CompressedOneStepTransfer.verifyAt,real_event K c F A same,right,ne_self_iff_false,and_false,
    chance,ite_false,Finset.expect_const_zero,add_zero]
  exact ScheduledFile.prob_nonnegative ..

include A same in
theorem below_floor_iff (seed : Fin 32 → UInt8) (registered : K.seed = List.ofFn seed)
    (budget : MachineProfile) (queries : ℕ) (ε : ℝ) (short : queries < k*27+9)
    (nonneg : 0 ≤ ε) (small : ε < 1) (raw : List Bool) (accepted : (K.verify raw).isSome)
    (space : raw.length+14 ≤ budget.control) (time : ∀ n, n+2 ≤ budget.time.eval n) :
    CompressedOpeningTransfer K.h8 seed K.blocks K.spans (CompressedOneStepTransfer.setupAt K registered)
      (CompressedOneStepTransfer.verifyAt K registered) c budget queries ε ↔
      (K.statements c).zn = F^[(K.statements c).steps] (K.statements c).z0 := by
  constructor
  · intro bound
    by_contra wrong
    have win := (real_event K c F A same raw).mpr ⟨accepted,wrong⟩
    have transported : verifiedFalseHistory K.h8 (List.ofFn seed) K.blocks K.spans
        (CompressedOneStepTransfer.verifyAt K registered) c raw := by
      clear bound
      generalize hx : List.ofFn seed = bs at registered ⊢
      cases registered
      exact win
    have rate := (CompressedTransferSupport.below_floor_iff _ _ _ _ _ _ _ _ _ _ short).mp bound
      _ _ (ConstantOutput.admitted_within raw budget space time)
    exact small.not_ge (by simpa [chance,transported] using rate)
  · intro endpoint bits attacker fits
    obtain ⟨s,h⟩ := transfer K c F A same seed registered endpoint budget queries bits attacker fits
    exact ⟨s,h.trans (add_le_add_right nonneg _)⟩

end ProtogaLattice.Exec.IVC.Lane.RegisteredDeterministic
