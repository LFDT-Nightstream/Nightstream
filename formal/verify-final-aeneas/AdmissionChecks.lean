import AdmissionClaims
import VerifyFinal
import SourceResult

open Aeneas Aeneas.Std Result nightstream CompressionTrace
open lifecycle.bounded_depth lifecycle.bounded_depth.compression
open NightstreamFPrime.Export.BoundedDepth.FinalVerifier

namespace Nightstream.Admission

def mode : lifecycle.bounded_depth.Compression → Mode
  | .Both => .both
  | .Light => .light

private theorem fromMode {self : BoundedDepth} {pc : U64} {count : Usize}
    (ok : BoundedDepth.check_mode self pc count = .ok (.Ok ())) :
    count.val = (mode self.compression).slots ∧ (mode self.compression = .light → pc.val = 1) := by
  unfold BoundedDepth.check_mode at ok
  cases m : self.compression <;>
    simp [m, lifecycle.bounded_depth.Compression.slots, lifecycle.bounded_depth.Compression.Insts.CoreCmpPartialEqCompression.eq,
      bind_ok, mode, Mode.slots] at ok ⊢
  all_goals split at ok <;> simp_all

theorem sourceChecks {self : BoundedDepth} {iteration : U64} {steps : Steps} {slots}
    (h : BoundedDepth.final_slots self iteration steps = .ok (.Ok slots)) :
    0 < iteration.val ∧ (steps.pc.val = 1 ∨ steps.pc.val = 2) ∧
      steps.slots.val.length = (mode self.compression).slots ∧
      (mode self.compression = .light → steps.pc.val = 1) := by
  unfold BoundedDepth.final_slots at h
  split at h
  · cases Result.ok.injEq.mp h
  rename_i nonzero
  have pos : 0 < iteration.val := by
    by_contra! zero
    exact nonzero (UScalar.eq_of_val_eq (by change iteration.val = 0; omega))
  obtain ⟨b, tested, h⟩ := returned h
  cases b with
  | false => cases Result.ok.injEq.mp h
  | true =>
    have counter : steps.pc.val = 1 ∨ steps.pc.val = 2 := by
      split at tested
      · rename_i one; exact Or.inl (congrArg UScalar.val one)
      · rename_i two; exact Or.inr (congrArg UScalar.val two)
      · cases Result.ok.injEq.mp tested
    obtain ⟨result, checked, h⟩ := returned h
    cases result with
    | Err e => simp [core.result.Result.Insts.CoreOpsTry.branch,
        core.result.Result.Insts.CoreOpsTry_traitFromResidualResult.from_residual] at h
    | Ok u => exact ⟨pos, counter, fromMode checked⟩

end Nightstream.Admission
