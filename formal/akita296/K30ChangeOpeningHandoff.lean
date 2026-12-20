import K30ChangeOpeningCausality

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open Exec Exec.IVC Exec.IVC.Lane
open CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1


open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

open K30V29W29
open Fresh24.W24Link.CanonicalData (unpack_result)

variable (req : Requests) (raw : Written) (answers : Replies)
  (lastT : LastT) (lastE : LastE) (z : Response)

local notation "m" => semantic req raw answers lastT lastE z

theorem semantic_last :
    (m).last.coords = tensorPoint answers 717 16 ∧
    (m).last.value = scalarAt raw 734 "tensor.final_claims" := by
  have eq : (m).last.result = (tensorPoint answers 717 16,scalarAt raw 734 "tensor.final_claims") := by
    apply unpack_result
    exact List.length_ofFn
  exact Prod.mk.inj eq

theorem terminalT_prefix (i : Fin 4) (j : Fin 8) :
    terminalT raw lastT i.castSucc j =
      Replay.ringOf 64 (raw.atStage 641).fields (8*i.val+j.val) := by
  unfold terminalT
  rw [Fin.val_castSucc,ite_eq_left i.isLt]

theorem terminalT_last : terminalT raw lastT 4 = lastT := rfl

theorem terminalE_prefix (i : Fin 4) :
    terminalE raw lastE i.castSucc = Replay.ringOf 64 (raw.atStage 734).fields i.val := by
  unfold terminalE
  rw [Fin.val_castSucc,ite_eq_left i.isLt]

theorem terminalE_last : terminalE raw lastE 4 = lastE := rfl

theorem semantic_tensor {S : Shape} {k n : ℕ}
    (count : n = Nat.log 2 (S.innerDegree / 2) + (Nat.log 2 S.blockLength + Nat.clog 2 S.blocks)) :
    let r := tensorAt raw answers k n S
    r.1.tensor r.2 = (tensorPoint answers k n,tensorScale answers k n,
      scalarAt raw (k+1+n) "tensor.final_claims") := by
  let r := tensorAt raw answers k n S
  have eq : r.1.result = (tensorPoint answers k n,scalarAt raw (k+1+n) "tensor.final_claims") := by
    apply unpack_result
    simpa only [tensorPoint, coords, List.length_ofFn, zero_add] using count
  have same := congrArg Prod.fst eq
  simp only [Fresh24.W24Link.Row.result, Fresh24.W24Link.Row.coords,
    List.ofFn_zero,List.nil_append] at same
  change r.1.tensor r.2 = _
  unfold Fresh24.W24Link.Row.tensor
  rw [same]
  rfl

theorem semantic_folds :
    Fresh24.W24Link.Row.result ((m).fold 0).row =
      (coords answers 283 25,scalarAt raw 308 "witness_evaluation") ∧
    Fresh24.W24Link.Row.tensor (Prod.fst ((m).fold 1).row) (Prod.snd ((m).fold 1).row) =
      (tensorPoint answers 358 21,tensorScale answers 358 21,scalarAt raw 380 "tensor.final_claims") ∧
    Fresh24.W24Link.Row.tensor (Prod.fst ((m).fold 2).row) (Prod.snd ((m).fold 2).row) =
      (tensorPoint answers 446 18,tensorScale answers 446 18,scalarAt raw 465 "tensor.final_claims") ∧
    Fresh24.W24Link.Row.tensor (Prod.fst ((m).fold 3).row) (Prod.snd ((m).fold 3).row) =
      (tensorPoint answers 528 17,tensorScale answers 528 17,scalarAt raw 546 "tensor.final_claims") ∧
    Fresh24.W24Link.Row.tensor (Prod.fst ((m).fold 4).row) (Prod.snd ((m).fold 4).row) =
      (tensorPoint answers 623 16,tensorScale answers 623 16,scalarAt raw 640 "tensor.final_claims") := by
  refine ⟨?_,?_,?_,?_,?_⟩
  · apply unpack_result
    exact List.length_ofFn
  · exact semantic_tensor raw answers (S := level₃.shape) (k := 358) (n := 21) (by decide)
  · exact semantic_tensor raw answers (S := level₄.shape) (k := 446) (n := 18) (by decide)
  · exact semantic_tensor raw answers (S := level₅.shape) (k := 528) (n := 17) (by decide)
  · exact semantic_tensor raw answers (S := level₆.shape) (k := 623) (n := 16) (by decide)

end

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic_last
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.terminalT_prefix
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.terminalT_last
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.terminalE_prefix
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.terminalE_last
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic_tensor
#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.semantic_folds
