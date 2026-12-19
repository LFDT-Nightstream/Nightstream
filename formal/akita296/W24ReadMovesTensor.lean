import W24ReadMovesSites

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice : ℕ}
  {key : Replay.Key} {k n c : ℕ} {full : Array Fq} {z : Array ℤ}
  [Fintype E] [DecidableEq E]
  (layout : pub.layout = layout24 zMax rice)
  (scripted : script pub.layout pub.plan = .ok pub.ops)
  (cp : Checkpoints E pub proof messages full z)

def tailAt : Option TraceStage → ℕ
  | some st => fusedIndex (layout24 0 0) st.level
  | none => 1577

def TailSites (k c l n : ℕ) : Prop :=
  Single k c ⟨l+1, "tensor.eta", none⟩ 1 ∧
  Sequence (k+1) (pointKey ⟨l+1, "tensor.sumcheck", none⟩) c n ∧
  roundsAt ((skeleton (layout24 0 0)).zipIdx.take c) ⟨l+1, "tensor.sumcheck", none⟩ n 2 = true

instance (k c l n : ℕ) : Decidable (TailSites k c l n) := by unfold TailSites; infer_instance

abbrev TensorSites (k : ℕ) (a : Option TraceStage) :=
  TailSites k (tailAt a) (previousLevel a) ((fold24 (previousLevel a)).vars - 1)

theorem tail₂ : TensorSites 290 (some .third) := by decide +kernel
theorem tail₃ : TensorSites 376 (some .fourth) := by decide +kernel
theorem tail₄ : TensorSites 455 (some .fifth) := by decide +kernel
theorem tail₅ : TensorSites 550 none := by decide +kernel

include layout scripted cp in
theorem TensorSites.read {a : Option TraceStage} (h : TensorSites k a) :
    ReadPath E pub proof messages k (tensorMoves E (tensorState pub proof messages a)
      (previousLevel a) ((fold24 (previousLevel a)).vars - 1)) := by
  have erased : pub.ops.toList.map Op.erase = skeleton (layout24 0 0) := by
    rw [script_erase (layout ▸ scripted)]
    rfl
  have eq : tensorEndIndex pub a = tailAt a := by
    cases a with
    | some st => simp only [tensorEndIndex, tailAt, layout]; rfl
    | none =>
      exact (congrArg (· - 1) (size_skeleton erased)).trans
        (by decide +kernel : (skeleton (layout24 0 0)).length - 1 = 1577)
  rw [tensorState, eq]
  refine readTensor (h.1.scalar layout scripted cp) (h.2.1.rounds layout scripted cp (d := 2) ?_)
  rw [← roundsAt_erase, take_erase erased]
  exact h.2.2

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tail₂
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tail₃
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tail₄
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.tail₅
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout.TensorSites.read

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldReadout
