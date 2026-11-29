import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeRange
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeErase
import NightstreamFPrime.Spec.Compression.Akita.Replay.Schedules
import NightstreamFPrime.Spec.Compression.Akita.Replay.ShapeLayout30

/-! Finding 16 for `range.k.end` on the scripts of `layout20` and `layout30` (Akita revision
`d50f700`; `Replay/ShapeRange.lean`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Akita

open Replayer

theorem skeleton30_w27_stages0 :
    stagesShape (skeleton (layout30 Key30.w27 0 0)).zipIdx 0 (fold30 Key30.w27 0) = true := by
  decide +kernel

theorem skeleton30_w27_stages1 :
    stagesShape (skeleton (layout30 Key30.w27 0 0)).zipIdx 1 (fold30 Key30.w27 1) = true := by
  decide +kernel

theorem skeleton30_w27_stages2 :
    stagesShape (skeleton (layout30 Key30.w27 0 0)).zipIdx 2 (fold30 Key30.w27 2) = true := by
  decide +kernel

theorem skeleton30_w27_stages3 :
    stagesShape (skeleton (layout30 Key30.w27 0 0)).zipIdx 3 (fold30 Key30.w27 3) = true := by
  decide +kernel

theorem skeleton30_w27_stages4 :
    stagesShape (skeleton (layout30 Key30.w27 0 0)).zipIdx 4 (fold30 Key30.w27 4) = true := by
  decide +kernel

theorem skeleton30_w27_stages5 :
    stagesShape (skeleton (layout30 Key30.w27 0 0)).zipIdx 5 (fold30 Key30.w27 5) = true := by
  decide +kernel

theorem skeleton30_w27_stages6 :
    stagesShape (skeleton (layout30 Key30.w27 0 0)).zipIdx 6 (fold30 Key30.w27 6) = true := by
  decide +kernel

theorem skeleton30_w26_stages0 :
    stagesShape (skeleton (layout30 Key30.w26 0 0)).zipIdx 0 (fold30 Key30.w26 0) = true := by
  decide +kernel

theorem skeleton30_w26_stages1 :
    stagesShape (skeleton (layout30 Key30.w26 0 0)).zipIdx 1 (fold30 Key30.w26 1) = true := by
  decide +kernel

theorem skeleton30_w26_stages2 :
    stagesShape (skeleton (layout30 Key30.w26 0 0)).zipIdx 2 (fold30 Key30.w26 2) = true := by
  decide +kernel

theorem skeleton30_w26_stages3 :
    stagesShape (skeleton (layout30 Key30.w26 0 0)).zipIdx 3 (fold30 Key30.w26 3) = true := by
  decide +kernel

theorem skeleton30_w26_stages4 :
    stagesShape (skeleton (layout30 Key30.w26 0 0)).zipIdx 4 (fold30 Key30.w26 4) = true := by
  decide +kernel

theorem skeleton30_w26_stages5 :
    stagesShape (skeleton (layout30 Key30.w26 0 0)).zipIdx 5 (fold30 Key30.w26 5) = true := by
  decide +kernel

theorem skeleton30_w26_stages6 :
    stagesShape (skeleton (layout30 Key30.w26 0 0)).zipIdx 6 (fold30 Key30.w26 6) = true := by
  decide +kernel

theorem skeleton30_stages {r : Key30.Row} (member : r ∈ Key30.rows) (ℓ : Fin 7) :
    stagesShape (skeleton (layout30 r 0 0)).zipIdx ℓ (fold30 r ℓ) = true := by
  simp only [Key30.rows, List.mem_cons, List.mem_nil_iff, or_false] at member
  rcases member with rfl | rfl
  · match ℓ with
    | 0 => exact skeleton30_w26_stages0
    | 1 => exact skeleton30_w26_stages1
    | 2 => exact skeleton30_w26_stages2
    | 3 => exact skeleton30_w26_stages3
    | 4 => exact skeleton30_w26_stages4
    | 5 => exact skeleton30_w26_stages5
    | 6 => exact skeleton30_w26_stages6
  · match ℓ with
    | 0 => exact skeleton30_w27_stages0
    | 1 => exact skeleton30_w27_stages1
    | 2 => exact skeleton30_w27_stages2
    | 3 => exact skeleton30_w27_stages3
    | 4 => exact skeleton30_w27_stages4
    | 5 => exact skeleton30_w27_stages5
    | 6 => exact skeleton30_w27_stages6

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- Finding 16 for `range.k.end` on each script of `layout30` with the messages of `decode`. -/
theorem script30_stages {r : Key30.Row} (member : r ∈ Key30.rows) {zMax rice : ℕ}
    {plan : Array Run} {ops : Array Op} (scripted : script (layout30 r zMax rice) plan = .ok ops)
    {rest : ℕ} (decoded : decode ops proof = .ok (messages, rest)) (ℓ : Fin 7) :
    ∃ R, (∃ key, ops[R]? = some (.check key (rangeCheckOf ℓ (fold30 r ℓ)))) ∧
      ∀ k < (productStages (fold30 r ℓ).logBasis).length, ∃ c nodes arity weights, c < R ∧
        (∃ key, ops[c]? = some (.check key (.stage nodes arity weights
          ⟨ℓ, s!"range.{k}.output", none⟩ ⟨ℓ, s!"range.{k}.children", none⟩))) ∧
        ((runFrom pub proof messages (ops.zipIdx.toList.take R) (channelStart pub)).1 = .ok () →
          ((stageValue pub (stateBefore pub proof messages ops R)
            (rangeCheckOf ℓ (fold30 r ℓ))).map StageOut.accepts).getD false = true →
          (((holds pub (.stage nodes arity weights ⟨ℓ, s!"range.{k}.output", none⟩
            ⟨ℓ, s!"range.{k}.children", none⟩)).run).run
              (stateBefore pub proof messages ops c)).1 = .ok true) ∧
        ((runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () →
          (((holds pub (.stage nodes arity weights ⟨ℓ, s!"range.{k}.output", none⟩
            ⟨ℓ, s!"range.{k}.children", none⟩)).run).run
              (stateBefore pub proof messages ops c)).1 = .ok false →
          foldRunIn pub (stateBefore pub proof messages ops c) ℓ (fold30 r ℓ) = none) := by
  have erased : ops.toList.map Op.erase = skeleton (layout30 r 0 0) := by
    rw [script_erase scripted, skeleton30]
  exact erased_stages pub proof messages erased (decode_aligned decoded)
    (skeleton30_stages member ℓ)

end NightstreamFPrime.Spec.Compression.Akita.Replay
