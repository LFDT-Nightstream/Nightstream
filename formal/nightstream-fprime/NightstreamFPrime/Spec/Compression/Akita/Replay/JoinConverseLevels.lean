import NightstreamFPrime.Spec.Compression.Akita.Extract.StagedDraws
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinConverseRuns

/-! Theorem B of the join, direction "←", at the levels 0 to 5 of `key20.aks` (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 5.4 and Figure 4, steps 0, 3 and 5;
`Tier.Linked`, `Tier.TraceLinked` and `Terminal.Linked` of the model).

- `level_ok_of_model`: from such runs, the steps of `fused.end`, `tensor.opening` and
  `tensor.end` of a level have no stop when the run before them has none. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

section Combine

variable (pub : Public) (proof : ByteArray) (messages : Array Message) {ops : Array Op}

/-- The steps of `fused.end` at `c`, of `tensor.opening` at `o` and of `tensor.end` at `t` of a
level have no stop when the run before them has none, from the runs `model` of the game of the
level: after a run without a stop before `c`, the game of the fold runs on `path` to the result of
`foldRunIn`, and with the tensor reduction it runs to `some` on `path` and the path of the tensor
reduction on the state before `c'`. -/
theorem level_ok_of_model (aligned : ReadsAligned messages ops.zipIdx.toList 0)
    {level c o t c' ν : ℕ} {F : Fold} {r a e : ℕ}
    (fusedAt : ops[c]? = some (.check ⟨level, "fused.end", none⟩ (.fused level F)))
    (shape : foldShape (ops.zipIdx.toList.take c) level F r a e = true)
    (frame : TensorFrame ops level ν c t c')
    (openingAt : ops[o]? = some (.check ⟨level + 1, "tensor.opening", none⟩
      (.tensorOpening ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩
        ⟨level + 1, "tensor.partials", none⟩)))
    (held : frees ((ops.zipIdx.toList.take o).drop c)
      [⟨level, "fused.point", none⟩, ⟨level, "witness_evaluation", none⟩] [] = true)
    (co : c < o) (ot : o < t) (tc : t < c') {path : List Move}
    (model : (runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 =
        .ok () →
      ∃ (g : Game (Option (List E × E))) (x : List E × E × E),
        g.Runs path ((foldRunIn pub (stateBefore pub proof messages ops c) level F).map fun o =>
          (o.1.map Ext.into, o.2.into)) ∧
        (g.bind fun
          | none => .pure none
          | some (r2, v) => tensorCheck ν 0 r2 v).Runs
          (path ++ tensoredPathIn E ν level (stateBefore pub proof messages ops c')) (some x)) :
    ((runFrom pub proof messages (ops.zipIdx.toList.take c) (channelStart pub)).1 = .ok () →
        (((step pub proof messages c (.check ⟨level, "fused.end", none⟩ (.fused level F))).run).run
          (stateBefore pub proof messages ops c)).1 = .ok ()) ∧
      ((runFrom pub proof messages (ops.zipIdx.toList.take o) (channelStart pub)).1 = .ok () →
        (((step pub proof messages o (.check ⟨level + 1, "tensor.opening", none⟩
          (.tensorOpening ⟨level, "fused.point", none⟩ ⟨level, "witness_evaluation", none⟩
            ⟨level + 1, "tensor.partials", none⟩))).run).run
              (stateBefore pub proof messages ops o)).1 = .ok ()) ∧
      ((runFrom pub proof messages (ops.zipIdx.toList.take t) (channelStart pub)).1 = .ok () →
        (((step pub proof messages t (.check ⟨level + 1, "tensor.end", none⟩
          (.tensor (level + 1) ν ⟨level, "fused.point", none⟩
            ⟨level, "witness_evaluation", none⟩))).run).run
              (stateBefore pub proof messages ops t)).1 = .ok ()) := by
  refine ⟨fun before => ?_, fun before => ?_, fun before => ?_⟩
  · obtain ⟨g, x, fold, runs⟩ := model before
    exact fused_ok_of_runs pub proof messages shape before fold runs (by rfl)
  · obtain ⟨g, x, fold, runs⟩ := model (before_le pub proof messages (Nat.le_of_lt co) before)
    exact opening_ok_of_runs pub proof messages fusedAt shape co openingAt held (lt_trans ot tc)
      before fold runs
  · obtain ⟨g, x, fold, runs⟩ := model (before_le pub proof messages (by omega) before)
    exact tensor_ok_of_runs pub proof messages aligned frame tc fusedAt shape (lt_trans co ot)
      before fold runs

end Combine

end NightstreamFPrime.Spec.Compression.Akita.Replay
