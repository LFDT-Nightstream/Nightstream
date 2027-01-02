import ProtogaLattice.Spec.Accumulation.Hash.CompiledPath
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.Transcript

/-!
# Stages of the compiled transcript: their operations

`Spec.Accumulation.Hash.CompiledPath` defines a `Stage`, what the transcript has absorbed when it
makes one of its squeezes. This module holds the facts about a stage's operations that the
other modules on stages share.

* `lastSize_append_squeeze`, `eq_dropLast_append_of_endsSqueeze`: operations that end in a
  squeeze are the operations before it followed by a squeeze of `lastSize`.
* `Stage.endsSqueeze_ops`, `Stage.ops_eq_pre_append`: a stage's operations are `pre` followed by
  its squeeze of `size` elements.
* `Stage.pre_eq_append_absorb`: `pre` ends with an absorb.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

variable {F K : Type} [Field F] [Field K] [Algebra F K] {c m κ k ν lam l₂ s t ρ : ℕ}

omit [Field F] in
@[simp] theorem lastSize_append_squeeze (ops : List (SpongeOp F)) (n : ℕ) :
    lastSize (ops ++ [.squeeze n]) = n := by
  simp [lastSize]

namespace CompiledStep

variable {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ}

omit [Field F] in
theorem eq_dropLast_append_of_endsSqueeze {ops : List (SpongeOp F)} (h : EndsSqueeze ops) :
    ops = ops.dropLast ++ [.squeeze (lastSize ops)] := by
  obtain ⟨pre, n, rfl⟩ := h
  simp

/-- The operations of rounds end with the last round's absorb and squeeze. -/
theorem roundOps_concat (msgs : List (List F)) (msg : List F) :
    Z.roundOps (msgs ++ [msg]) = Z.roundOps msgs ++ [.absorb msg, .squeeze Z.acc.width] := by
  rw [roundOps_append]
  simp [roundOps]

namespace Stage

variable (st : Z.Stage)

theorem endsSqueeze_ops : EndsSqueeze st.ops := by
  unfold ops
  cases st.mid with
  | none => exact endsSqueeze_firstOps Z _ _ _
  | some a =>
    exact EndsSqueeze.append_roundOps Z
      ⟨Z.firstOps st.x st.μs st.first ++ [SpongeOp.absorb _], _, (List.append_assoc ..).symm⟩ _

/-- A stage's operations are those before its squeeze, then the squeeze. -/
theorem ops_eq_pre_append : st.ops = st.pre ++ [.squeeze st.size] :=
  eq_dropLast_append_of_endsSqueeze st.endsSqueeze_ops

/-- The operations before a stage's squeeze end with an absorb. -/
theorem pre_eq_append_absorb : ∃ init xs, st.pre = init ++ [.absorb xs] := by
  have hsplit : ∃ init xs n, st.ops = init ++ [SpongeOp.absorb xs, SpongeOp.squeeze n] := by
    unfold ops
    cases st.mid with
    | none =>
      rcases List.eq_nil_or_concat st.first with h | ⟨init, last, h⟩
      · exact ⟨[], _, _, by rw [h]; rfl⟩
      · refine ⟨Z.headOps st.x st.μs ++ Z.roundOps (init.map Z.encVec), Z.encVec last,
          Z.acc.width, ?_⟩
        rw [h, List.concat_eq_append, firstOps, List.map_append, List.map_singleton,
          roundOps_concat, List.append_assoc]
    | some a =>
      rcases List.eq_nil_or_concat st.second with h | ⟨init, last, h⟩
      · exact ⟨Z.firstOps st.x st.μs st.first,
          List.ofFn a.1 ++ Z.encK a.2.1 ++ Z.encK a.2.2, Z.midSize, by
            rw [h]; simp [midOps, roundOps]⟩
      · refine ⟨st.midOps a ++ Z.roundOps (init.map Z.encVec), Z.encVec last, Z.acc.width, ?_⟩
        rw [h, List.concat_eq_append, List.map_append, List.map_singleton, roundOps_concat,
          List.append_assoc]
  obtain ⟨init, xs, n, h⟩ := hsplit
  refine ⟨init, xs, ?_⟩
  rw [pre, h, show init ++ [SpongeOp.absorb xs, SpongeOp.squeeze n] =
    (init ++ [SpongeOp.absorb xs]) ++ [SpongeOp.squeeze n] by simp, List.dropLast_concat]

end Stage

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
