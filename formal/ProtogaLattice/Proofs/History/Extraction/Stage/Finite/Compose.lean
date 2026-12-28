import ProtogaLattice.Implementation.Machines.Cost.ProfileSequence
import ProtogaLattice.Proofs.History.Extraction.Stage.Finite.Advance

/-!
# Composition of typed maps that bounded machines compute

Decision record: `paper/decisions/DR-049-canonical-codes-and-machine-composition.md`, section 2.

* `realizes_then`: **two typed maps that machines within `P` and `Q` compute compose within
  `P.then Q`**, when the first one's output encoding is the second one's input encoding.
* `table_then_table`, `table_both_table`, `tableThen_profile`: the bounds hold real machines. Two table machines
  compose within the profile of their two controls and 43 units, in time
  `4 X + 9 + 3 c (X + 1)` for the first table's control `c`.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame

open ProtogaLattice.Protocols.IVC Polynomial

/-- **Typed maps that bounded machines compute compose.** -/
theorem realizes_then {α β γ : Type} {P Q : MachineProfile} {input : Encoding α}
    {middle : Encoding β} {output : Encoding γ} {f : α → β} {g : β → γ}
    (first : realizes P input middle f) (second : realizes Q middle output g) :
    realizes (P.then Q) input output (g ∘ f) := by
  obtain ⟨run₁, within₁, agree₁⟩ := first
  obtain ⟨run₂, within₂, agree₂⟩ := second
  refine ⟨fun x r => run₂ (run₁ x r) r, within₁.then within₂, fun t => ?_⟩
  show run₂ (run₁ (input.encode t) Fin.elim0) Fin.elim0 = _
  rw [agree₁, agree₂]
  rfl

namespace FiniteStageAdvance

/-- **Two table machines compose within the profile of the composition.** -/
theorem table_then_table {n m : ℕ} (first : Prefix n → List Bool)
    (second : Prefix m → List Bool) :
    ((profile first).then (profile second)).Admits (fun _ => 0)
      fun x _ => second (take m (first (take n x))) :=
  (table_admitted first).then (table_admitted second)

/-- **The profile of two table machines one after the other**: the two controls and 43 units,
no tape, and time `4 X + 9 + 3 c (X + 1)` at the first table's control `c`. -/
theorem tableThen_profile {n m : ℕ} (first : Prefix n → List Bool)
    (second : Prefix m → List Bool) :
    ((profile first).then (profile second)).control =
        controlSize (machine first) + controlSize (machine second) + 43 ∧
      ∀ k, ((profile first).then (profile second)).time.eval k =
        4 * k + 9 + 3 * (controlSize (machine first) * (k + 1)) := by
  refine ⟨rfl, fun k => ?_⟩
  simp only [MachineProfile.then, MachineProfile.reach, profile, eval_add, eval_mul, eval_comp,
    eval_X, eval_one, eval_C, eval_ofNat]
  ring

/-- **Two table machines on one input are within the profile of the pair.** -/
theorem table_both_table {n m : ℕ} (first : Prefix n → List Bool)
    (second : Prefix m → List Bool) :
    ((profile first).both (profile second)).Admits (fun _ => 0)
      fun x _ => FoldProjectionMachine.frame (first (take n x)) (second (take m x)) :=
  (table_admitted first).both (table_admitted second)

end FiniteStageAdvance

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame
