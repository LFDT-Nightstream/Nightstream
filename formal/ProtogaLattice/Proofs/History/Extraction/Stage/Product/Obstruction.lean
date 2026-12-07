import ProtogaLattice.Proofs.History.Extraction.Adaptive.OutputSupport

/-!
# Canonical stage tape encodings and the cost of parent projection
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct

open Protocols.IVC

def oneWord (w : List Bool) : Encoding Unit where
  encode _ := w
  decode bs := if bs=w then some () else none
  canonical bs u := by
    cases u
    by_cases h : bs=w
    · simp [h]
    · simp [h,Ne.symm h]

def shortPair : Encoding (Unit × Bool) where
  encode p := if p.2 then [true] else []
  decode
    | [] => some ((),false)
    | [true] => some ((),true)
    | _ => none
  canonical bs p := by
    rcases p with ⟨⟨⟩,b⟩
    cases bs with
    | nil => cases b <;> simp
    | cons x xs =>
      cases xs with
      | nil => cases x <;> cases b <;> simp
      | cons y ys => cases x <;> cases b <;> simp

theorem different : (Unit × Bool) ≠ Unit := by
  intro h
  have card := Fintype.card_congr (Equiv.cast h)
  simp at card

noncomputable def separated {T : Types} (base : StageWire T) (w : List Bool) : StageWire T := by
  classical
  refine {base with tape := fun τ _ => ?_}
  by_cases hu : τ = Unit
  · exact hu.symm ▸ oneWord w
  by_cases hp : τ = (Unit × Bool)
  · exact hp.symm ▸ shortPair
  exact base.tape τ

theorem unit_bytes {T : Types} (base : StageWire T) (w : List Bool) :
    ((separated base w).tape Unit).encode () = w := by
  classical
  simp only [separated,dite_true]
  rfl

theorem product_bytes {T : Types} (base : StageWire T) (w : List Bool) :
    ((separated base w).tape (Unit × Bool)).encode ((),false) = [] := by
  classical
  simp only [separated,dite_eq_right different,dite_true]
  rfl

/-- Canonical stage-tape codecs alone give no uniform budget for recovering the parent tape.
Even a two-value product can encode one pair as empty and its parent as an arbitrarily long word. -/
theorem projection_obstruction {T : Types} (base : StageWire T) (p : MachineProfile) :
    ∃ wire : StageWire T, ¬ realizes p (wire.tape (Unit × Bool)) (wire.tape Unit) Prod.fst := by
  let n := meanOutputBudget p 0
  let w := List.replicate (n+1) false
  refine ⟨separated base w,?_⟩
  rintro ⟨run,cost,correct⟩
  have eq := correct ((),false)
  change run (((separated base w).tape (Unit × Bool)).encode ((),false)) Fin.elim0 =
    ((separated base w).tape Unit).encode () at eq
  rw [product_bytes,unit_bytes] at eq
  have total := output_sum_le cost []
  have one := Finset.single_le_sum (f:=fun t => (run [] t).length) (fun _ _ => Nat.zero_le _)
    (Finset.mem_univ (Fin.elim0 : Fin 0 → Bool))
  have bound := one.trans total
  rw [eq] at bound
  change w.length ≤ n * 2^0 at bound
  simp [w] at bound

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StageProduct
