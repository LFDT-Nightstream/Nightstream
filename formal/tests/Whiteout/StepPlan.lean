import tests.Whiteout.StepRange
import tests.Whiteout.StepMass
import tests.Whiteout.StepEnvelope

/-! # The exact normalized plan for all sixty-four create rotations -/

namespace Whiteout.StepPlan
open Whiteout.Privacy Whiteout.Sampler
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepSpin,`StepFactor,`StepMass,`StepEnvelope,`LawNonce,
      `LawTransport,`CoinRows,`CoinTransport] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def axis (t : Ticket) := OracleLabel.residue t.2.2
private def density (t : Ticket) (j : ℕ) := mass (offsets (axis t) j)
private def goal (t : Ticket) := density t 64

private def stage (w : Witness) (t : Ticket) (j : Index) : Stage Space LineKey :=
  let r := axis t
  let v := rot (Witness.s w) j
  ⟨chart v j 0, chart v j (r j).val, r j, fun _ => curvature v,
    fun l => slopeAt v l.2, factor (offsets r j.val) j,
    denom (offsets r j.val), denom (offsets r (j.val+1))⟩

private theorem denom_step (r : Index → Fin 4) (j : Index) :
    denom (offsets r (j.val+1)) * theta 0 =
    denom (offsets r j.val) * theta (r j).val := by
  have pass {a b c d : ℝ} (eq : a*c = b*d) (k : ℝ) : a*k*c = b*k*d := by
    rw [mul_right_comm,eq,mul_right_comm]
  delta denom
  exact pass (denominator r j) _

private theorem along (v : Payloads) (j : Index) (r d : Lifts)
    (same : ∀ i, i ≠ j → r i = d i) (l : LineKey) (i : ℤ) :
    mass r ((chart v j (r j)).symm (l,i)) =
      factor d j l * weight (curvature v) (slopeAt v l.2) (r j) i / denom r :=
  congrArg (fun x => x / denom r) (split v j r d same l i)

private theorem valid (w : Witness) (t : Ticket) (j : Index) :
    (stage w t j).Valid (density t j.val) (density t (j.val+1)) := by
  let v := rot (Witness.s w) j
  let r := axis t
  obtain ⟨lo,hi⟩ := bounds v (allowed w j)
  have pos (x : ℝ) : 0 < theta x := (envelope (κ := 1/16) le_rfl (by norm_num) 0 x).1
  refine Stage.Valid.mk ⟨denom_pos _,denom_pos _⟩ ⟨pos _,pos _⟩ (dummy (r j))
    (denom_step r j) (fun _ => le_trans (by norm_num) lo)
    (fun l => ⟨(envelope lo hi (slopeAt v l.2) 0).1,(envelope lo hi _ _).1⟩)
    (fun l => (envelope lo hi (slopeAt v l.2) (r j).val).2) ?_ ?_
  · intro l i
    have e := along v j (offsets r j.val) (offsets r j.val) (fun _ _ => rfl) l i
    rw [offset_before,Int.cast_zero] at e
    exact e
  · intro l i
    have e := along v j (offsets r (j.val+1)) (offsets r j.val)
      (fun a => away r j a) l i
    rw [offset_after,Int.cast_natCast] at e
    exact e

private def idx (n : ℕ) : Index := ⟨n%64,Nat.mod_lt _ (by decide)⟩

private def plan (w : Witness) : Plan LineKey (fun _ => 64) goal :=
  Plan.mk (fun t n => stage w t (idx n)) density
    (fun t n h => by
      have eq : (idx n).val = n := Nat.mod_eq_of_lt h
      have e := valid w t (idx n)
      rw [eq] at e
      exact e) (fun _ => rfl)

private def data (w : Witness) : Data (plan w) :=
  Data.mk (fun _ => place) (fun t f hf hl => by
    change _ = value (density t 0) f
    delta density
    rw [start_zero]
    exact placed f hf hl)
    (fun _ n _ x => inputs (rot (Witness.s w) (idx n)) (idx n) (allowed w (idx n)) x)

private theorem normalized (t : Ticket) :
    (∀ x, 0 ≤ goal t x) ∧ ∑' x, goal t x = 1 :=
  normal (offsets (axis t) 64)

end
end Whiteout.StepPlan
