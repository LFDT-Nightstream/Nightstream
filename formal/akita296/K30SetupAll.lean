import K30ScheduleAll
import K30CostV27
import K30CostV28
import K30OpeningV29W28
import K30OpeningV29W29
import K30OpeningV30W29
import K30OpeningV30W30
import K30ReportKey

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 2000000

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open K30Schedule (Registered)
open Fresh24.W24 (Located)

noncomputable section

private def selected : Registered → Schedule
  | .v27 => V27.schedule
  | .v28 => V28.schedule
  | .v29w28 => V29W28.schedule
  | .v29w29 => V29W29.schedule
  | .v30w29 => V30W29.schedule
  | .v30w30 => V30W30.schedule

def view (r : Registered) : Schedule :=
  { selected r with root := r.root, offload := r.level₁ }

def stages : Registered → ℕ
  | .v27 | .v28 => 587
  | .v29w28 | .v29w29 => 570
  | .v30w29 => 611
  | .v30w30 => 635

def loss (r : Registered) (E : Type) [Fintype E] : ℝ :=
  match r with
  | .v27 => V27.loss E
  | .v28 => V28.loss E
  | .v29w28 => V29W28.loss E
  | .v29w29 => V29W29.loss E
  | .v30w29 => V30W29.loss E
  | .v30w30 => V30W30.loss E

abbrev Supply := Fin (2 ^ 24) → Zq
abbrev Coord := Fin 2048

variable (r : Registered)

theorem key_shape : ((view r).root.shape 0) = Shape.key30 := by cases r <;> rfl
theorem key_fold : ((view r).root.fold 0) = Descriptor.key30 := by cases r <;> rfl

theorem widths (g : Fin 3) :
    ((view r).root.shape g).blocks * ((view r).root.shape g).blockLength *
      ((view r).root.shape g).innerDegree = 2 ^ ![30, r.wVars, r.vVars] g :=
  (r.widths g).1

theorem stages_le : stages r ≤ 635 := by cases r <;> decide
theorem loops_le : r.loops ≤ 4094 := r.ceilings.1.trans (by decide)
theorem tree_le : r.tree ≤ 3758027792449536 := r.ceilings.2

theorem loss_le (E : Type) [Field E] [Fintype E] [Algebra Zq E] [Degree2 E] :
    loss r E ≤ 1 / 2 ^ 110 := by
  cases r
  · exact V27.loss_le E
  · exact V28.loss_le E
  · exact V29W28.loss_le E
  · exact V29W29.loss_le E
  · exact V30W29.loss_le E
  · exact V30W30.loss_le E

theorem setup_le : 2 ^ r.setupVars ≤ 2 ^ 24 := by cases r <;> decide

theorem occurrences : (view r).views.length = 54 := by cases r <;> decide

theorem fits : ∀ i ∈ (view r).views, i.size ≤ 2 ^ r.setupVars := by
  cases r
  · exact V27.fits.1
  · exact V28.fits.1
  · exact V29W28.fits.1
  · exact V29W29.fits.1
  · exact V30W29.fits.1
  · exact V30W30.fits.1

variable (s : Supply)

/-- Akita (35) and bee78ec, akita-cpu-backend/src/setup/setup_prefix.rs,
setup_prefix_extraction_preserves_actual_tail. The commitment includes all
coefficients of the power-of-two prefix even beyond the last used view. -/
def supply : Fin (2 ^ r.setupVars) → Zq := fun i => s (Fin.castLE (setup_le r) i)

theorem same_view (i : Setup.Instance) (mem : i ∈ (view r).views) :
    Setup.view i (supply r s) = Setup.view i s := by
  ext row col
  refine ext_coeff fun lane valid => ?_
  have inside := (i.index_lt row col valid).trans_le (fits r i mem)
  rw [Setup.view, Matrix.of_apply, coeff_ofCoeffs _ valid, dite_eq_left inside,
    Setup.view, Matrix.of_apply, coeff_ofCoeffs _ valid, dite_eq_left (inside.trans_le (setup_le r))]
  rfl

def full (z : Located (supply r s) (view r).views) : Located s (view r).views := by
  refine ⟨z.1, ?_⟩
  unfold Fresh24.W24.Solution
  rw [← same_view r s _ (List.get_mem _ z.1)]
  exact z.2

def report (z : (view r).Break (supply r s)) : Option (Located s (view r).views) :=
  ((view r).report (supply r s) z).map (full r s)

theorem report_iff (z : (view r).Break (supply r s)) :
    (report r s z).isSome ↔ (view r).Held (supply r s) z := by
  rw [report, Option.isSome_map]
  exact (view r).report_iff _ z

end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.key_shape
#audit_axioms ProtogaLattice.Akita.K30.key_fold
#audit_axioms ProtogaLattice.Akita.K30.widths
#audit_axioms ProtogaLattice.Akita.K30.stages_le
#audit_axioms ProtogaLattice.Akita.K30.loops_le
#audit_axioms ProtogaLattice.Akita.K30.tree_le
#audit_axioms ProtogaLattice.Akita.K30.loss_le
#audit_axioms ProtogaLattice.Akita.K30.setup_le
#audit_axioms ProtogaLattice.Akita.K30.occurrences
#audit_axioms ProtogaLattice.Akita.K30.fits
#audit_axioms ProtogaLattice.Akita.K30.same_view
#audit_axioms ProtogaLattice.Akita.K30.full
#audit_axioms ProtogaLattice.Akita.K30.report_iff
