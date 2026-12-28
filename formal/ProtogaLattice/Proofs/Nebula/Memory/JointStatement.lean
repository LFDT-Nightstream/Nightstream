import ProtogaLattice.Proofs.Nebula.Memory.Unified

/-! # Bounded memory along a joint execution -/

namespace ProtogaLattice.Protocols.Memory.Unified

open ProtogaLattice.Protocols.IVC

variable {σ : Type} {p : Geometry} {app : Transition σ}

def Bounded (p : Geometry) (m : Machine) : Prop :=
  ∀ i < p.cells, (m.memory i).value < 2 ^ 32

theorem Run.bounded {s t : σ} {m n : Machine} {trace}
    (run : Run p app s m trace t n) (initial : Bounded p m) : Bounded p n := by
  induction run with
  | nil => exact initial
  | step _ access _ ih =>
    obtain ⟨eq, valid⟩ := accessAll_eq_some access
    apply ih
    rw [eq]
    exact replay_values (fun a ha => (valid a ha).2.2.1) initial

theorem StepFacts.bounded {w : Step σ} (h : StepFacts p app w) :
    Bounded p w.before := by
  intro i lt
  refine (h.ranges (0, i, (w.before.memory i).value) ?_).2.2
  apply Multiset.mem_add.mpr
  apply Or.inl
  apply Multiset.mem_coe.mpr
  apply List.mem_append.mpr
  exact Or.inl (List.mem_map.mpr ⟨i, List.mem_range.mpr lt, rfl⟩)

variable {T : Types} {S : Scheme T} {K : Type} [Field K]
  {commit : σ × Image p → T.State} {read : T.Witness → Step σ}

theorem RefinesStep.bounded (refines : RefinesStep S commit read K app) {z : T.State}
    {ws : List T.Witness} (valid : S.ValidRun z ws) {w : T.Witness} (hw : w ∈ ws) :
    Bounded p (read w).before := by
  induction ws generalizing z with
  | nil => contradiction
  | cons a as ih =>
    rcases List.mem_cons.mp hw with rfl | rest
    · exact (refines.holds z w valid.1).toStepFacts.bounded
    · exact ih valid.2 rest

end ProtogaLattice.Protocols.Memory.Unified
