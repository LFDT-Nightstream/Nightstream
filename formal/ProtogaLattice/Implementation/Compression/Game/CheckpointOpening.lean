import ProtogaLattice.Proofs.Compression.Game.OpeningKnowledge

/-! # Opening knowledge under a checkpoint coupling

SuperNeo #296, `FinalAkita.final_sound` and `Key30.Tower.extraction_le` at `68b0b0d`
(Apache-2.0, see `NOTICE`), charge an accepted extractor miss and a Module-SIS output
separately. Applying those bounds here requires a schedule-specific extractor and a reduction
from its reported breaks to valid Module-SIS solutions.
-/

namespace ProtogaLattice.Compression.Game

open scoped BigOperators

variable {α Real Certificate Break : Type}

noncomputable section

open Classical in
def chance {Ω : Type} [Fintype Ω] (event : Ω → Prop) : ℝ :=
  𝔼 ω, if event ω then 1 else 0

/-- A coupling of the real opening and the state-restoration game on a common oracle and
extractor tape. A certified decommitment reconstructs the same accepted result, including its
public statement. `law` is the ideal marginal for a single strategy and every event. -/
structure CheckpointOpening (ideal : Game α) (queries : ℕ)
    (Certificate Break : Type) where
  Tape : Type
  finite : Fintype Tape
  strategy : Strategy (Option α)
  actual : Tape → Option α
  recovered : Tape → Option α
  outcome : Tape → Option (Certificate ⊕ Break)
  certified : ∀ ω c, outcome ω = some (.inl c) → actual ω = recovered ω
  law : ∀ event, @chance Tape finite (fun ω => event (recovered ω)) =
    prob strategy (restore ideal queries []) event

namespace CheckpointOpening

variable {ideal : Game α} {queries : ℕ} (c : CheckpointOpening ideal queries Certificate Break)

attribute [local instance] CheckpointOpening.finite

def Miss (ω : c.Tape) : Prop := (c.actual ω).isSome ∧ c.outcome ω = none

def Collision (ω : c.Tape) : Prop := ∃ b : Break, c.outcome ω = some (.inr b)

theorem win_le (event : Option α → Prop) (reject : ¬ event none) :
    chance (fun ω => event (c.actual ω)) ≤ prob c.strategy (restore ideal queries []) event +
      (chance c.Miss + chance c.Collision) := by
  classical
  rw [← c.law event]
  unfold chance
  rw [← Finset.expect_add_distrib, ← Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro ω _
  by_cases won : event (c.actual ω)
  · have accepted : (c.actual ω).isSome := by
      cases h : c.actual ω with
      | none => exact (reject (h ▸ won)).elim
      | some => rfl
    cases h : c.outcome ω with
    | none => simp [won, Miss, accepted, h, Collision]; positivity
    | some v =>
      cases v with
      | inl cert =>
        have eq := c.certified ω cert h
        simp [won, ← eq, Miss, Collision, h]
      | inr b => simp [won, Miss, Collision, h]; positivity
  · simp only [won, ite_false]
    positivity

end CheckpointOpening

/-- Given a checkpoint coupling for each prover, only accepted misses and returned collisions
contribute to the opening knowledge error. `Break` is an abstract outcome type. A caller using
a Module-SIS hardness bound for `collision` must show its reported outputs solve that instance. -/
theorem OpeningKnowledge.of_checkpoint
    {ideal : Game α} {queries : ℕ} {winsOf : Real → ℝ} {event : Option α → Prop}
    {εMiss εBreak : ℝ}
    (couple : Real → CheckpointOpening ideal queries Certificate Break)
    (reject : ¬ event none)
    (realLaw : ∀ real, winsOf real =
      @chance _ (couple real).finite (fun ω => event ((couple real).actual ω)))
    (miss : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ εMiss)
    (collision : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ εBreak) :
    OpeningKnowledge ideal winsOf event queries (εMiss + εBreak) := by
  intro real
  refine ⟨(couple real).strategy, ?_⟩
  rw [realLaw]
  exact ((couple real).win_le event reject).trans
    (add_le_add_right (add_le_add (miss real) (collision real)) _)

end
end ProtogaLattice.Compression.Game
