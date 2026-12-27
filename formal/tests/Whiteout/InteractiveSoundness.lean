import tests.Whiteout.InteractiveCreate

/-! # Soundness of the ideal interactive create game -/

namespace Whiteout.Interactive

open ProtogaLattice.Compression ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Protocols.IVC
open ProtogaLattice.Exec.Circuit ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "E" => Fq2 Q 2

noncomputable section

variable {draws : ℕ} (r : Joint.Registered draws) (shape : CreateProfile r.batches r.profile.wVars)

def game : Game Attempt := run shape r.split.group r.weights

def good (a : Attempt) : Prop :=
  RegisteredGood r shape a.draws (RegisteredLanes.embedTable a.W) a.values

def accepts (a : Attempt) : Prop :=
  Satisfied (registeredInputs r shape a.draws) (RegisteredLanes.embedTable a.W) a.pads a.wire

def failure (a : Attempt) : Prop :=
  accepts r shape a ∧ (¬r.Extracted a.W ∨ (r.FalseClaim ∧ ¬r.Collision a.W))

theorem budget : Budget (game r shape) 422 :=
  run_budget shape r.split.group r.weights r.batchDegree r.degree

theorem avoids : (game r shape).Avoids (good r shape) :=
  (run_safe shape r.split.group r.weights (publicTable r)).avoids

theorem good_bound (s : Strategy Attempt) :
    prob s (game r shape) (fun a => ¬good r shape a) ≤ error 422 :=
  prob_not_le s _ _ _ (avoids r shape) (budget r shape).cost

theorem failure_bad (lanes : PrivateLanes r) (a : Attempt) (failed : failure r shape a) :
    ¬good r shape a := by
  intro ok
  have path := registered_path r shape a.draws (RegisteredLanes.embedTable a.W) a.values lanes ok
  rw [← a.decode_wire] at path
  obtain ⟨found, collision⟩ := registered_execution r a.W _ _ _ failed.1 path
  exact failed.2.elim (fun h => h found) (fun h => h.2 (collision h.1))

theorem extraction_bound (lanes : PrivateLanes r) (s : Strategy Attempt) :
    prob s (game r shape) (failure r shape) ≤ error 422 :=
  (prob_mono s _ (failure_bad r shape lanes)).trans (good_bound r shape s)

theorem false_accept (lanes : PrivateLanes r) (s : Strategy Attempt) :
    prob s (game r shape) (fun a => accepts r shape a ∧ r.FalseClaim ∧ ¬r.Collision a.W) ≤
      error 422 :=
  (prob_mono s _ fun _ h => ⟨h.1, Or.inr h.2⟩).trans (extraction_bound r shape lanes s)

def restoredFailure (output : Option Attempt) : Prop :=
  ∃ a, output = some a ∧ failure r shape a

theorem restored_bound (lanes : PrivateLanes r) (s : Strategy (Option Attempt)) (queries : ℕ) :
    prob s (restore (game r shape) queries []) (restoredFailure r shape) ≤
      queries * error 23 := by
  refine (prob_mono s _ ?_).trans (restore_sound _ s _ _ (avoids r shape)
    (budget r shape).node (error_nonneg 23) queries)
  rintro _ ⟨a, rfl, h⟩ chosen
  exact failure_bad r shape lanes a h (chosen a rfl)

theorem checkpoint {queries : ℕ} {Certificate Break : Type}
    (lanes : PrivateLanes r) (c : CheckpointOpening (game r shape) queries Certificate Break)
    (opening : ∀ ω a cert, c.actual ω = some a → c.outcome ω = some (.inl cert) →
      accepts r shape a) :
    @chance _ c.finite (fun ω => (c.actual ω).isSome ∧ r.FalseClaim) ≤
      queries * error 23 + (@chance _ c.finite c.Miss + @chance _ c.finite c.Collision) +
      @chance _ c.finite (fun ω => ∃ a, c.actual ω = some a ∧ r.Collision a.W) := by
  let _ := c.finite
  let restored := fun ω => restoredFailure r shape (c.recovered ω)
  let missing := fun ω => c.Miss ω ∨ c.Collision ω
  have hr : chance restored ≤ queries * error 23 := by
    rw [c.law (restoredFailure r shape)]
    exact restored_bound r shape lanes c.strategy queries
  have hm : chance missing ≤ chance c.Miss + chance c.Collision :=
    Chain.chance_union _ _ _ fun _ h => h
  have combined : chance (fun ω => restored ω ∨ missing ω) ≤
      queries * error 23 + (chance c.Miss + chance c.Collision) :=
    (Chain.chance_union _ restored missing fun _ h => h).trans (add_le_add hr hm)
  refine (Chain.chance_union _ _ _ ?_).trans (add_le_add_left combined _)
  rintro ω ⟨someResult, bad⟩
  obtain ⟨a, ha⟩ := Option.isSome_iff_exists.mp someResult
  by_cases collision : r.Collision a.W
  · exact Or.inr ⟨a, ha, collision⟩
  left
  cases outcome : c.outcome ω with
  | none => exact Or.inr (Or.inl ⟨someResult, outcome⟩)
  | some evidence =>
    cases evidence with
    | inl cert =>
      exact Or.inl ⟨a, (c.certified ω cert outcome).symm.trans ha,
        opening ω a cert ha outcome, Or.inr ⟨bad, collision⟩⟩
    | inr br => exact Or.inr (Or.inr ⟨br, outcome⟩)

theorem v1_errors : error 422 < (2 : ℝ) ^ (-119 : ℤ) ∧ error 23 < (2 : ℝ) ^ (-123 : ℤ) := by
  have card : (Fintype.card E : ℝ) = (Q : ℝ) ^ 2 := by
    have h : Fintype.card E = Q ^ 2 := by rw [Fq2.card]
    exact_mod_cast h
  have modulus : (Q : ℝ) = 2 ^ 64 - 59 := by norm_num [ProtogaLattice.Params.v1Modulus]
  unfold error
  rw [card, modulus]
  constructor <;> norm_num

end
end Whiteout.Interactive
