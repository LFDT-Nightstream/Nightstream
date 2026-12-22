import tests.Research.TwoAccumulator.Walk

/-! # SuperNeo's two-slot schedule and refresh of the refresh slot -/

namespace ProtogaLattice.Research.TwoAccumulator

inductive CircuitKind
  | light
  | refresh
  deriving DecidableEq, Repr

structure Slots (α : Type) where
  light : α
  refresh : α
  deriving DecidableEq, Repr

variable {α : Type}

def Slots.get (s : Slots α) : CircuitKind → α
  | .light => s.light
  | .refresh => s.refresh

def Slots.replace (s : Slots α) (selected : CircuitKind) (value : α) : Slots α :=
  match selected with
  | .light => { s with light := value }
  | .refresh => { s with refresh := value }

theorem Slots.selected (s : Slots α) (which : CircuitKind) (value : α) :
    (s.replace which value).get which = value := by
  cases which <;> rfl

theorem Slots.inactive (s : Slots α) (which other : CircuitKind) (value : α) (hne : other ≠ which) :
    (s.replace which value).get other = s.get other := by
  cases which <;> cases other <;> simp_all [replace, get]

structure Schedule where
  previous : CircuitKind
  depths : Slots ℕ
  deriving DecidableEq, Repr

def base : Schedule := ⟨.light, ⟨0, 0⟩⟩

def Schedule.activeDepth (s : Schedule) := s.depths.get s.previous

def Schedule.kind (s : Schedule) (cap : ℕ) : CircuitKind :=
  if s.activeDepth < cap then .light else .refresh

-- SuperNeo-deprecated 96fddfbc, SPEC.md Algorithms 3 and 5.
def Schedule.advance (s : Schedule) (cap : ℕ) : Schedule :=
  let current := s.kind cap
  let depth := match current with
    | .light => s.activeDepth + 1
    | .refresh => 0
  ⟨current, s.depths.replace s.previous depth⟩

def Schedule.within (s : Schedule) (cap : ℕ) : Prop :=
  ∀ slot, s.depths.get slot ≤ cap

theorem Schedule.unchanged (s : Schedule) (cap : ℕ) (other : CircuitKind)
    (inactive : other ≠ s.previous) :
    (s.advance cap).depths.get other = s.depths.get other :=
  Slots.inactive _ _ _ _ inactive

theorem Schedule.bounded (s : Schedule) (cap : ℕ) (h : s.within cap) :
    (s.advance cap).within cap := by
  intro slot
  by_cases selected : slot = s.previous
  · subst slot
    by_cases small : s.activeDepth < cap
    · simpa only [advance, Slots.selected, kind, small, ↓reduceIte] using Nat.succ_le_of_lt small
    · simp [advance, Slots.selected, kind, small]
  · rw [s.unchanged cap slot selected]
    exact h slot

theorem Schedule.self_refresh (s : Schedule) (cap : ℕ) (selected : s.previous = .refresh)
    (full : s.depths.refresh = cap) :
    s.advance cap = ⟨.refresh, ⟨s.depths.light, 0⟩⟩ := by
  simp [advance, kind, activeDepth, selected, Slots.get, full, Slots.replace]

def afterFolds (cap : ℕ) : ℕ → Schedule
  | 0 => base
  | n + 1 => (afterFolds cap n).advance cap

theorem all_depths_bounded (cap n : ℕ) : (afterFolds cap n).within cap := by
  induction n with
  | zero => intro slot; cases slot <;> exact Nat.zero_le _
  | succ n ih => exact Schedule.bounded _ cap ih

def restore (current : Slots α) (answer : CircuitKind × α) : Slots α :=
  current.replace answer.1 answer.2

theorem restore_selected (prior : Slots α) (slot : CircuitKind) (updated : α) :
    restore (prior.replace slot updated) (slot, prior.get slot) = prior := by
  cases slot <;> rfl

theorem reconstruction_budget {View : Type} (read : View → Slots α → (CircuitKind × α) × ℕ)
    (view : View) (n lightCost refreshCost : ℕ) (last : Slots α)
    (priced : ∀ s, (read view s).2 ≤
      match (read view s).1.1 with
      | .light => lightCost
      | .refresh => refreshCost) :
    (LocalWalk.scan restore read view n last).2 ≤ n * max lightCost refreshCost := by
  apply LocalWalk.time
  intro i _
  specialize priced (LocalWalk.atStep restore read view last i)
  exact priced.trans (by split <;> simp)

end ProtogaLattice.Research.TwoAccumulator
