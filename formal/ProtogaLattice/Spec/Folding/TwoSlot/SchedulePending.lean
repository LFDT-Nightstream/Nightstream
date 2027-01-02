import ProtogaLattice.Spec.Folding.TwoSlot.Schedule

/-!
# The pending fresh instances of each kind under the two-slot schedule

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 1 (the pending set) and
section 7 (variant R). Specification only.

In variant R a fold puts the fresh instance it folds on the pending list of that instance's
kind, which is the schedule's `previous`. A refresh fold then certifies the whole list of that
kind, the instance it has just put there included, and empties it. The other kind's list does
not change.

* `Schedule.pendingNext`, `pendingCount`: the number of pending instances of each kind after a
  fold and after `n` folds from the base step.
* `Schedule.pendingStep`, `pendingFrom`, `pendingAfter`: the pending lists themselves, after one
  fold and after the folds of a list of fresh instances in order.
* `certifiedFrom`, `certifiedAfter`: the lists that the refresh folds certify, in order, each
  with its kind.
-/

namespace ProtogaLattice.Protocols.TwoSlot

/-- The pending counts after the fold that the schedule `s` selects: a light fold adds one to
the count of the kind `s.previous`, and a refresh fold sets it to zero. -/
def Schedule.pendingNext (s : Schedule) (cap : ℕ) (p : CircuitKind → ℕ) : CircuitKind → ℕ :=
  Function.update p s.previous
    (match s.kind cap with
      | .light => p s.previous + 1
      | .refresh => 0)

/-- **The number of pending fresh instances of each kind after `n` folds** from the base step:
none after no fold, and afterwards by `Schedule.pendingNext` along the schedule. -/
def pendingCount (cap : ℕ) : ℕ → CircuitKind → ℕ
  | 0 => fun _ => 0
  | n + 1 => (afterFolds cap n).pendingNext cap (pendingCount cap n)

variable {α : Type}

/-- The pending lists after the fold of the fresh instance `u` that the schedule `s` selects: a
light fold appends `u` to the list of the kind `s.previous`, and a refresh fold empties it. -/
def Schedule.pendingStep (s : Schedule) (cap : ℕ) (p : CircuitKind → List α) (u : α) :
    CircuitKind → List α :=
  Function.update p s.previous
    (match s.kind cap with
      | .light => p s.previous ++ [u]
      | .refresh => [])

/-- The pending lists after the folds of the fresh instances `us` in order, from the schedule
`s` and the lists `p`. -/
def pendingFrom (cap : ℕ) : Schedule → (CircuitKind → List α) → List α → CircuitKind → List α
  | _, p, [] => p
  | s, p, u :: us => pendingFrom cap (s.advance cap) (s.pendingStep cap p u) us

/-- **The pending lists after the folds of the fresh instances `us`** in order from the base
step. -/
def pendingAfter (cap : ℕ) (us : List α) : CircuitKind → List α :=
  pendingFrom cap base (fun _ => []) us

/-- The lists that the refresh folds certify along the folds of `us` from the schedule `s` and
the pending lists `p`, in order, each with its kind: at a refresh fold of `u`, the pending list
of the kind `s.previous` with `u` appended. -/
def certifiedFrom (cap : ℕ) :
    Schedule → (CircuitKind → List α) → List α → List (CircuitKind × List α)
  | _, _, [] => []
  | s, p, u :: us =>
    (match s.kind cap with
      | .light => []
      | .refresh => [(s.previous, p s.previous ++ [u])]) ++
      certifiedFrom cap (s.advance cap) (s.pendingStep cap p u) us

/-- **The lists that the refresh folds certify along the folds of `us`** from the base step. -/
def certifiedAfter (cap : ℕ) (us : List α) : List (CircuitKind × List α) :=
  certifiedFrom cap base (fun _ => []) us

end ProtogaLattice.Protocols.TwoSlot
