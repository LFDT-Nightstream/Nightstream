import ProtogaLattice.Spec.Folding.TwoSlot.SchedulePending
import ProtogaLattice.Spec.IVC.Scheme.TwoSlotHonestLog
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlot

/-!
# A refresh fold certifies exactly `cap + 1` pending instances

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 1 (the pending set) and
section 7 (variant R).

The pending count of a kind is the depth of that kind's slot, at every cap and after every
number of folds: a light fold adds one to both and a refresh fold sets both to zero. A refresh
fold is selected exactly when the depth of the slot it folds into is the cap, so with the
instance it folds it certifies `cap + 1` instances, the first refresh and the refresh of the
refresh slot included. The count is the same for both kinds and needs no padding.

* `pendingCount_eq_depth`: **the pending count of a kind is its slot's depth.**
* `pendingCount_le`: no kind has more than `cap` pending instances between folds.
* `pending_at_refresh`, `pending_at_refresh_step`: **at every refresh fold the refreshed kind
  has `cap` pending instances before the fold, so the fold certifies `cap + 1`**, stated for the
  schedule's kind and for `stepKind`.
* `pending_at_light`: a light fold finds fewer than `cap` pending instances of its kind.
* `length_pendingFrom`, `length_pendingAfter`: the pending lists have the pending counts'
  lengths.
* `length_of_mem_certifiedAfter`: **every certified list has `cap + 1` members.**
* `pendingFrom_append`, `certifiedFrom_append`: the lists after more folds.
-/

namespace ProtogaLattice.Protocols.TwoSlot

/-- **The pending count of a kind is the depth of its slot**, at every cap and after every
number of folds. -/
theorem pendingCount_eq_depth (cap : ℕ) :
    ∀ (n : ℕ) (kind : CircuitKind), pendingCount cap n kind = (afterFolds cap n).depths.get kind
  | 0, kind => by cases kind <;> rfl
  | n + 1, kind => by
    have ih := pendingCount_eq_depth cap n
    simp only [pendingCount, Schedule.pendingNext, afterFolds]
    by_cases hk : kind = (afterFolds cap n).previous
    · subst hk
      rw [Function.update_self]
      cases hkind : (afterFolds cap n).kind cap
      · show pendingCount cap n _ + 1 = ((afterFolds cap n).advance cap).depths.get _
        rw [Schedule.advance_light hkind, ih]
        rfl
      · show 0 = ((afterFolds cap n).advance cap).depths.get _
        rw [Schedule.advance_refresh hkind]
    · rw [Function.update_of_ne hk, ih, Schedule.unchanged _ _ _ hk]

/-- No kind has more than `cap` pending instances between two folds. -/
theorem pendingCount_le (cap n : ℕ) (kind : CircuitKind) : pendingCount cap n kind ≤ cap := by
  rw [pendingCount_eq_depth]
  exact all_depths_bounded cap n kind

/-- **A refresh fold certifies `cap + 1` instances.** When the fold after `n` folds is a refresh
fold, the kind it refreshes has exactly `cap` pending instances, and the fold adds the instance
it folds. -/
theorem pending_at_refresh (cap n : ℕ) (h : (afterFolds cap n).kind cap = .refresh) :
    pendingCount cap n (afterFolds cap n).previous + 1 = cap + 1 := by
  rw [pendingCount_eq_depth]
  have hle : (afterFolds cap n).activeDepth ≤ cap := all_depths_bounded cap n _
  have hge := (Schedule.kind_refresh_iff _ cap).mp h
  have : (afterFolds cap n).depths.get (afterFolds cap n).previous = cap :=
    Nat.le_antisymm hle hge
  rw [this]

/-- A light fold finds fewer than `cap` pending instances of the kind it folds. -/
theorem pending_at_light (cap n : ℕ) (h : (afterFolds cap n).kind cap = .light) :
    pendingCount cap n (afterFolds cap n).previous < cap := by
  rw [pendingCount_eq_depth]
  exact (Schedule.kind_light_iff _ cap).mp h

/-- **At every refresh step the refreshed kind has `cap + 1` pending instances**: when step
`n + 1` runs the refresh circuit, the kind of step `n`'s circuit has `cap` pending instances
after `n` folds, and step `n + 1` certifies them with the instance it folds. -/
theorem pending_at_refresh_step (cap n : ℕ) (h : stepKind cap (n + 1) = .refresh) :
    pendingCount cap n (afterFolds cap n).previous + 1 = cap + 1 :=
  pending_at_refresh cap n h

/-- The kind that fold `n + 1` folds is the kind of step `n`'s circuit. -/
theorem previous_afterFolds (cap : ℕ) : ∀ n, (afterFolds cap n).previous = stepKind cap n
  | 0 => rfl
  | _ + 1 => rfl

variable {α : Type}

theorem Schedule.length_pendingStep (s : Schedule) (cap : ℕ) (p : CircuitKind → List α) (u : α)
    (kind : CircuitKind) :
    (s.pendingStep cap p u kind).length = s.pendingNext cap (fun k => (p k).length) kind := by
  unfold Schedule.pendingStep Schedule.pendingNext
  by_cases hk : kind = s.previous
  · subst hk
    rw [Function.update_self, Function.update_self]
    cases s.kind cap <;> simp
  · rw [Function.update_of_ne hk, Function.update_of_ne hk]

/-- The pending lists after more folds are the pending lists of those folds from where the
first ones end. -/
theorem pendingFrom_append (cap : ℕ) :
    ∀ (us vs : List α) (s : Schedule) (p : CircuitKind → List α),
      pendingFrom cap s p (us ++ vs) =
        pendingFrom cap (us.foldl (fun s _ => s.advance cap) s) (pendingFrom cap s p us) vs
  | [], _, _, _ => rfl
  | _ :: us, vs, _, _ => pendingFrom_append cap us vs _ _

/-- The certified lists after more folds are those of the first folds, then those of the others
from where the first ones end. -/
theorem certifiedFrom_append (cap : ℕ) :
    ∀ (us vs : List α) (s : Schedule) (p : CircuitKind → List α),
      certifiedFrom cap s p (us ++ vs) = certifiedFrom cap s p us ++
        certifiedFrom cap (us.foldl (fun s _ => s.advance cap) s) (pendingFrom cap s p us) vs
  | [], _, _, _ => rfl
  | u :: us, vs, s, p => by
    simp only [List.cons_append, certifiedFrom, pendingFrom, List.foldl_cons,
      certifiedFrom_append cap us vs, List.append_assoc]

theorem foldl_advance (cap : ℕ) (us : List α) (n : ℕ) :
    us.foldl (fun s _ => s.advance cap) (afterFolds cap n) = afterFolds cap (n + us.length) := by
  induction us generalizing n with
  | nil => rfl
  | cons u us ih =>
    rw [List.foldl_cons, List.length_cons, ← Nat.add_assoc, Nat.add_right_comm]
    exact ih (n + 1)

/-- From the schedule after `n` folds and lists with the pending counts' lengths, the pending
lists after the folds of `us` have the lengths of the pending counts after `n + |us|` folds. -/
theorem length_pendingFrom (cap : ℕ) :
    ∀ (us : List α) (n : ℕ) (p : CircuitKind → List α),
      (∀ kind, (p kind).length = pendingCount cap n kind) →
      ∀ kind, (pendingFrom cap (afterFolds cap n) p us kind).length =
        pendingCount cap (n + us.length) kind
  | [], _, _, h, kind => h kind
  | u :: us, n, p, h, kind => by
    rw [pendingFrom, List.length_cons, ← Nat.add_assoc, Nat.add_right_comm]
    refine length_pendingFrom cap us (n + 1) _ (fun k => ?_) kind
    rw [Schedule.length_pendingStep, pendingCount]
    congr 1
    exact funext h

/-- **The pending list of a kind after the folds of `us` has the pending count's length**, the
depth of that kind's slot. -/
theorem length_pendingAfter (cap : ℕ) (us : List α) (kind : CircuitKind) :
    (pendingAfter cap us kind).length = pendingCount cap us.length kind := by
  have h := length_pendingFrom cap us 0 (fun _ => []) (fun _ => rfl) kind
  rwa [Nat.zero_add] at h

theorem length_of_mem_certifiedFrom (cap : ℕ) :
    ∀ (us : List α) (n : ℕ) (p : CircuitKind → List α),
      (∀ kind, (p kind).length = pendingCount cap n kind) →
      ∀ e ∈ certifiedFrom cap (afterFolds cap n) p us, e.2.length = cap + 1
  | [], _, _, _, e, he => by simp [certifiedFrom] at he
  | u :: us, n, p, h, e, he => by
    rw [certifiedFrom, List.mem_append] at he
    rcases he with he | he
    · cases hkind : (afterFolds cap n).kind cap with
      | light => simp [hkind] at he
      | refresh =>
        simp only [hkind, List.mem_singleton] at he
        subst he
        rw [List.length_append, h, List.length_singleton]
        exact pending_at_refresh cap n hkind
    · refine length_of_mem_certifiedFrom cap us (n + 1) _ (fun k => ?_) e he
      rw [Schedule.length_pendingStep, pendingCount]
      congr 1
      exact funext h

/-- **Every list that a refresh fold certifies has exactly `cap + 1` members**, for both kinds,
at every cap and at every refresh fold of the run, the first included. -/
theorem length_of_mem_certifiedAfter (cap : ℕ) (us : List α) {e : CircuitKind × List α}
    (he : e ∈ certifiedAfter cap us) : e.2.length = cap + 1 :=
  length_of_mem_certifiedFrom cap us 0 (fun _ => []) (fun _ => rfl) e he

end ProtogaLattice.Protocols.TwoSlot
