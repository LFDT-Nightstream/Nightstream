import ProtogaLattice.Implementation.Folding.TwoSlot.Step

/-! # Forward extraction from private mixed openings and separate public frames -/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Exec ProtogaLattice.Params

variable {m κ : ℕ}

structure Terminal (κ : ℕ) where
  schedule : Schedule
  light : Block κ
  refresh : Block κ
  deriving DecidableEq

def endpoint (A : Key κ m) (s : Cursor m) : Terminal κ :=
  ⟨s.schedule, commit A s.slots.light, commit A s.slots.refresh⟩

variable (A : Key κ m) (cap : ℕ) (last : Terminal κ)

inductive History : Cursor m → List (Frame κ) → List (Block m) → List (Block m) → Prop
  | done {s} (endpoints : endpoint A s = last) : History s [] [] []
  | more {s f out fresh fs os ws} (step : Step A cap s f out fresh)
      (rest : History (s.next cap out) fs os ws) :
      History s (f :: fs) (out :: os) (fresh :: ws)

def consume : Cursor m → List (Frame κ) → List (Block m) → List (Block m) →
    Option (List (Block m))
  | s, [], [], acc => if endpoint A s = last then some acc.reverse else none
  | s, f :: fs, out :: os, acc =>
    match read A cap s f out with
    | none => none
    | some fresh => consume (s.next cap out) fs os (fresh :: acc)
  | _, _, _, _ => none

def extract (fs : List (Frame κ)) (os : List (Block m)) :=
  consume A cap last (initial m) fs os []

theorem consume_sound (s : Cursor m) (fs : List (Frame κ)) (os acc result : List (Block m))
    (ok : consume A cap last s fs os acc = some result) :
    ∃ ws, History A cap last s fs os ws ∧ result = acc.reverse ++ ws := by
  induction fs generalizing s os acc with
  | nil =>
    cases os with
    | cons => simp [consume] at ok
    | nil =>
      rw [consume] at ok
      split at ok
      · rename_i done
        exact ⟨[], .done done, by simpa using (Option.some.inj ok).symm⟩
      · contradiction
  | cons f fs ih =>
    cases os with
    | nil => simp [consume] at ok
    | cons out os =>
      rw [consume] at ok
      cases h : read A cap s f out with
      | none => simp [h] at ok
      | some fresh =>
        rw [h] at ok
        obtain ⟨ws, hist, eq⟩ := ih (s.next cap out) os (fresh :: acc) ok
        exact ⟨fresh :: ws, .more ((read_iff ..).mp h) hist, by simpa using eq⟩

theorem consume_complete {s : Cursor m} {fs : List (Frame κ)} {os ws : List (Block m)}
    (hist : History A cap last s fs os ws) (acc : List (Block m)) :
    consume A cap last s fs os acc = some (acc.reverse ++ ws) := by
  induction hist generalizing acc with
  | done h => simp [consume, h]
  | more step _ ih => simp [consume, (read_iff ..).mpr step, ih]

theorem extract_iff (fs : List (Frame κ)) (os ws : List (Block m)) :
    extract A cap last fs os = some ws ↔ History A cap last (initial m) fs os ws := by
  constructor
  · intro h
    obtain ⟨ys, hist, hys⟩ := consume_sound A cap last _ fs os [] ws h
    simpa [hys] using hist
  · intro h
    exact consume_complete A cap last h []

theorem History.lengths {s : Cursor m} {fs : List (Frame κ)} {os ws : List (Block m)}
    (hist : History A cap last s fs os ws) : os.length = fs.length ∧ ws.length = fs.length := by
  induction hist with
  | done => simp
  | more _ _ ih => simpa using ih

theorem History.end_schedule {s : Cursor m} {fs : List (Frame κ)} {os ws : List (Block m)}
    (hist : History A cap last s fs os ws) (start : ℕ) (schedule : s.schedule = afterFolds cap start) :
    last.schedule = afterFolds cap (start + fs.length) := by
  induction hist generalizing start with
  | done endEq =>
    subst last
    exact schedule
  | more step _ ih =>
    rw [List.length_cons, ← Nat.add_assoc, Nat.add_right_comm]
    exact ih (start + 1) (by simp only [Cursor.next, schedule, afterFolds])

theorem accepted_depths (fs : List (Frame κ)) (os ws : List (Block m))
    (accepted : extract A cap last fs os = some ws) :
    last.schedule = afterFolds cap fs.length ∧ last.schedule.within cap := by
  have h := (extract_iff A cap last fs os ws).mp accepted
  have finalEq : last.schedule = afterFolds cap fs.length := by
    simpa using History.end_schedule A cap last h 0 rfl
  exact ⟨finalEq, finalEq.symm ▸ all_depths_bounded cap fs.length⟩

end ProtogaLattice.Exec.TwoSlot
