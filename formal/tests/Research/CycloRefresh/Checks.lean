import tests.Research.CycloRefresh.Budget
import tests.Research.CycloRefresh.Scan
import tests.Research.CycloRefresh.RoundTrip

/-! # Replay cutoffs, missing alternatives and a 209-step counter example -/

namespace ProtogaLattice.Research.CycloRefresh.Checks
open ProtogaLattice.Protocols.IVC

example : Replay.scan (· == 3) id 0 3 = (none, 3) := by decide
example : Replay.scan (· == 3) id 0 4 = (some 3, 4) := by decide
example : Replay.scan (· == 3) id 0 100 = (some 3, 4) := by decide

example : Replay.table (fun i x : ℕ => x == i) id (fun _ => 9) [1, 3] 5 =
    (Function.update (Function.update (fun _ => 9) 3 9) 1 1, 5) := by rfl

example : Replay.table (fun i x : ℕ => x == i) id (fun _ => 9) [1, 3] 6 =
    (Function.update (Function.update (fun _ => 9) 3 3) 1 1, 6) := by rfl

open Finset Classical
noncomputable section

example (w : Replay.Window Unit Bool (#{false, true}))
    (ok : w.1 () = true) :
    Replay.failed {false, true} (fun x => x () = true) w := by
  refine ⟨(), ok, fun i hit => hit.1 ?_⟩
  have other : Function.update w.1 () (w.2 i) () = true := hit.2
  simpa [ok] using other

example : #C = 5^64 := ProtogaLattice.Params.card_nega64Challenges

abbrev counter : Types := ⟨Unit, Unit, ℕ, Unit, Unit, ℕ, Unit, Unit, ℕ, Unit⟩

def scheme : Scheme counter where
  key := ()
  verify _ _ _ _ _ := some ()
  default := ()
  step n _ := n + 1
  valid _ _ := True
  hash _ := ()
  out _ := ()
  decEq := Classical.typeDecidableEq _

def rel : Relations counter where
  running _ _ _ := True
  fresh u w := u = w
  read w := (⟨(), 0, w, w, (), w, (), ()⟩, ⟨w + 1, (), ()⟩)
  breaks _ := False

theorem counter_sound : scheme.CircuitSound rel := by
  intro u w _
  exact ⟨⟨trivial, rfl, rfl, Or.inl ⟨rfl, rfl, rfl⟩⟩, rfl⟩

def block (z : ℕ) : ℕ → List (Row counter)
  | 0 => []
  | n + 1 => (z, z) :: block (z + 1) n

theorem block_ok (z n : ℕ) : rowsOK rel z (block z n) (z + n) := by
  induction n generalizing z with
  | zero => rfl
  | succ n ih =>
    rw [show z + (n + 1) = z + 1 + n by omega]
    exact ⟨rfl, rfl, ih (z + 1)⟩

theorem block_length (z n : ℕ) : (block z n).length = n := by
  induction n generalizing z with
  | zero => rfl
  | succ n ih => rw [block, List.length_cons, ih]

def history := block 0 65 ++ (block 65 64 ++ (block 129 64 ++ block 193 16))

theorem history_209 :
    Statement.Valid scheme ⟨0, 209, 209⟩ (witnesses rel history) := by
  have joined : rowsOK rel 0 history 209 :=
    rows_append rel (block_ok 0 65) (rows_append rel (block_ok 65 64)
      (rows_append rel (block_ok 129 64) (block_ok 193 16)))
  exact ⟨by simp [history, witnesses, block_length], rows_sound scheme rel counter_sound joined⟩

example : ¬ rowsOK rel 129 (block 130 64) 194 := by
  intro ok
  exact (by decide : (130 : ℕ) ≠ 129) ok.2.1

example : ¬ Statement.Valid scheme ⟨0, 209, 208⟩ (witnesses rel history) := by
  intro ok
  exact (by decide : (209 : ℕ) ≠ 208) (history_209.1.symm.trans ok.1)

example : ¬ Statement.Valid scheme ⟨0, 210, 209⟩ (witnesses rel history) := by
  intro ok
  exact (by decide : (209 : ℕ) ≠ 210) (history_209.2.2.symm.trans ok.2.2)

end
end ProtogaLattice.Research.CycloRefresh.Checks
