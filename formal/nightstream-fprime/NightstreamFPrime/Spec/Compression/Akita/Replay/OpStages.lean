import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinStage
import NightstreamFPrime.Spec.Compression.Akita.Replay.OpTable

/-! One pass over the stages of a script (Akita revision `d50f700`; `Replay/OpTable.lean`).

- `overStages p` reads the operations once: at each stage `p` gets the number of the stage, the
  index of its work, the operations after this work and the index of the next work.
  `overStages_sound`: the pass from a stage gives `p` at each later stage.
- `OpTable.works_of`: the works of the table are the indices of the works of the script. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

/-- `p` at each stage of a script from the stage `k` with the work `w` and the operations `s` after
it, for the later works `ws`. -/
def overStages (p : ℕ → ℕ → List (Op × ℕ) → Option ℕ → Bool) :
    ℕ → ℕ → List (Op × ℕ) → List ℕ → Bool
  | k, w, s, [] => p k w s none
  | k, w, s, w' :: ws => p k w s (some w') &&
      (Nat.blt w w' && overStages p (k + 1) w' (s.drop (w' - w)) ws)

theorem overStages_sound {p : ℕ → ℕ → List (Op × ℕ) → Option ℕ → Bool} {l : List (Op × ℕ)}
    {W rest : List ℕ} : ∀ {ws : List ℕ} {k w : ℕ}, W.drop k = w :: (ws ++ rest) →
    overStages p k w (l.drop (w + 1)) ws = true → ∀ {j : ℕ}, k ≤ j → j ≤ k + ws.length →
      p j (W.getD j 0) (l.drop (W.getD j 0 + 1))
          (if j < k + ws.length then some (W.getD (j + 1) 0) else none) = true ∧
        (j < k + ws.length → W.getD j 0 < W.getD (j + 1) 0)
  | [], k, w, works, pass, j, ge, le => by
      have same : j = k := by
        rw [List.length_nil] at le
        omega
      subst same
      have at_ : W.getD j 0 = w := by
        rw [List.getD_eq_getElem?_getD, ← Nat.add_zero j, ← List.getElem?_drop, works]
        rfl
      have last : ¬j < j + ([] : List ℕ).length := by
        rw [List.length_nil]
        omega
      rw [ite_eq_right last, at_]
      exact ⟨pass, fun h => absurd h last⟩
  | w' :: ws, k, w, works, pass, j, ge, le => by
      have later : W.drop (k + 1) = w' :: (ws ++ rest) := by
        rw [← List.drop_drop, works]
        rfl
      rw [overStages, Bool.and_eq_true, Bool.and_eq_true, Nat.blt_eq] at pass
      obtain ⟨here, lt, next⟩ := pass
      rw [List.length_cons] at le ⊢
      rcases Nat.lt_or_eq_of_le ge with gt | same
      · rw [List.drop_drop, show w + 1 + (w' - w) = w' + 1 by omega] at next
        have found := overStages_sound later next (j := j) (by omega) (by omega)
        rw [show k + 1 + ws.length = k + (ws.length + 1) by omega] at found
        exact found
      · subst same
        have at_ : W.getD k 0 = w := by
          rw [List.getD_eq_getElem?_getD, ← Nat.add_zero k, ← List.getElem?_drop, works]
          rfl
        have after : W.getD (k + 1) 0 = w' := by
          rw [List.getD_eq_getElem?_getD, ← Nat.add_zero (k + 1), ← List.getElem?_drop, later]
          rfl
        rw [at_, after, ite_eq_left (by omega)]
        exact ⟨here, fun _ => lt⟩

theorem isWork_kind (op : Op) : isWork op = Nat.beq op.kind 3 := by cases op <;> rfl

/-- The works of the table are the indices of the works of the script. -/
theorem OpTable.works_of (ops : List Op) :
    ((ops.zipIdx.filter fun x => isWork x.1).map (·.2)) = (OpTable.of ops).works := by
  simp only [isWork_kind]
  rfl

end NightstreamFPrime.Spec.Compression.Akita.Replay
