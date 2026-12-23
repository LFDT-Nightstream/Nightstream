import ProtogaLattice.Implementation.Folding.TwoSlot.History

/-! # Structural work of the concrete reader at fixed key dimensions -/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Exec ProtogaLattice.Params

variable {m κ : ℕ}

theorem finite_word : Finite Word := by
  apply Finite.of_injective (fun w : Word => fun i : Fin 64 => w.coeffs[i])
  rintro ⟨x⟩ ⟨y⟩ h
  have he : x = y := Vector.ext fun i hi => congrFun h ⟨i, hi⟩
  exact congrArg RqC.mk he

theorem finite_vector {α : Type} [Finite α] (n : ℕ) : Finite (Vector α n) := by
  apply Finite.of_injective (fun w : Vector α n => fun i : Fin n => w[i])
  exact fun _ _ h => Vector.ext fun i hi => congrFun h ⟨i, hi⟩

theorem finite_circuit : Finite CircuitKind := by
  apply Finite.of_surjective (fun x : Bool => if x then CircuitKind.refresh else CircuitKind.light)
  rintro (_ | _)
  · exact ⟨false, rfl⟩
  · exact ⟨true, rfl⟩

theorem finite_frame (κ : ℕ) : Finite (Frame κ) := by
  let : Finite Word := finite_word
  let : Finite CircuitKind := finite_circuit
  let : Finite (Block 10) := finite_vector 10
  let : Finite (Block κ) := finite_vector κ
  let : Finite Mode := by
    apply Finite.of_surjective (fun x : Option (Block 10) =>
      match x with | none => Mode.light | some cs => Mode.refresh cs)
    rintro (_ | cs)
    · exact ⟨none, rfl⟩
    · exact ⟨some cs, rfl⟩
  apply Finite.of_surjective (fun x : CircuitKind × Mode × Word × Block κ × Block κ =>
    Frame.mk x.1 x.2.1 x.2.2.1 x.2.2.2.1 x.2.2.2.2)
  rintro ⟨i, mode, c, fresh, out⟩
  exact ⟨(i, mode, c, fresh, out), rfl⟩

abbrev Reached (cap m : ℕ) := {s : Cursor m // s.schedule.within cap}

theorem finite_reached (cap m : ℕ) : Finite (Reached cap m) := by
  let : Finite Word := finite_word
  let : Finite CircuitKind := finite_circuit
  let : Finite (Block m) := finite_vector m
  let pack (s : Reached cap m) : CircuitKind × Fin (cap+1) × Fin (cap+1) × Block m × Block m :=
    (s.1.schedule.previous, ⟨s.1.schedule.depths.light, Nat.lt_succ_of_le (s.2 .light)⟩,
      ⟨s.1.schedule.depths.refresh, Nat.lt_succ_of_le (s.2 .refresh)⟩,
      s.1.slots.light, s.1.slots.refresh)
  apply Finite.of_injective pack
  rintro ⟨⟨⟨k, l, r⟩, x, y⟩, _⟩ ⟨⟨⟨k', l', r'⟩, x', y'⟩, _⟩ h
  simp [pack, Fin.ext_iff] at h
  obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := h
  rfl

structure Prices (κ m : ℕ) where
  frame : Cursor m → Frame κ → Block m → ℕ
  terminal : Cursor m → ℕ

variable (cap : ℕ) (p : Prices κ m)

theorem uniform_cost :
    ∃ c, ∀ s : Cursor m, s.schedule.within cap →
      p.terminal s ≤ c ∧ ∀ f out, p.frame s f out ≤ c := by
  let : Finite (Reached cap m) := finite_reached cap m
  let : Finite (Frame κ) := finite_frame κ
  let : Finite Word := finite_word
  let : Finite (Block m) := finite_vector m
  obtain ⟨t, ht⟩ := (Set.finite_range fun s : Reached cap m => p.terminal s.1).bddAbove
  obtain ⟨u, hu⟩ := (Set.finite_range fun x : Reached cap m × Frame κ × Block m =>
    p.frame x.1.1 x.2.1 x.2.2).bddAbove
  refine ⟨max t u, fun s hs => ⟨?_, fun f out => ?_⟩⟩
  · exact le_max_of_le_left (ht ⟨⟨s, hs⟩, rfl⟩)
  · exact le_max_of_le_right (hu ⟨(⟨s, hs⟩, f, out), rfl⟩)

variable (A : Key κ m)

def work : Cursor m → List (Frame κ) → List (Block m) → ℕ
  | s, [], [] => 1 + p.terminal s
  | s, f :: fs, out :: os =>
    let charge := 1 + p.frame s f out
    match read A cap s f out with
    | none => charge
    | some _ => charge + 1 + work (s.next cap out) fs os
  | _, _, _ => 1

theorem work_le (c : ℕ) (maximum : ∀ s : Cursor m, s.schedule.within cap →
    p.terminal s ≤ c ∧ ∀ f out, p.frame s f out ≤ c)
    (s : Cursor m) (fs : List (Frame κ)) (os : List (Block m)) (hs : s.schedule.within cap) :
    work cap p A s fs os ≤ fs.length * (c + 2) + (c + 1) := by
  induction fs generalizing s os with
  | nil =>
    cases os <;> simp only [work, List.length_nil, zero_mul]
    · have := (maximum s hs).1
      omega
    · omega
  | cons f fs ih =>
    cases os with
    | nil => simp only [work]; omega
    | cons out os =>
      have h := (maximum s hs).2 f out
      have t := ih (s.next cap out) os (s.schedule.bounded cap hs)
      simp only [work, List.length_cons, Nat.succ_mul]
      split <;> omega

theorem extraction_linear :
    ∃ c, ∀ fs : List (Frame κ), ∀ os : List (Block m),
      work cap p A (initial m) fs os ≤ fs.length * (c + 2) + (c + 1) := by
  obtain ⟨c, maximum⟩ := uniform_cost cap p
  exact ⟨c, fun fs os => work_le cap p A c maximum _ fs os
    (all_depths_bounded cap 0)⟩

def unitPrices (κ m : ℕ) : Prices κ m := ⟨fun _ _ _ => 0, fun _ => 0⟩

theorem accepted_visits {last : Terminal κ} {s : Cursor m} {fs : List (Frame κ)}
    {os ws : List (Block m)} (ok : History A cap last s fs os ws) :
    work cap (unitPrices κ m) A s fs os = 2 * fs.length + 1 := by
  induction ok with
  | done => rfl
  | more step _ ih =>
    rw [work]
    simp only [(read_iff ..).mpr step, List.length_cons, ih]
    unfold unitPrices
    dsimp only
    omega

end ProtogaLattice.Exec.TwoSlot
