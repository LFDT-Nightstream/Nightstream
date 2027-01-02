import ProtogaLattice.Implementation.Folding.TwoSlot.Capture
import ProtogaLattice.Proofs.Folding.TwoSlot.Work

/-! # Cost of materializing the view and its equivalence to the recovered openings -/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Exec ProtogaLattice.Params

variable {m κ : ℕ}

def regenerate (cap : ℕ) : Cursor m → List (Frame κ) → List (Block m) → Option (List (Block m))
  | _, [], [] => some []
  | s, f :: fs, w :: ws =>
    let out := f.fold s.parent w
    (regenerate cap (s.next cap out) fs ws).map (out :: ·)
  | _, _, _ => none

theorem history_regenerates {A : Key κ m} {cap : ℕ} {last : Terminal κ} {s : Cursor m}
    {fs : List (Frame κ)} {os ws : List (Block m)} (ok : History A cap last s fs os ws) :
    regenerate cap s fs ws = some os := by
  induction ok with
  | done => rfl
  | more step _ ih => simp only [regenerate, step.equation, ih, Option.map_some]

theorem mixed_of_extracted {A : Key κ m} {cap : ℕ} {last : Terminal κ}
    {fs : List (Frame κ)} {os ws : List (Block m)}
    (ok : extract A cap last fs os = some ws) :
    regenerate cap (initial m) fs ws = some os :=
  history_regenerates ((extract_iff ..).mp ok)

theorem finite_input (m : ℕ) : Finite (Input m) := by
  let : Finite Word := finite_word
  let : Finite (Block 10) := finite_vector 10
  let : Finite (Block m) := finite_vector m
  apply Finite.of_surjective (fun x : Block m × Word × Block 10 => Input.mk x.1 x.2.1 x.2.2)
  rintro ⟨w, c, d⟩
  exact ⟨(w, c, d), rfl⟩

variable (cap : ℕ) (emit : Cursor m → Input m → ℕ) (finish : Cursor m → ℕ)

def recordWork : Cursor m → List (Input m) → ℕ
  | s, [] => 1 + finish s
  | s, x :: xs =>
    1 + emit s x + recordWork (s.next cap (x.out s cap)) xs

theorem recording_linear :
    ∃ a, ∀ xs : List (Input m), recordWork cap emit finish (initial m) xs ≤ (xs.length + 1) * a := by
  let : Finite (Reached cap m) := finite_reached cap m
  let : Finite (Input m) := finite_input m
  obtain ⟨u, hu⟩ := (Set.finite_range fun x : Reached cap m × Input m =>
    emit x.1.1 x.2).bddAbove
  obtain ⟨t, ht⟩ := (Set.finite_range fun s : Reached cap m => finish s.1).bddAbove
  have aux (s : Cursor m) (hs : s.schedule.within cap) (xs : List (Input m)) :
      recordWork cap emit finish s xs ≤ (xs.length + 1) * (max t u + 1) := by
    induction xs generalizing s with
    | nil =>
      have h : finish s ≤ t := ht ⟨⟨s, hs⟩, rfl⟩
      simp only [recordWork, List.length_nil, zero_add, one_mul]
      omega
    | cons x xs ih =>
      have bound : emit s x ≤ u := hu ⟨(⟨s, hs⟩, x), rfl⟩
      have rest := ih (s.next cap (x.out s cap)) (s.schedule.bounded cap hs)
      rw [recordWork, List.length_cons, Nat.succ_mul (xs.length + 1)]
      omega
  exact ⟨_, aux (initial m) (all_depths_bounded cap 0)⟩

variable (p : Prices κ m) (A : Key κ m)

theorem record_and_extract_linear :
    ∃ c, ∀ xs : List (Input m),
      let t := record A cap (initial m) xs
      recordWork cap emit finish (initial m) xs + work cap p A (initial m) t.frames t.mixed ≤
        (xs.length + 1) * c := by
  obtain ⟨a, ha⟩ := recording_linear cap emit finish
  obtain ⟨b, hb⟩ := extraction_linear cap p A
  refine ⟨a + (b + 2), fun xs => ?_⟩
  let t := record A cap (initial m) xs
  have h := hb t.frames t.mixed
  have len : t.frames.length = xs.length := (record_lengths A cap (initial m) xs).1
  rw [len] at h
  rw [Nat.mul_add]
  refine Nat.add_le_add (ha xs) (h.trans ?_)
  rw [Nat.succ_mul]
  omega

theorem recovered_history {depth : ℕ} (fits : depth ≤ 64) (xs : List (Input m))
    (valid : ∀ x ∈ xs, x.Valid) :
    let t := record A depth (initial m) xs
    extract A depth t.last t.frames t.mixed = some (xs.map Input.fresh) ∧
    work depth (unitPrices κ m) A (initial m) t.frames t.mixed = 2 * xs.length + 1 ∧
    t.last.schedule = afterFolds depth xs.length := by
  let t := record A depth (initial m) xs
  have h := roundtrip A fits xs valid
  have len := (record_lengths A depth (initial m) xs).1
  refine ⟨h, ?_, ?_⟩
  · rw [accepted_visits depth A ((extract_iff ..).mp h), len]
  · rw [(accepted_depths A depth t.last _ _ _ h).1, len]

end ProtogaLattice.Exec.TwoSlot
