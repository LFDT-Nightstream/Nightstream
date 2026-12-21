import ProtogaLattice.Proofs.Compression.Verifier.MainLane
import ProtogaLattice.Implementation.Compression.Transcript.Replay

/-!
# The kind-15 layout for a selected v1 row

All claims have the same number of witness cells, so the stable sort in
`compress/layout.rs::place` leaves `claimList` in order. Running claims precede
fresh claims. Each histogram starts at the first multiple of its size after
the previous slice. Only running claims use their count slice.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedSchedule

open Circuit Compression.Verifier CompressedTranscript
attribute [local instance] fact_nonSquare_v1

def histogramSlice (cursor steps : ℕ) : Slice :=
  let w := tableWidth steps
  ⟨cursor + (w - cursor % w) % w, Nat.clog 2 (2 * (128 * (steps - 1)) + 1)⟩

variable {k : ℕ} (steps : Fin k → ℕ)

def cursor (i : ℕ) : ℕ :=
  tableEnd (claimCount steps * 2^25) ((longRuns (List.ofFn steps)).take i)

def layout (witnessVars : ℕ) : Compress.Layout (claimCount steps) where
  witness i := ⟨i.val * 2^25, 25⟩
  counts i := histogramSlice (cursor steps i) (steps (claimAt steps i).1)
  witnessVars := witnessVars
  spanVars := tableSpan (List.ofFn steps)
  keyBlockVars := 19

variable {e : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span)

/-- Use the shared v1 key and the dimensions of the selected Akita row. -/
def setup (row : ℕ × ℕ) : CompressSetup (v1Runs h8 seed B spans) where
  A := deriveKey Params.v1Modulus 64 17 (2^19) seed
  key _ := rfl
  idx _ := rfl
  lookups := 4
  rowVars := 5
  layout ns := layout ns row.1
  columnVars _ := 2
  zeros ns := row.2 - tableSpan (List.ofFn ns) - 2

theorem selected_dimensions (ns : List ℕ) (row : ℕ × ℕ) (selected : pick ns = some row) :
    row ∈ rows ∧ (dimensions ns).1 ≤ 2^row.1 ∧ (dimensions ns).2 ≤ 2^row.2 := by
  unfold pick at selected
  split at selected
  · contradiction
  · have ok := List.find?_some selected
    exact ⟨List.mem_of_find?_eq_some selected, of_decide_eq_true ok⟩

theorem has_profiles (ns : List ℕ) (row : ℕ × ℕ) (selected : pick ns = some row) :
    (CompressedProfile.catalog.lookup row).isSome := by
  have mem := (selected_dimensions ns row selected).1
  rw [← CompressedProfile.catalog_rows, List.mem_map] at mem
  obtain ⟨p,h,hp⟩ := mem
  exact List.lookup_isSome_iff.mpr ⟨p,h,beq_iff_eq.mpr hp.symm⟩

theorem row_bounds (ns : List ℕ) (row : ℕ × ℕ) (selected : pick ns = some row) :
    0 < row.1 ∧ row.1 < Params.v1Modulus := by
  have mem := (selected_dimensions ns row selected).1
  simp only [rows,List.mem_cons,List.not_mem_nil,or_false] at mem
  rcases mem with h|h|h|h|h|h <;> subst row <;> decide

/-- Padding the inverse point with zeros to the selected row never truncates it. -/
theorem inverse_fits (ns : List ℕ) (row : ℕ × ℕ) (selected : pick ns = some row) :
    tableSpan ns + 2 ≤ row.2 := by
  have cap := (selected_dimensions ns row selected).2.2
  let span := (longRuns ns).length * 2^25
  change 4 * max 1 span ≤ 2 ^ row.2 at cap
  have lower : 2 ≤ row.2 := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
    (le_trans (show 2^2 ≤ 4 * max 1 span by omega) cap)
  rw [← Nat.sub_add_cancel lower, pow_add, mul_comm] at cap
  have small : span ≤ 2 ^ (row.2 - 2) := (le_max_right 1 span).trans
    (Nat.le_of_mul_le_mul_right cap (by decide : 0 < 4))
  exact (Nat.add_le_add_right (Nat.clog_le_of_le_pow small) _).trans (Nat.sub_add_cancel lower).le

theorem histogram_aligned (x n : ℕ) :
    2 ^ (histogramSlice x n).vars ∣ (histogramSlice x n).offset := by
  let w := tableWidth n
  change w ∣ x + (w - x % w) % w
  rw [Nat.dvd_iff_mod_eq_zero, Nat.add_mod_mod, ← Nat.mod_add_mod,
    Nat.add_sub_of_le (Nat.mod_lt x (show 0 < w from Nat.two_pow_pos _)).le, Nat.mod_self]

theorem tableEnd_append (x : ℕ) (a b : List ℕ) :
    tableEnd x (a ++ b) = tableEnd (tableEnd x a) b := by
  induction a generalizing x with
  | nil => rfl
  | cons n a ih => exact ih (afterTable x (tableWidth n))

theorem tableEnd_ge (x : ℕ) (ns : List ℕ) : x ≤ tableEnd x ns := by
  induction ns generalizing x with
  | nil => exact le_rfl
  | cons n ns ih =>
    apply le_trans _ (ih (afterTable x (tableWidth n)))
    unfold afterTable
    omega

theorem cursor_mono : Monotone (cursor steps) := by
  intro i j le
  obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_le le
  unfold cursor
  rw [List.take_add, tableEnd_append]
  exact tableEnd_ge _ _

local notation "long" => longRuns (List.ofFn steps)

theorem running_at (i : Fin (claimCount steps)) (running : (claimAt steps i).2 = true) :
    (long)[i.val]? = some (steps (claimAt steps i).1) := by
  let indices := (List.finRange k).filter (fun c => decide (2 ≤ steps c))
  let first := indices.map (·, true)
  have atI : (first ++ (List.finRange k).map (·, false))[i.val]? = some (claimAt steps i) :=
    List.getElem?_eq_getElem i.isLt
  have before : i.val < first.length := by
    by_contra! after
    rw [List.getElem?_append_right after,List.getElem?_map] at atI
    obtain ⟨_,_,h⟩ := Option.map_eq_some_iff.mp atI
    rw [← h] at running
    contradiction
  have shape : long = indices.map steps := by
    rw [longRuns, List.ofFn_eq_map, List.filter_map]
    rfl
  rw [List.getElem?_append_left before] at atI
  unfold first at atI
  rw [List.getElem?_map] at atI
  obtain ⟨c,hc,he⟩ := Option.map_eq_some_iff.mp atI
  rw [shape,List.getElem?_map,hc,← he]
  rfl

theorem cursor_next (i : Fin (claimCount steps)) (running : (claimAt steps i).2 = true) :
    let s := histogramSlice (cursor steps i) (steps (claimAt steps i).1)
    s.offset + 2 ^ s.vars = cursor steps (i.val + 1) := by
  simp only [cursor,List.take_add_one,running_at steps i running,tableEnd_append]
  rfl

theorem cursor_le (i : ℕ) :
    cursor steps i ≤ (dimensions (List.ofFn steps)).1 := by
  change _ ≤ tableEnd (((List.ofFn steps).length + (long).length) * 2^25) long
  rw [List.length_ofFn, ← claim_count steps]
  have h := tableEnd_ge (cursor steps i) ((long).drop i)
  unfold cursor at h
  rwa [← tableEnd_append, List.take_append_drop] at h

theorem fits_of_inside {s : Slice} {vars : ℕ} (aligned : 2 ^ s.vars ∣ s.offset)
    (inside : s.offset + 2 ^ s.vars ≤ 2 ^ vars) : s.Fits vars :=
  ⟨aligned, inside, (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
    ((Nat.le_add_left _ _).trans inside)⟩

/-- Selection of the row suffices for alignment, capacities and pairwise separation. -/
theorem packed (ns : Fin k → ℕ) (row : ℕ × ℕ) (selected : pick (List.ofFn ns) = some row) :
    MainLane.Packed (layout ns row.1) 25
      (fun i => runBound (v1Runs h8 seed B spans) ns (claimAt ns i).1)
      (fun i => (claimAt ns i).2) := by
  let L := layout ns row.1
  let last := claimCount ns * 2^25
  have fit (i : ℕ) := (cursor_le ns i).trans (selected_dimensions _ _ selected).2.1
  have base (i : ℕ) : last ≤ cursor ns i := tableEnd_ge _ _
  have total : last ≤ 2 ^ row.1 := (base 0).trans (fit 0)
  have witnessEnd (i : Fin (claimCount ns)) :
      (L.witness i).offset + 2 ^ (L.witness i).vars ≤ last := by
    change i.val * 2^25 + 2^25 ≤ claimCount ns * 2^25
    rw [← Nat.succ_mul]
    exact Nat.mul_le_mul_right _ i.isLt
  have countStart (i : Fin (claimCount ns)) : cursor ns i ≤ (L.counts i).offset :=
    Nat.le_add_right _ _
  have ordered (i j : Fin (claimCount ns)) (before : i < j) (tab : (claimAt ns i).2 = true) :
      (L.counts i).offset + 2 ^ (L.counts i).vars ≤ (L.counts j).offset :=
    (cursor_next ns i tab).le.trans ((cursor_mono ns before).trans (countStart j))
  have spanCap := Nat.le_pow_clog (by decide : 1 < 2) ((longRuns (List.ofFn ns)).length * 2^25)
  refine ⟨fun i => rfl, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i
    exact fits_of_inside (dvd_mul_left _ _) ((witnessEnd i).trans total)
  · intro i tab
    exact fits_of_inside (histogram_aligned _ _) ((cursor_next ns i tab).le.trans (fit _))
  · intro i _
    change _ ≤ tableWidth (ns (claimAt ns i).1)
    rw [running_table h8 seed B spans ns (claimAt ns i).1]
    exact Nat.le_pow_clog (by decide) _
  · intro i tab
    obtain ⟨inside, _⟩ := List.getElem?_eq_some_iff.mp (running_at ns i tab)
    apply fits_of_inside (dvd_mul_left _ _)
    change i.val * 2^25 + 2^25 ≤ 2 ^ tableSpan (List.ofFn ns)
    rw [← Nat.succ_mul]
    exact (Nat.mul_le_mul_right _ inside).trans spanCap
  · apply Nat.clog_le_of_le_pow
    unfold last at total
    rw [claim_count] at total
    exact (Nat.mul_le_mul_right _ (Nat.le_add_left _ _)).trans total
  · intro i j ne
    change i.val * 2^25 + 2^25 ≤ j.val * 2^25 ∨ j.val * 2^25 + 2^25 ≤ i.val * 2^25
    rw [← Nat.succ_mul, ← Nat.succ_mul]
    exact (lt_or_gt_of_ne ne).elim (fun h => Or.inr (Nat.mul_le_mul_right _ h))
      (fun h => Or.inl (Nat.mul_le_mul_right _ h))
  · intro i j _
    exact Or.inl ((witnessEnd i).trans ((base j).trans (countStart j)))
  · intro i j ne tabI tabJ
    exact (lt_or_gt_of_ne ne).elim (fun h => Or.inr (ordered j i h tabJ))
      (fun h => Or.inl (ordered i j h tabI))

end ProtogaLattice.Exec.IVC.Lane.CompressedSchedule
