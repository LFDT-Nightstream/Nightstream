import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisterCubeCells
import ProtogaLattice.Proofs.Circuits.Assembly.Bridge
import ProtogaLattice.Implementation.Circuits.Assembly.Block

/-!
# The rows of a compiled circuit with a seventh power

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. A step
circuit is a list of rows `a · b + s^7 = c` compiled to a CCS (`compile`, `linkedCCS`). A row
of the CCS's fourth matrix has a cell only where the row's form `s` is written with a constant
or a term. So the rows of the CCS with a seventh power are at most the rows of the list whose
`s` is not the zero form as written, and those are counted by the list's structure.

* `Row.Seventh`, `seventhRows`: **a row with a seventh power**, and their number in a list.
* `seventhRows_le_length`, `seventhRows_append`: at most the rows, and additive.
* `rowUsed_compile`: a used row of the compiled CCS's fourth matrix is a row with a seventh
  power.
* `sevenths_compile_le`, `sevenths_linkedCCS_le`: **the compiled CCS has at most
  `seventhRows rows` rows with a seventh power.** The link rows have none.
* `seventhRows_place_le`, `seventhRows_assemble_le`: a block placed on a circuit's columns
  adds at most its own.
* `seventhRows_rest`: the rest block has none.
* `sevenths_congr`: the count reads the fourth matrix alone.
-/

namespace ProtogaLattice.Exec.Circuit

open ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open Poseidon2 (Form formRows formCells)
open Fin.CommRing

variable {q : ℕ} [NeZero q]

/-- **A row with a seventh power**: its form `s` is written with a constant or a term. -/
def Row.Seventh (r : Row q) : Prop :=
  r.s.const ≠ 0 ∨ r.s.terms ≠ []

instance : DecidablePred (Row.Seventh (q := q)) := fun r =>
  inferInstanceAs (Decidable (r.s.const ≠ 0 ∨ r.s.terms ≠ []))

/-- **The number of rows of a list with a seventh power.** -/
def seventhRows (rows : List (Row q)) : ℕ :=
  rows.countP fun r => decide r.Seventh

theorem seventhRows_le_length (rows : List (Row q)) : seventhRows rows ≤ rows.length :=
  List.countP_le_length

theorem seventhRows_append (rows more : List (Row q)) :
    seventhRows (rows ++ more) = seventhRows rows + seventhRows more :=
  List.countP_append

/-- A list whose rows have no seventh power counts none. -/
theorem seventhRows_eq_zero {rows : List (Row q)} (plain : ∀ r ∈ rows, ¬r.Seventh) :
    seventhRows rows = 0 :=
  List.countP_eq_zero.mpr fun r member => by simpa using plain r member

/-- The image of a list under a map that makes no seventh power has at most the list's. -/
theorem seventhRows_map_le (f : Row q → Row q) (keeps : ∀ r, (f r).Seventh → r.Seventh)
    (rows : List (Row q)) : seventhRows (rows.map f) ≤ seventhRows rows := by
  unfold seventhRows
  rw [List.countP_map]
  exact List.countP_mono_left fun r _ held => by
    simpa using keeps r (by simpa using held)

/-- **The form of a row with no seventh power has no coefficient.** -/
theorem Lin.toForm_plain (M : ℕ) {f : Lin q} (const : f.const = 0) (terms : f.terms = [])
    (c : Fin M) : (f.toForm M).coeffs[c] = 0 := by
  rw [Lin.toForm, Poseidon2.Form.coeff_add, Form.const, Poseidon2.Form.coeff_smul, const,
    zero_mul, zero_add, terms, List.map_nil, List.sum_nil, Poseidon2.Form.coeff_zero]

/-- **A cell of the forms' rows is on the row of a form with a coefficient.** -/
theorem form_of_mem_formRows {n M : ℕ} (L : List (Form q M)) {a : FqCell q n M}
    (member : a ∈ (formRows 0 L : List (FqCell q n M))) :
    ∃ f, L[a.row.val]? = some f ∧ ∃ c : Fin M, f.coeffs[c] ≠ 0 := by
  unfold formRows at member
  obtain ⟨⟨f, j⟩, listed, cell⟩ := List.mem_flatMap.mp member
  have at_ : L[j]? = some f := List.mk_mem_zipIdx_iff_getElem?.mp listed
  change a ∈ (if h : j < n then formCells ⟨j, h⟩ f else []) at cell
  by_cases inside : j < n
  · rw [dite_eq_left inside] at cell
    simp only [formCells, List.mem_filterMap, List.mem_finRange, true_and] at cell
    obtain ⟨c, held⟩ := cell
    by_cases zero : f.coeffs[c] = 0
    · rw [ite_eq_left zero] at held
      cases held
    · rw [ite_eq_right zero] at held
      obtain rfl := Option.some.inj held
      exact ⟨f, at_, c, zero⟩
  · rw [dite_eq_right inside] at cell
    cases cell

/-- **A used row of the compiled CCS's fourth matrix is a row with a seventh power.** -/
theorem rowUsed_compile {n M : ℕ} (w : ℕ) (rows : List (Row q)) {r : ℕ}
    (used : RowUsed (compile (2 ^ n) M w rows) 3 r) :
    ∃ row, rows[r]? = some row ∧ row.Seventh := by
  obtain ⟨a, member, rfl⟩ := used
  have cells : a ∈ (formRows 0 (rows.map fun r => r.s.toForm M) :
      List (FqCell q (2 ^ n) M)) := member
  obtain ⟨f, at_, c, coeff⟩ := form_of_mem_formRows _ cells
  rw [List.getElem?_map] at at_
  rcases row : rows[a.row.val]? with _ | row'
  · rw [row] at at_
    cases at_
  · rw [row] at at_
    obtain rfl := Option.some.inj at_
    refine ⟨row', rfl, ?_⟩
    by_contra plain
    unfold Row.Seventh at plain
    rw [not_or, not_not, not_not] at plain
    exact coeff (Lin.toForm_plain M plain.1 plain.2 c)

/-- The marked indices below `N` of a list are at most its marked elements. -/
theorem count_le_countP {α : Type} (l : List α) (P : α → Bool) (p : ℕ → Prop)
    [DecidablePred p] (marks : ∀ r, p r → ∃ x, l[r]? = some x ∧ P x = true) :
    ∀ N, Nat.count p N ≤ (l.take N).countP P
  | 0 => by simp
  | N + 1 => by
    rw [Nat.count_succ, List.take_add_one, List.countP_append]
    refine Nat.add_le_add (count_le_countP l P p marks N) ?_
    by_cases held : p N
    · obtain ⟨x, at_, marked⟩ := marks N held
      rw [ite_eq_left held, at_]
      simp [marked]
    · rw [ite_eq_right held]
      exact Nat.zero_le _

/-- **The compiled CCS has at most `seventhRows rows` rows with a seventh power.** -/
theorem sevenths_compile_le {n M : ℕ} (w : ℕ) (rows : List (Row q)) :
    sevenths (compile (2 ^ n) M w rows) ≤ seventhRows rows := by
  refine Nat.le_trans (count_le_countP rows (fun r => decide r.Seventh) _
    (fun r used => ?_) (2 ^ n)) (List.Sublist.countP_le (List.take_sublist _ _))
  obtain ⟨row, at_, seventh⟩ := rowUsed_compile w rows used
  exact ⟨row, at_, decide_eq_true seventh⟩

theorem seventhRows_linkRows (w : ℕ) : seventhRows (linkRows (q := q) w) = 0 := by
  refine seventhRows_eq_zero fun r member => ?_
  simp only [linkRows, List.mem_map, List.mem_range] at member
  obtain ⟨j, -, rfl⟩ := member
  exact fun seventh => seventh.elim (fun const => const rfl) fun terms => terms rfl

theorem seventhRows_shift (off : ℕ) (rows : List (Row q)) :
    seventhRows (rows.map (Row.shift off)) ≤ seventhRows rows :=
  seventhRows_map_le (Row.shift off) (fun r seventh => seventh.imp id fun terms empty => terms (by
    change (r.s.terms.map fun t => (t.1 + off, t.2)) = []
    rw [empty, List.map_nil])) rows

/-- **The linked CCS has at most `seventhRows rows` rows with a seventh power**: the link rows
have none. -/
theorem sevenths_linkedCCS_le {n M : ℕ} (w : ℕ) (rows : List (Row q)) :
    sevenths (linkedCCS (2 ^ n) w rows M) ≤ seventhRows rows := by
  refine (sevenths_compile_le w _).trans ?_
  rw [seventhRows_append, seventhRows_linkRows, zero_add]
  exact seventhRows_shift _ rows

/-- A row placed on another assignment's columns has a seventh power only if it had one. -/
theorem seventhRows_place_le (k : ℕ) (col : ℕ → ℕ) (rows : List (Row q)) :
    seventhRows (rows.map (Row.place k col)) ≤ seventhRows rows :=
  seventhRows_map_le (Row.place k col) (fun r seventh => by
    by_contra plain
    unfold Row.Seventh at plain
    rw [not_or, not_not, not_not] at plain
    refine seventh.elim (fun const => const ?_) fun terms => terms ?_
    · change r.s.const + ((r.s.terms.filter fun t => t.1 = 0).map Prod.snd).sum = 0
      rw [plain.1, plain.2, List.filter_nil, List.map_nil, List.sum_nil, add_zero]
    · change ((r.s.terms.filter fun t => t.1 ≠ 0 ∧ t.1 < k).map fun t => (col t.1, t.2)) = []
      rw [plain.2, List.filter_nil, List.map_nil]) rows

/-- **A circuit's rows with a block placed on its columns have at most the circuit's rows with
a seventh power and the block's.** -/
theorem seventhRows_assemble_le {zw : ℕ} (fRows : List (Row q)) (zc ac : ℕ) (B : Block q zw) :
    seventhRows (assemble fRows zc ac B) ≤ seventhRows fRows + seventhRows B.rows := by
  unfold assemble
  rw [seventhRows_append]
  exact Nat.add_le_add_left (seventhRows_place_le _ _ _) _

/-- **The rest block has no row with a seventh power.** -/
theorem seventhRows_rest (zw : ℕ) : seventhRows (Block.rest q zw).rows = 0 := by
  refine seventhRows_eq_zero fun r member => ?_
  simp only [Block.rest, List.mem_map] at member
  obtain ⟨j, -, rfl⟩ := member
  exact fun seventh => seventh.elim (fun const => const rfl) fun terms => terms rfl

omit [NeZero q] in
/-- **The count reads the fourth matrix alone.** -/
theorem sevenths_congr {n M : ℕ} {C C' : FqCCS q (2 ^ n) M 4} (same : C.mats 3 = C'.mats 3) :
    sevenths C = sevenths C' := by
  unfold sevenths
  refine Nat.le_antisymm (Nat.count_mono_left fun r _ used => ?_)
    (Nat.count_mono_left fun r _ used => ?_)
  · obtain ⟨a, member, row⟩ := used
    exact ⟨a, same ▸ member, row⟩
  · obtain ⟨a, member, row⟩ := used
    exact ⟨a, same ▸ member, row⟩

end ProtogaLattice.Exec.Circuit
