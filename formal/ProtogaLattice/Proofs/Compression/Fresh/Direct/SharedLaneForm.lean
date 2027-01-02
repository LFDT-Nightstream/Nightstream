import ProtogaLattice.Proofs.Compression.Fresh.Direct.SharedLane
import ProtogaLattice.Proofs.Compression.Akita.Terminal.Physical.Weight

/-!
# The shared lane's forms: what the verifier evaluates

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 9, "Shared
lanes". The direct game ends with one claim a named value: the packed table against the form
`x ↦ mle point (fun i => weights i x)`. The verifier evaluates that form's extension at the
opening's point. This file gives the shared lane's form in closed terms.

The sum-check's point is `ρ ++ τ`: `ρ` for the rows of the CCS and `τ` for the index variables.
The form is a sum over the slots of `eq(τ, t)` times the CCS's own form at `ρ` on the cells
that slot `t` reads. Where the slots' columns lie in aligned blocks, that sum is one product:
the CCS's form at `(ρ, y)`, which is the verifier's cost for one run, times a sum over the
slots that is `eq(τ, y)` when the slots fill the index cube.

* `rowExt`, `form`: the CCS's matrix at a row point, and the lane's form.
* `form_split`, `form_slots`: the form at `ρ ++ τ` is a sum over the slots of `eq(τ, t)` times
  the CCS's row extensions on the cells that slot `t` reads.
* `mle_point`, `form_eval`: the form's extension at a point `y` of the table.
* `block_eval`, `slots_eval`: a block of aligned columns factors as the CCS's form times the
  slots' sum, and the slots' sum over the whole index cube is `eq(τ, y)`.
* `form_eval_block`: **the form's extension is the CCS's own form times the slots' sum, plus
  the routed columns**, slot by slot.
* `draws_index`: the index variables add `index` to the numerator of each draw's bound.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh.SharedLane

open Finset ProtogaLattice.Math ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec
  ProtogaLattice.Compression.Lib ProtogaLattice.Exec.IVC.Lane.AkitaTerminalPhysicalWeight

variable {q : ℕ} [NeZero q] {E : Type} [Field E] [Algebra (ZMod q) E] {n M s : ℕ}

/-- **The CCS's matrix `l` at the row point `ρ`**, column by column. -/
noncomputable def rowExt (C : FqCCS q (2 ^ n) M s) (l : Fin s) (ρ : List E) (c : Fin M) : E :=
  mle ρ fun r => entry C l r c

/-- **The lane's form for matrix `l` at a point of the rows**: the weight of each cell of the
packed table. -/
noncomputable def form (C : FqCCS q (2 ^ n) M s) (count : ℕ) (read : ℕ → Fin M → Option ℕ)
    (l : Fin s) (point : List E) (x : ℕ) : E :=
  mle point fun i => weights C count read l i x

omit [NeZero q] in
/-- **The form at `ρ ++ τ` is the extension over the slots of the CCS's row extensions.** -/
theorem form_split (C : FqCCS q (2 ^ n) M s) (count : ℕ) (read : ℕ → Fin M → Option ℕ)
    (l : Fin s) (ρ τ : List E) (length : ρ.length = n) (x : ℕ) :
    form C count read l (ρ ++ τ) x = mle τ fun t =>
      if t < count then ∑ c : Fin M, if read t c = some x then rowExt C l ρ c else 0 else 0 := by
  unfold form
  rw [mle_append_split]
  refine congrArg (mle τ) (funext fun t => ?_)
  have rows : mle ρ (fun y => weights C count read l (y + 2 ^ ρ.length * t) x) =
      mle ρ fun y => if t < count then
        ∑ c : Fin M, if read t c = some x then entry C l y c else 0 else 0 := by
    refine mle_congr ρ fun y small => ?_
    rw [length] at small ⊢
    unfold weights
    rw [div_slot t ⟨y, small⟩, mod_slot t ⟨y, small⟩]
  rw [rows]
  by_cases real : t < count
  · simp only [ite_eq_left real]
    rw [mle_finset_sum]
    refine sum_congr rfl fun c _ => ?_
    by_cases here : read t c = some x
    · simp only [ite_eq_left here]
      rfl
    · simp only [ite_eq_right here]
      exact mle_const ρ 0
  · simp only [ite_eq_right real]
    exact mle_const ρ 0

omit [NeZero q] in
/-- **The form at `ρ ++ τ` is a sum over the slots**: `eq(τ, t)` times the CCS's row extensions
on the cells that slot `t` reads. -/
theorem form_slots (C : FqCCS q (2 ^ n) M s) {count : ℕ} (read : ℕ → Fin M → Option ℕ)
    (l : Fin s) (ρ τ : List E) (length : ρ.length = n) (slots : count ≤ 2 ^ τ.length) (x : ℕ) :
    form C count read l (ρ ++ τ) x = ∑ t ∈ range count,
      eqAt τ t * ∑ c : Fin M, if read t c = some x then rowExt C l ρ c else 0 := by
  rw [form_split C count read l ρ τ length, mle_eq_cubeSum, cubeSum_eq_sum_range,
    ← sum_subset (range_subset_range.mpr slots)]
  · exact sum_congr rfl fun t ht => by rw [ite_eq_left (mem_range.mp ht)]
  · intro t _ out
    rw [ite_eq_right (by simpa using out), mul_zero]

omit [NeZero q] [Algebra (ZMod q) E] in
/-- The extension of a table that holds `v` at one cell. -/
theorem mle_point (y : List E) (a : ℕ) (inside : a < 2 ^ y.length) (v : E) :
    mle y (fun x => if a = x then v else 0) = eqAt y a * v := by
  rw [mle_eq_cubeSum, cubeSum_eq_sum_range, sum_eq_single a]
  · rw [ite_eq_left rfl]
  · intro x _ other
    rw [ite_eq_right (Ne.symm other), mul_zero]
  · intro absent
    exact (absent (mem_range.mpr inside)).elim

omit [NeZero q] in
/-- **The form's extension at a point `y` of the table**: a sum over the slots and the columns
of `eq(τ, t)`, the CCS's row extension, and `eq(y, ·)` at the cell read. -/
theorem form_eval (C : FqCCS q (2 ^ n) M s) {count : ℕ} (read : ℕ → Fin M → Option ℕ)
    (l : Fin s) (ρ τ y : List E) (length : ρ.length = n) (slots : count ≤ 2 ^ τ.length)
    (fits : ∀ t < count, ∀ c x, read t c = some x → x < 2 ^ y.length) :
    mle y (form C count read l (ρ ++ τ)) = ∑ t ∈ range count,
      eqAt τ t * ∑ c : Fin M, rowExt C l ρ c * (read t c).elim 0 (eqAt y) := by
  have each : form C count read l (ρ ++ τ) = fun x => ∑ t ∈ range count,
      eqAt τ t * ∑ c : Fin M, if read t c = some x then rowExt C l ρ c else 0 :=
    funext fun x => form_slots C read l ρ τ length slots x
  rw [each, mle_finset_sum]
  refine sum_congr rfl fun t ht => ?_
  rw [mle_mul_left, mle_finset_sum]
  refine congrArg _ (sum_congr rfl fun c _ => ?_)
  rcases held : read t c with _ | a
  · simp only [reduceCtorEq, ite_false, Option.elim_none, mul_zero]
    exact mle_const y 0
  · simp only [Option.some.injEq, Option.elim_some]
    rw [mle_point y a (fits t (mem_range.mp ht) c a held), mul_comm]

omit [NeZero q] [Algebra (ZMod q) E] in
/-- **A block of aligned columns factors.** When slot `t` holds column `c` at the cell
`loc c + 2^|y| · (base + t)`, the slots' sum is the product of the columns' sum at `y` and the
slots' sum at `z`. -/
theorem block_eval (count : ℕ) (τ y z : List E) (g : Fin M → E) (loc : Fin M → ℕ) (base : ℕ)
    (inside : ∀ c, loc c < 2 ^ y.length) :
    ∑ t ∈ range count, eqAt τ t *
        ∑ c : Fin M, g c * eqAt (y ++ z) (loc c + 2 ^ y.length * (base + t)) =
      (∑ c : Fin M, g c * eqAt y (loc c)) * ∑ t ∈ range count, eqAt τ t * eqAt z (base + t) := by
  rw [mul_sum]
  refine sum_congr rfl fun t _ => ?_
  rw [mul_sum, sum_mul]
  refine sum_congr rfl fun c _ => ?_
  rw [eqAt_join y z _ _ (inside c)]
  ring

omit [NeZero q] [Algebra (ZMod q) E] in
/-- **The slots' sum over the whole index cube is `eq(τ, y)`**, times the block's place among
the higher variables: the index variables cost the verifier one product of their number of
factors. -/
theorem slots_eval (τ y top : List E) (length : y.length = τ.length) (b : ℕ) :
    ∑ t ∈ range (2 ^ τ.length), eqAt τ t * eqAt (y ++ top) (t + 2 ^ y.length * b) =
      eqEval τ y * eqAt top b := by
  rw [← joint_sum τ y length, sum_mul]
  refine sum_congr rfl fun t ht => ?_
  rw [eqAt_join y top t b (by rw [length]; exact mem_range.mp ht), mul_assoc]

omit [NeZero q] in
/-- **The form's extension is the CCS's own form times the slots' sum, plus the routed
columns.** The columns that are not `routed` lie in aligned blocks, slot `t` at the block
`base + t`. Their part is one product: the CCS's row extensions on its own columns at `y`, and
the slots' sum. The routed columns, the gate and the public input, are read cell by cell. -/
theorem form_eval_block (C : FqCCS q (2 ^ n) M s) {count : ℕ} (read : ℕ → Fin M → Option ℕ)
    (l : Fin s) (ρ τ y z : List E) (length : ρ.length = n) (slots : count ≤ 2 ^ τ.length)
    (fits : ∀ t < count, ∀ c x, read t c = some x → x < 2 ^ (y ++ z).length)
    (routed : Fin M → Bool) (loc : Fin M → ℕ) (base : ℕ) (inside : ∀ c, loc c < 2 ^ y.length)
    (aligned : ∀ t < count, ∀ c, routed c = false →
      read t c = some (loc c + 2 ^ y.length * (base + t))) :
    mle (y ++ z) (form C count read l (ρ ++ τ)) =
      (∑ c : Fin M, (if routed c then 0 else rowExt C l ρ c) * eqAt y (loc c)) *
          ∑ t ∈ range count, eqAt τ t * eqAt z (base + t) +
        ∑ t ∈ range count, eqAt τ t * ∑ c : Fin M,
          if routed c then rowExt C l ρ c * (read t c).elim 0 (eqAt (y ++ z)) else 0 := by
  rw [form_eval C read l ρ τ (y ++ z) length slots fits,
    ← block_eval count τ y z _ loc base inside, ← sum_add_distrib]
  refine sum_congr rfl fun t ht => ?_
  rw [← mul_add, ← sum_add_distrib]
  refine congrArg _ (sum_congr rfl fun c _ => ?_)
  rcases side : routed c
  · rw [aligned t (mem_range.mp ht) c side]
    simp
  · simp

omit [NeZero q] [Algebra (ZMod q) E] in
omit [Field E] in
/-- **The index variables add `index` to the numerator of each draw's bound**
(`sharedGame_densityLe`), and nothing to the degree. -/
theorem draws_index [Fintype E] (rows index D members : ℕ) :
    ((rows + index + D + members : ℕ) : ℝ) / Fintype.card E =
      ((rows + D + members : ℕ) : ℝ) / Fintype.card E + (index : ℝ) / Fintype.card E := by
  push_cast
  ring

end ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
