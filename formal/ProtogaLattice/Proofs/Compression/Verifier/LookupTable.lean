import ProtogaLattice.Implementation.Compression.Argument.Final
import ProtogaLattice.Proofs.Compression.Verifier.LookupTail

/-!
# The lookup table's codes and batched inverses

Rust `compress::lookup` (`crates/protogalattice/src/compress/lookup.rs`) at `Base = ZMod q` and
`E = F_q[u]/(u² − 2)`, with the table `tableValue bound v = v − bound` for `v ≤ 2·bound`.

* `lookupCode` is `lookup::code`. `none` stands for `OUTSIDE = u16::MAX`. Rust narrows a code to
  `u16`, so the two agree when `2·bound < 2^16 − 1`, and Rust's `Q − bound` needs `bound ≤ Q`.
  `lookupCode_eq_some_iff` reads a code as the index of a table value.
* `batchInverse` is `lookup::batch_inverse`, Montgomery's trick with one inversion. The recursion
  of `montgomery` multiplies the running prefix on the way down, as the first Rust loop does, and
  carries the inverse back on the way up, as the reversed loop does. It is stated for any field.
  Rust's `Fq::inv` is the Fermat power; here it is the field's inverse.
* `tableInverses` is `Inverses::new`, and `none` is `Err(CompressError::Challenge)`.
  `tableInverses_isSome_iff` makes that refusal the no-pole condition of `Lib.lookup_sound` on the
  table, which `Compression.Verifier.Accepts` requires.
* `inverseAt` is `Inverses::at`, and `inverseAt_eq_fromCode` makes it `LookupTail.fromCode`, the
  dictionary of the committed inverse columns.
* `combineInverses inv weights idx` is entry `idx` of `Inverses::combine`, and
  `combineInverses_eq` makes it `Σ_k weights_k / (τ_k − tableValue bound idx)`. Rust's
  `weights[k].scale(c)` is `weights k * algebraMap Base E c`, and `algebraMap Base E c` is
  `Fq2.ofBase (ofZ c)` (`Fq2.algebraMap_eq`).
-/

namespace ProtogaLattice.Compression.Verifier.LookupTable

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane.CompressedArgument
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "q" => ProtogaLattice.Params.v1Modulus

section Montgomery

variable {F : Type} [Field F]

/-- The backward step of Rust `batch_inverse` at one index, `inverses[index] = inverse * prefix`
then `inverse *= value`. `tail` holds the later inverses and the carried inverse. -/
def montgomeryStep (product x : F) (tail : List F × F) : List F × F :=
  (tail.2 * product :: tail.1, tail.2 * x)

/-- Rust `batch_inverse` from the running prefix `product`: the inverses of `xs` and the carried
inverse, after the single inversion of the whole product. -/
def montgomery (product : F) : List F → List F × F
  | [] => ([], product⁻¹)
  | x :: xs => montgomeryStep product x (montgomery (product * x) xs)

theorem montgomery_eq (xs : List F) : ∀ product : F, product ≠ 0 → (∀ x ∈ xs, x ≠ 0) →
    montgomery product xs = (xs.map (·⁻¹), product⁻¹) := by
  induction xs with
  | nil => exact fun _ _ _ => rfl
  | cons x xs ih =>
    intro product live nonzero
    have first : x ≠ 0 := nonzero x (List.mem_cons.mpr (Or.inl rfl))
    have head : (product * x)⁻¹ * product = x⁻¹ := by
      rw [mul_inv, mul_right_comm, inv_mul_cancel₀ live]
      exact one_mul _
    have carried : (product * x)⁻¹ * x = product⁻¹ := by
      rw [mul_inv, mul_assoc, inv_mul_cancel₀ first]
      exact mul_one _
    have rest := ih (product * x) (mul_ne_zero live first) fun y member =>
      nonzero y (List.mem_cons.mpr (Or.inr member))
    show montgomeryStep product x (montgomery (product * x) xs) = _
    rw [rest]
    show ((product * x)⁻¹ * product :: xs.map (·⁻¹), (product * x)⁻¹ * x) =
      (x⁻¹ :: xs.map (·⁻¹), product⁻¹)
    rw [head, carried]

/-- Rust `lookup::batch_inverse`. -/
def batchInverse (xs : List F) : List F :=
  (montgomery 1 xs).1

theorem batchInverse_eq_map (xs : List F) (nonzero : ∀ x ∈ xs, x ≠ 0) :
    batchInverse xs = xs.map (·⁻¹) := by
  have sweep := montgomery_eq xs 1 one_ne_zero nonzero
  exact congrArg Prod.fst sweep

/-- With no zero among them, the batch holds the inverse of each value at its index. -/
theorem batchInverse_eq (xs : List F) (nonzero : ∀ x ∈ xs, x ≠ 0) :
    (batchInverse xs).length = xs.length ∧
      ∀ (i : ℕ) (inside : i < xs.length), (batchInverse xs)[i]? = some (xs[i])⁻¹ := by
  rw [batchInverse_eq_map xs nonzero]
  refine ⟨by rw [List.length_map], fun i inside => ?_⟩
  rw [List.getElem?_map, List.getElem?_eq_getElem inside, Option.map_some]

end Montgomery

/-- Rust `lookup::code`: the index of `x` in the table `[−bound, bound]`, and `none` for Rust's
`OUTSIDE`. -/
def lookupCode (bound : ℕ) (x : Base) : Option ℕ :=
  if x.val ≤ bound then some (x.val + bound)
  else if q - bound ≤ x.val then some (x.val - (q - bound))
  else none

/-- A code is the index of the table value that the cell holds. -/
theorem lookupCode_eq_some_iff {bound : ℕ} (small : 2 * bound < q) {x : Base} {idx : ℕ} :
    lookupCode bound x = some idx ↔ idx < 2 * bound + 1 ∧ x = tableValue bound idx := by
  constructor
  · intro code
    by_cases low : x.val ≤ bound
    · simp only [lookupCode, low, ↓reduceIte] at code
      obtain rfl := Option.some.inj code
      refine ⟨by omega, ?_⟩
      rw [tableValue, Nat.cast_add, ZMod.natCast_zmod_val, add_sub_cancel_right]
    · by_cases high : q - bound ≤ x.val
      · have below : x.val < q := ZMod.val_lt x
        simp only [lookupCode, low, high, ↓reduceIte] at code
        obtain rfl := Option.some.inj code
        refine ⟨by omega, ?_⟩
        rw [tableValue, Nat.cast_sub high, Nat.cast_sub (show bound ≤ q by omega),
          ZMod.natCast_self, ZMod.natCast_zmod_val]
        ring
      · simp only [lookupCode, low, high, ↓reduceIte] at code
        cases code
  · rintro ⟨inside, rfl⟩
    by_cases side : bound ≤ idx
    · have lifted : (tableValue bound idx : Base) = ((idx - bound : ℕ) : Base) := by
        rw [tableValue]
        exact Eq.symm (Nat.cast_sub side)
      have residue : (tableValue bound idx : Base).val = idx - bound := by
        rw [lifted]
        exact ZMod.val_natCast_of_lt (by omega)
      have hle : idx - bound ≤ bound := by omega
      simp only [lookupCode, residue, hle, ↓reduceIte, Nat.sub_add_cancel side]
    · have lifted : (tableValue bound idx : Base) = ((q - (bound - idx) : ℕ) : Base) := by
        rw [tableValue, Nat.cast_sub (show bound - idx ≤ q by omega),
          Nat.cast_sub (show idx ≤ bound by omega), ZMod.natCast_self]
        ring
      have residue : (tableValue bound idx : Base).val = q - (bound - idx) := by
        rw [lifted]
        exact ZMod.val_natCast_of_lt (by omega)
      have hnotle : ¬ q - (bound - idx) ≤ bound := by omega
      have hge : q - bound ≤ q - (bound - idx) := by omega
      simp only [lookupCode, residue, hnotle, hge, ↓reduceIte]
      exact congrArg some (by omega)

theorem lookupCode_ne_none_iff {bound : ℕ} (small : 2 * bound < q) (x : Base) :
    lookupCode bound x ≠ none ↔ ∃ v < 2 * bound + 1, x = tableValue bound v := by
  constructor
  · intro inside
    obtain ⟨v, code⟩ := Option.ne_none_iff_exists'.mp inside
    exact ⟨v, (lookupCode_eq_some_iff small).mp code⟩
  · rintro ⟨v, below, value⟩ outside
    rw [(lookupCode_eq_some_iff small).mpr ⟨below, value⟩] at outside
    cases outside

/-- Rust `Inverses::new`'s differences `τ + bound − index` for each index of the table. -/
def differences (bound : ℕ) (tau : Base) : List Base :=
  (List.range (2 * bound + 1)).map fun (index : ℕ) => tau + (bound : Base) - (index : Base)

theorem differences_ne_zero {bound : ℕ} {tau : Base}
    (regular : ∀ v < 2 * bound + 1, tau ≠ tableValue bound v) :
    ∀ x ∈ differences bound tau, x ≠ 0 := by
  intro x member zero
  rw [differences, List.mem_map] at member
  obtain ⟨v, inside, rfl⟩ := member
  refine regular v (List.mem_range.mp inside) ?_
  rw [tableValue]
  exact eq_sub_of_add_eq (sub_eq_zero.mp zero)

/-- Rust `Inverses::new`: `none` is `Err(CompressError::Challenge)`, a challenge in the table.
Otherwise column `k` holds `1 / (τ_k − value)` for each value of the table. -/
def tableInverses (bound : ℕ) (taus : Fin 4 → Base) : Option (Fin 4 → List Base) :=
  if ∃ k, lookupCode bound (taus k) ≠ none then none
  else some fun k => batchInverse (differences bound (taus k))

/-- Rust `Inverses::new` builds the inverses exactly when no challenge is a pole of the table. -/
theorem tableInverses_isSome_iff {bound : ℕ} (small : 2 * bound < q) (taus : Fin 4 → Base) :
    (tableInverses bound taus).isSome ↔
      ∀ k : Fin 4, ∀ v < 2 * bound + 1, taus k ≠ tableValue bound v := by
  by_cases pole : ∃ k, lookupCode bound (taus k) ≠ none
  · simp only [tableInverses, pole, ↓reduceIte]
    refine iff_of_false (by simp) fun regular => ?_
    obtain ⟨k, inside⟩ := pole
    obtain ⟨v, below, value⟩ := (lookupCode_ne_none_iff small (taus k)).mp inside
    exact regular k v below value
  · simp only [tableInverses, pole, ↓reduceIte]
    exact iff_of_true rfl fun k v below value =>
      pole ⟨k, (lookupCode_ne_none_iff small (taus k)).mpr ⟨v, below, value⟩⟩

theorem tableInverses_column {bound : ℕ} (small : 2 * bound < q) {taus : Fin 4 → Base}
    {inv : Fin 4 → List Base} (built : tableInverses bound taus = some inv) (k : Fin 4) :
    inv k = (List.range (2 * bound + 1)).map fun v => (taus k - tableValue bound v)⁻¹ := by
  by_cases pole : ∃ k, lookupCode bound (taus k) ≠ none
  · simp only [tableInverses, pole, ↓reduceIte] at built
    cases built
  · simp only [tableInverses, pole, ↓reduceIte] at built
    have regular : ∀ v < 2 * bound + 1, taus k ≠ tableValue bound v := fun v below value =>
      pole ⟨k, (lookupCode_ne_none_iff small (taus k)).mpr ⟨v, below, value⟩⟩
    have column : inv k = batchInverse (differences bound (taus k)) :=
      congrFun (Option.some.inj built).symm k
    rw [column, batchInverse_eq_map _ (differences_ne_zero regular), differences, List.map_map]
    refine List.map_congr_left fun v _ => ?_
    have same : taus k + (bound : Base) - (v : Base) = taus k - tableValue bound v := by
      rw [tableValue]
      ring
    show (taus k + (bound : Base) - (v : Base))⁻¹ = (taus k - tableValue bound v)⁻¹
    rw [same]

/-- Rust `Inverses::at`: the inverse of column `k` at a code, and zero for a code outside the
table, `OUTSIDE` among them. -/
def inverseAt (inv : Fin 4 → List Base) (k : Fin 4) (code : ℕ) : Base :=
  (inv k)[code]?.getD 0

theorem inverseAt_eq {bound : ℕ} (small : 2 * bound < q) {taus : Fin 4 → Base}
    {inv : Fin 4 → List Base} (built : tableInverses bound taus = some inv) (k : Fin 4) {v : ℕ}
    (below : v < 2 * bound + 1) : inverseAt inv k v = (taus k - tableValue bound v)⁻¹ := by
  rw [inverseAt, tableInverses_column small built k, List.getElem?_map,
    List.getElem?_range below, Option.map_some, Option.getD_some]

/-- Rust `Inverses::at` is the dictionary that `LookupTail.Candidate.encoded` reads. -/
theorem inverseAt_eq_fromCode {bound : ℕ} (small : 2 * bound < q) {taus : Fin 4 → Base}
    {inv : Fin 4 → List Base} (built : tableInverses bound taus = some inv) (k : Fin 4)
    (code : ℕ) : inverseAt inv k code = LookupTail.fromCode (taus k) bound code := by
  by_cases inside : code ≤ 2 * bound
  · simp only [LookupTail.fromCode, inside, ↓reduceIte, one_div]
    exact inverseAt_eq small built k (show code < 2 * bound + 1 by omega)
  · have missing : (inv k)[code]? = none := by
      rw [tableInverses_column small built k]
      exact List.getElem?_eq_none (by rw [List.length_map, List.length_range]; omega)
    simp only [LookupTail.fromCode, inside, ↓reduceIte]
    exact congrArg (fun cell : Option Base => cell.getD 0) missing

/-- Entry `idx` of Rust `Inverses::combine`: the columns' inverses at `idx` batched by `weights`. -/
def combineInverses (inv : Fin 4 → List Base) (weights : Fin 4 → E) (idx : ℕ) : E :=
  ∑ k, weights k * algebraMap Base E (inverseAt inv k idx)

/-- Rust `Inverses::combine` is the batched table side of the lookup sums at each value. -/
theorem combineInverses_eq {bound : ℕ} (small : 2 * bound < q) {taus : Fin 4 → Base}
    {inv : Fin 4 → List Base} (built : tableInverses bound taus = some inv)
    (weights : Fin 4 → E) {v : ℕ} (below : v < 2 * bound + 1) :
    combineInverses inv weights v =
      ∑ k, weights k * algebraMap Base E ((taus k - tableValue bound v)⁻¹) := by
  unfold combineInverses
  exact Finset.sum_congr rfl fun k _ =>
    congrArg (fun cell : Base => weights k * algebraMap Base E cell)
      (inverseAt_eq small built k below)

end ProtogaLattice.Compression.Verifier.LookupTable
