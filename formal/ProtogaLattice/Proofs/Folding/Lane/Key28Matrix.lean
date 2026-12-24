import ProtogaLattice.Proofs.Folding.Lane.Key28Checks

/-!
# Equivalence of executable key28 sparse matrix evaluation with `matrixPart`

Proves `digitWeights_eq`, `matrixRows_eq`, `matrixPart_eq_matrixPass`, and `matrixPart_twoStep_eq` connecting the executable radix-7 matrix pass to `Key28File.Passing`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.Key28Checks

open ProtogaLattice.Compression
open Circuit CompressedArgument Key28File Key28Transcript Compress Compress.Lane Finset
open Verifier (slotValue window blockForm weightedRow)
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey Circuit.Key28.ops ScheduledFile.pinnedSeed

local notation "Q" => ProtogaLattice.Params.v1Modulus
local notation "head28" => v2Key28LaneFirstColumn
local notation "fields28" => chainApp.block.fields
local notation "cols28" => v2Key28LaneFirstColumn + chainApp.block.fields.length
local instance : Inhabited E := ⟨0⟩

theorem digitWeights_size (point : Fin 18 → E) (form : ℕ → E) :
    (digitWeights point form).size = cols28 := by
  rw [digitWeights, Array.size_ofFn]

private theorem place_width (c : ℕ) (hc : 8 < c) :
    (spanPlace 23 head28 fields28 c).2 = if c < cols28 then 23 else 0 := by
  unfold spanPlace
  rw [ite_eq_right (by omega)]
  split
  · rw [ite_eq_left (by omega)]
  · rw [Block.length_fields, Block.fields, List.getElem?_replicate]
    by_cases h : c - head28 < chainApp.block.k
    · rw [ite_eq_left h, ite_eq_left (by omega)]; rfl
    · rw [ite_eq_right h, ite_eq_right (by omega)]

private theorem place_fits (c : ℕ) :
    let p := spanPlace 23 head28 fields28 c
    p.1 + p.2 ≤ 2^18 * 64 := by
  intro p
  have size := (v2Key28_chainApp_fits (ℓz := 17) (by decide) le_rfl).2.2.2
  unfold spanElements at size
  by_cases h : 0 < p.2
  · have bound := spanPlace_end_le h
    change p.1 + p.2 ≤ _ at bound
    omega
  · unfold p spanPlace at h ⊢
    split_ifs at h ⊢
    · decide
    · exact False.elim (h (by dsimp only [Span.width]; decide))
    · cases e : fields28[c - head28]? with
      | none => change 0 + 0 ≤ 2^18 * 64; decide
      | some s =>
        rw [e] at h
        cases s <;> exact False.elim (h (by dsimp only [Span.width]; decide))

private theorem window_eq (form : ℕ → E) (t h : ℕ) :
    window 64 (7 : E) (fun j => (Array.ofFn fun i : Fin 64 =>
      Algebra.conjugate 64 form i)[j]!) 23 t h =
    window 64 (7 : Base) (Algebra.conjugate 64 form) 23 t h := by
  rw [Verifier.window_eq, Verifier.window_eq]
  refine sum_congr rfl fun i _ => ?_
  rw [getElem!_pos _ _ (by rw [Array.size_ofFn]; exact Nat.mod_lt _ (by decide)),
    Array.getElem_ofFn, map_pow, map_pow, map_ofNat, map_ofNat]

private theorem table_slot (point : Fin 18 → E) (form : ℕ → E) (start : ℕ)
    (fits : start + 23 ≤ 2^18 * 64) :
    eqVal (eqTable point) (start / 64) *
        window 64 (7 : Base) (Algebra.conjugate 64 form) 23 0 (start % 64) +
      (if start % 64 + 23 ≤ 64 then 0 else eqVal (eqTable point) (start / 64 + 1) *
        window 64 (7 : Base) (Algebra.conjugate 64 form) 23 1 (start % 64)) =
      slotValue 64 (2^18) (List.ofFn point) (7 : Base) (Algebra.conjugate 64 form) start 23 := by
  rw [eqVal_eqTable _ _ (by omega), slotValue]
  split
  · rw [show (start % 64 + 23 + 64 - 1) / 64 = 1 by omega, sum_range_one,
      Nat.add_zero, ite_eq_left (by omega), add_zero]
  · rw [eqVal_eqTable _ _ (by omega), show (start % 64 + 23 + 64 - 1) / 64 = 2 by omega,
      sum_range_succ, sum_range_one, Nat.add_zero, ite_eq_left (by omega), ite_eq_left (by omega)]
    rfl

private theorem block_eq (point : Fin 18 → E) (i : ℕ) :
    (eqVec point)[i]! = eqVal (eqTable point) i := by
  by_cases h : i < 2^18
  · rw [getElem!_pos (eqVec point) i h, eqVal, getElem!_pos _ _ (by rw [eqTable_size]; exact h)]
    rfl
  · rw [getElem!_neg (eqVec point) i h, eqVal, getElem!_neg _ _ (by rw [eqTable_size]; exact h)]

theorem digitWeights_eq (point : Fin 18 → E) (form : ℕ → E) (c : ℕ) :
    (digitWeights point form)[c]! =
      let p := spanPlace 23 head28 fields28 c
      if c ≤ 8 then 0 else
        slotValue 64 (2^18) (List.ofFn point) (7 : Base) (Algebra.conjugate 64 form) p.1 p.2 := by
  dsimp only
  by_cases inBounds : c < cols28
  · rw [getElem!_pos _ _ (by rw [digitWeights_size]; exact inBounds)]
    simp only [digitWeights, Array.getElem_ofFn]
    split
    · rfl
    rename_i hc
    have width := (place_width c (by omega)).trans (ite_eq_left inBounds)
    have fits := place_fits c
    dsimp only at fits
    rw [width] at fits ⊢
    rw [getElem!_pos (Array.ofFn _) _ (by rw [Array.size_ofFn]; exact Nat.mod_lt _ (by decide)),
      getElem!_pos (Array.ofFn _) _ (by rw [Array.size_ofFn]; exact Nat.mod_lt _ (by decide)),
      Array.getElem_ofFn, Array.getElem_ofFn, window_eq, window_eq, block_eq, block_eq]
    exact table_slot point form _ fits
  · have hc : 8 < c := by unfold v2Key28LaneFirstColumn at inBounds; omega
    rw [getElem!_neg _ _ (by rw [digitWeights_size]; exact inBounds), ite_eq_right (by omega),
      place_width c hc, ite_eq_right inBounds, Verifier.slotValue_eq (by decide), sum_range_zero]
    rfl

private def evalLin (digits : Array E) (f : Lin Q) : E :=
  (f.terms.map fun t => Fq2.ofBase t.2 * digits[t.1]!).sum

private def evalRow (digits : Array E) (ω : E) (r : Row Q) : E :=
  evalLin digits r.a + ω * (evalLin digits r.b + ω * (evalLin digits r.c + ω * evalLin digits r.s))

private def stepRow (eval : Row Q → E) (weight : ℕ → E) (r : Row Q)
    (s : E × Std.Legacy.Range) : Id (ForInStep (E × Std.Legacy.Range)) :=
  match Std.Stream.next? s.2 with
  | none => pure (.done s)
  | some (y, rest) => pure (.yield (s.1 + weight y * eval r, rest))

private theorem loop_eq (rs : List (Row Q)) (eval : Row Q → E) (weight : ℕ → E) (first : ℕ)
    (acc : E) :
    (forIn rs (acc, [first:first + rs.length]) (stepRow eval weight)).run.1 =
      acc + ∑ i ∈ range rs.length, weight (first + i) * (rs[i]?.map eval).getD 0 := by
  induction rs generalizing first acc with
  | nil => simp
  | cons r rs ih =>
    have next : Std.Stream.next? [first:first + (r :: rs).length] =
        some (first, [first + 1:first + 1 + rs.length]) := by
      simp only [Std.Stream.next?, List.length_cons, ite_eq_left (show first < first + 1 + rs.length by omega),
        show first + (rs.length + 1) = first + 1 + rs.length by omega]
    rw [List.forIn_cons]
    simp only [stepRow, next, pure_bind]
    rw [ih, List.length_cons, sum_range_succ']
    simp only [List.getElem?_cons_succ, List.getElem?_cons_zero, Option.map_some, Option.getD_some,
      Nat.add_zero, Nat.add_right_comm first 1, Nat.add_assoc]
    ring

private theorem matrixRows_sum (rs : List (Row Q)) (first : ℕ) (digits : Array E)
    (ω : E) (weight : ℕ → E) :
    matrixRows rs first digits ω weight =
      ∑ i ∈ range rs.length, weight (first + i) * (rs[i]?.map (evalRow digits ω)).getD 0 := by
  have h := loop_eq rs (evalRow digits ω) weight first 0
  rw [zero_add] at h
  have lin (f : Lin Q) : evalLin digits f =
      f.terms.foldl (fun total t => total + Fq2.ofBase t.2 * digits[t.1]!) 0 := by
    rw [evalLin, List.sum_eq_foldl, List.foldl_map]
  conv_lhs at h => unfold evalRow; simp only [lin]
  exact h

private abbrev layout28 := (radixSpanLayoutC 17 fields28).span
local notation "relation28" => runRowsBase (ℓ₀ := 6) (ℓ₁ := 18) 7
local notation "ι" => algebraMap Base E

private theorem entries_eq (cs : CCS) (hw : cs.w = 4) (m : Fin 4) (y : Fin (2^24))
    (point : Fin 18 → E) (form : ℕ → E) :
    let R := relation28 layout28 (cs.toSpec.priv cs.pubSet)
    ((R.entries m y).map fun e => ι e.2 *
      slotValue 64 (2^18) (List.ofFn point) (1 : Base) (Algebra.conjugate 64 form) e.1 1).sum =
    ∑ b, ι (cs.toSpec.M m ((binEquiv 24).symm y) b) * (digitWeights point form)[(binEquiv 17 b).val]! := by
  have guard : m.val < 4 ∧ y.val < 2 ^ (6 + 18) := ⟨m.isLt, y.isLt⟩
  simp only [layout28, runRowsBase, dite_eq_left guard, Fin.eta, List.map_map, Function.comp_apply,
    sum_map_toList, Fintype.sum_sigma]
  refine sum_congr rfl fun b _ => ?_
  simp only [show (2:ℕ)^6 = 64 by decide, radixSpanLayoutC, (spanLayoutC_lane _).1,
    (spanLayoutC_lane _).2, Nat.div_add_mod, digitWeights_eq, Verifier.slotValue_eq (by decide : 0 < 64),
    sum_range_one, pow_zero, map_one, one_mul, add_zero, Protocols.FieldCCS.priv, FqCCS.pubSet,
    mem_filter, mem_univ, true_and, FqCCS.isPub, hw, decide_eq_true_eq, ← binEquiv_eq_zero_iff]
  by_cases low : (binEquiv 17 b).val ≤ 8
  · rw [ite_eq_left low, mul_zero]
    apply sum_eq_zero
    intro i _
    by_cases h : (binEquiv 17 b).val = 0
    · simp [h]
    · simp [h, show 0 < (binEquiv 17 b).val ∧ (binEquiv 17 b).val ≤ 4 + 4 by omega]
  · rw [ite_eq_right low]
    simp only [ite_eq_right (show (binEquiv 17 b).val ≠ 0 by omega),
      ite_eq_right (show ¬(0 < (binEquiv 17 b).val ∧ (binEquiv 17 b).val ≤ 4 + 4) by omega)]
    rw [← Fin.sum_univ_eq_sum_range, mul_sum]
    have width := spanLayoutC_width_apply (ℓz := 17) (m := 2^18) (N := 64)
      (w := 23) (head := head28) (spans := fields28) b
    rw [spanWidth, ite_eq_left (place_fits _)] at width
    simp only [Nat.cast_ofNat, map_mul, mul_assoc]
    exact congrArg (fun n => ∑ i : Fin n, ι (cs.toSpec.M m ((binEquiv 24).symm y) b) *
      (ι ((7 : Base)^i.val) * blockForm 64 (2^18) (List.ofFn point) (Algebra.conjugate 64 form)
        ((spanPlace 23 head28 fields28 (binEquiv 17 b)).1 + i.val))) width

private theorem sparse_eq (digits : Array E) (size : digits.size ≤ 2^17)
    (zero : digits[0]! = 0) (f : Lin Q) :
    (∑ c : Fin (2^17), ι (toZ (f.coeffAt c)) * digits[c.val]!) = evalLin digits f := by
  have constant (c : Fin (2^17)) :
      ι (toZ (if c.val = 0 then f.const else 0)) * digits[c.val]! = 0 := by
    split
    · rename_i h; rw [h, zero, mul_zero]
    · rw [toZ_zero, map_zero, zero_mul]
  simp only [Lin.coeffAt, toZ_add, map_add, add_mul, constant, zero_add, evalLin]
  generalize f.terms = ts
  induction ts with
  | nil => simp [toZ_zero]
  | cons t ts ih =>
    have atCol (c : Fin (2^17)) :
        ι (toZ ((((t :: ts).filter fun x => x.1 = c.val).map Prod.snd).sum)) =
          (if t.1 = c.val then Fq2.ofBase t.2 else 0) +
          ι (toZ (((ts.filter fun x => x.1 = c.val).map Prod.snd).sum)) := by
      by_cases h : t.1 = c.val <;> simp [h, toZ_add, ofBase_eq_algebraMap]
    simp only [atCol, add_mul, sum_add_distrib, ih, List.map_cons, List.sum_cons]
    refine congrArg₂ (· + ·) ?_ rfl
    by_cases ht : t.1 < 2^17
    · have matchCol (c : Fin (2^17)) : t.1 = c.val ↔ (⟨t.1, ht⟩ : Fin (2^17)) = c :=
        ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩
      simp only [matchCol, ite_mul, zero_mul, sum_ite_eq, mem_univ, ite_true]
    · rw [getElem!_neg digits t.1 (by omega), show (default : E) = 0 from rfl, mul_zero]
      exact sum_eq_zero fun c _ => by rw [ite_eq_right (by omega), zero_mul]

private theorem compiled_eq (rs : List (Row Q)) (m : Fin 4) (sel : Row Q → Lin Q)
    (mat : (compile (2^24) (2^17) 4 rs).mats m =
      Poseidon2.formRows 0 (rs.map fun r => (sel r).toForm (2^17)))
    (y : Fin (2^24)) (digits : Array E) (size : digits.size ≤ 2^17) (zero : digits[0]! = 0) :
    let cs := compile (2^24) (2^17) 4 rs
    (∑ b, ι (cs.toSpec.M m ((binEquiv 24).symm y) b) * digits[(binEquiv 17 b).val]!) =
      (rs[y.val]?.map fun r => evalLin digits (sel r)).getD 0 := by
  intro cs
  have coeff (b : Fin 17 → Bool) :
      cs.toSpec.M m ((binEquiv 24).symm y) b =
      toZ (((rs.map fun r => (sel r).toForm (2^17)).getD y.val 0).coeffs[binEquiv 17 b]) := by
    let z : Fin (2^17) → Fin Q := fun c => if c = binEquiv 17 b then 1 else 0
    have h := FqCCS.toZ_mulVecC cs m z ((binEquiv 24).symm y)
    rw [Equiv.apply_symm_apply] at h
    change toZ (Poseidon2.rowSum z y (cs.mats m)) = _ at h
    rw [mat, Poseidon2.rowSum_formRows, ite_eq_left (Nat.zero_le _), Nat.sub_zero] at h
    simpa only [Protocols.FieldCCS.mulVec, Poseidon2.Form.eval, z, Equiv.apply_eq_iff_eq,
      apply_ite toZ, toZ_one, toZ_zero, mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ,
      ite_true] using h.symm
  cases h : rs[y.val]? with
  | none =>
    simp only [coeff, List.getD_eq_getElem?_getD, List.getElem?_map, h, Option.map_none,
      Option.getD_none, Poseidon2.Form.coeff_zero, toZ_zero, map_zero, zero_mul, sum_const_zero]
  | some r =>
    simp only [coeff, List.getD_eq_getElem?_getD, List.getElem?_map, h, Option.map_some,
      Option.getD_some, Lin.coeff_toForm]
    exact ((binEquiv 17).sum_comp (fun c => ι (toZ ((sel r).coeffAt c)) * digits[c.val]!)).trans
      (sparse_eq digits size zero (sel r))

local notation "compiled28" => compile (2^24) (2^17) 4

private theorem weighted_eq (rs : List (Row Q)) (y : Fin (2^24))
    (point : Fin 18 → E) (form : ℕ → E) (ω : E) :
    let cs := compiled28 rs
    let R := relation28 layout28 (cs.toSpec.priv cs.pubSet)
    weightedRow R y 4 (fun m => ω ^ (17 + m))
      (fun s => slotValue 64 (2^18) (List.ofFn point) (1 : Base) (Algebra.conjugate 64 form) s 1) =
      ω ^ 17 * (rs[y.val]?.map (evalRow (digitWeights point form) ω)).getD 0 := by
  intro cs R
  let digits := digitWeights point form
  have size : digits.size ≤ 2^17 := by
    rw [digitWeights_size, Block.length_fields, chainApp_block_sized.1]
    decide
  have zero : digits[0]! = 0 := by rw [digitWeights_eq, ite_eq_left (by decide)]
  let select : Fin 4 → Row Q → Lin Q := ![Row.a, Row.b, Row.c, Row.s]
  have mat (m : Fin 4) : cs.mats m =
      Poseidon2.formRows 0 (rs.map fun r => (select m r).toForm (2^17)) := by
    fin_cases m <;> rfl
  rw [weightedRow, ← Fin.sum_univ_eq_sum_range]
  have entry (m : Fin 4) := (entries_eq cs rfl m y point form).trans
    (compiled_eq rs m (select m) (mat m) y digits size zero)
  simp only [R, entry, Fin.sum_univ_four]
  cases rs[y.val]? with
  | none => simp
  | some r =>
    change ω ^ (17 + 0) * evalLin digits r.a + ω ^ (17 + 1) * evalLin digits r.b +
      ω ^ (17 + 2) * evalLin digits r.c + ω ^ (17 + 3) * evalLin digits r.s =
        ω ^ 17 * evalRow digits ω r
    unfold evalRow
    ring

theorem matrixRows_eq (rs : List (Row Q)) (fit : rs.length ≤ 2^24) (first : ℕ)
    (point : Fin 18 → E) (form : ℕ → E) (ω : E) (weight : ℕ → E) :
    let cs := compiled28 rs
    let R := relation28 (radixSpanLayoutC 17 fields28).span (cs.toSpec.priv cs.pubSet)
    ω ^ 17 * matrixRows rs first (digitWeights point form) ω weight =
      ∑ y ∈ range R.rows, weight (first + y) * weightedRow R y 4 (fun m => ω ^ (17 + m))
        (fun s => slotValue 64 (2^18) (List.ofFn point) R.ratio (Algebra.conjugate 64 form)
          (R.start s) (R.width s)) := by
  intro cs R
  rw [matrixRows_sum, mul_sum]
  refine Eq.trans ?_ (sum_subset (range_subset_range.mpr (show rs.length ≤ R.rows from fit)) ?_)
  · refine sum_congr rfl fun y hy => ?_
    have h := weighted_eq rs ⟨y, lt_of_lt_of_le (mem_range.mp hy) fit⟩ point form ω
    exact (mul_left_comm _ _ _).trans (congrArg (weight (first + y) * ·) h.symm)
  · intro y hy hout
    have h := weighted_eq rs ⟨y, mem_range.mp hy⟩ point form ω
    have z : rs[y]? = none := List.getElem?_eq_none (not_lt.mp (mt mem_range.mpr hout))
    apply mul_eq_zero_of_right
    refine h.trans ?_
    simp [z]

private theorem shift_eval (digits : Array E) (ω : E) (r : Row Q) :
    evalRow digits ω (r.shift 9) = evalRow (digits.extract 9 digits.size) ω r := by
  have get (c : ℕ) : digits[c + 9]! = (digits.extract 9 digits.size)[c]! := by
    have size : (digits.extract 9 digits.size).size = digits.size - 9 := by simp
    by_cases h : c + 9 < digits.size
    · rw [Nat.add_comm, getElem!_pos digits _ (by omega),
        getElem!_pos (digits.extract 9 digits.size) c (by omega), Array.getElem_extract]
    · rw [getElem!_neg digits _ h, getElem!_neg (digits.extract 9 digits.size) c (by omega)]
  simp only [evalRow, Row.shift, evalLin, Lin.shift, List.map_map, Function.comp_def, get]

private theorem matrix_linked (rs : List (Row Q)) (digits : Array E) (ω : E) (weight : ℕ → E) :
    matrixRows (linkRows 4 ++ rs.map (Row.shift 9)) 0 digits ω weight =
      matrixRows (linkRows 4) 0 digits ω weight +
        matrixRows rs 8 (digits.extract 9 digits.size) ω weight := by
  have len : (linkRows 4 : List (Row Q)).length = 8 := by simp [linkRows]
  simp only [matrixRows_sum, List.length_append, List.length_map, len, sum_range_add, Nat.zero_add]
  refine congrArg₂ (· + ·) (sum_congr rfl fun i hi => ?_) (sum_congr rfl fun i _ => ?_)
  · rw [List.getElem?_append_left (by rw [len]; exact mem_range.mp hi)]
  · rw [List.getElem?_append_right (by rw [len]; omega), len, Nat.add_sub_cancel_left,
      List.getElem?_map, Option.map_map]
    simp only [Function.comp_def, shift_eval]

private theorem by_claim (P : Verifier.Params Base E) (rel : ℕ → Verifier.Factored Base)
    (st : Verifier.Statement P) (ch : Verifier.Challenges P) (ρ : List E) :
    Verifier.matrixPass P rel Fin.val st ch ρ =
      ∑ i, Verifier.claimPass P rel Fin.val ch ρ i
        ((Verifier.uses P ch ρ i).coefficient, (st i).point) := by
  unfold Verifier.matrixPass
  simp only [Verifier.groupValue_eq]
  change Verifier.groupSum (Verifier.claimPass P rel Fin.val ch ρ) (Verifier.groups _ _) = _
  exact Verifier.groupSum_groups (fun _ _ h => congrArg _ (Fin.ext (Prod.mk.inj h).1)) _

variable (h8 : 4 + 4 < 2^17)
local notation "pinned" => ScheduledFile.pinnedSeed
local notation "chain" => chainApp.block
local notation "lane28" => v2Key28LaneIVC h8 pinned chain fields28
local notation "batch28" => Key28.lanes lane28 1

theorem matrixPart_eq_matrixPass (S : RadixCompressSetup 7 batch28)
    (st : Verifier.Statement (S.argParams steps)) (ch : Verifier.Challenges (S.argParams steps))
    (ρ : List E) (point : Fin 18 → E) (weight : ℕ → E)
    (shared : ∀ i, (Verifier.uses (S.argParams steps) ch ρ i).point = List.ofFn point)
    (weights : ∀ y < 2^24, weight y = ∑ i,
      (Verifier.uses (S.argParams steps) ch ρ i).coefficient * Lib.eqAt (st i).point y) :
    matrixPart pinnedRows point (Verifier.laneForm (S.argParams steps) ch ρ) ch.omega weight =
      (S.vf steps).matrixPart st ch ρ := by
  let P := S.argParams steps
  change ∀ i : Fin P.claims, (Verifier.uses P ch ρ i).point = List.ofFn point at shared
  let rel := laneRowsBase 7 (fun i => layOf batch28 (claimAt steps i).1)
    (fun i => privOf batch28 (claimAt steps i).1)
  let linked := linkRows 4 ++ pinnedRows.map (Row.shift 9)
  let cs := compiled28 linked
  let R := relation28 layout28 (cs.toSpec.priv cs.pubSet)
  let form := Verifier.laneForm P ch ρ
  let row := fun y => weightedRow R y 4 (fun m => ch.omega ^ (17 + m))
    (fun s => slotValue 64 (2^18) (List.ofFn point) R.ratio (Algebra.conjugate 64 form)
      (R.start s) (R.width s))
  have fit : linked.length ≤ 2^24 := by
    have len : (linkRows 4 : List (Row Q)).length = 8 := by simp [linkRows]
    unfold linked
    rw [List.length_append, len, List.length_map]
    have dims := Circuit.Key28.dimensions h8 pinned chain fields28
    rw [pinnedRows_eq h8, circuitRows, assemble, List.length_append, List.length_map,
      dims.2.1, chainApp_block_sized.2]
    decide
  have same (i : Fin P.claims) : rel i.val = R := by
    have eq := laneRowsBase_val 7 (fun j => layOf batch28 (claimAt steps j).1)
      (fun j => privOf batch28 (claimAt steps j).1) i
    refine eq.trans ?_
    unfold R cs linked
    rw [pinnedRows_eq h8]
    rfl
  have claim (i : Fin P.claims) :
      Verifier.claimPass P rel Fin.val ch ρ i
        ((Verifier.uses P ch ρ i).coefficient, (st i).point) =
      ∑ y ∈ range R.rows, ((Verifier.uses P ch ρ i).coefficient * Lib.eqAt (st i).point y) * row y := by
    unfold Verifier.claimPass Verifier.rowValue Verifier.slots
    rw [same, shared, mul_sum]
    exact sum_congr rfl fun y _ => (mul_assoc _ _ (row y)).symm
  refine Eq.trans ?_ (by_claim P rel st ch ρ).symm
  rw [matrixPart, ← matrix_linked, matrixRows_eq linked fit]
  simp only [claim]
  conv_rhs => rw [sum_comm]
  refine sum_congr rfl fun y hy => ?_
  rw [Nat.zero_add, weights y (mem_range.mp hy), sum_mul]

section TwoStep

variable {z0 zn : State} (rf : ReplayedFile (twoStep z0 zn))

private theorem point_length (main : 24 ≤ rf.file.main.1.val) :
    (uses rf running).point.length = 18 := by
  change (((List.ofFn rf.draws.rho).take 24).drop 6).length = 18
  rw [List.length_drop, List.length_take, List.length_ofFn, min_eq_left main]

private theorem sum_claims (f : Fin (claimCount steps) → E) :
    ∑ i, f i = f running + f fresh :=
  Fin.sum_univ_two f

private theorem checked_matrix (main : 24 ≤ rf.file.main.1.val) (pp : State) (freshFinal : E) :
    let checks := namedChecks pinnedRows (twoStep z0 zn 0) pp (rf.file.parts 0) (rf.draws.fresh 0)
      freshFinal (uses rf running) (uses rf fresh)
    checks.running (rf.file.named running) = true →
    checks.fresh (rf.file.named fresh) = true →
    checkClaimsAndComputeMatrix rf pp freshFinal = .ok (checks,
      matrixPart pinnedRows (pointFn 18 (uses rf running).point) (laneForm rf) rf.draws.omega checks.rowWeight) := by
  intro checks runOk freshOk
  unfold checks at runOk freshOk
  simp only [checkClaimsAndComputeMatrix, point_length rf main, beq_self_eq_true, runOk, freshOk, ite_true]
  rfl

private theorem replay_points (S : RadixCompressSetup 7 batch28)
    (four : S.lookups = 4)
    (span : (S.layout steps).spanVars = Key28Schedule.tableSpan (List.ofFn steps)) :
    let path := ReplayedFile.path (twoStep z0 zn) h8 pinned chain fields28 S four span rf
    let st := path.statement h8 pinned chain fields28 S rf.file
    (st running).point = List.ofFn (rf.file.parts 0).running.r ∧
      (st fresh).point = List.ofFn (rf.draws.fresh 0).rho := by
  intro path st
  refine ⟨rfl, ?_⟩
  change List.ofFn (pointFn 24 (List.ofFn (rf.draws.fresh 0).rho)) = _
  exact ofFn_pointFn List.length_ofFn

private theorem shared_point (main : 24 ≤ rf.file.main.1.val)
    (u : Fin (claimCount steps) → Algebra.Use E) (eq : ∀ i, u i = uses rf i)
    (i : Fin (claimCount steps)) :
    (u i).point = List.ofFn (pointFn 18 (uses rf running).point) := by
  have same : (uses rf i).point = (uses rf running).point := by
    simp only [uses, Key28Schedule.placedLayout]
  exact (congrArg Algebra.Use.point (eq i)).trans
    (same.trans (ofFn_pointFn (point_length rf main)).symm)

private theorem weight_sum (u : Fin (claimCount steps) → Algebra.Use E) (eq : ∀ i, u i = uses rf i)
    (p : Fin (claimCount steps) → List E)
    (hr : p running = List.ofFn (rf.file.parts 0).running.r)
    (hf : p fresh = List.ofFn (rf.draws.fresh 0).rho) (y : ℕ) :
    (uses rf running).coefficient * Lib.eqAt (List.ofFn (rf.file.parts 0).running.r) y +
      (uses rf fresh).coefficient * Lib.eqAt (List.ofFn (rf.draws.fresh 0).rho) y =
      ∑ i, (u i).coefficient * Lib.eqAt (p i) y := by
  rw [sum_claims, eq, eq, hr, hf]

theorem uses_eq (S : RadixCompressSetup 7 batch28)
    (four : S.lookups = 4)
    (span : (S.layout steps).spanVars = Key28Schedule.tableSpan (List.ofFn steps))
    (layout : S.layout steps = Key28Schedule.placedLayout rf.row steps) :
    let path := ReplayedFile.path (twoStep z0 zn) h8 pinned chain fields28 S four span rf
    Verifier.uses (S.argParams steps) path.aggregate.challenges (List.ofFn rf.draws.rho) = uses rf := by
  intro path
  funext i
  let ρ := List.ofFn rf.draws.rho
  change Algebra.Use.mk (rf.draws.mu ^ i.val * ((S.layout steps).witness i).selector ρ)
    ((ρ.take ((S.layout steps).witness i).vars).drop 6) (2^18) = _
  rw [layout]
  rfl

theorem matrixPart_twoStep_eq (S : RadixCompressSetup 7 batch28)
    (four : S.lookups = 4)
    (span : (S.layout steps).spanVars = Key28Schedule.tableSpan (List.ofFn steps))
    (layout : S.layout steps = Key28Schedule.placedLayout rf.row steps)
    (main : 24 ≤ rf.file.main.1.val) (pp : State) (freshFinal : E) :
    let checks := namedChecks pinnedRows (twoStep z0 zn 0) pp (rf.file.parts 0) (rf.draws.fresh 0)
      freshFinal (uses rf running) (uses rf fresh)
    let path := ReplayedFile.path (twoStep z0 zn) h8 pinned chain fields28 S four span rf
    let st := path.statement h8 pinned chain fields28 S rf.file
    checks.running (rf.file.named running) = true →
    checks.fresh (rf.file.named fresh) = true →
    checkClaimsAndComputeMatrix rf pp freshFinal = .ok (checks,
      (S.vf steps).matrixPart st path.aggregate.challenges (List.ofFn path.aggregate.rho)) := by
  intro checks path st runOk freshOk
  let ch : Verifier.Challenges (S.argParams steps) := path.aggregate.challenges
  let ρ := List.ofFn rf.draws.rho
  let point := pointFn 18 (uses rf running).point
  have use_eq := congrFun (uses_eq h8 rf S four span layout)
  have shared := shared_point rf main (Verifier.uses (S.argParams steps) ch ρ) use_eq
  have weights (y : ℕ) (hy : y < 2^24) :
      checks.rowWeight y = ∑ i : Fin (claimCount steps),
        (Verifier.uses (S.argParams steps) ch ρ i).coefficient * Lib.eqAt (st i).point y := by
    refine (namedChecks_rowWeight_eq pinnedRows (twoStep z0 zn 0) pp (rf.file.parts 0) (rf.draws.fresh 0)
      freshFinal (uses rf running) (uses rf fresh) y hy).trans ?_
    have pts := replay_points h8 rf S four span
    exact weight_sum rf (Verifier.uses (S.argParams steps) ch ρ) use_eq
      (fun i => (st i).point) pts.1 pts.2 y
  have form : Verifier.laneForm (S.argParams steps) ch ρ = laneForm rf := rfl
  have omega_eq : ch.omega = rf.draws.omega := rfl
  have matrix := matrixPart_eq_matrixPass h8 S st ch ρ point checks.rowWeight shared weights
  rw [form, omega_eq] at matrix
  exact (checked_matrix rf main pp freshFinal runOk freshOk).trans
    (congrArg (fun m => Except.ok (checks, m)) matrix)

end TwoStep

end ProtogaLattice.Exec.IVC.Lane.Key28Checks
