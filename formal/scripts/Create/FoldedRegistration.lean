import scripts.Create.JointCells
import scripts.Create.FoldedProof
import scripts.Create.PinnedKey

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC Lane
open CompressedArgument CompressedTranscript CompressedPrefix
open Compression.Algebra Compression.Lib
open private LaneData LaneData.mk LaneData.circuit LaneData.pp LaneData.statement
  matrixCells coefficient publicWord start width positions layout verify from scripts.Create.FoldedCheck
open private known sparseRow sparse Registered Registered.mk Registered.digest from scripts.Create.FoldedProof
open private pinnedKey pinnedKey_bytes from scripts.Create.PinnedKey
attribute [local instance] Circuit.fact_nonSquare_v1

namespace CreateHistory.Folded

open Finset
open Circuit (v1LaneFirstColumn v1LaneFirstRow CellBlock)
open Export.LanePackage (xc lfOps lane_h8 xc_alone_v1)
open Export.Package (ppDigestS ppDigestS_eq)
open Compression.Verifier (Factored)
local notation "Q" => Params.v1Modulus
local notation "seed" => ScheduledFile.pinnedSeed
local notation "W" => (Array (Fin Q))

variable {e : ℕ}

private def encodeCell (c : FqCell Q (2^25) (2^e)) : Cell :=
  ⟨c.row, c.col, c.val⟩

private def physical (cs : FqCCS Q (2^25) (2^e) 4) (ss : List Span) : Assembly :=
  ⟨Array.ofFn fun m => ((cs.mats m).map encodeCell).toArray,
   (0 :: (List.replicate (v1LaneFirstColumn - 1) 41 ++ ss.map (Span.width 41))).toArray⟩

section
variable (cs : FqCCS Q (2^25) (2^e) 4) (ss : List Span)
local notation "a" => (physical cs ss)

private theorem cells_eq (m : Fin 4) :
    (matrixCells a m).toList = (cs.mats m).map encodeCell := by
  simp [matrixCells, physical, m.isLt]

private theorem cells_rows (m : Fin 4) :
    ∀ c ∈ (matrixCells a m).toList, c.row < 2^25 := by
  rw [cells_eq]
  intro c h
  obtain ⟨x,_,rfl⟩ := List.mem_map.mp h
  exact x.row.isLt

private def pushOffset (p : ℕ × Array ℕ) (w : ℕ) := (p.1 + w, p.2.push p.1)

private theorem offsets (xs : List ℕ) :
    let p := xs.foldl pushOffset (0,#[])
    p.1 = xs.sum ∧ p.2.size = xs.length ∧
    ∀ j, p.2[j]? = if j < xs.length then some (xs.take j).sum else none := by
  induction xs using List.reverseRecOn with
  | nil => simp
  | append_singleton xs x ih =>
    obtain ⟨total, size, get⟩ := ih
    simp only [List.foldl_append, List.foldl_cons, List.foldl_nil, pushOffset,
      Array.size_push, List.sum_append, List.sum_singleton, List.length_append, List.length_singleton,
      total, size, true_and]
    intro j
    rw [Array.getElem?_push, size, get]
    split_ifs <;> first | rfl | omega | (subst j; simp) |
      simp [List.take_append_of_le_length (show j ≤ xs.length by omega)]

private theorem positions_eq (xs : Array ℕ) (j : ℕ) :
    (positions xs)[j]? = if j < xs.toList.length then some (xs.toList.take j).sum else none := by
  rw [positions, ← Array.foldl_toList]
  exact (offsets xs.toList).2.2 j

private theorem sum_widths (xs : List Span) :
    (xs.map (Span.width 41)).sum = spanLanes 41 xs := by
  induction xs with
  | nil => simp [spanLanes]
  | cons x xs ih => rw [List.map_cons, List.sum_cons, ih, spanLanes_cons]

private theorem placementAux (head : ℕ) (hp : 0 < head) (j : ℕ) :
    let widths := (0 :: (List.replicate (head-1) 41 ++ ss.map (Span.width 41))).toArray
    ((positions widths)[j]?.getD 0, widths[j]?.getD 0) = spanPlace 41 head ss j := by
  simp only [positions_eq, List.getElem?_toArray,
    List.length_cons, List.length_append, List.length_map, List.length_replicate]
  cases j with
  | zero => simp [spanPlace]
  | succ n =>
    simp only [List.take_succ_cons, List.sum_cons, zero_add, List.getElem?_cons_succ,
      spanPlace, Nat.succ_ne_zero, ite_false, Nat.add_sub_cancel]
    by_cases h : n + 1 < head
    · have hn : n < (List.replicate (head-1) 41).length := by rw [List.length_replicate]; omega
      rw [ite_eq_left (by omega), List.take_append_of_le_length hn.le, List.take_replicate,
        min_eq_left (by omega), List.sum_replicate_nat, Nat.mul_comm, List.getElem?_append_left hn,
        List.getElem?_replicate, ite_eq_left (by omega), ite_eq_left h]
      rfl
    · have hn : (List.replicate (head-1) 41).length ≤ n := by rw [List.length_replicate]; omega
      rw [ite_eq_right h, List.getElem?_append_right hn, List.take_append, List.take_of_length_le hn,
        List.length_replicate, List.sum_append, List.sum_replicate_nat, Nat.mul_comm,
        ← List.map_take, sum_widths, List.getElem?_map, show n - (head-1) = n + 1 - head by omega]
      cases hit : ss[n+1-head]? with
      | none =>
        have := List.getElem?_eq_none_iff.mp hit
        rw [ite_eq_right (by omega)]
        rfl
      | some s =>
        have := (List.getElem?_eq_some_iff.mp hit).choose
        rw [ite_eq_left (by omega)]
        rfl

private theorem placement (j : ℕ) :
    (start a j, width a j) = spanPlace 41 v1LaneFirstColumn ss j :=
  placementAux ss v1LaneFirstColumn (by decide) j
end

private theorem roundtrip (x : Fin Q) : Fin.ofNat Q x.val = x :=
  Fin.ext (Nat.mod_eq_of_lt x.isLt)

section
variable (cs : FqCCS Q (2^25) (2^e) 4) (ss : List Span)
local notation "A" => (physical cs ss)
local notation "C" => (cs.toSpec.priv cs.pubSet)
local notation "ι" => algebraMap Base E

private theorem dot (m : Fin 4) (y : Fin 25 → Bool) (v : ℕ → Base) :
    ((matrixCells A m).toList.map fun c =>
      if c.row = (binEquiv 25 y).val then toZ (Fin.ofNat Q c.value) * v c.col else 0).sum =
      ∑ b, cs.toSpec.M m y b * v (binEquiv e b) := by
  rw [cells_eq]
  have h := FqCCS.toZ_mulVecC cs m (fun j => ofZ (v j)) y
  simp only [Protocols.FieldCCS.mulVec, toZ_ofZ] at h
  refine Eq.trans ?_ h
  unfold FqCCS.mulVecC
  induction cs.mats m with
  | nil => simp [toZ_zero]
  | cons x xs ih =>
    simp only [List.map_cons, List.sum_cons, encodeCell, Fin.val_inj, roundtrip, ih]
    by_cases h : x.row = binEquiv 25 y <;>
      simp [h, toZ_add, toZ_mul, toZ_ofZ]

private def knownValue (words : W) (n : ℕ) : Base :=
  if n = 0 then 1 else if n ≤ 8 then toZ (words[n-1]?.getD 0) else 0

private theorem known_dot (m : Fin 4) (y : Fin 25 → Bool) (words : W) :
    sparseRow (matrixCells A m).toList (known words) (binEquiv 25 y) =
    ι (∑ b, cs.toSpec.M m y b * knownValue words (binEquiv e b)) := by
  rw [← dot cs ss m y (knownValue words), map_list_sum, List.map_map]
  apply congrArg List.sum
  refine List.map_congr_left fun c _ => ?_
  simp only [Function.comp_apply, known, knownValue, coefficient, publicWord, apply_ite (ι),
    map_zero, map_one, map_mul, Fq2.algebraMap_eq, ofZ_toZ]
  by_cases h : c.col = 0
  · simp [h]
  by_cases k : c.col ≤ 8 <;> simp [h,k]

private theorem constant (m : Fin 4) (y : Fin 25 → Bool) :
    (C).M m y (fun _ => false) = cs.toSpec.M m y (fun _ => false) := by
  have z := (binEquiv_eq_zero_iff e (fun _ => false)).mpr rfl
  simp only [Protocols.FieldCCS.priv, FqCCS.pubSet, mem_filter, mem_univ, true_and,
    FqCCS.isPub, decide_eq_true_eq, z, lt_self_iff_false, false_and, ite_false]

private theorem running_row (m : Fin 4) (y : Fin 25 → Bool) :
    sparseRow (matrixCells A m).toList (known #[]) (binEquiv 25 y) =
    ι ((C).M m y (fun _ => false)) := by
  rw [known_dot, constant]
  simp only [knownValue, binEquiv_eq_zero_iff, Array.getElem?_empty, Option.getD_none, toZ_zero,
    ite_self, mul_ite, mul_one, mul_zero, sum_ite_eq', mem_univ, ite_true]

private theorem word_public (hw : cs.w = 4) (x : Fin (cs.w+cs.w) → Fin Q) (b : Fin e → Bool) :
    knownValue (Array.ofFn x) (binEquiv e b) =
      (if b = (fun _ => false) then 1 else 0) +
      (if b ∈ cs.pubSet then cs.pubVals x b else 0) := by
  simp only [knownValue, ← binEquiv_eq_zero_iff, FqCCS.pubSet, mem_filter, mem_univ, true_and, FqCCS.isPub, decide_eq_true_eq,
    FqCCS.pubVals, FqCCS.pubAt, Array.getElem?_ofFn]
  split_ifs <;> first | omega | simp

private theorem fresh_row (hw : cs.w = 4) (m : Fin 4) (y : Fin 25 → Bool)
    (x : Fin (cs.w+cs.w) → Fin Q) :
    sparseRow (matrixCells A m).toList (known (Array.ofFn x)) (binEquiv 25 y) =
      ι ((C).M m y (fun _ => false)) + ι (∑ b ∈ cs.pubSet, cs.toSpec.M m y b * cs.pubVals x b) := by
  rw [known_dot, constant, ← map_add]
  simp [word_public cs hw, mul_add, mul_ite, sum_add_distrib, FqCCS.pubSet, sum_filter]

end

private def digitWeight (first count x : ℕ) : Base :=
  if first ≤ x ∧ x < first + count then 3 ^ (x - first) else 0

private theorem digit_sum (first count x : ℕ) :
    (∑ d : Fin count, if first + d.val = x then (3 : Base)^d.val else 0) =
      digitWeight first count x := by
  by_cases h : first ≤ x
  · have he : ∀ d : ℕ, first+d = x ↔ d = x-first := by intro; omega
    rw [Fin.sum_univ_eq_sum_range (fun d => if first+d = x then (3 : Base)^d else 0)]
    simp only [he, sum_ite_eq', mem_range, digitWeight, h, true_and]
    split_ifs <;> first | rfl | omega
  · have he : ∀ d : ℕ, first+d ≠ x := by intro; omega
    simp [digitWeight, he, h]

section
variable (cs : FqCCS Q (2^25) (2^e) 4) (ss : List Span)
local notation "A" => (physical cs ss)
local notation "L" => (LaneLayoutC.span (spanLayoutC e (2^19) 64 41 v1LaneFirstColumn ss))
local notation "C" => (cs.toSpec.priv cs.pubSet)
local notation "place" => (spanPlace 41 v1LaneFirstColumn ss)

private theorem digits_fit (budget : spanElements 64 41 v1LaneFirstColumn ss ≤ 2^19)
    (b : Fin e → Bool) : (L).width b = (place (binEquiv e b)).2 := by
  change spanWidth e (2^19) 64 41 v1LaneFirstColumn ss b = _
  unfold spanWidth
  split
  · rfl
  · by_contra h
    have bound := spanPlace_end_le (Nat.pos_of_ne_zero (Ne.symm h))
    unfold spanElements at budget
    omega

private theorem run_entry (budget : spanElements 64 41 v1LaneFirstColumn ss ≤ 2^19)
    (m : Fin 4) (y : Fin 25 → Bool) (x : ℕ) :
    (Compress.Lane.runRows (ℓ₀ := 6) (ℓ₁ := 19) L C).matrices.entry m (binEquiv 25 y) x =
    ∑ b, (if b = (fun _ => false) then 0 else (C).M m y b) *
      digitWeight (place (binEquiv e b)).1 (place (binEquiv e b)).2 x := by
  have guard : m.val < 4 ∧ (binEquiv 25 y).val < 2^25 := ⟨m.isLt, (binEquiv 25 y).isLt⟩
  have slot : ∀ j : ℕ, (j ≤ x ∧ x < j+1) ↔ j = x := by intro; omega
  simp only [Compress.Lane.runRows, Factored.matrices, dite_eq_left guard, Fin.eta,
    Equiv.symm_apply_apply, List.map_map, Function.comp_def, Factored.run, sum_map_toList,
    one_pow, mul_one, slot]
  rw [Fintype.sum_sigma]
  refine sum_congr rfl fun b _ => ?_
  rw [← digits_fit ss budget b, ← digit_sum, mul_sum]
  refine sum_congr rfl fun d _ => ?_
  have loc : 2^6 * (((L).lane ⟨b,d⟩).1 : ℕ) + ((L).lane ⟨b,d⟩).2 =
      (place (binEquiv e b)).1 + d := Nat.div_add_mod _ 64
  rw [loc, mul_ite, mul_zero]

attribute [local irreducible] physical

private theorem sparse_entry (m : Fin 4) (y : Fin 25 → Bool) (x : ℕ) :
    (sparse A).matrices.entry m (binEquiv 25 y) x =
    ∑ b, cs.toSpec.M m y b *
      (if 8 < (binEquiv e b).val then
        digitWeight (place (binEquiv e b)).1 (place (binEquiv e b)).2 x else 0) := by
  let v := fun j => if 8 < j then digitWeight (place j).1 (place j).2 x else 0
  refine Eq.trans ?_ (dot cs ss m y v)
  simp only [Factored.matrices, Factored.run, sparse, List.map_map, Function.comp_def]
  apply congrArg List.sum
  refine List.map_congr_left fun c _ => ?_
  unfold v
  have hs := congrArg Prod.fst (placement cs ss c.col)
  have hw := congrArg Prod.snd (placement cs ss c.col)
  dsimp only at hs hw
  simp only [digitWeight, hs, hw]
  split_ifs <;> first | rfl | omega | simp

private theorem column_scale (hw : cs.w = 4) (m : Fin 4) (y : Fin 25 → Bool)
    (b : Fin e → Bool) (t : Base) :
    cs.toSpec.M m y b * (if 8 < (binEquiv e b).val then t else 0) =
      (if b = (fun _ => false) then 0 else (C).M m y b) * t := by
  simp only [Protocols.FieldCCS.priv, FqCCS.pubSet, mem_filter, mem_univ, true_and,
    FqCCS.isPub, decide_eq_true_eq, hw, ← binEquiv_eq_zero_iff]
  split_ifs <;> first | omega | simp

private theorem sum_cells_zero {xs : List Cell} {f : Cell → Base} (h : ∀ c ∈ xs, f c = 0) :
    (xs.map f).sum = 0 := by
  refine List.sum_eq_zero fun _ hv => ?_
  obtain ⟨c,hc,rfl⟩ := List.mem_map.mp hv
  exact h c hc

private theorem matrix_entry (hw : cs.w = 4)
    (budget : spanElements 64 41 v1LaneFirstColumn ss ≤ 2^19)
    (m row x : ℕ) :
    (sparse A).matrices.entry m row x = (Compress.Lane.runRows (ℓ₀ := 6) (ℓ₁ := 19) L C).matrices.entry m row x := by
  by_cases h : m < 4 ∧ row < 2^25
  · obtain ⟨y, hy⟩ := (binEquiv 25).surjective ⟨row,h.2⟩
    have hr : (binEquiv 25 y).val = row := congrArg Fin.val hy
    rw [← hr, sparse_entry cs ss ⟨m,h.1⟩, run_entry cs ss budget ⟨m,h.1⟩]
    exact sum_congr rfl fun b _ => column_scale cs hw _ _ b _
  · have empty : (Compress.Lane.runRows (ℓ₀ := 6) (ℓ₁ := 19) L C).matrices.entry m row x = 0 := by
      simp only [Compress.Lane.runRows, Factored.matrices, dite_eq_right h, List.map_nil, List.sum_nil]
    rw [empty]
    by_cases hm : m < 4
    · have hr : ∀ c ∈ (matrixCells A m).toList, c.row ≠ row :=
        fun c hc => ne_of_lt (lt_of_lt_of_le (cells_rows cs ss ⟨m,hm⟩ c hc) (by omega))
      simp only [Factored.matrices, Factored.run, sparse, List.map_map, Function.comp_def]
      refine sum_cells_zero fun c hc => ?_
      simp [hr c hc]
    · simp [Factored.matrices, sparse, matrixCells, physical, Array.getElem?_ofFn, hm]

private theorem matrices_eq (hw : cs.w = 4)
    (budget : spanElements 64 41 v1LaneFirstColumn ss ≤ 2^19) :
    (sparse A).matrices = (Compress.Lane.runRows (ℓ₀ := 6) (ℓ₁ := 19) L C).matrices := by
  rw [Factored.matrices, Factored.matrices, Compression.Verifier.Matrices.mk.injEq]
  exact ⟨rfl,rfl,funext fun m => funext fun row => funext (matrix_entry cs ss hw budget m row)⟩

end

attribute [local irreducible] physical LaneIVC.pp deriveKey Duplex.hash

section
variable {k : ℕ} (h8 : 4 + 4 < 2^e) (blocks : Fin k → Circuit.Block Q 4)
  (ss : Fin k → List Span) (st : Fin k → Statement)

local notation "X" => v1Runs h8 seed blocks ss

private noncomputable def setup : CompressSetup X where
  A := deriveKey Q 64 17 (2^19) seed
  key _ := rfl
  idx _ := rfl
  lookups := 4
  rowVars := 5
  layout := layout
  columnVars _ := 2
  zeros ns := ((CompressedSchedule.pick (List.ofFn ns)).getD (0,0)).2 -
    tableSpan (List.ofFn ns) - 2

private noncomputable def expandedLane (c : Fin k) : LaneData :=
  LaneData.mk (physical (X c).dk.cs (ss c)) (X c).ppElems (st c)

private theorem expanded_registered
    (budget : ∀ c, spanElements 64 41 v1LaneFirstColumn (ss c) ≤ 2^19) :
    Registered h8 blocks ss (expandedLane h8 blocks ss st) := by
  refine Registered.mk rfl (fun c => cells_rows (X c).dk.cs (ss c))
    (fun c => matrices_eq (X c).dk.cs (ss c) rfl (budget c))
    (fun c => running_row (X c).dk.cs (ss c)) ?_
  intro c p m y
  exact fresh_row (X c).dk.cs (ss c) rfl m y
    (CompressedPrefix.run h8 seed blocks ss c (st c) p).fresh.2

end

private def exponent (C : CellBlock Q) := max 17 (Nat.clog 2 (v1LaneFirstColumn + C.k))

private theorem fits_columns (C : CellBlock Q) (fits : exponent C ≤ e) :
    v1LaneFirstColumn + C.k ≤ 2^e := by
  exact (Nat.le_pow_clog (by decide : 1 < 2) _).trans
    (Nat.pow_le_pow_right two_pos (le_trans (le_max_right ..) fits))

set_option compiler.extract_closed false in
private def prefixCCS (_ : Unit) :=
  (xc lane_h8 ⟨0, []⟩ [] [] (Circuit.rows (lfOps lane_h8 ⟨0, []⟩ []))).dk.cs

set_option compiler.extract_closed false in
private def assembled (C : CellBlock Q) (fits : exponent C ≤ e) :=
  Circuit.assembleCells 4 26 v1LaneFirstRow v1LaneFirstColumn
    ((prefixCCS ()).padCols (Circuit.v1_lane17_le (fits_columns C fits))) C

private theorem assembled_eq (C : CellBlock Q) (fits : exponent C ≤ e) :
    assembled C fits =
    Circuit.assembleCells 4 26 v1LaneFirstRow v1LaneFirstColumn
      ((Circuit.v1LaneAlone lane_h8).padCols (Circuit.v1_lane17_le (fits_columns C fits))) C := by
  rw [assembled, prefixCCS, xc_alone_v1]

private def physicalLane (C : CellBlock Q) (ss : List Span) (st : Statement)
    (fits : exponent C ≤ e) : LaneData :=
  let compiled := assembled C fits
  withTab compiled.mats fun mats =>
  let cs := { compiled with mats := mats }
  let pp := ppDigestS Duplex.v1 Params.v1.words seed 17 (2^19) cs (spanWords v1LaneFirstColumn ss)
  withTab (fun j : Fin 4 => (Duplex.elemsOfBytes (q := Q) pp).getD j.val 0) fun key =>
    LaneData.mk (physical cs ss) key st

attribute [local irreducible] ppDigest

section
variable {k : ℕ} [NeZero k] (cells : Fin k → CellBlock Q) (ss : Fin k → List Span)
  (st : Fin k → Statement) (fits : ∀ c, exponent (cells c) ≤ e)
local notation "B" => (fun c => Circuit.Block.ofCells (zw := 4) (cells c))
local notation "lanes" => (fun c => physicalLane (cells c) (ss c) (st c) (fits c))

include fits in
private theorem state_room : 4+4 < 2^e := by
  have h := fits_columns (cells 0) (fits 0)
  unfold v1LaneFirstColumn at h
  omega

local notation "h8" => (state_room cells fits)
local notation "X" => v1Runs h8 seed B ss

variable (well : ∀ c, (cells c).WellFormed 4)
  (rows : ∀ c, v1LaneFirstRow + (cells c).used ≤ 2^25)
  (counts : ∀ c, (ss c).length = (cells c).k)
  (budget : ∀ c, spanElements 64 41 v1LaneFirstColumn (ss c) ≤ 2^19)

include well rows counts budget fits in
private theorem registered : Registered h8 B ss lanes := by
  have eq : lanes = expandedLane h8 B ss st := by
    funext c
    have hc : assembled (cells c) (fits c) = (X c).dk.cs := by
      rw [assembled_eq]
      exact (Circuit.v1_laneAssembleCells h8 seed (cells c) (ss c) (well c) (rows c)
        (fits_columns (cells c) (fits c)) (counts c) (budget c)).2
    have hp : (X c).pp = ppDigest Q Duplex.v1 Params.v1.words seed 17 (2^19)
        (assembled (cells c) (fits c)) (spanWords v1LaneFirstColumn (ss c)) := by
      rw [assembled_eq]
      exact Circuit.v1_lanePp h8 seed (cells c) (ss c) (well c) (rows c)
        (fits_columns (cells c) (fits c)) (counts c) (budget c)
    simp only [physicalLane, withTab, expandedLane, ppDigestS_eq, ← hp]
    rw [hc]
    rfl
  rw [eq]
  exact expanded_registered h8 B ss st budget

open Classical AdaptiveFoldGame in
include well rows counts budget fits in
private theorem verify_physical_runs_iff (bytes : Bytes) :
    verify lanes bytes = .ok () ↔
      ∃ f, CompressedVerifiedFile.read st pinnedKey (fun c => (X c).ppElems) bytes = some f ∧
        AkitaRegisteredJoin.verifyRegisteredBits st h8 seed B ss (setup h8 B ss) rfl rfl
          pinnedKey false (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1))
          0 AkitaSetupPage.pageSize (seedBits bytes) =
            some (CompressedVerifiedFile.File.runs st h8 seed B ss f) := by
  have r := registered cells ss st fits well rows counts budget
  rw [← Registered.digest r]
  exact verify_runs_iff h8 B ss (setup h8 B ss) lanes pinnedKey pinnedKey_bytes bytes r

end

section Registration

open JointCircuit
open private cells spans accept accepted from scripts.Create.JointCells

variable (r : Fin 3 → Registration) (st : Fin 3 → Statement)

local notation "C" => (fun i => cells (r i))
local notation "ss" => (fun i => spans (r i))
local notation "B" => (fun i => Circuit.Block.ofCells (zw := 4) (C i))

private def batchExponent := univ.sup fun i => exponent (C i)

private theorem fits_batch (i : Fin 3) : exponent (C i) ≤ batchExponent r :=
  le_sup (f := fun i => exponent (C i)) (mem_univ i)

private def verifyRegistered (bytes : Bytes) : Except String Unit :=
  if (List.finRange 3).all fun i => accept (r i) then
    withTab (fun i => physicalLane (C i) (ss i) (st i) (fits_batch r i))
      fun lanes => verify lanes bytes
  else .error "invalid folded lane registration"

attribute [local irreducible] physicalLane verify CompressedVerifiedFile.read
  AkitaRegisteredJoin.verifyRegisteredBits

open Classical AdaptiveFoldGame in
private theorem verify_registered_runs_iff (bytes : Bytes) :
    let room := state_room C (fits_batch r)
    let runs := v1Runs room seed B ss
    verifyRegistered r st bytes = .ok () ↔
      (∀ i, accept (r i) = true) ∧
      ∃ f, CompressedVerifiedFile.read st pinnedKey (fun c => (runs c).ppElems) bytes = some f ∧
        AkitaRegisteredJoin.verifyRegisteredBits st room seed B ss (setup room B ss) rfl rfl
          pinnedKey false (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1))
          0 AkitaSetupPage.pageSize (seedBits bytes) =
            some (CompressedVerifiedFile.File.runs st room seed B ss f) := by
  simp only [verifyRegistered, List.all_eq_true, List.mem_finRange, forall_const]
  split
  · rename_i ok
    have bounds := fun i => accepted (ok i)
    rw [and_iff_right ok, withTab]
    exact verify_physical_runs_iff C ss st (fits_batch r)
      (fun i => (bounds i).1) (fun i => (bounds i).2.2.1) (fun i => (bounds i).2.1)
      (fun i => (bounds i).2.2.2.1) bytes
  · rename_i bad
    simp [bad]

open Memory.Joint

private def historyStatements (initial terminal : Fin 3 → Fin 3 → State)
    (lane : Fin 3) : Statement :=
  let calls := List.finRange 3
  let last := calls.foldl (fun prior i =>
    Ordered.link prior (initial i lane) 1 (terminal i lane)) 0
  ⟨calls.length, 0, last⟩

open Classical AdaptiveFoldGame in
private theorem verify_history_runs_iff
    (columns : ∀ c, v1LaneFirstColumn + (r c).spans.size =
      if c.val < 2 then 2486475 else 1221907)
    (initial terminal : Fin 3 → Fin 3 → State) (bytes : Bytes) :
    let room : 4 + 4 < 2^22 := by decide
    let statements := historyStatements initial terminal
    let runs := v1Runs room seed B ss
    verifyRegistered r statements bytes = .ok () ↔
      (∀ i, accept (r i) = true) ∧
      ∃ f, CompressedVerifiedFile.read statements pinnedKey (fun c => (runs c).ppElems) bytes = some f ∧
        AkitaRegisteredJoin.verifyRegisteredBits statements room seed B ss (setup room B ss) rfl rfl
          pinnedKey false (AkitaTerminalReplay.terminalPlan (AkitaTerminalCheck.openingArity - 1))
          0 AkitaSetupPage.pageSize (seedBits bytes) =
            some (CompressedVerifiedFile.File.runs statements room seed B ss f) := by
  have e : ∀ i, exponent (C i) = if i.val < 2 then 22 else 21 := by
    intro i
    change max 17 (Nat.clog 2 (v1LaneFirstColumn + (r i).spans.size)) = _
    rw [columns]
    split <;> decide
  have batch : batchExponent r = 22 := by
    apply le_antisymm
    · refine Finset.sup_le fun i _ => ?_
      rw [e]
      split <;> decide
    · have h := fits_batch r 0
      rw [e] at h
      exact h
  intro room
  clear_value room
  revert room
  rw [← batch]
  exact fun _ => verify_registered_runs_iff r (historyStatements initial terminal) bytes

end Registration

end CreateHistory.Folded

#audit_axioms CreateHistory.Folded.verify_physical_runs_iff private_in scripts.Create.FoldedRegistration
#audit_axioms CreateHistory.Folded.verify_history_runs_iff private_in scripts.Create.FoldedRegistration
#audit_axioms CreateHistory.Folded.verify_registered_runs_iff private_in scripts.Create.FoldedRegistration
