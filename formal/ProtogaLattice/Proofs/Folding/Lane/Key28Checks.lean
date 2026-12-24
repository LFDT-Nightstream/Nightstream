import ProtogaLattice.Implementation.Folding.Lane.Computation.Key28Checks

/-!
# Equivalence of executable key28 named checks with the compression specification

Proves `eqVal_eqTable`, `weightAt_rowWeights`, `colWeightZero_eq`, `claimCheck_iff`, `freshCheck_iff`, `namedChecks_iff`, and `namedChecks_twoStep_iff` for `Key28Checks`.
-/

namespace ProtogaLattice.Exec.IVC.Lane.Key28Checks

open ProtogaLattice.Compression
open Circuit CompressedArgument Key28File Key28Transcript Compress Compress.Lane
open Verifier (ClaimValues)
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64

local notation "Q" => ProtogaLattice.Params.v1Modulus
local instance : Inhabited E := ⟨0⟩

theorem eqTable_size {n : ℕ} (r : Fin n → E) : (eqTable r).size = 2 ^ n :=
  (eqVec r).size_toArray

theorem eqVal_eqTable {n : ℕ} (r : Fin n → E) (i : ℕ) (hi : i < 2 ^ n) :
    eqVal (eqTable r) i = Lib.eqAt (List.ofFn r) i := by
  let x := (binEquiv n).symm ⟨i, hi⟩
  have index : (binEquiv n x).val = i := congrArg Fin.val ((binEquiv n).apply_symm_apply ⟨i, hi⟩)
  rw [← index, eqAt_binEquiv, Compress.eqVal_cube, ← cubeGet_eqVec, eqVal,
    getElem!_pos _ _ (by rw [eqTable_size]; exact (binEquiv n x).isLt)]
  rfl

theorem weightAt_rowWeights (r : Fin 24 → E) (y : ℕ) (hy : y < 2 ^ 24) :
    weightAt (rowWeights r) y = Lib.eqAt (List.ofFn r) y := by
  have split := Verifier.eqAt_split 12 (List.ofFn r) y
  rw [take_ofFn (ℓ₀ := 12) (ℓ₁ := 12), drop_ofFn (ℓ₀ := 12) (ℓ₁ := 12)] at split
  simp only [weightAt, rowWeights, eqTable_size]
  rw [eqVal_eqTable _ _ (Nat.mod_lt _ (by decide)), eqVal_eqTable _ _ (by omega)]
  exact split

theorem evalKTerm_eq {F : Type} [Field F] [Algebra F E] (P : Verifier.Params F E)
    (st : Verifier.Statement P) (ch : Verifier.Challenges P) (ρ : List E) (c : Fin P.claims)
    (lanes : P.laneVars = 6) :
    evalKTerm (Verifier.laneForm P ch ρ) ch.omega (Verifier.uses P ch ρ c) (st c).point P.rows =
      (Verifier.uses P ch ρ c).coefficient *
        ((∑ h ∈ Finset.range P.lanes, Verifier.laneForm P ch ρ h * Verifier.evalLanes P st ch c h) *
          Algebra.prefixEquality (Verifier.uses P ch ρ c).point (P.shape c).blocks
            ((st c).point.drop P.laneVars)) := by
  simp only [evalKTerm, Verifier.evalLanes, Verifier.Params.lanes, lanes, ← mul_assoc]
  rfl

theorem namedChecks_rowWeight_eq (rs : List (Row Q)) (s : Statement) (pp : State)
    (part : Part s.steps) (d : FreshDraws24) (freshFinal : E) (runUse freshUse : Algebra.Use E)
    (y : ℕ) (hy : y < 2 ^ 24) :
    (namedChecks rs s pp part d freshFinal runUse freshUse).rowWeight y =
      runUse.coefficient * Lib.eqAt (List.ofFn part.running.r) y +
        freshUse.coefficient * Lib.eqAt (List.ofFn d.rho) y := by
  simp only [namedChecks, weightAt_rowWeights _ y hy]

private abbrev Cell := FqCell Q (2^24) (2^17)

private theorem fold_zero {rows cols : ℕ} (cs : FqCCS Q rows cols 4) (weight : ℕ → E) (m : Fin 4) :
    colWeightZero cs weight m =
      (((cs.mats m).filter fun c => c.col.val == 0).map fun c =>
        weight c.row.val * Fq2.ofBase c.val).sum := by
  unfold colWeightZero
  generalize cs.mats m = L
  suffices ∀ a : E, L.foldl (fun acc c =>
      if c.col.val == 0 then acc + weight c.row.val * Fq2.ofBase c.val else acc) a =
      a + ((L.filter fun c => c.col.val == 0).map fun c =>
        weight c.row.val * Fq2.ofBase c.val).sum by
    simpa using this 0
  induction L with
  | nil => simp
  | cons c L ih =>
    intro a
    rw [List.foldl_cons, ih, List.filter_cons]
    split <;> simp [add_assoc]

local notation "column" => colWeight (ℓ₀ := 6) (ℓ₁ := 18) (ℓz := 17)

theorem colWeightZero_eq {n z : ℕ} (cs : FqCCS Q (2^(6+n)) (2^z) 4) (weight : ℕ → E) (m : Fin 4) (r : Fin (6+n) → E)
    (hw : ∀ y < 2^(6+n), weight y = Lib.eqAt (List.ofFn r) y) :
    colWeightZero cs weight m =
      colWeight (ℓ₀ := 6) (ℓ₁ := n) (ℓz := z) (cs.toSpec.priv cs.pubSet) r m (fun _ => false) := by
  have zero : (binEquiv z fun _ => false).val = 0 := (binEquiv_eq_zero_iff _ _).mpr rfl
  have priv : (fun _ => false) ∉ cs.pubSet := by
    intro h
    have := (of_decide_eq_true (Finset.mem_filter.mp h).2).1
    rw [zero] at this
    exact (Nat.lt_irrefl 0) this
  rw [fold_zero, colWeight]
  simp only [Protocols.FieldCCS.priv, priv, ite_false, FqCCS.toSpec, sum_map_filter]
  generalize cs.mats m = L
  induction L with
  | nil => simp
  | cons c L ih =>
    have test (x : Fin (6+n) → Bool) :
        (c.row = binEquiv (6+n) x ∧ c.col = binEquiv z (fun _ => false)) ↔
          x = (binEquiv (6+n)).symm c.row ∧ c.col.val = 0 := by
      rw [Equiv.eq_symm_apply, eq_comm (a := c.row), Fin.ext_iff (a := c.col), zero]
    simp only [List.map_cons, List.sum_cons, map_add, mul_add, Finset.sum_add_distrib]
    rw [ih]
    apply congrArg (· + _)
    simp only [decide_eq_true_eq, test, beq_iff_eq]
    by_cases hc : c.col.val = 0
    · have h := eqAt_binEquiv r ((binEquiv (6+n)).symm c.row)
      rw [Equiv.apply_symm_apply] at h
      rw [ite_eq_left hc, hw _ c.row.isLt, h, ofBase_eq_algebraMap]
      simp only [hc, and_true, apply_ite (algebraMap Base E), map_zero, mul_ite, mul_zero,
        Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    · simp [hc]

local notation "bits28" => Protocols.binBits (by decide : 4 + 2 ≤ 2^3)
local notation "scale28" => laneScale (ℓ₀ := 6) (ℓ₁ := 18) bits28
local notation "acc28" => toLaneAcc (ℓ₁ := 18) (binEquiv 6) bits28

theorem claimCheck_iff {κ n z : ℕ} (acc : LaneAccC (RqC Q 64) E κ 6 n 4 3 1 64) (constant : Fin 4 → E) (named : Named)
    (cs : Protocols.FieldCCS Base (6 + n) z 4) (v : ClaimValues Base E)
    (commit : ∀ j (hj : j < κ), ∀ h < 64,
      v.commitment j h = cells (lv := 6) (RqC.toRq (acc.cm ⟨j,hj⟩)) h)
    (point : v.point = List.ofFn acc.r)
    (key : ∀ h : Fin 64, v.evalK h = named 0 h)
    (matrix : ∀ (m : Fin 4) (h : Fin 64), v.evalA m h = named m.succ h)
    (offset : ∀ m, constant m = colWeight (ℓ₀ := 6) (ℓ₁ := n) (ℓz := z) cs acc.r m (fun _ => false)) :
    claimCheck acc constant named = true ↔
      ClaimCheck Fq2.basis cs (toLaneAcc (binEquiv 6) bits28 acc) (laneScale (ℓ₀ := 6) bits28 acc) v := by
  let lanes : Named := Fin.cases (named 0) fun m h =>
    named m.succ h + constant m * Fq2.ofBase (acc.u.coeff h)
  have read (l : Fin 5) (h : Fin 64) :
      lanes l h = namedLanes cs v acc.r (RqC.toRq acc.u) l h := by
    cases l using Fin.cases with
    | zero => exact (key h).symm
    | succ m =>
      simp only [lanes, namedLanes, Fin.cases_succ, matrix, offset, cells,
        dite_eq_left (show h.val < 2^6 from h.isLt), RqC.cf_toRq, ofBase_eq_algebraMap]
      rfl
  have claims (l : Fin 5) :
      (fun a : Fin 2 => RqC.toRq (RqC.ofFn fun h => (lanes l h).coord a)) =
        Protocols.claimOf (namedClaims Fq2.basis cs v acc.r (RqC.toRq acc.u)) l := by
    funext a
    rw [RqC.toRq_eq_iff, RqC.zcoeff_ofFn]
    change _ = Math.Nega.cf Base (2^6) _
    simp only [Protocols.claimOf, namedClaims, Equiv.symm_apply_apply,
      LinearEquiv.apply_symm_apply, Fq2.basis_repr]
    exact funext fun h => by rw [read]
  rw [ClaimCheck]
  refine Iff.trans ?_ ((and_iff_right commit).trans (and_iff_right point)).symm
  rw [claimCheck, decide_eq_true_eq,
    ← (RqC.equivRq (q := Q) (N := 64)).injective.eq_iff, map_sum]
  refine iff_of_eq (congrArg (· = RqC.toRq acc.e) (Finset.sum_congr rfl fun a _ => ?_))
  rw [map_mul, map_sub, map_sum, RqC.equivRq_apply, toRq_pow]
  refine congrArg (_ * ·) (congrArg (· - RqC.toRq (acc.Y a)) (Finset.sum_congr rfl fun l _ => ?_))
  rw [RqC.equivRq_apply, congrFun (mulCoordC_eq _ _) a, claims l, stackCfC_eq, laneCfOfC_eq]
  rfl

theorem freshCheckFor_iff {κ n z : ℕ} (b : ℕ) (cs : FqCCS Q (2^(6+n)) (2^z) 4)
    (alpha : Fin (6+n) → E) (gamma : E) (rho : Fin (6+n) → E) (value : E) (offset : Fin 4 → E)
    (named : Named) (inputs : Fin (cs.w + cs.w) → Fin Q) (cm : Fin κ → RqC Q 64) (v : ClaimValues Base E)
    (commit : ∀ j (hj : j < κ), ∀ h < 64,
      v.commitment j h = cells (lv := 6) (RqC.toRq (cm ⟨j,hj⟩)) h)
    (point : v.point = List.ofFn rho)
    (key : v.evalK 0 = named 0 0)
    (matrix : ∀ m : Fin 4, v.evalA m 0 = named m.succ 0)
    (hoff : ∀ m, offset m = colWeight (ℓ₀ := 6) (ℓ₁ := n) (ℓz := z) (cs.toSpec.priv cs.pubSet) rho m (fun _ => false) +
      cs.toSpec.pubEval cs.pubSet (cs.pubVals inputs) m rho) :
    freshCheckFor b cs alpha gamma rho value offset named = true ↔
      FreshCheck (ℓ₀ := 6) (ℓ₁ := n) (ℓz := z) b cs.toSpec cs.pubSet (cs.pubVals inputs)
        (fun j => RqC.toRq (cm j)) alpha gamma rho value v := by
  rw [FreshCheck]
  refine Iff.trans ?_ ((and_iff_right commit).trans (and_iff_right point)).symm
  rw [freshCheckFor, freshValue, beq_iff_eq,
    combineC_eq, ← toFinset_rangeList, List.prod_toFinset _ (rangeList_nodup b), key]
  simp only [hoff, matrix, add_assoc]

theorem freshCheck_iff (cs : CCS) (d : FreshDraws24) (value : E) (offset : Fin 4 → E)
    (named : Named) (inputs : Fin (cs.w + cs.w) → Fin Q) (cm : Commitment) (v : ClaimValues Base E)
    (commit : ∀ j (hj : j < 16), ∀ h < 64,
      v.commitment j h = cells (lv := 6) (RqC.toRq (cm ⟨j,hj⟩)) h)
    (point : v.point = List.ofFn d.rho)
    (key : v.evalK 0 = named 0 0)
    (matrix : ∀ m : Fin 4, v.evalA m 0 = named m.succ 0)
    (hoff : ∀ m, offset m = column (cs.toSpec.priv cs.pubSet) d.rho m (fun _ => false) +
      cs.toSpec.pubEval cs.pubSet (cs.pubVals inputs) m d.rho) :
    freshCheck cs d value offset named = true ↔
      FreshCheck (ℓ₀ := 6) (ℓ₁ := 18) (ℓz := 17) 4 cs.toSpec cs.pubSet (cs.pubVals inputs)
        (fun j => RqC.toRq (cm j)) d.alpha d.gamma d.rho value v := by
  exact freshCheckFor_iff (n := 18) (z := 17) 4 cs d.alpha d.gamma d.rho value offset named
    inputs cm v commit point key matrix hoff

private theorem lowCells (f : Lin Q) (j : Fin (2^24)) (p : ℕ → Bool)
    (low : ∀ c, p c = true → c < 9) :
    ((Lin.ofConst f.const).shift 9 |>.cells (M := 2^17) j).filter (fun c => p c.col.val) =
      ((f.shift 9).cells (M := 2^17) j).filter (fun c => p c.col.val) := by
  rw [← Lin.formCells_toForm, ← Lin.formCells_toForm]
  simp only [Poseidon2.formCells, List.filter_filterMap, Lin.coeff_toForm]
  refine List.filterMap_congr fun c _ => ?_
  by_cases hc : p c.val = true
  · have lt := low _ hc
    have empty : ((f.shift 9).terms.filter fun t => t.1 = c.val) = [] := by
      refine List.filter_eq_nil_iff.mpr fun t ht he => ?_
      obtain ⟨t, _, rfl⟩ := List.mem_map.mp ht
      simp only [decide_eq_true_eq] at he
      omega
    rw [Lin.coeffAt, Lin.coeffAt, empty]
    rfl
  · split_ifs <;> simp [Option.filter, hc]

private def constants (r : Row Q) : Row Q :=
  ⟨.ofConst r.a.const, .ofConst r.b.const, .ofConst r.c.const, .ofConst r.s.const⟩

private theorem lowRows (rs : List (Row Q)) (p : ℕ → Bool) (low : ∀ c, p c = true → c < 9)
    (sel : Row Q → Lin Q) (shift : ∀ r, sel (r.shift 9) = (sel r).shift 9)
    (const : ∀ r, sel (constants r) = .ofConst (sel r).const) :
    (linRows 0 ((linkRows 4 ++ (rs.map constants).map (Row.shift 9)).map sel) : List Cell).filter
        (fun c => p c.col.val) =
      (linRows 0 ((linkRows 4 ++ rs.map (Row.shift 9)).map sel) : List Cell).filter
        (fun c => p c.col.val) := by
  simp only [linRows, List.map_append, List.zipIdx_append, List.flatMap_append, List.filter_append]
  congr 1
  simp only [List.zipIdx_map, List.flatMap_map, List.filter_flatMap]
  refine List.flatMap_congr fun x _ => ?_
  simp only [Prod.map_fst, Prod.map_snd, id_eq, shift, const]
  split
  · exact lowCells _ _ p low
  · rfl

private abbrev full (rs : List (Row Q)) : CCS := linkedCCS (2^24) 4 rs (2^17)

private theorem lowColumns (rs : List (Row Q)) (p : ℕ → Bool) (low : ∀ c, p c = true → c < 9)
    (m : Fin 4) :
    (((publicAndConstantCCS rs).val.mats m).filter fun c => p c.col.val) =
      (((full rs).mats m).filter fun c => p c.col.val) := by
  rw [full, linkedCCS, compile_eq]
  fin_cases m
  · exact lowRows rs p low Row.a (fun _ => rfl) (fun _ => rfl)
  · exact lowRows rs p low Row.b (fun _ => rfl) (fun _ => rfl)
  · exact lowRows rs p low Row.c (fun _ => rfl) (fun _ => rfl)
  · exact lowRows rs p low Row.s (fun _ => rfl) (fun _ => rfl)

private theorem constant_eq (rs : List (Row Q)) (r : Fin 24 → E) (m : Fin 4) :
    colWeightZero (publicAndConstantCCS rs).val (weightAt (rowWeights r)) m =
      column ((full rs).toSpec.priv (full rs).pubSet) r m (fun _ => false) := by
  rw [← colWeightZero_eq (n := 18) (z := 17) _ _ _ _ (weightAt_rowWeights r), fold_zero, fold_zero,
    lowColumns rs (· == 0) (by simp)]

private theorem public_eq (rs : List (Row Q)) (r : Fin 24 → E)
    (x : Fin (4 + 4) → Fin Q) (m : Fin 4) :
    pubValC (ℓn := 24) (ℓz := 17) (publicAndConstantCCS rs).val x r m =
      (full rs).toSpec.pubEval (full rs).pubSet ((full rs).pubVals x) m r := by
  refine Eq.trans ?_ (pubValC_eq (ℓn := 24) (ℓz := 17) (full rs) x r m)
  have eq := lowColumns rs (fun c => decide (0 < c ∧ c ≤ 4 + 4))
    (fun c hc => Nat.lt_succ_of_le (of_decide_eq_true hc).2) m
  have width : (full rs).w = 4 := rfl
  simp only [pubValC, FqCCS.isPub, FqCCS.pubAt, width, (publicAndConstantCCS rs).property, eq]
  rfl

private theorem fresh_full (rs : List (Row Q)) (d : FreshDraws24) (value : E)
    (offset : Fin 4 → E) (named : Named) :
    freshCheck (publicAndConstantCCS rs).val d value offset named =
      freshCheck (full rs) d value offset named := by
  have terms : (publicAndConstantCCS rs).val.terms = (full rs).terms := rfl
  simp only [freshCheck, freshCheckFor, freshValue, combineC, terms]

private theorem get_ofFn (f : Fin 4 → E) (m : Fin 4) : (Vector.ofFn f).get m = f m :=
  Vector.getElem_ofFn m.isLt

private theorem running_iff (rs : List (Row Q)) (s : Statement) (pp : State)
    (part : Part s.steps) (d : FreshDraws24) (value : E) (runUse freshUse : Algebra.Use E)
    (named : Named) (v : ClaimValues Base E)
    (commit : ∀ j (hj : j < 16), ∀ h < 64,
      v.commitment j h = cells (lv := 6) (RqC.toRq (part.running.cm ⟨j,hj⟩)) h)
    (point : v.point = List.ofFn part.running.r)
    (key : ∀ h : Fin 64, v.evalK h = named 0 h)
    (matrix : ∀ (m : Fin 4) (h : Fin 64), v.evalA m h = named m.succ h) :
    (namedChecks rs s pp part d value runUse freshUse).running named = true ↔
      ClaimCheck Fq2.basis ((full rs).toSpec.priv (full rs).pubSet)
        (acc28 part.running) (scale28 part.running) v := by
  simp only [namedChecks]
  refine claimCheck_iff (z := 17) _ _ _ _ _ commit point key matrix fun m => ?_
  simp only [get_ofFn, constant_eq]

private theorem fresh_iff (rs : List (Row Q)) (s : Statement) (pp : State)
    (part : Part s.steps) (d : FreshDraws24) (value : E) (runUse freshUse : Algebra.Use E)
    (named : Named) (v : ClaimValues Base E)
    (commit : ∀ j (hj : j < 16), ∀ h < 64,
      v.commitment j h = cells (lv := 6) (RqC.toRq (part.commitment ⟨j,hj⟩)) h)
    (point : v.point = List.ofFn d.rho)
    (key : v.evalK 0 = named 0 0)
    (matrix : ∀ m : Fin 4, v.evalA m 0 = named m.succ 0) :
    (namedChecks rs s pp part d value runUse freshUse).fresh named = true ↔
      FreshCheck (ℓ₀ := 6) (ℓ₁ := 18) (ℓz := 17) 4 (full rs).toSpec (full rs).pubSet
        ((full rs).pubVals (Fin.append part.input (key28StateHash pp s.steps s.z0 s.zn part.running)))
        (fun j => RqC.toRq (part.commitment j)) d.alpha d.gamma d.rho value v := by
  simp only [namedChecks, fresh_full]
  refine freshCheck_iff _ _ _ _ _ _ _ _ commit point key matrix fun m => ?_
  simp only [get_ofFn, constant_eq]
  refine congrArg (fun z => _ + z) ?_
  exact public_eq rs d.rho (Fin.append part.input (key28StateHash pp s.steps s.z0 s.zn part.running)) m

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey Circuit.Key28.ops ScheduledFile.pinnedSeed

variable (h8 : 4 + 4 < 2^17) (seed : Bytes) (B : Block Q 4) (spans : List Span)
local notation "Y" => v2Key28LaneBase h8 seed B spans
local notation "X" => v2Key28LaneIVC h8 seed B spans

def circuitRows : List (Row Q) :=
  assemble (rows (Circuit.Key28.ops Y)) (laneZiColumn Y) (Circuit.Key28.lastCol Y) B

local notation "pinned" => ScheduledFile.pinnedSeed
local notation "chain" => chainApp.block
local notation "fields28" => chainApp.block.fields

theorem pinnedRows_eq : pinnedRows = circuitRows h8 pinned chain fields28 := by
  let shape := v2Key28LaneBase h8 pinned chain fields28
  have last : Circuit.Key28.lastCol shape =
      (Circuit.Key28.slot shape).width + width (Circuit.Key28.ops shape) := by
    rw [Circuit.Key28.lastCol_eq, Circuit.Key28.ops_eq, (Circuit.Key28.onInputs shape).next_eq]
  rw [circuitRows, last]
  rfl

variable {k : ℕ} {st : Fin k → Statement}
  (S : RadixCompressSetup 7 (Key28.lanes (v2Key28LaneIVC h8 seed B spans) k)) (a : File st)
  (path : Replay h8 seed B spans S a)
local notation "ns" => (CompressedPrefix.Statement.steps ∘ st)
local notation "runs" => a.runs h8 seed B spans
local notation "out" => path.freshOutput h8 seed B spans S a
local notation "claims" => path.statement h8 seed B spans S a

theorem namedChecks_claim_iff (rs : List (Row Q)) (hrs : rs = circuitRows h8 seed B spans)
    (runUse freshUse : Algebra.Use E) (i : Fin (claimCount ns)) (c : Fin k) (b : Bool)
    (atClaim : claimAt ns i = (c, b)) :
    let checks := namedChecks rs (st c) (X).ppElems (a.parts c) (path.fresh c)
      (path.freshValue c) runUse freshUse
    (if b then checks.running else checks.fresh) (a.named i) = true ↔
      CompressSetup.ClaimOK runs out (c, b) (claims i) := by
  subst rs
  have point : (claims i).point = List.ofFn (CompressSetup.claimPoint runs out (c, b)) :=
    congrArg (fun j => List.ofFn (CompressSetup.claimPoint runs out j)) atClaim
  have commit (j : ℕ) (hj : j < 16) (h : ℕ) :
      (claims i).commitment j h = cells (lv := 6) (CompressSetup.claimCm runs (c, b) ⟨j,hj⟩) h := by
    change (if a : j < 16 then
      cells (lv := 6) (CompressSetup.claimCm runs (claimAt ns i) ⟨j,a⟩) h else 0) = _
    rw [dite_eq_left hj, atClaim]
  have key (h : Fin 64) : (claims i).evalK h = a.named i 0 h := by
    change (if k : h.val < 64 then a.named i 0 ⟨h.val,k⟩ else 0) = _
    rw [dite_eq_left h.isLt]
  have matrix (m : Fin 4) (h : Fin 64) : (claims i).evalA m h = a.named i m.succ h := by
    change (if k : m.val < 4 ∧ h.val < 64 then a.named i ⟨m.val+1,by omega⟩ ⟨h.val,k.2⟩ else 0) = _
    rw [dite_eq_left (And.intro m.isLt h.isLt)]
    rfl
  cases b with
  | true =>
    exact running_iff (circuitRows h8 seed B spans) (st c) (X).ppElems (a.parts c) (path.fresh c)
      (path.freshValue c) runUse freshUse (a.named i) (claims i)
      (fun j hj h _ => commit j hj h) point key matrix
  | false =>
    have roundtrip : pointFn 24 (List.ofFn (path.fresh c).rho) = (path.fresh c).rho :=
      List.ofFn_injective (ofFn_pointFn List.length_ofFn)
    change (claims i).point = List.ofFn (pointFn 24 (List.ofFn (path.fresh c).rho)) at point
    rw [roundtrip] at point
    have check := fresh_iff (circuitRows h8 seed B spans) (st c) (X).ppElems (a.parts c)
      (path.fresh c) (path.freshValue c) runUse freshUse (a.named i) (claims i)
      (fun j hj h _ => commit j hj h) point (key 0) (fun m => matrix m 0)
    rw [← roundtrip] at check
    exact check

theorem namedChecks_iff (rs : List (Row Q)) (hrs : rs = circuitRows h8 seed B spans)
    (runUse freshUse : Algebra.Use E) :
    (∀ i : Fin (claimCount ns),
      let (c, b) := claimAt ns i
      let checks := namedChecks rs (st c) (X).ppElems (a.parts c) (path.fresh c)
        (path.freshValue c) runUse freshUse
      (if b then checks.running else checks.fresh) (a.named i) = true) ↔
      CompressSetup.Checks runs out claims := by
  refine forall_congr' fun i => ?_
  exact namedChecks_claim_iff h8 seed B spans S a path rs hrs runUse freshUse i
    (claimAt ns i).1 (claimAt ns i).2 rfl

section TwoStep

local notation "lane" => v2Key28LaneIVC h8 pinned chain fields28

theorem namedChecks_twoStep_iff {z0 zn : State}
    (setup : RadixCompressSetup 7 (Key28.lanes lane 1)) (f : File (twoStep z0 zn))
    (replay : Replay h8 pinned chain fields28 setup f)
    (runUse freshUse : Algebra.Use E) :
    let checks := namedChecks pinnedRows (twoStep z0 zn 0) (lane).ppElems (f.parts 0)
      (replay.fresh 0) (replay.freshValue 0) runUse freshUse
    (checks.running (f.named running) = true ∧ checks.fresh (f.named fresh) = true) ↔
      CompressSetup.Checks (f.runs h8 pinned chain fields28)
        (replay.freshOutput h8 pinned chain fields28 setup f)
        (replay.statement h8 pinned chain fields28 setup f) := by
  have all := namedChecks_iff h8 pinned chain fields28 setup f replay pinnedRows
    (pinnedRows_eq h8) runUse freshUse
  refine Iff.trans ?_ all
  constructor
  · rintro ⟨hr, hf⟩ i
    have cases : i = running ∨ i = fresh :=
      (by decide : ∀ j : Fin (claimCount steps), j = running ∨ j = fresh) i
    rcases cases with rfl | rfl
    · exact hr
    · exact hf
  · exact fun h => ⟨h running, h fresh⟩

end TwoStep

end ProtogaLattice.Exec.IVC.Lane.Key28Checks

