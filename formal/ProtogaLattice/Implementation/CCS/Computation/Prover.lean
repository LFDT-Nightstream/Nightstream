import ProtogaLattice.Implementation.CCS.Computation.Field

/-!
# A CCS over `ℤ_q`, executable: its tables, the claims' values and the public term

Decision records: `paper/decisions/DR-010-field-circuits-ccs-linearization.md`, items 3 and 4, and
`paper/decisions/DR-015-merged-sumcheck.md`. The spec is `Spec.CCS.Linearization.Linearize` (`FieldCCS`,
`combine`) and `Spec.CCS.Encoding.Coeff` (`claimValCoeff`), instantiated at `E = Fq2 q r` with the basis
`1, u` and `R_q = RqC q N` through `RqC.toRq`. DR-015's merged prover and verifier
(`Implementation.Folding.Merged.Computation.Prover`, `Implementation.Folding.Merged.Computation.Verifier`) read the CCS through these.

* `mulVecTab C l z` is the table of `M_l z` over the rows, in `E` (`toMv_mulVecTab`: its multilinear
  extension is the spec's), and `mulVecVec` the same table stored once (`cubeGet_mulVecVec`).
* `combineC = combine` (`combineC_eq`).
* `claimValC y = θ(y_0) + θ(y_1) u` is `claimValCoeff` (`claimValC_eq`).
* `pubValC C x u l` is DR-014's `P_l(u) = ∑_{(row, col, v) ∈ M_l, col public} eq(u, row) v x_col`,
  one `eq` per public cell, the verifier's term for the public values `x`. It is the spec's
  `pubEval` (`pubValC_eq`).
* `mulVecRing C l w′` is `M_l w′` over `R_q` (`toRq_foldr_cells`), and `claimsOfVec v u a =
  ∑_x coord_a(eq(x, u)) v_x` a claim from its stored values.
-/

namespace ProtogaLattice.Exec

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.RoK ProtogaLattice.Protocols

variable {q r N : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] {ℓn ℓz s : ℕ}

/-- DR-003's basis `bE` of `E = F_q[u]/(u^2 − r)`: `1, u`. -/
local notation "bF" => (Fq2.basis : Module.Basis (Fin 2) (ZMod q) (Fq2 q r))

/-! ## The sum-check polynomial and the verifier -/

/-- The table of `M_l z` over the rows, in `E`. -/
def mulVecTab (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (z : Fin (2 ^ ℓz) → Fin q) :
    (Fin ℓn → Bool) → Fq2 q r :=
  fun x => Fq2.ofBase (C.mulVecC l z (binEquiv ℓn x))

/-- The table of `M_l z`, stored over the rows in the binary order. -/
def mulVecVec (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (z : Fin (2 ^ ℓz) → Fin q) :
    Vector (Fq2 q r) (2 ^ ℓn) :=
  Vector.ofFn fun i => Fq2.ofBase (C.mulVecC l z i)

omit [Fact (NonSquare q r)] in
theorem cubeGet_mulVecVec (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (z : Fin (2 ^ ℓz) → Fin q) :
    cubeGet (mulVecVec (r := r) C l z) = mulVecTab C l z := by
  funext x
  simp [cubeGet, mulVecVec, mulVecTab]

omit [Fact (NonSquare q r)] in
theorem ofBase_eq_algebraMap (c : Fin q) :
    (Fq2.ofBase c : Fq2 q r) = algebraMap (ZMod q) (Fq2 q r) (toZ c) := by
  rw [Fq2.algebraMap_eq, ofZ_toZ]

theorem toMv_mulVecTab (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (z : Fin (2 ^ ℓz) → Fin q) :
    (VPoly.toMv (.tab (mulVecTab (r := r) C l z)) : MvPolynomial (Fin ℓn) (Fq2 q r)) =
      mle (C.toSpec.mulVec l fun b => toZ (z (binEquiv ℓz b))) := by
  rw [VPoly.toMv_tab, ← tabPoly_algebraMap]
  congr 1
  funext x
  rw [mulVecTab, ofBase_eq_algebraMap, FqCCS.toZ_mulVecC]

/-- `∑_j c_j ∏_{l ∈ S_j} y_l` over `E`. -/
def combineC (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (y : Fin s → Fq2 q r) : Fq2 q r :=
  (C.terms.map fun T => Fq2.ofBase T.1 * (T.2.map y).prod).sum

theorem combineC_eq (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (y : Fin s → Fq2 q r) :
    combineC C y = C.toSpec.combine y := by
  simp only [combineC, FieldCCS.combine, FqCCS.toSpec, List.map_map]
  congr 1
  exact List.map_congr_left fun T _ => by rw [Function.comp_apply, ofBase_eq_algebraMap]

/-! ## The claims -/

/-- The verifier's value of a claim: `θ(y_0) + θ(y_1) u`. -/
def claimValC (y : Fin 2 → RqC q N) : Fq2 q r :=
  ⟨thetaC (y 0), thetaC (y 1)⟩

theorem claimValC_eq (y : Fin 2 → RqC q N) :
    claimValC (r := r) y = claimValCoeff (negaCoeffRep q N) bF fun a => RqC.toRq (y a) := by
  refine Fq2.toQA_injective ?_
  rw [claimValCoeff, Fin.sum_univ_two, Fq2.basis_zero, Fq2.basis_one, Fq2.toQA_add, Fq2.toQA_smul,
    Fq2.toQA_smul, ← toZ_thetaC, ← toZ_thetaC]
  ext
  · show toZ (thetaC (y 0)) = toZ (thetaC (y 0)) * toZ 1 + toZ (thetaC (y 1)) * toZ 0
    rw [toZ_one, toZ_zero, mul_one, mul_zero, add_zero]
  · show toZ (thetaC (y 1)) = toZ (thetaC (y 0)) * toZ 0 + toZ (thetaC (y 1)) * toZ 1
    rw [toZ_one, toZ_zero, mul_one, mul_zero, zero_add]

/-! ## The public values' term -/

/-- DR-014's `P_l(u) = ∑_{(row, col, v) ∈ M_l, col public} eq(u, row) v x_col`: one `eq` per
public cell. -/
def pubValC (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (x : Fin (C.w + C.w) → Fin q)
    (u : Fin ℓn → Fq2 q r) (l : Fin s) : Fq2 q r :=
  ((C.mats l).filter fun c => C.isPub c.col).foldr (fun c acc =>
    eqVal (cube ((binEquiv ℓn).symm c.row)) u * Fq2.ofBase (c.val * C.pubAt x c.col) + acc) 0

/-- `P_l(u)` over one list of cells, with the public columns `pub` and the values `v` at the
columns. -/
theorem foldr_pubCells (L : List (FqCell q (2 ^ ℓn) (2 ^ ℓz))) (pub : Fin (2 ^ ℓz) → Bool)
    (v : Fin (2 ^ ℓz) → Fin q) (u : Fin ℓn → Fq2 q r) :
    (L.filter fun c => pub c.col).foldr (fun c acc =>
        eqVal (cube ((binEquiv ℓn).symm c.row)) u * Fq2.ofBase (c.val * v c.col) + acc) 0 =
      ∑ x, algebraMap (ZMod q) (Fq2 q r) (∑ b ∈ univ.filter (fun b => pub (binEquiv ℓz b) = true),
        ((L.filter fun c => c.row = binEquiv ℓn x ∧ c.col = binEquiv ℓz b).map
          fun c => toZ c.val).sum * toZ (v (binEquiv ℓz b))) * eqVal (cube x) u := by
  induction L with
  | nil => simp
  | cons c L ih =>
    set r₀ := (binEquiv ℓn).symm c.row
    set b₀ := (binEquiv ℓz).symm c.col
    have hsplit : ∀ x b, ((List.filter (fun c' => decide (c'.row = binEquiv ℓn x ∧
        c'.col = binEquiv ℓz b)) (c :: L)).map fun c => toZ c.val).sum =
        (if x = r₀ ∧ b = b₀ then toZ c.val else 0) +
          ((L.filter fun c' => c'.row = binEquiv ℓn x ∧ c'.col = binEquiv ℓz b).map
            fun c => toZ c.val).sum := fun x b => by
      have hc : (c.row = binEquiv ℓn x ∧ c.col = binEquiv ℓz b) ↔ (x = r₀ ∧ b = b₀) := by
        rw [Equiv.eq_symm_apply, Equiv.eq_symm_apply, eq_comm, @eq_comm _ (binEquiv ℓz b)]
      rw [List.filter_cons]
      by_cases h : x = r₀ ∧ b = b₀
      · rw [ite_eq_left (decide_eq_true (hc.mpr h)), ite_eq_left h, List.map_cons, List.sum_cons]
      · rw [ite_eq_right (by simpa using fun h' => h (hc.mp h')), ite_eq_right h, zero_add]
    have hcell : ∑ x, algebraMap (ZMod q) (Fq2 q r) (∑ b ∈ univ.filter
        (fun b => pub (binEquiv ℓz b) = true), (if x = r₀ ∧ b = b₀ then toZ c.val else 0) *
          toZ (v (binEquiv ℓz b))) * eqVal (cube x) u =
        if pub c.col = true then eqVal (cube r₀) u * Fq2.ofBase (c.val * v c.col) else 0 := by
      split_ifs with hp
      · have hb₀ : b₀ ∈ univ.filter fun b => pub (binEquiv ℓz b) = true := by
          rw [mem_filter, Equiv.apply_symm_apply]
          exact ⟨mem_univ _, hp⟩
        rw [sum_eq_single r₀ (fun x _ hx => by
            rw [sum_eq_zero fun b _ => by rw [ite_eq_right fun h => hx h.1, zero_mul], map_zero,
              zero_mul])
          (fun h => absurd (mem_univ r₀) h),
          sum_eq_single_of_mem b₀ hb₀ fun b _ hb => by rw [ite_eq_right fun h => hb h.2, zero_mul],
          ite_eq_left ⟨rfl, rfl⟩, Equiv.apply_symm_apply, ofBase_eq_algebraMap, toZ_mul, mul_comm]
      · refine sum_eq_zero fun x _ => ?_
        rw [sum_eq_zero fun b hb => ?_, map_zero, zero_mul]
        rw [ite_eq_right, zero_mul]
        rintro ⟨-, rfl⟩
        rw [mem_filter, Equiv.apply_symm_apply] at hb
        exact hp hb.2
    simp only [hsplit, add_mul, sum_add_distrib, map_add, hcell]
    rw [List.filter_cons]
    split_ifs with hp
    · rw [List.foldr_cons, ih]
    · rw [ih, zero_add]

/-- `pubValC` is the spec's `pubEval` on the public columns and values. -/
theorem pubValC_eq (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (x : Fin (C.w + C.w) → Fin q)
    (u : Fin ℓn → Fq2 q r) (l : Fin s) :
    pubValC C x u l = C.toSpec.pubEval C.pubSet (C.pubVals x) l u := by
  rw [pubValC, foldr_pubCells, FieldCCS.pubEval, eval_mle]
  refine sum_congr rfl fun row _ => ?_
  rw [eqVal_cube]
  rfl

/-- `(M_l w′)_i` over `R_q`, for ring values `w′`. -/
def mulVecRing (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (w' : Fin (2 ^ ℓz) → RqC q N)
    (i : Fin (2 ^ ℓn)) : RqC q N :=
  ((C.mats l).filter fun c => c.row = i).foldr (fun c acc => RqC.scale c.val (w' c.col) + acc) 0

theorem toRq_foldr_cells (L : List (FqCell q (2 ^ ℓn) (2 ^ ℓz))) (w' : Fin (2 ^ ℓz) → RqC q N)
    (x : Fin ℓn → Bool) :
    RqC.toRq ((L.filter fun c => c.row = binEquiv ℓn x).foldr
        (fun c acc => RqC.scale c.val (w' c.col) + acc) 0) =
      ∑ b, algebraMap (ZMod q) (NegaQ q N)
        (((L.filter fun c => c.row = binEquiv ℓn x ∧ c.col = binEquiv ℓz b).map
          fun c => toZ c.val).sum) * RqC.toRq (w' (binEquiv ℓz b)) := by
  induction L with
  | nil => simp [RqC.toRq_zero]
  | cons c L ih =>
    by_cases hr : c.row = binEquiv ℓn x
    · have hb : ∀ b, (decide (c.row = binEquiv ℓn x ∧ c.col = binEquiv ℓz b) = true) ↔
          b = (binEquiv ℓz).symm c.col := fun b => by
        rw [decide_eq_true_iff, Equiv.eq_symm_apply]
        exact ⟨fun h => h.2.symm, fun h => ⟨hr, h.symm⟩⟩
      rw [List.filter_cons_of_pos (by simpa using hr), List.foldr_cons, RqC.toRq_add,
        RqC.toRq_scale, ih]
      have hsplit : ∀ b, ((List.filter (fun c' => decide (c'.row = binEquiv ℓn x ∧
          c'.col = binEquiv ℓz b)) (c :: L)).map fun c => toZ c.val).sum =
          (if b = (binEquiv ℓz).symm c.col then toZ c.val else 0) +
            ((L.filter fun c' => c'.row = binEquiv ℓn x ∧ c'.col = binEquiv ℓz b).map
              fun c => toZ c.val).sum := fun b => by
        rw [List.filter_cons]
        by_cases h : b = (binEquiv ℓz).symm c.col
        · rw [ite_eq_left ((hb b).mpr h), List.map_cons, List.sum_cons, ite_eq_left h]
        · rw [ite_eq_right (fun h' => h ((hb b).mp h')), ite_eq_right h, zero_add]
      simp only [hsplit, map_add, add_mul, sum_add_distrib, apply_ite (algebraMap (ZMod q) (NegaQ q N)),
        map_zero, ite_mul, zero_mul, sum_ite_eq', mem_univ, ite_true, Equiv.apply_symm_apply]
    · rw [List.filter_cons_of_neg (by simpa using hr), ih]
      refine sum_congr rfl fun b _ => ?_
      rw [List.filter_cons_of_neg (by simp [hr])]

/-- A claim from the stored values `v_x = (M_l w′)_x`: `∑_x coord_a(eq(x, u)) v_x`. -/
def claimsOfVec (v : Vector (RqC q N) (2 ^ ℓn)) (u : Fin ℓn → Fq2 q r) (a : Fin 2) : RqC q N :=
  sumCube ℓn fun x => RqC.scale ((eqVal (cube x) u).coord a) v[(binEquiv ℓn x).val]

end ProtogaLattice.Exec
