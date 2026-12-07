import ProtogaLattice.Implementation.Folding.Range.Computation.Rq
import ProtogaLattice.Foundations.Ring.Rq.Digits
import ProtogaLattice.Spec.CCS.Encoding.Coeff

/-!
# A CCS over `ℤ_q` and DR-010's digit encoding, executable

Decision record: `paper/decisions/DR-010-field-circuits-ccs-linearization.md`, items 1 and 2. The
spec is `Spec.CCS.Linearization.Linearize` (`FieldCCS`) and `Spec.CCS.Encoding.Coeff` (`thetaCoeff`,
`decodeCoeff`) at v1's ring `RqC q N`, whose elements have `N` coefficients.

* `FqCCS q n M s` is a CCS over `ℤ_q` with `n` rows, `M` columns, `s` sparse matrices (lists of
  cells `(row, col, val)`; repeated cells add), terms `(c_j, S_j)` and a state width `w`. Column `0`
  is the constant. With `n = 2^ℓn` and `M = 2^ℓz` it denotes `toSpec : FieldCCS (ZMod q) ℓn ℓz s`,
  rows and columns read through `binEquiv`. `mulVecC`, `rowValC` and `satC` compute the matrix
  products, the rows and the check that every row vanishes (`toZ_mulVecC`, `toZ_rowValC`,
  `satC_iff`).
* The public state (DR-014, decision 2): columns `1, …, w` are the input state and
  `w + 1, …, 2w` the output state (`isPub`), and a step's public values are
  `x = (s_in, s_out)`, `2w` elements. `pubAt x` places them at their columns, `pubOf z` reads them
  from an assignment (`pubAt_pubOf`), `inOf z` and `outOf z` are its two halves
  (`append_inOf_outOf`), and `privCCS` removes the cells in public columns. Through
  `toSpec` they are the spec's `P` (`pubSet`), `x` (`pubVals`) and `priv P` (`toSpec_privCCS`). At
  `w = 0` nothing is public and `privCCS C = C` (`privCCS_eq_self`). DR-014 asks `2w < M`, so that
  every state coordinate has a column; the statements here hold for every `w`.
* `thetaC x = ∑_{t<N} x_t 3^t` is `θ` (`toZ_thetaC`). The witness has one entry per value, at the
  value's column, and `decodeC w b = θ(w_b)` reads value `b ≠ 0` from it; it is `decodeCoeff` at
  `pos = binEquiv ℓz` (`toZ_decodeC`).
* `encodeC z` is the honest witness: entry `b` holds the balanced ternary digits of the centred
  `z_b` (`balDigit 3 1`), and entry `0` is zero. When `q/2 ≤ ∑_{i<N} 3^i` its coefficients are in
  `{−1, 0, 1}` (`infNorm_encodeC_le`), and when `z_0 = 1` it decodes to `z` (`decodeC_encodeC`).
  For v1's prime `2^64 − 59`, `q/2 ≤ (3^41 − 1)/2`, so 41 of the 64 digits suffice; `tests/Exec/ExecCCS.lean`
  checks that the two values of largest centred size leave the last coefficient zero.
-/

namespace ProtogaLattice.Exec

open Finset ProtogaLattice.Math ProtogaLattice.Protocols

variable {q : ℕ}

/-- A sparse matrix entry over `ℤ_q`: `M[row, col] = val`. -/
structure FqCell (q n M : ℕ) where
  row : Fin n
  col : Fin M
  val : Fin q

/-- A CCS over `ℤ_q` with `n` rows and `M` columns: `s` sparse matrices, terms `(c_j, S_j)` and the
state width `w`. Column `0` is the constant, and columns `1, …, 2w` are the public state
(DR-014). -/
structure FqCCS (q n M s : ℕ) where
  mats : Fin s → List (FqCell q n M)
  terms : List (Fin q × List (Fin s))
  w : ℕ := 0

section ToZ

variable [NeZero q]

theorem toZ_list_sum (L : List (Fin q)) : toZ L.sum = (L.map toZ).sum := by
  induction L with
  | nil => exact toZ_zero
  | cons a L ih => rw [List.sum_cons, toZ_add, ih, List.map_cons, List.sum_cons]

theorem toZ_list_prod (L : List (Fin q)) : toZ L.prod = (L.map toZ).prod := by
  induction L with
  | nil => exact toZ_one
  | cons a L ih => rw [List.prod_cons, toZ_mul, ih, List.map_cons, List.prod_cons]

end ToZ

namespace FqCCS

variable [NeZero q] {n M s : ℕ} (C : FqCCS q n M s)

/-- `(M_l z)_i`. -/
def mulVecC (l : Fin s) (z : Fin M → Fin q) (i : Fin n) : Fin q :=
  ((C.mats l).filter fun c => c.row = i).foldr (fun c acc => c.val * z c.col + acc) 0

/-- Row `i`: `∑_j c_j ∏_{l ∈ S_j} (M_l z)_i`. -/
def rowValC (z : Fin M → Fin q) (i : Fin n) : Fin q :=
  (C.terms.map fun T => T.1 * (T.2.map fun l => C.mulVecC l z i).prod).sum

/-- Every row of `z` vanishes. -/
def satC (z : Fin M → Fin q) : Bool :=
  (List.finRange n).all fun i => C.rowValC z i = 0

/-- `deg = max_j |S_j|`. -/
def degree : ℕ :=
  (C.terms.map fun T => T.2.length).foldr max 0

variable {ℓn ℓz : ℕ}

/-- The CCS over `ZMod q` that `C` denotes, rows and columns read through `binEquiv`. -/
def toSpec (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) : FieldCCS (ZMod q) ℓn ℓz s where
  M l x b := (((C.mats l).filter fun c => c.row = binEquiv ℓn x ∧ c.col = binEquiv ℓz b).map
    fun c => toZ c.val).sum
  terms := C.terms.map fun T => (toZ T.1, T.2)

omit [NeZero q] in
theorem degree_toSpec (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) : C.toSpec.degree = C.degree := by
  simp only [FieldCCS.degree, toSpec, degree, List.map_map]
  rfl

/-- The product over one list of cells, for `toZ_mulVecC`. -/
theorem toZ_foldr_cells (L : List (FqCell q (2 ^ ℓn) (2 ^ ℓz))) (z : Fin (2 ^ ℓz) → Fin q)
    (x : Fin ℓn → Bool) :
    toZ ((L.filter fun c => c.row = binEquiv ℓn x).foldr (fun c acc => c.val * z c.col + acc) 0) =
      ∑ b, ((L.filter fun c => c.row = binEquiv ℓn x ∧ c.col = binEquiv ℓz b).map
        fun c => toZ c.val).sum * toZ (z (binEquiv ℓz b)) := by
  induction L with
  | nil => simp [toZ_zero]
  | cons c L ih =>
    by_cases hr : c.row = binEquiv ℓn x
    · have hb : ∀ b, (decide (c.row = binEquiv ℓn x ∧ c.col = binEquiv ℓz b) = true) ↔
          b = (binEquiv ℓz).symm c.col := fun b => by
        rw [decide_eq_true_iff, Equiv.eq_symm_apply]
        exact ⟨fun h => h.2.symm, fun h => ⟨hr, h.symm⟩⟩
      rw [List.filter_cons_of_pos (by simpa using hr), List.foldr_cons, toZ_add, toZ_mul, ih]
      have hsplit : ∀ b, ((List.filter (fun c' => decide (c'.row = binEquiv ℓn x ∧
          c'.col = binEquiv ℓz b)) (c :: L)).map fun c => toZ c.val).sum =
          (if b = (binEquiv ℓz).symm c.col then toZ c.val else 0) +
            ((L.filter fun c' => c'.row = binEquiv ℓn x ∧ c'.col = binEquiv ℓz b).map
              fun c => toZ c.val).sum := fun b => by
        rw [List.filter_cons]
        by_cases h : b = (binEquiv ℓz).symm c.col
        · rw [ite_eq_left ((hb b).mpr h), List.map_cons, List.sum_cons, ite_eq_left h]
        · rw [ite_eq_right (fun h' => h ((hb b).mp h')), ite_eq_right h, zero_add]
      simp only [hsplit, add_mul, sum_add_distrib, ite_mul, zero_mul, sum_ite_eq', mem_univ,
        ite_true, Equiv.apply_symm_apply]
    · rw [List.filter_cons_of_neg (by simpa using hr), ih]
      refine sum_congr rfl fun b _ => ?_
      rw [List.filter_cons_of_neg (by simp [hr])]

theorem toZ_mulVecC [Fact q.Prime] (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (l : Fin s) (z : Fin (2 ^ ℓz) → Fin q)
    (x : Fin ℓn → Bool) :
    toZ (C.mulVecC l z (binEquiv ℓn x)) =
      C.toSpec.mulVec l (fun b => toZ (z (binEquiv ℓz b))) x :=
  toZ_foldr_cells _ z x

theorem toZ_rowValC [Fact q.Prime] (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (z : Fin (2 ^ ℓz) → Fin q)
    (x : Fin ℓn → Bool) :
    toZ (C.rowValC z (binEquiv ℓn x)) = C.toSpec.rowVal (fun b => toZ (z (binEquiv ℓz b))) x := by
  simp only [rowValC, FieldCCS.rowVal, toSpec, toZ_list_sum, List.map_map]
  congr 1
  refine List.map_congr_left fun T _ => ?_
  simp only [Function.comp_apply, toZ_mul, toZ_list_prod, List.map_map]
  congr 2
  refine List.map_congr_left fun l _ => ?_
  exact toZ_mulVecC C l z x

theorem satC_iff [Fact q.Prime] (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (z : Fin (2 ^ ℓz) → Fin q) :
    C.satC z = true ↔ C.toSpec.Sat fun b => toZ (z (binEquiv ℓz b)) := by
  simp only [satC, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq,
    FieldCCS.Sat]
  constructor
  · intro h x
    rw [← toZ_rowValC, h, toZ_zero]
  · intro h i
    have := h ((binEquiv ℓn).symm i)
    rw [← toZ_rowValC, Equiv.apply_symm_apply, ← toZ_zero] at this
    exact toZ_injective this

/-! ## The public state -/

/-- Column `c` is public: `1 ≤ c ≤ 2w`. -/
def isPub (c : Fin M) : Bool :=
  decide (0 < c.val ∧ c.val ≤ C.w + C.w)

/-- The public values `x = (s_in, s_out)` at their columns `1, …, 2w`, and `0` at the others. -/
def pubAt (x : Fin (C.w + C.w) → Fin q) (c : Fin M) : Fin q :=
  if h : 0 < c.val ∧ c.val ≤ C.w + C.w then x ⟨c.val - 1, by omega⟩ else 0

/-- The public values that an assignment `z` holds: its columns `1, …, 2w`. -/
def pubOf (z : Fin M → Fin q) (i : Fin (C.w + C.w)) : Fin q :=
  if h : i.val + 1 < M then z ⟨i.val + 1, h⟩ else 0

theorem pubAt_pubOf (z : Fin M → Fin q) {c : Fin M} (hc : C.isPub c = true) :
    C.pubAt (C.pubOf z) c = z c := by
  rw [isPub, decide_eq_true_eq] at hc
  have h1 : c.val - 1 + 1 < M := by omega
  rw [pubAt, dite_eq_left hc, pubOf, dite_eq_left h1]
  exact congrArg z (Fin.ext (show c.val - 1 + 1 = c.val by omega))

/-- The input state that an assignment `z` holds: its columns `1, …, w`. -/
def inOf (z : Fin M → Fin q) (i : Fin C.w) : Fin q :=
  C.pubOf z (Fin.castAdd C.w i)

/-- The output state that an assignment `z` holds: its columns `w + 1, …, 2w`. -/
def outOf (z : Fin M → Fin q) (i : Fin C.w) : Fin q :=
  C.pubOf z (Fin.natAdd C.w i)

/-- The public values are the input state, then the output state. -/
theorem append_inOf_outOf (z : Fin M → Fin q) : Fin.append (C.inOf z) (C.outOf z) = C.pubOf z :=
  Fin.append_castAdd_natAdd

/-- The public columns as the spec's columns: DR-014's `P`. -/
def pubSet (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) : Finset (Fin ℓz → Bool) :=
  univ.filter fun b => C.isPub (binEquiv ℓz b) = true

/-- The public values as the spec reads them, on its columns. -/
def pubVals (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) (x : Fin (C.w + C.w) → Fin q) :
    (Fin ℓz → Bool) → ZMod q :=
  fun b => toZ (C.pubAt x (binEquiv ℓz b))

/-- An assignment that holds `x` at its public columns is its own substitution by `x`. -/
theorem pubSubst_pubVals (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) {x : Fin (C.w + C.w) → Fin q}
    {z : Fin (2 ^ ℓz) → Fin q} (hx : C.pubOf z = x) :
    pubSubst C.pubSet (C.pubVals x) (fun b => toZ (z (binEquiv ℓz b))) =
      fun b => toZ (z (binEquiv ℓz b)) :=
  pubSubst_of_eqOn fun c hc => by
    rw [pubSet, mem_filter] at hc
    rw [pubVals, ← hx, pubAt_pubOf C z hc.2]

end FqCCS

/-- The CCS without its public cells, DR-014's `M^priv`: the cells whose column is public are
removed. -/
def privCCS [NeZero q] {n M s : ℕ} (C : FqCCS q n M s) : FqCCS q n M s :=
  { C with mats := fun l => (C.mats l).filter fun c => !C.isPub c.col }

/-- At `w = 0` no column is public, so the private CCS is the CCS. -/
theorem privCCS_eq_self [NeZero q] {n M s : ℕ} {C : FqCCS q n M s} (h : C.w = 0) :
    privCCS C = C := by
  have hp : ∀ c : Fin M, C.isPub c = false := fun c => by
    simp only [FqCCS.isPub, h, decide_eq_false_iff_not, not_and, not_le]
    omega
  simp only [privCCS, hp, Bool.not_false, List.filter_true]

/-- The private CCS denotes the spec's `priv P`. -/
theorem toSpec_privCCS [NeZero q] [Fact q.Prime] {ℓn ℓz s : ℕ}
    (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) : (privCCS C).toSpec = C.toSpec.priv C.pubSet := by
  simp only [FqCCS.toSpec, privCCS, FieldCCS.priv, FqCCS.pubSet, mem_filter, mem_univ, true_and,
    List.filter_filter]
  congr 1
  funext l x b
  split_ifs with hb
  · rw [List.filter_eq_nil_iff.mpr, List.map_nil, List.sum_nil]
    intro c _ hc
    simp only [Bool.and_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at hc
    rw [hc.1.2, hb] at hc
    exact Bool.noConfusion hc.2
  · congr 2
    refine List.filter_congr fun c _ => ?_
    by_cases hc : c.row = binEquiv ℓn x ∧ c.col = binEquiv ℓz b
    · rw [hc.2, Bool.eq_false_iff.mpr hb, Bool.not_false, Bool.and_true]
    · simp only [hc, decide_false, Bool.false_and]

/-! ## `θ`, the decoding and the encoding -/

section Digits

variable [NeZero q] {N : ℕ}

/-- `θ(x) = ∑_t x_t 3^t`. -/
def thetaC (x : RqC q N) : Fin q :=
  sumFin fun t => x.coeff t * Fin.ofNat q (3 ^ t.val)

theorem toZ_thetaC [Fact q.Prime] [NeZero N] (x : RqC q N) : toZ (thetaC x) = thetaCoeff (negaCoeffRep q N) (RqC.toRq x) := by
  rw [thetaCoeff_eq_sum, thetaC, toZ_sumFin]
  refine sum_congr rfl fun t _ => ?_
  rw [toZ_mul, toZ_ofNat, coeff_rep_toRq]
  push_cast
  rfl

/-- Value `b`: `1` for `b = 0`, and `θ(w_b)` otherwise. -/
def decodeC {ℓz : ℕ} (w : Fin (2 ^ ℓz) → RqC q N) (b : Fin (2 ^ ℓz)) : Fin q :=
  if b.val = 0 then 1 else thetaC (w b)

theorem binEquiv_eq_zero_iff (n : ℕ) (x : Fin n → Bool) :
    (binEquiv n x : ℕ) = 0 ↔ x = fun _ => false := by
  rw [val_binEquiv, sum_eq_zero_iff]
  constructor
  · intro h
    funext s
    have := h s (mem_univ s)
    cases hs : x s
    · rfl
    · rw [hs, ite_eq_left rfl] at this
      exact absurd this (pow_ne_zero _ two_ne_zero)
  · rintro rfl s _
    rfl

theorem toZ_decodeC [Fact q.Prime] [NeZero N] {ℓz : ℕ} (w : Fin (2 ^ ℓz) → RqC q N)
    (b : Fin ℓz → Bool) :
    toZ (decodeC w (binEquiv ℓz b)) = Protocols.decodeCoeff (negaCoeffRep q N) (binEquiv ℓz)
      (fun i => RqC.toRq (w i)) b := by
  by_cases hb : b = fun _ => false
  · rw [decodeC, ite_eq_left ((binEquiv_eq_zero_iff ℓz b).mpr hb), toZ_one, hb, decodeCoeff_zero]
  · rw [decodeC, ite_eq_right (fun h => hb ((binEquiv_eq_zero_iff ℓz b).mp h)),
      decodeCoeff_of_ne _ _ _ hb, toZ_thetaC]

/-- The honest witness of `z`: entry `b` holds the balanced ternary digits of the centred `z_b`,
and entry `0` is zero. The digits are computed once per entry, not once per coefficient. -/
def encodeC {ℓz : ℕ} (z : Fin (2 ^ ℓz) → Fin q) (b : Fin (2 ^ ℓz)) : RqC q N :=
  if b.val = 0 then 0 else
    let ds := balDigits 3 1 N (centre (z b))
    RqC.ofFn fun t => ofInt (ds.getD t 0)

theorem encodeC_of_ne {ℓz : ℕ} (z : Fin (2 ^ ℓz) → Fin q) {b : Fin (2 ^ ℓz)}
    (hb : b.val ≠ 0) :
    encodeC (N := N) z b = RqC.ofFn fun t => ofInt (balDigit 3 1 N (centre (z b)) t) := by
  rw [encodeC, ite_eq_right hb]
  rfl

theorem toZ_thetaC_ofFn (f : Fin N → Fin q) :
    toZ (thetaC (RqC.ofFn f)) = ∑ t : Fin N, toZ (f t) * 3 ^ (t : ℕ) := by
  rw [thetaC, toZ_sumFin]
  refine sum_congr rfl fun t _ => ?_
  rw [RqC.coeff_ofFn, toZ_mul, toZ_ofNat]
  push_cast
  rfl

/-- Every entry of the honest witness has coefficients in `{−1, 0, 1}`. -/
theorem infNorm_encodeC_le (hq : q / 2 ≤ ∑ i ∈ range N, 3 ^ i) {ℓz : ℕ}
    (z : Fin (2 ^ ℓz) → Fin q) (b : Fin (2 ^ ℓz)) :
    RqC.infNorm (encodeC (N := N) z b) ≤ 1 := by
  rw [RqC.infNorm_eq]
  refine Finset.sup_le fun t _ => ?_
  by_cases hb : b.val = 0
  · rw [encodeC, ite_eq_left hb]
    show cabs (RqC.zcoeff (RqC.ofFn fun _ => (0 : Fin q)) t) ≤ 1
    rw [RqC.zcoeff_ofFn, toZ_zero, cabs_zero]
    exact Nat.zero_le _
  · rw [encodeC_of_ne z hb, RqC.zcoeff_ofFn]
    beta_reduce
    rw [toZ_ofInt]
    refine (cabs_intCast_le _).trans ?_
    have hc : |centre (z b)| ≤ balReach 3 1 N := by
      rw [centre_eq_valMinAbs, balReach, Int.abs_eq_natAbs, Nat.cast_one, one_mul]
      exact_mod_cast (ZMod.natAbs_valMinAbs_le (toZ (z b))).trans hq
    have h := abs_balDigit_le (by norm_num) (by norm_num) hc t
    rw [← Int.natCast_natAbs, Nat.cast_one] at h
    exact_mod_cast h

/-- The honest witness decodes to `z`, when `z_0 = 1`. -/
theorem decodeC_encodeC [NeZero N] {ℓz : ℕ}
    (z : Fin (2 ^ ℓz) → Fin q) (hz : ∀ b : Fin (2 ^ ℓz), b.val = 0 → z b = 1)
    (b : Fin (2 ^ ℓz)) : decodeC (encodeC (N := N) z) b = z b := by
  unfold decodeC
  split_ifs with hb
  · exact (hz b hb).symm
  · apply toZ_injective
    rw [encodeC_of_ne z hb, toZ_thetaC_ofFn]
    simp only [toZ_ofInt]
    have hs : 0 < N := by have := NeZero.pos N; omega
    generalize N = s at hs ⊢
    obtain ⟨s, rfl⟩ : ∃ k, s = k + 1 := ⟨s - 1, by omega⟩
    conv_rhs => rw [← ZMod.coe_valMinAbs (toZ (z b)), ← centre_eq_valMinAbs,
      ← sum_balDigit 3 1 s (centre (z b))]
    push_cast
    exact sum_congr rfl fun t _ => mul_comm _ _

end Digits

end ProtogaLattice.Exec
