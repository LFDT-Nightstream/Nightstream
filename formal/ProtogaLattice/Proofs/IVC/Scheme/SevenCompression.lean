import ProtogaLattice.Implementation.IVC.Verifier.Final
import ProtogaLattice.Proofs.Folding.Lane.RadixLayout

/-! # The radix-7 matrix pass and running claim equations -/

namespace ProtogaLattice.Exec.Compress.Lane.Seven

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.RoK
open ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Algebra
open ProtogaLattice.Compression.Verifier ProtogaLattice.Compression.Game ProtogaLattice.Compression
open scoped Matrix
section Claims

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {κ ℓ₀ ℓ₁ ℓz s : ℕ}

local notation "ι" => algebraMap (ZMod q) E

noncomputable def runRows (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) : Factored (ZMod q) where
  rows := 2 ^ (ℓ₀ + ℓ₁)
  columns := 2 ^ ℓ₀ * 2 ^ ℓ₁
  entries m y :=
    if h : m < s ∧ y < 2 ^ (ℓ₀ + ℓ₁) then
      (univ : Finset (Σ c : Fin ℓz → Bool, Fin (L.width c))).toList.map fun x =>
        (2 ^ ℓ₀ * (L.lane x).1 + (L.lane x).2,
          (if x.1 = (fun _ => false) then 0
            else cs.M ⟨m, h.1⟩ ((binEquiv (ℓ₀ + ℓ₁)).symm ⟨y, h.2⟩) x.1) * ((7 : ℕ) : ZMod q) ^ (x.2 : ℕ))
    else []
  start x := x
  width _ := 1
  ratio := 1

noncomputable def laneRows {n : ℕ} (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (i : ℕ) : Factored (ZMod q) :=
  if h : i < n then runRows (L ⟨i, h⟩) (cs ⟨i, h⟩) else ⟨0, 0, fun _ _ => [], id, fun _ => 1, 1⟩

noncomputable def laneForm {n : ℕ} (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (c : Fin n) : List E → ℕ → ℕ → ℕ → E :=
  (laneRows L cs c).matrices.form (2 ^ ℓ₀)

noncomputable def entryCells (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (m : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool)
    (k : Fin (2 ^ ℓ₁)) (t : ℕ) : ZMod q :=
  if ht : t < 2 ^ ℓ₀ then
    ∑ col, (if col = (fun _ => false) then 0 else cs.M m y col) * L.toLayoutBase 7 q col k ⟨t, ht⟩
  else 0

noncomputable def params {n : ℕ} (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
    (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n) :
    Compression.Verifier.Params (ZMod q) E where
  claims := n
  shape c :=
    { blocks := 2 ^ ℓ₁
      witness := layout.witness c
      publicCells := 0
      lookup := table c
      bound := bound c
      counts := layout.counts c }
  witnessVars := layout.witnessVars
  spanVars := layout.spanVars
  lookups := lookups
  laneVars := ℓ₀
  rows := κ
  rowVars := rowVars
  keyBlockVars := layout.keyBlockVars
  key := keyOf A
  matrices := s
  matrixForm := laneForm L cs

end Claims

section Rows

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ℓ₀ ℓ₁ ℓz s n : ℕ}

local notation "ι" => algebraMap (ZMod q) E

local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

theorem runRows_rows (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) :
    (runRows L cs).matrices.rows = 2 ^ (ℓ₀ + ℓ₁) :=
  rfl

theorem runRows_entry (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (m : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool) (k : Fin (2 ^ ℓ₁)) {t : ℕ} (lane : t < 2 ^ ℓ₀) :
    (runRows L cs).matrices.entry m (binEquiv (ℓ₀ + ℓ₁) y) (2 ^ ℓ₀ * k + t) =
      entryCells L cs m y k t := by
  have guard : (m : ℕ) < s ∧ (binEquiv (ℓ₀ + ℓ₁) y : ℕ) < 2 ^ (ℓ₀ + ℓ₁) :=
    ⟨m.isLt, (binEquiv (ℓ₀ + ℓ₁) y).isLt⟩
  have cell : ∀ (k' : Fin (2 ^ ℓ₁)) (t' : Fin (2 ^ ℓ₀)),
      2 ^ ℓ₀ * (k' : ℕ) + t' = 2 ^ ℓ₀ * k + t ↔ (k', t') = (k, ⟨t, lane⟩) := fun k' t' => by
    constructor
    · intro equal
      have pos : 0 < 2 ^ ℓ₀ := pow_pos two_pos _
      have hdiv := congrArg (· / 2 ^ ℓ₀) equal
      have hmod := congrArg (· % 2 ^ ℓ₀) equal
      simp only [Nat.mul_add_div pos, Nat.div_eq_of_lt t'.isLt, Nat.div_eq_of_lt lane, add_zero,
        Nat.mul_add_mod, Nat.mod_eq_of_lt t'.isLt, Nat.mod_eq_of_lt lane] at hdiv hmod
      exact Prod.ext (Fin.ext hdiv) (Fin.ext hmod)
    · intro equal
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj equal
      rfl
  have run : ∀ x : ℕ, (x ≤ 2 ^ ℓ₀ * k + t ∧ 2 ^ ℓ₀ * k + t < x + 1) ↔ x = 2 ^ ℓ₀ * k + t :=
    fun x => by omega
  rw [entryCells, dite_eq_left lane]
  simp only [runRows, Factored.matrices, dite_eq_left guard, Fin.eta, Equiv.symm_apply_apply,
    List.map_map, Function.comp_def, Factored.run, Finset.sum_map_toList, SpanLayout.toLayoutBase, Nat.cast_ofNat,
    mul_sum, one_pow, mul_one, run, cell, Prod.mk.eta, mul_ite, mul_zero]
  rw [Fintype.sum_sigma]

theorem cells_laneEntry (L : SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀))
    (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s) (m : Fin s) (y : Fin (ℓ₀ + ℓ₁) → Bool)
    (k : Fin (2 ^ ℓ₁)) {i : ℕ} (hi : i < 2 ^ ℓ₀) :
    cells (laneEntry rtT (L.toLayoutBase 7 q) cs m y k) i = conjugate (2 ^ ℓ₀) (entryCells L cs m y k) i := by
  rw [laneEntry, show (negaRingTwist q (2 ^ ℓ₀)).tw = negaTwR from rfl, cells_negaTwR _ hi]
  rfl

variable (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)

theorem laneRows_val (c : Fin n) : laneRows L cs c = runRows (L c) (cs c) :=
  dite_eq_left c.isLt

theorem laneForm_point (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (m : Fin s) (k : Fin (2 ^ ℓ₁)) {h : ℕ}
    (lane : h < 2 ^ ℓ₀) :
    laneForm L cs c (List.ofFn r) m k h = conjugate (2 ^ ℓ₀)
      (fun t => ∑ y, eqVal (cube y) r * ι (entryCells (L c) (cs c) m y k t)) h := by
  simp only [laneForm, laneRows_val, Matrices.form]
  refine conjugate_congr lane fun t ht => ?_
  rw [runRows_rows, sum_range_rows]
  refine sum_congr rfl fun y _ => ?_
  rw [eqAt_binEquiv, runRows_entry (L c) (cs c) m y k ht]

end Rows

section Left

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {κ ℓ₀ ℓ₁ ℓz s n : ℕ}
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

local notation "ι" => algebraMap (ZMod q) E

local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

theorem ringLeft_commit (c : Fin n) (p : List E) {z : ℕ → E} {w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)}
    (hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ → z (2 ^ ℓ₀ * j + h) = ι (cells (w j) h))
    {e : ℕ} (row : e < κ) {l : ℕ} (lane : l < 2 ^ ℓ₀) :
    ringLeft (2 ^ ℓ₀) (2 ^ ℓ₁) ((params (E := E) A L cs bound table lookups rowVars layout).form c p) z e
        l = ι (cells ((A *ᵥ w) ⟨e, row⟩) l) := by
  simp only [ringLeft, Params.form, params, row, ite_true]
  rw [Matrix.mulVec, dotProduct, cells_sum, map_sum, ← Fin.sum_univ_eq_sum_range]
  refine sum_congr rfl fun j _ => ?_
  rw [cells_mul _ _ lane, ringMul_map]
  refine (mul_congr_left lane (fun i _ => ?_) _).trans (mul_congr_right _ _ _ fun h lt => ?_)
  · rw [keyOf, dite_eq_left row, dite_eq_left j.isLt]
  · exact hz j h lt

theorem form_evalK (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (j : ℕ) :
    (params (E := E) A L cs bound table lookups rowVars layout).form c (List.ofFn r) κ j =
      fun h => eqAt (List.ofFn fun j => r (Fin.natAdd ℓ₀ j)) j *
        conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))) h := by
  simp only [Params.form, params, lt_irrefl, ite_false, ite_true, Params.lanes]
  rw [take_ofFn, drop_ofFn]

theorem ringLeft_evalK (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) {z : ℕ → E}
    {w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)}
    (hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ → z (2 ^ ℓ₀ * j + h) = ι (cells (w j) h))
    (l : ℕ) :
    ringLeft (2 ^ ℓ₀) (2 ^ ℓ₁) ((params (E := E) A L cs bound table lookups rowVars layout).form c
        (List.ofFn r)) z κ l =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))))
        (fun h => ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
          ι (cells (w (binEquiv ℓ₁ x)) h)) l := by
  simp only [ringLeft, form_evalK]
  rw [mul_sum_right, ← Fin.sum_univ_eq_sum_range, ← (binEquiv ℓ₁).sum_comp]
  refine sum_congr rfl fun x _ => ?_
  rw [mul_smul_left, mul_smul_right, eqAt_binEquiv]
  congr 1
  exact mul_congr_right _ _ _ fun h lt => hz _ h lt

theorem form_evalA (c : Fin n) (p : List E) (m : Fin s) (j : ℕ) :
    (params (E := E) A L cs bound table lookups rowVars layout).form c p (κ + 1 + m) j =
      laneForm L cs c p m j := by
  simp only [Params.form, params, show ¬ (κ + 1 + (m : ℕ) < κ) by omega,
    show κ + 1 + (m : ℕ) ≠ κ by omega, ite_false, show κ + 1 + (m : ℕ) - κ - 1 = m by omega]

theorem ringLeft_evalA (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (m : Fin s) (u : NegaQ q (2 ^ ℓ₀))
    {z : ℕ → E} {w : Fin (2 ^ ℓ₁) → NegaQ q (2 ^ ℓ₀)}
    (hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ → z (2 ^ ℓ₀ * j + h) = ι (cells (w j) h))
    {l : ℕ} (lane : l < 2 ^ ℓ₀) :
    ringLeft (2 ^ ℓ₀) (2 ^ ℓ₁) ((params (E := E) A L cs bound table lookups rowVars layout).form c
        (List.ofFn r)) z (κ + 1 + m) l +
        colWeight (cs c) r m (fun _ => false) * ι (cells u l) =
      ∑ y, eqVal (cube y) r *
        ι (cells (laneRowVal rtT ((L c).toLayoutBase 7 q) (cs c) m u w y) l) := by
  have block : ∀ k : Fin (2 ^ ℓ₁), ∑ y, eqVal (cube y) r *
      ι (cells (laneEntry rtT ((L c).toLayoutBase 7 q) (cs c) m y k * w k) l) =
        mul (2 ^ ℓ₀) (laneForm L cs c (List.ofFn r) m k) (fun h => z (2 ^ ℓ₀ * k + h)) l :=
    fun k => by
      have each : ∀ y, eqVal (cube y) r *
          ι (cells (laneEntry rtT ((L c).toLayoutBase 7 q) (cs c) m y k * w k) l) =
            mul (2 ^ ℓ₀) (fun i => eqVal (cube y) r *
              ι (conjugate (2 ^ ℓ₀) (entryCells (L c) (cs c) m y k) i))
                (fun h => ι (cells (w k) h)) l := fun y => by
        rw [cells_mul _ _ lane,
          mul_congr_left lane (fun i hi => cells_laneEntry (L c) (cs c) m y k hi), ringMul_map,
          mul_smul_left]
      rw [sum_congr rfl fun y _ => each y, ← mul_sum_left,
        mul_congr_right _ _ _ fun h lt => hz k h lt]
      refine mul_congr_left lane (fun i hi => ?_) _
      rw [laneForm_point L cs c r m k hi, conjugate_sum]
      refine sum_congr rfl fun y _ => ?_
      rw [conjugate_smul, conjugate_map]
  have rhs : ∀ y, eqVal (cube y) r * ι (cells (laneRowVal rtT ((L c).toLayoutBase 7 q) (cs c) m u w y) l) =
      eqVal (cube y) r * ι ((cs c).M m y fun _ => false) * ι (cells u l) +
        ∑ k, eqVal (cube y) r * ι (cells (laneEntry rtT ((L c).toLayoutBase 7 q) (cs c) m y k * w k) l) :=
    fun y => by
      rw [laneRowVal, cells_add, cells_algebraMap_mul, cells_sum, map_add, map_sum, _root_.map_mul,
        mul_add, mul_sum]
      ring
  simp only [rhs, sum_add_distrib]
  rw [sum_comm, add_comm]
  congr 1
  · rw [colWeight, sum_mul]
  · simp only [block]
    simp only [ringLeft, form_evalA]
    rw [← Fin.sum_univ_eq_sum_range (fun j => mul (2 ^ ℓ₀) (laneForm L cs c (List.ofFn r) m j)
      (fun h => z (2 ^ ℓ₀ * j + h)) l)]

theorem right_commit (v : ClaimValues (ZMod q) E) {e : ℕ} (row : e < κ) (l : ℕ) :
    (params (E := E) A L cs bound table lookups rowVars layout).right v e l = ι (v.commitment e l) := by
  rw [Params.right, ite_eq_left (show e < (params (E := E) A L cs bound table lookups
    rowVars layout).rows from row)]

theorem right_evalK (v : ClaimValues (ZMod q) E) :
    (params (E := E) A L cs bound table lookups rowVars layout).right v κ = v.evalK := by
  rw [Params.right, ite_eq_right (show ¬ κ < (params (E := E) A L cs bound table lookups
    rowVars layout).rows from lt_irrefl κ), ite_eq_left (show κ = (params (E := E) A L cs bound
    table lookups rowVars layout).rows from rfl)]

theorem right_evalA (v : ClaimValues (ZMod q) E) (m : ℕ) :
    (params (E := E) A L cs bound table lookups rowVars layout).right v (κ + 1 + m) = v.evalA m := by
  rw [Params.right, ite_eq_right (show ¬ κ + 1 + m < (params (E := E) A L cs bound table
    lookups rowVars layout).rows by change ¬ κ + 1 + m < κ; omega), ite_eq_right (show κ + 1 + m ≠
    (params (E := E) A L cs bound table lookups rowVars layout).rows by change κ + 1 + m ≠ κ; omega)]
  congr 1
  change κ + 1 + m - κ - 1 = m
  omega

end Left
section Sound

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Algebra (ZMod q) E] {ν : ℕ}
  (bE : Module.Basis (Fin ν) (ZMod q) E) {κ ℓ₀ ℓ₁ ℓz s n t : ℕ}
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

local notation "ι" => algebraMap (ZMod q) E

local notation "rtT" => negaRingTwist q (2 ^ ℓ₀)

theorem claim_rings (st : Statement (params (E := E) A L cs bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (holds : Relation (params A L cs bound table lookups rowVars layout) st W)
    (c : Fin n) (r : Fin (ℓ₀ + ℓ₁) → E) (point : (st c).point = List.ofFn r) :
    (∀ e (row : e < κ), ∀ l < 2 ^ ℓ₀,
      cells ((A *ᵥ sliceWitness W (layout.witness c)) ⟨e, row⟩) l = (st c).commitment e l) ∧
    (∀ h < 2 ^ ℓ₀, (st c).evalK h =
      mul (2 ^ ℓ₀) (conjugate (2 ^ ℓ₀) (eqAt (List.ofFn fun i => r (Fin.castAdd ℓ₁ i))))
        (fun h => ∑ x, eqVal (cube x) (fun j => r (Fin.natAdd ℓ₀ j)) *
          ι (cells (sliceWitness (lv := ℓ₀) W (layout.witness c) (binEquiv ℓ₁ x)) h)) h) ∧
    ∀ (u : NegaQ q (2 ^ ℓ₀)) (k : Fin s), ∀ h < 2 ^ ℓ₀, (st c).evalA k h +
      colWeight (cs c) r k (fun _ => false) * ι (cells u h) =
        ∑ y, eqVal (cube y) r * ι (cells (laneRowVal rtT ((L c).toLayoutBase 7 q) (cs c) k u
          (sliceWitness W (layout.witness c)) y) h) := by
  obtain ⟨rings, -, -⟩ := holds c
  have hz : ∀ (j : Fin (2 ^ ℓ₁)) (h : ℕ), h < 2 ^ ℓ₀ →
      sliceOf W (layout.witness c) (2 ^ ℓ₀ * j + h) =
        ι (cells (sliceWitness (lv := ℓ₀) W (layout.witness c) j) h) := fun j h lane => by
    rw [sliceOf, sliceWitness, cells_cf_symm _ lane]
  simp only [point] at rings
  refine ⟨fun e row l lane => (algebraMap (ZMod q) E).injective ?_, fun h lane => ?_,
    fun u k h lane => ?_⟩
  · have ring := rings e (by change e < κ + 1 + s; omega) l lane
    have left := ringLeft_commit A L cs bound table lookups rowVars layout c (List.ofFn r) hz row
      lane
    exact left.symm.trans (ring.trans (right_commit A L cs bound table lookups rowVars layout _ row l))
  · have ring := rings κ (by change κ < κ + 1 + s; omega) h lane
    rw [right_evalK] at ring
    exact ring.symm.trans (ringLeft_evalK A L cs bound table lookups rowVars layout c r hz h)
  · have ring := rings (κ + 1 + k) (by change κ + 1 + (k : ℕ) < κ + 1 + s; omega) h lane
    rw [right_evalA] at ring
    rw [← ring]
    exact ringLeft_evalA A L cs bound table lookups rowVars layout c r k u hz lane

theorem claim_sound (inst : Fin n → StackAccInst (NegaQ q (2 ^ ℓ₀)) E κ (ℓ₀ + ℓ₁) s (2 ^ ℓ₀) ν t)
    (g : Fin n → E) (st : Statement (params (E := E) A L cs bound table lookups rowVars layout))
    (W : ℕ → ZMod q) (fits : ∀ c, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ (layout.witness c).vars)
    (holds : Relation (params A L cs bound table lookups rowVars layout) st W) (c : Fin n)
    (tab : table c = true)
    (hG : ∀ t, (inst c).G 0 t = g c * eqAt (List.ofFn fun i => (inst c).r (Fin.castAdd ℓ₁ i)) t)
    (check : ClaimCheck bE (cs c) (inst c) (g c) (st c)) :
    LaneAccRel bE rtT (binEquiv ℓ₁) ((L c).toLayoutBase 7 q) (negaNorm q (2 ^ ℓ₀)) A (cs c) (bound c)
      (inst c) (sliceWitness W (layout.witness c)) := by
  obtain ⟨-, -, cellsIn⟩ := holds c
  obtain ⟨commit, point, stacked⟩ := check
  obtain ⟨hcm, hK, hA⟩ := claim_rings A L cs bound table lookups rowVars layout st W holds c
    (inst c).r point
  refine ⟨funext fun e => eq_of_cells fun l lane =>
    (hcm e e.isLt l lane).trans (commit e e.isLt l lane), ?_, ?_⟩
  · rw [(negaNorm q (2 ^ ℓ₀)).vecNorm_le_iff]
    intro j
    rw [negaNorm_norm, negaInfNorm_le_iff]
    intro h
    have cell : 2 ^ ℓ₀ * (j : ℕ) + h < 2 ^ (layout.witness c).vars := by
      have := Nat.mul_le_mul_left (2 ^ ℓ₀) (show (j : ℕ) + 1 ≤ 2 ^ ℓ₁ from j.isLt)
      have := h.isLt
      have := fits c
      rw [mul_add, mul_one] at *
      omega
    obtain ⟨v, v_lt, equal⟩ := cellsIn tab _ cell
    have equal : W ((layout.witness c).offset + (2 ^ ℓ₀ * j + h)) = tableValue (bound c) v := equal
    rw [sliceWitness, LinearEquiv.apply_symm_apply]
    change cabs (W ((layout.witness c).offset + (2 ^ ℓ₀ * j + h))) ≤ bound c
    rw [equal]
    exact cabs_tableValue v_lt
  · have named := named_eq bE (binEquiv ℓ₁) ((L c).toLayoutBase 7 q) (cs c) (st c) (inst c) (g c)
      (sliceWitness W (layout.witness c)) hG hK (hA (inst c).u)
    simp only [named] at stacked
    exact stacked

end Sound
section Game

variable {q : ℕ} [Fact q.Prime] {E : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra (ZMod q) E] {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) {κ ℓ₀ ℓ₁ ℓz s n t : ℕ}
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) (NegaQ q (2 ^ ℓ₀)))
  (L : Fin n → SpanLayout ℓz (2 ^ ℓ₁) (2 ^ ℓ₀)) (cs : Fin n → FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
  (bound : Fin n → ℕ) (table : Fin n → Bool) (lookups rowVars : ℕ) (layout : Layout n)

omit [Fintype E] in

noncomputable def laneVerifier (columnVars zeros : ℕ) :
    VerifierData (params (E := E) A L cs bound table lookups rowVars layout) :=
  ⟨matrixPass _ (laneRows L cs) Fin.val, columnVars, zeros⟩

theorem matrixSpec_laneVerifier (columnVars zeros : ℕ) :
    MatrixSpec (laneVerifier (E := E) A L cs bound table lookups rowVars layout columnVars zeros) :=
  matrixPass_spec _ _ _ (fun _ => rfl) (fun _ _ _ => rfl) columnVars zeros
end Game

end ProtogaLattice.Exec.Compress.Lane.Seven
