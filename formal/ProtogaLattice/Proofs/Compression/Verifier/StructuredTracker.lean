import ProtogaLattice.Proofs.Compression.Verifier.MultiSlice

/-! # Structured main rounds from equality tiles and a running claim -/

namespace ProtogaLattice.Compression.Verifier

open ProtogaLattice.Exec ProtogaLattice.Compression.Lib
open Finset hiding fold fold_const

variable {K : Type} [Field K] {n : ℕ}

private def cache (bits : ℕ) (t : ℕ → K) : Array K :=
  Array.ofFn fun i : Fin (2 ^ bits) => t i.val

private def readCell (a : Array K) (i : ℕ) : K := a[i]?.getD 0

omit [Field K] in
private theorem cache_congr {bits : ℕ} {t u : ℕ → K} (h : ∀ i < 2 ^ bits, t i = u i) :
    cache bits t = cache bits u := by
  unfold cache
  exact congrArg Array.ofFn (funext fun i => h i i.isLt)

private theorem read_cache {bits i : ℕ} (t : ℕ → K) (h : i < 2 ^ bits) :
    readCell (cache bits t) i = t i := by
  simp [readCell, cache, h]

private def dot (p : List K) : (ℕ → K) → K :=
  let eq := cache p.length (eqAt p)
  fun t => ∑ j ∈ range (2 ^ p.length), readCell eq j * t j

private theorem dot_eq (p : List K) (t : ℕ → K) : dot p t = mle p t := by
  rw [dot, mle_eq_cubeSum, cubeSum_eq_sum_range]
  exact sum_congr rfl fun _ h => by rw [read_cache _ (mem_range.mp h)]

structure TrackerState (K : Type) where
  factor : K
  active : Array K

variable (split : ℕ) (beta : List K) (xi : K) (table : ℕ → K)

def trackerInit : TrackerState K :=
  ⟨xi, if split = 0 then cache beta.length table else
    let high := dot (beta.drop split)
    cache split fun u => high fun h => table (u + 2 ^ split * h)⟩

def TrackerInv (point : List K) (t : TrackerState K) : Prop :=
  t.factor = xi * eqEval (beta.take point.length) point ∧
  t.active = if point.length < split then
    cache (split - point.length) (fold point (Scaled.project split (beta.drop split) table))
  else cache (beta.length - point.length) (fold point table)

theorem trackerInit_inv : TrackerInv split beta xi table [] (trackerInit split beta xi table) := by
  by_cases h : split = 0
  · simp [TrackerInv, trackerInit, h, eqEval, fold]
  · simp [TrackerInv, trackerInit, h, Nat.pos_of_ne_zero h, eqEval, fold, dot_eq]
    rfl

def trackerBind (point : List K) (t : TrackerState K) (b x : K) : TrackerState K :=
  let next := point.length + 1
  let active := if next = split then
      let low := dot (point ++ [x])
      cache (beta.length - split) fun h => low fun u => table (u + 2 ^ split * h)
    else
      let stop := if point.length < split then split else beta.length
      cache (stop - next) (bindLow x (readCell t.active))
  ⟨t.factor * ((1 - x) * (1 - b) + x * b), active⟩

private theorem eq_snoc (pre point : List K) (len : pre.length = point.length) (b x : K) :
    eqEval (pre ++ [b]) (point ++ [x]) =
      eqEval pre point * ((1 - x) * (1 - b) + x * b) := by
  induction pre generalizing point with
  | nil =>
    obtain rfl : point = [] := List.length_eq_zero_iff.mp len.symm
    simp [eqEval]
    ring
  | cons a pre ih =>
    cases point with
    | nil => simp at len
    | cons y ys =>
      simp only [List.cons_append, eqEval, ih ys (Nat.succ.inj len), mul_assoc]

private theorem bind_cache (m i : ℕ) (h : i < m) (x : K) (t : ℕ → K) :
    cache (m - (i+1)) (bindLow x (readCell (cache (m-i) t))) =
      cache (m - (i+1)) (bindLow x t) := by
  refine cache_congr fun j hj => ?_
  have size : 2 ^ (m-i) = 2 ^ (m-(i+1)) * 2 := by
    rw [← pow_succ, show m-(i+1)+1 = m-i by omega]
  rw [bindLow, bindLow, read_cache _ (by omega), read_cache _ (by omega)]

variable {split beta xi table} {point pre rest : List K} {t : TrackerState K} {b : K}

theorem trackerBind_inv (inv : TrackerInv split beta xi table point t)
    (len : pre.length = point.length) (atRound : beta = pre ++ b :: rest) (x : K) :
    TrackerInv split beta xi table (point ++ [x]) (trackerBind split beta table point t b x) := by
  have size : beta.length = point.length + 1 + rest.length := by
    rw [atRound, List.length_append, List.length_cons, len]; omega
  have before : beta.take point.length = pre := by rw [atRound, ← len, List.take_left]
  have after : beta.take (point.length + 1) = pre ++ [b] := by
    rw [atRound, ← len, List.take_append, List.take_of_length_le (by omega),
      Nat.add_sub_cancel_left, List.take_succ_cons, List.take_zero]
  simp only [TrackerInv, trackerBind, List.length_append, List.length_singleton, inv.1, before,
    after, eq_snoc pre point len, mul_assoc, true_and]
  by_cases switch : point.length + 1 = split
  · rw [ite_eq_left switch, ite_eq_right (by omega : ¬ point.length + 1 < split)]
    have rebuild := Scaled.rebuild_eq (point ++ [x]) table
    simp only [dot_eq, switch, ← rebuild]
    unfold Scaled.rebuild
    simp [switch]
  · rw [ite_eq_right switch, inv.2]
    simp only [fold_append_single]
    by_cases low : point.length < split
    · simp only [ite_eq_left low, ite_eq_left (show point.length + 1 < split by omega)]
      exact bind_cache _ _ low _ _
    · simp only [ite_eq_right low, ite_eq_right (show ¬ point.length + 1 < split by omega)]
      exact bind_cache beta.length point.length (by omega) _ _

def trackerEval (split i : ℕ) (t : TrackerState K) (b : K) (rest : List K) (x : K) : K :=
  let tail := if i < split then rest.take (split - (i+1)) else rest
  let weights := dot tail
  let q0 := weights fun j => readCell t.active (2 * j)
  let q1 := weights fun j => readCell t.active (2 * j + 1)
  t.factor * ((1 - x) * (1 - b) + x * b) * ((1 - x) * q0 + x * q1)

private theorem eval_cache (p : List K) (f : ℕ → K) (x : K) :
    (1-x) * dot p (fun j => readCell (cache (p.length+1) f) (2*j)) +
      x * dot p (fun j => readCell (cache (p.length+1) f) (2*j+1)) = mle (x :: p) f := by
  rw [dot_eq, dot_eq, ← mle_mul_left, ← mle_mul_left, ← mle_add, mle_cons]
  refine mle_congr _ fun j hj => ?_
  rw [read_cache _ (by rw [pow_succ]; omega), read_cache _ (by rw [pow_succ]; omega)]
  rfl

theorem trackerEval_eq (inv : TrackerInv split beta xi table point t)
    (fits : split ≤ beta.length) (len : pre.length = point.length)
    (atRound : beta = pre ++ b :: rest) (x : K) :
    trackerEval split point.length t b rest x =
      Scaled.sample (xi * eqEval pre point) b rest (fold point table) x := by
  have size : beta.length = point.length + 1 + rest.length := by
    rw [atRound, List.length_append, List.length_cons, len]; omega
  have before : beta.take point.length = pre := by rw [atRound, ← len, List.take_left]
  simp only [trackerEval, inv.1, inv.2, before]
  split
  · rename_i low
    let k := split - (point.length + 1)
    have length : (rest.take k).length = k := by
      rw [List.length_take, min_eq_left (by unfold k; omega)]
    have high : beta.drop split = rest.drop k := by
      rw [atRound, List.drop_append, List.drop_eq_nil_of_le (by omega), List.nil_append,
        show split - pre.length = k + 1 by unfold k; omega, List.drop_succ_cons]
    have h := Scaled.sample_project (xi * eqEval pre point) b point (rest.take k)
      (rest.drop k) table x
    rw [List.take_append_drop, length, show point.length + 1 + k = split by unfold k; omega] at h
    rw [high, show split - point.length = (rest.take k).length + 1 by rw [length]; unfold k; omega,
      eval_cache]
    exact h
  · rw [show beta.length - point.length = rest.length + 1 by omega, eval_cache]
    rfl

/-- Rust `compress/sumcheck/mod.rs::coefficients` with the value at one inferred
from the running claim in `structured.rs::push_round`. -/
def cubicFromClaim (zero claim two cubic : K) : UPoly K :=
  let sum := (claim - zero) - zero - cubic
  let quadratic := (two - zero - 8 * cubic - (sum + sum)) / 2
  ⟨[zero, sum - quadratic, quadratic, cubic]⟩

private theorem eval_cubic (p : Polynomial K) (degree : p.natDegree ≤ 3) (x : K) :
    p.eval x = p.coeff 0 + p.coeff 1 * x + p.coeff 2 * x ^ 2 + p.coeff 3 * x ^ 3 := by
  have h := coeffPoly_eval (fun i : Fin 4 => p.coeff i) x
  rw [coeffPoly_coeff p degree] at h
  rw [h]
  simp [Fin.sum_univ_succ, add_assoc]

theorem cubicFromClaim_eq (p : Polynomial K) (degree : p.natDegree ≤ 3) {claim : K}
    (sum : p.eval 0 + p.eval 1 = claim) (two : (2 : K) ≠ 0) :
    (cubicFromClaim (p.eval 0) claim (p.eval 2) (p.coeff 3)).toPoly = p := by
  suffices coeffs : (cubicFromClaim (p.eval 0) claim (p.eval 2) (p.coeff 3)).coeffs =
      List.ofFn (fun i : Fin 4 => p.coeff i) by
    exact (congrArg (fun cs => (UPoly.mk cs).toPoly) coeffs).trans
      ((IVC.Lane.CompressedArgument.toPoly_ofFn _).trans (coeffPoly_coeff p degree))
  simp [cubicFromClaim, ← sum, eval_cubic p degree, List.ofFn_succ]
  constructor <;> field_simp <;> ring

private def third (f : K → K) : K := f 3 - 3 * f 2 + 3 * f 1 - f 0

private theorem third_sum {ι : Type} (s : Finset ι) (f : ι → K → K) :
    third (fun x => ∑ j ∈ s, f j x) = ∑ j ∈ s, third (f j) := by
  simp only [third, mul_sum, sum_sub_distrib, sum_add_distrib]

private theorem third_product (w g : ℕ → K) (j : ℕ) :
    third (fun x => bindLow x w j * bindLow x g j) = 0 := by
  unfold third bindLow
  ring

structure WciTileAcc (K : Type) where
  u0 : K
  u1 : K
  uq : K

def WciTileAcc.finish (a : WciTileAcc K) (x : K) : K :=
  (1 - x) * a.u0 + x * a.u1 + x * (x - 1) * a.uq

theorem WciTileAcc.finish_two (a : WciTileAcc K) :
    a.finish 2 = (a.u1 + a.u1) - a.u0 + (a.uq + a.uq) := by
  unfold finish
  ring

theorem WciTileAcc.cubic (a : WciTileAcc K) (hi chunk factor b : K) :
    let f := fun x => -(factor * ((1-x)*(1-b) + x*b) * (chunk * (hi * a.finish x)))
    f 3 - 3*f 2 + 3*f 1 - f 0 = 6 * (-(factor * (b+b-1) * (a.uq * hi * chunk))) := by
  dsimp only
  rw [finish_two]
  unfold finish
  ring

private def tile (lo : List K) (base : ℕ) (w a : ℕ → K) : WciTileAcc K :=
  let pairs := range (2 ^ lo.length)
  let wl := fun j => w (2*(base+j))
  let wh := fun j => w (2*(base+j)+1)
  let il := fun j => a (2*(base+j)) * eqAt lo j
  let ih := fun j => a (2*(base+j)+1) * eqAt lo j
  ⟨∑ j ∈ pairs, wl j * il j, ∑ j ∈ pairs, wh j * ih j,
    ∑ j ∈ pairs, (wh j - wl j) * (ih j - il j)⟩

private theorem tile_eq (lo : List K) (base : ℕ) (w a : ℕ → K) (x : K) :
    (tile lo base w a).finish x =
      ∑ j ∈ range (2 ^ lo.length), eqAt lo j * (bindLow x w (base+j) * bindLow x a (base+j)) := by
  simp only [tile, WciTileAcc.finish, mul_sum, ← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  unfold bindLow
  ring

private def outer (p : List K) (bits : ℕ) (inner : List K → ℕ → K) : K :=
  let hi := p.drop bits
  ∑ k ∈ range (2 ^ hi.length), eqAt hi k * inner (p.take bits) (2 ^ bits * k)

private theorem outer_eq (p : List K) (bits : ℕ) (h : bits ≤ p.length)
    (inner : List K → ℕ → K) (f : ℕ → K)
    (ok : ∀ base, inner (p.take bits) base =
      ∑ j ∈ range (2 ^ (p.take bits).length), eqAt (p.take bits) j * f (base+j)) :
    outer p bits inner = ∑ j ∈ range (2 ^ p.length), eqAt p j * f j := by
  have width : 2 ^ p.length = 2 ^ bits * 2 ^ (p.drop bits).length := by
    rw [← pow_add, List.length_drop, Nat.add_sub_of_le h]
  rw [outer, width, Algebra.sum_range_mul]
  refine sum_congr rfl fun k _ => ?_
  rw [ok, List.length_take, min_eq_left h, mul_sum]
  refine sum_congr rfl fun j hj => ?_
  rw [← eqAt_split bits p, Nat.mul_comm _ k, Nat.add_comm _ j,
    Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (mem_range.mp hj),
    Nat.add_mul_div_right _ _ (by positivity), Nat.div_eq_of_lt (mem_range.mp hj), zero_add]
  ring

def eqTilesForRound (rest : List K) (localBits : ℕ) (w a : ℕ → K) (x : K) : K :=
  outer rest localBits fun block start =>
    outer block (min 8 block.length) fun lo offset => (tile lo (start+offset) w a).finish x

private theorem wci_eq (rest : List K) (l : ℕ) (h : l ≤ rest.length) (w a : ℕ → K) (x : K) :
    eqTilesForRound rest l w a x =
      ∑ j ∈ range (2 ^ rest.length), eqAt rest j * (bindLow x w j * bindLow x a j) := by
  apply outer_eq _ _ h
  intro base
  apply outer_eq _ _ (min_le_right ..)
  intro offset
  simp only [tile_eq, Nat.add_assoc]

private def blockSum (bits l : ℕ) (f : ℕ → K) : K :=
  ∑ k ∈ range (2 ^ (bits-l)), ∑ j ∈ range (2 ^ l), f (2 ^ l * k + j)

private theorem blockSum_eq {bits l : ℕ} (h : l ≤ bits) (f : ℕ → K) :
    blockSum bits l f = ∑ j ∈ range (2 ^ bits), f j := by
  rw [blockSum, ← Algebra.sum_range_mul, ← pow_add, Nat.add_sub_of_le h]

def combineStructuredRound (rest : List K) (localBits : ℕ) (w g a : ℕ → K)
    (factor b lam scaled x : K) : K :=
  let accumulate := blockSum rest.length localBits (K := K)
  let wg := accumulate fun j => bindLow x w j * bindLow x g j
  let inv0 := accumulate fun j => a (2*j)
  let inv1 := accumulate fun j => a (2*j+1)
  wg + (scaled + lam * ((1 - x) * inv0 + x * inv1) -
    factor * ((1 - x) * (1 - b) + x * b) * eqTilesForRound rest localBits w a x)

private def tileCubic (rest : List K) (l : ℕ) (w a : ℕ → K) (factor b : K) : K :=
  let uq := outer rest l fun block start =>
    outer block (min 8 block.length) fun lo offset => (tile lo (start+offset) w a).uq
  (-factor) * (b+b-1) * uq

private theorem combine_cubic (rest : List K) (l : ℕ) (w g a : ℕ → K)
    (split i : ℕ) (t : TrackerState K) (b lam : K) :
    third (fun x => combineStructuredRound rest l w g a t.factor b lam
      (trackerEval split i t b rest x) x) = 6 * tileCubic rest l w a t.factor b := by
  have wg : third (fun x => blockSum rest.length l
      (fun j => bindLow x w j * bindLow x g j)) = 0 := by
    simp only [blockSum, third_sum, third_product, sum_const_zero]
  have scaled : third (trackerEval split i t b rest) = 0 := by
    unfold third trackerEval
    ring
  have tiles : third (fun x => -(t.factor * ((1-x)*(1-b) + x*b) *
      eqTilesForRound rest l w a x)) = 6 * tileCubic rest l w a t.factor b := by
    simp only [tileCubic, eqTilesForRound, outer, mul_sum, ← sum_neg_distrib, third_sum]
    refine sum_congr rfl fun k _ => sum_congr rfl fun j _ => ?_
    simp only [third, WciTileAcc.cubic]
    ring
  unfold third at *
  unfold combineStructuredRound
  dsimp only
  linear_combination wg + scaled + tiles

variable {T : Fin 6 → ℕ → K} {lam : K}

theorem eqTiles_wci_eq (inv : TrackerInv split beta xi (T 4) point t)
    (fits : split ≤ beta.length) (len : pre.length = point.length)
    (atRound : beta = pre ++ b :: rest)
    (check : ∀ i < 2 ^ beta.length, T 2 i = xi * eqAt beta i)
    (constant : ∀ i < 2 ^ beta.length, T 5 i = lam)
    (l : ℕ) (localFit : l ≤ rest.length) (x : K) :
    combineStructuredRound rest l (fold point (T 0)) (fold point (T 1)) (fold point (T 3))
      t.factor b lam (trackerEval split point.length t b rest x) x =
      (combRound beta.length T mainComb point).eval x := by
  have size : beta.length = point.length + 1 + rest.length := by
    rw [atRound, List.length_append, List.length_cons, len]; omega
  have before : beta.take point.length = pre := by rw [atRound, ← len, List.take_left]
  have checks := fold_congr point (rest.length+1) (t := T 2) (u := fun i => xi * eqAt beta i)
    (by rw [show point.length + (rest.length+1) = beta.length by omega]; exact check)
  have sums := fold_congr point (rest.length+1) (t := T 5) (u := fun _ => lam)
    (by rw [show point.length + (rest.length+1) = beta.length by omega]; exact constant)
  rw [fold_const] at sums
  rw [atRound, fold_mul_left,
    IVC.DirectFresh.DirectBatch.fold_eqAt_prefix pre _ point len] at checks
  rw [Scaled.main_round T _ pre point rest xi b x len size (by
    intro j hj; rw [check j hj, ← atRound]), trackerEval_eq inv fits len atRound,
    combineStructuredRound, inv.1, before, wci_eq rest l localFit, combRound,
    cubeSum_eq_sum_range, Polynomial.eval_finsetSum, show beta.length - point.length - 1 =
      rest.length by omega]
  simp only [blockSum_eq localFit]
  rw [← add_sub_assoc, ← add_assoc, add_right_comm _ (Scaled.sample ..), add_sub_right_comm]
  apply congrArg (· + _)
  simp only [mul_sum, ← sum_add_distrib, ← sum_sub_distrib]
  refine sum_congr rfl fun j hj => ?_
  have small := mem_range.mp hj
  have even : 2*j < 2 ^ (rest.length+1) := by rw [pow_succ]; omega
  have odd : 2*j+1 < 2 ^ (rest.length+1) := by rw [pow_succ]; omega
  simp [mainComb, lineAt_eval, Scaled.withoutScaled, Function.update, bindLow,
    fold_const, checks _ even, checks _ odd, sums _ even, sums _ odd, eqAt,
    show (2*j) % 2 = 0 by omega, show (2*j+1) % 2 = 1 by omega,
    show 2*j / 2 = j by omega, show (2*j+1) / 2 = j by omega]
  ring

noncomputable def mainRoundSpec (n : ℕ) (T : Fin 6 → ℕ → K) : RoundSpec K n where
  round _ past := combRound n T mainComb (List.ofFn past)

variable {C : Type}

structure StructuredLayout (C : Type) (n : ℕ) (T : Fin 6 → ℕ → K) where
  blockVars : ℕ
  slice : C → Slice
  beta : C → List K
  xi : C → K
  lam : C → K
  fits : ∀ c, (slice c).Fits n
  width : ∀ c, blockVars ≤ (slice c).vars
  size : ∀ c, (beta c).length = (slice c).vars
  apart : ∀ c d, c ≠ d → MainLane.Apart (slice c) (slice d)
  check : ∀ c, ∀ j < 2 ^ (slice c).vars, T 2 ((slice c).offset+j) = xi c * eqAt (beta c) j
  constant : ∀ c, ∀ j < 2 ^ (slice c).vars, T 5 ((slice c).offset+j) = lam c
  outside : ∀ j, (∀ c, j < (slice c).offset ∨ (slice c).offset + 2 ^ (slice c).vars ≤ j) →
    T 2 j = 0 ∧ T 4 j = 0 ∧ T 5 j = 0

namespace StructuredLayout

variable (L : StructuredLayout C n T)

private def cut (c : C) := min ((L.slice c).vars / 2) (L.blockVars - 1)

private def base (s : Slice) (i : ℕ) := s.offset / 2 ^ s.vars * 2 ^ (s.vars - i)

private def cells (s : Slice) (i : ℕ) := Ico (base s i) (base s i + 2 ^ (s.vars-i))

private theorem aligned (c : C) {i : ℕ} (h : i ≤ L.blockVars) :
    base (L.slice c) i * 2 ^ i = (L.slice c).offset := by
  rw [base, mul_assoc, ← pow_add, Nat.sub_add_cancel (h.trans (L.width c)),
    Nat.div_mul_cancel (L.fits c).1]

private theorem shifted (c : C) (h : point.length ≤ L.blockVars) (k : Fin 6) :
    (fun j => fold point (T k) (base (L.slice c) point.length + j)) =
      fold point (Scaled.sliceTables T (L.slice c) k) := by
  funext j
  rw [fold_shift, fold_shift]
  congr 1
  funext u
  rw [Scaled.sliceTables, ← L.aligned c h]
  ring_nf

private theorem outside_fold {j : ℕ} (h : point.length ≤ L.blockVars)
    (out : ∀ c, j ∉ cells (L.slice c) point.length) :
    fold point (T 2) j = 0 ∧ fold point (T 4) j = 0 ∧ fold point (T 5) j = 0 := by
  have zero (u : ℕ) := L.outside (u + 2 ^ point.length * j)
  have miss (u : ℕ) (hu : u < 2 ^ point.length) (c : C) :
      u + 2 ^ point.length * j < (L.slice c).offset ∨
        (L.slice c).offset + 2 ^ (L.slice c).vars ≤ u + 2 ^ point.length * j := by
    have hc := out c
    simp only [cells, mem_Ico, not_and, not_lt] at hc
    rw [← L.aligned c h, Nat.mul_comm _ j]
    by_cases before : j < base (L.slice c) point.length
    · have step := Nat.mul_le_mul_right (2 ^ point.length) before
      rw [Nat.succ_mul] at step
      omega
    · have step := Nat.mul_le_mul_right (2 ^ point.length) (hc (by omega))
      rw [add_mul, ← pow_add, Nat.sub_add_cancel (h.trans (L.width c))] at step
      omega
  have vanish (k : Fin 6) (hk : ∀ u < 2 ^ point.length, T k (u + 2 ^ point.length * j) = 0) :
      fold point (T k) j = 0 := by
    rw [fold_shift]
    exact (mle_congr point (u := fun _ => 0) hk).trans (mle_const ..)
  exact ⟨vanish 2 fun u hu => (zero u (miss u hu)).1,
    vanish 4 fun u hu => (zero u (miss u hu)).2.1,
    vanish 5 fun u hu => (zero u (miss u hu)).2.2⟩

private def entries (U : Fin 6 → ℕ → K) : Fin 6 → ℕ → K :=
  ![U 0, U 1, fun _ => 0, U 3, fun _ => 0, fun _ => 0]

private def Tracks (p : List K) (ts : C → TrackerState K) : Prop :=
  ∀ c, TrackerInv (L.cut c) (L.beta c) (L.xi c) (Scaled.sliceTables T (L.slice c) 4) p (ts c)

private theorem roundBeta (c : C) (h : point.length < L.blockVars) :
    ∃ b rest, L.beta c = (L.beta c).take point.length ++ b :: rest ∧
      (L.beta c).drop point.length = b :: rest ∧
      ((L.beta c).take point.length).length = point.length ∧
      L.blockVars - (point.length + 1) ≤ rest.length := by
  have width := L.width c
  have size := L.size c
  have len : ((L.beta c).drop point.length).length = (L.beta c).length - point.length :=
    List.length_drop
  cases e : (L.beta c).drop point.length with
  | nil => rw [e, List.length_nil] at len; omega
  | cons b rest =>
    rw [e, List.length_cons] at len
    exact ⟨b, rest, by rw [← e, List.take_append_drop], rfl,
      by rw [List.length_take]; omega, by omega⟩

variable [Fintype C]

private def sample (p : List K) (U : Fin 6 → ℕ → K) (ts : C → TrackerState K) (x : K) : K :=
  let outside := range (2 ^ (n - p.length - 1)) \
    univ.biUnion (fun c => Scaled.pairRange (L.slice c) p.length)
  (∑ j ∈ outside, bindLow x (U 0) j * bindLow x (U 1) j) +
    ∑ c, match (L.beta c).drop p.length with
      | [] => 0
      | b :: rest =>
        let col := fun k j => U k (base (L.slice c) p.length + j)
        let t := ts c
        combineStructuredRound rest (L.blockVars - (p.length+1)) (col 0) (col 1) (col 3)
          t.factor b (L.lam c) (trackerEval (L.cut c) p.length t b rest x) x

private theorem sample_eq {ts : C → TrackerState K} (ok : L.Tracks point ts)
    (h : point.length < L.blockVars) (x : K) :
    L.sample point (entries (fun k => fold point (T k))) ts x =
      (combRound n T mainComb point).eval x := by
  rw [Scaled.slice_round_all T n L.slice univ point (fun c _ => L.fits c)
    (fun c _ => h.trans_le (L.width c)) (fun c _ d _ => L.apart c d),
    Polynomial.eval_add, Polynomial.eval_finsetSum, Scaled.outsideAll, Polynomial.eval_finsetSum]
  refine congrArg₂ (· + ·) (sum_congr rfl fun j hj => ?_) (sum_congr rfl fun c _ => ?_)
  · have out (c : C) : j ∉ cells (L.slice c) (point ++ [x]).length := by
      have neg : j ∉ Scaled.pairRange (L.slice c) point.length :=
        fun mem => (mem_sdiff.mp hj).2 (mem_biUnion.mpr ⟨c, mem_univ _, mem⟩)
      simpa only [cells, base, List.length_append, List.length_singleton, Scaled.pairRange,
        Scaled.firstPair, Nat.sub_sub] using neg
    have zero := L.outside_fold (point := point ++ [x]) (by simpa using h) out
    simp only [fold_append_single] at zero
    rw [LookupTail.pair_eval]
    simp [LookupTail.pairEval, entries, zero.1, zero.2.2]
  · obtain ⟨b, rest, eq, drop, len, fits⟩ := L.roundBeta c h
    have splitFit : L.cut c ≤ (L.beta c).length := by rw [L.size]; unfold cut; omega
    have step := eqTiles_wci_eq (T := Scaled.sliceTables T (L.slice c)) (ok c) splitFit len eq
      (by rw [L.size]; exact L.check c) (lam := L.lam c) (by rw [L.size]; exact L.constant c)
      _ fits x
    rw [L.size] at step
    simp only [drop]
    rw [← L.shifted c h.le, ← L.shifted c h.le, ← L.shifted c h.le] at step
    exact step

private def join (i : ℕ) (U : Fin 6 → ℕ → K) (ts : C → TrackerState K) : Fin 6 → ℕ → K :=
  let lookup := fun (f : C → ℕ → K) j =>
    ∑ c, if j ∈ cells (L.slice c) i then f c (j - base (L.slice c) i) else 0
  ![U 0, U 1, lookup (fun c k => (ts c).factor * eqAt ((L.beta c).drop i) k), U 3,
    lookup (fun c => readCell (ts c).active), lookup (fun c _ => L.lam c)]

omit [Fintype C] in
private theorem bounds {i j : ℕ} (hi : i ≤ L.blockVars) (c : C) (hc : j ∈ cells (L.slice c) i) :
    (L.slice c).offset ≤ j * 2 ^ i ∧ j * 2 ^ i < (L.slice c).offset + 2 ^ (L.slice c).vars := by
  obtain ⟨lo, high⟩ := mem_Ico.mp hc
  have top := Nat.mul_lt_mul_of_pos_right high (show 0 < 2 ^ i by positivity)
  rw [add_mul, ← pow_add, Nat.sub_add_cancel (hi.trans (L.width c)), L.aligned c hi] at top
  exact ⟨by rw [← L.aligned c hi]; exact Nat.mul_le_mul_right _ lo, top⟩

private theorem join_eq {ts : C → TrackerState K} (ok : L.Tracks point ts)
    (last : point.length + 1 = L.blockVars) :
    L.join point.length (entries (fun k => fold point (T k))) ts = fun k => fold point (T k) := by
  have h : point.length ≤ L.blockVars := by omega
  funext k j
  by_cases own : ∃ c, j ∈ cells (L.slice c) point.length
  · obtain ⟨c, hc⟩ := own
    have unique (d : C) (ne : d ≠ c) : j ∉ cells (L.slice d) point.length := by
      intro hd
      have := L.bounds h c hc
      have := L.bounds h d hd
      have sep := L.apart d c ne
      unfold MainLane.Apart at sep
      omega
    have lookup (f : C → K) :
        (∑ d, if j ∈ cells (L.slice d) point.length then
          f d else 0) = f c := by
      rw [sum_eq_single_of_mem c (mem_univ _) (fun d _ ne => ite_eq_right (unique d ne)),
        ite_eq_left hc]
    let u := j - base (L.slice c) point.length
    let r := (L.slice c).vars - point.length
    have small : u < 2 ^ r := by
      have := mem_Ico.mp hc
      unfold u r
      omega
    have localEq (a : Fin 6) :
        fold point (T a) j = fold point (Scaled.sliceTables T (L.slice c) a) u := by
      simp only [← L.shifted c h, u, Nat.add_sub_of_le (mem_Ico.mp hc).1]
    have cap := h.trans (L.width c)
    have size : point.length + r = (L.slice c).vars := Nat.add_sub_of_le cap
    have check := fold_congr point r (t := Scaled.sliceTables T (L.slice c) 2)
      (u := fun i => L.xi c * eqAt (L.beta c) i) (by rw [size]; exact L.check c) u small
    have sums := fold_congr point r (t := Scaled.sliceTables T (L.slice c) 5)
      (u := fun _ => L.lam c) (by rw [size]; exact L.constant c) u small
    have eq := IVC.DirectFresh.DirectBatch.fold_eqAt_prefix ((L.beta c).take point.length)
      ((L.beta c).drop point.length) point (by rw [List.length_take, L.size, min_eq_left cap])
    rw [List.take_append_drop] at eq
    rw [fold_mul_left, eq, ← localEq] at check
    rw [fold_const, ← localEq] at sums
    have high : ¬ point.length < L.cut c := by unfold cut; omega
    have active : readCell (ts c).active u = fold point (T 4) j := by
      rw [(ok c).2, ite_eq_right high, L.size, read_cache _ small, localEq]
    fin_cases k <;> first | rfl | simp [join, lookup, (ok c).1, check, sums, ← active, u, mul_assoc]
  · push Not at own
    obtain ⟨e, b, s⟩ := L.outside_fold h own
    fin_cases k <;> first | rfl | simp [join, own, e, b, s]

private inductive Phase (K C : Type) where
  | blocks (point : List K) (cols : Fin 6 → ℕ → K) (ts : C → TrackerState K)
  | joined (cols : Fin 6 → ℕ → K)

private def valid (p : List K) : Phase K C → Prop
  | .blocks q U ts => p.length < L.blockVars ∧ q = p ∧
      U = entries (fun k => fold p (T k)) ∧ L.Tracks p ts
  | .joined U => U = fun k => fold p (T k)

private def start : Phase K C :=
  if L.blockVars = 0 then .joined T
  else .blocks [] (entries T) fun c =>
    trackerInit (L.cut c) (L.beta c) (L.xi c) (Scaled.sliceTables T (L.slice c) 4)

private def bindEntries (x : K) (U : Fin 6 → ℕ → K) := fun k => bindLow x (U k)

private def step (x : K) : Phase K C → Phase K C
  | .joined U => .joined (bindEntries x U)
  | .blocks p U ts =>
    if p.length + 1 = L.blockVars then .joined (bindEntries x (L.join p.length U ts))
    else .blocks (p ++ [x]) (bindEntries x U) fun c =>
      trackerBind (L.cut c) (L.beta c) (Scaled.sliceTables T (L.slice c) 4) p (ts c)
        (((L.beta c).drop p.length).headD 0) x

private def evaluate (i : ℕ) : Phase K C → K → K
  | .joined U => MainRounds.dense U (n-i) []
  | .blocks p U ts => L.sample p U ts

omit [Fintype C] in
private theorem start_ok : L.valid [] L.start := by
  unfold start
  split
  · rfl
  · exact ⟨Nat.pos_of_ne_zero ‹_›, rfl, rfl, fun _ => trackerInit_inv ..⟩

private theorem step_ok {s : Phase K C} (ok : L.valid point s) (x : K) :
    L.valid (point ++ [x]) (L.step x s) := by
  cases s with
  | joined U =>
    change U = _ at ok
    simp only [step, valid, ok, fold_append_single]
    rfl
  | blocks p U ts =>
    obtain ⟨h, rfl, rfl, tracks⟩ := ok
    rw [step]
    split
    · rename_i last
      simp only [L.join_eq tracks last, valid, fold_append_single]
      rfl
    · refine ⟨by simp only [List.length_append, List.length_singleton]; omega, rfl, ?_, ?_⟩
      · funext k j
        fin_cases k <;> simp [bindEntries, entries, fold_append_single, bindLow]
      · intro c
        obtain ⟨b, rest, eq, drop, len, _⟩ := L.roundBeta c h
        simp only [drop]
        exact trackerBind_inv (tracks c) len eq x

private theorem evaluate_eq {s : Phase K C} (ok : L.valid point s) :
    L.evaluate point.length s = (combRound n T mainComb point).eval := by
  funext x
  cases s with
  | blocks p U ts =>
    obtain ⟨h, rfl, rfl, tracks⟩ := ok
    exact L.sample_eq tracks h x
  | joined U =>
    change U = _ at ok
    rw [evaluate, ok, MainRounds.dense_eq]
    simp [combRound, fold]

private def leading (i : ℕ) : Phase K C → K
  | .blocks p U ts =>
    ∑ c, match (L.beta c).drop p.length with
      | [] => 0
      | b :: rest =>
        let col := fun k j => U k (base (L.slice c) p.length + j)
        tileCubic rest (L.blockVars - (p.length+1)) (col 0) (col 3) (ts c).factor b
  | .joined U =>
    ∑ j ∈ range (2 ^ (n - i - 1)),
      let diff := fun k => U k (2*j+1) - U k (2*j)
      (-diff 0) * diff 2 * diff 3

private theorem leading_eq (i : ℕ) (s : Phase K C) :
    third (L.evaluate i s) = 6 * L.leading i s := by
  cases s with
  | blocks p U ts =>
    have add (f g : K → K) : third (fun x => f x + g x) = third f + third g := by
      unfold third
      ring
    change third (fun x => L.sample p U ts x) = _
    simp only [sample, leading, add, third_sum, third_product, sum_const_zero,
      zero_add, mul_sum]
    refine sum_congr rfl fun c _ => ?_
    cases (L.beta c).drop p.length with
    | nil => simp [third]
    | cons b rest => exact combine_cubic ..
  | joined U =>
    change third (fun x => MainRounds.dense U (n-i) [] x) = _
    simp only [MainRounds.dense, List.length_nil, Nat.sub_zero, leading,
      ← List.sum_toFinset _ List.nodup_range, List.toFinset_range, third_sum, mul_sum]
    refine sum_congr rfl fun j _ => ?_
    simp only [third, LookupTail.pairEval, fold, bindLow]
    ring

private def message (i : ℕ) (s : Phase K C) (claim : K) : UPoly K :=
  let f := L.evaluate i s
  cubicFromClaim (f 0) claim (f 2) (L.leading i s)

private theorem message_eq (six : (6 : K) ≠ 0) {s : Phase K C} (ok : L.valid point s)
    (short : point.length < n) {claim : K} (sum : combTruth n T mainComb point = claim) :
    (L.message point.length s claim).toPoly = combRound n T mainComb point := by
  have truth := combRound_truth n 3 T mainComb mainComb_degree
  have degree := truth.degree point short
  have top : L.leading point.length s = (combRound n T mainComb point).coeff 3 := by
    apply mul_left_cancel₀ six
    rw [← L.leading_eq, L.evaluate_eq ok, third]
    simp only [eval_cubic _ degree]
    ring
  have two : (2 : K) ≠ 0 := fun h => six (by rw [show (6 : K) = 2 * 3 by ring, h, zero_mul])
  rw [message, L.evaluate_eq ok, top]
  exact cubicFromClaim_eq _ degree ((truth.halves point short).trans sum) two

end StructuredLayout

open ProtogaLattice.Exec.IVC.Lane.CompressedArgument

variable [Fintype C] (L : StructuredLayout C n T) (six : (6 : K) ≠ 0)

variable (claim₀ : K)

def structuredMainRefinement (hclaim : claim₀ = combTruth n T mainComb []) : Refinement (mainRoundSpec n T) where
  State _ := StructuredLayout.Phase K C × K
  init := (L.start, claim₀)
  emit i s := L.message i.val s.1 s.2
  bind i s x := (L.step x s.1, (L.message i.val s.1 s.2).eval x)
  Inv i s pre := L.valid (List.ofFn pre) s.1 ∧
    combTruth n T mainComb (List.ofFn pre) = s.2
  initial := by
    rw [List.ofFn_zero]
    exact ⟨L.start_ok, hclaim.symm⟩
  correct i s pre ok := by
    have eq := L.message_eq six ok.1 (by simp) ok.2
    rw [List.length_ofFn] at eq
    exact eq
  preserve i s pre ok x := by
    rw [ofFn_snoc]
    refine ⟨L.step_ok ok.1 x, ?_⟩
    have short : (List.ofFn pre).length < n := by simp
    have eq := L.message_eq six ok.1 short ok.2
    rw [List.length_ofFn] at eq
    rw [← UPoly.eval_toPoly, eq]
    exact ((combRound_truth n 3 T mainComb mainComb_degree).binds _ x short).symm

def structuredMain_replacement (hclaim : claim₀ = combTruth n T mainComb []) :
    SumcheckProverC.Replacement (TExpr.prover (TableRounds.columns n T) MainRounds.expression) :=
  MainRounds.ofToSpec (p := (structuredMainRefinement L six claim₀ hclaim).prover)
    (structuredMainRefinement L six claim₀ hclaim).prefix_correct

namespace MainLane.Batch

open ProtogaLattice.Math
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable def structuredLayout {κ a b z s : ℕ} (B : Batch κ a b z s n)
    (packed : Packed B.layout (a+b) B.bound B.table)
    (τ : Fin B.params.lookups → Base) (ch : Challenges B.params) :
    StructuredLayout {c : Fin B.params.claims // (B.params.shape c).lookup = true}
      B.params.witnessVars (mainTables B.params B.statement B.W (inverses B.params B.W τ) τ ch) where
  -- compress/sumcheck/mod.rs: WEIGHT_CHUNK = 4 * PAIRS_PER_TASK = 2^16.
  blockVars := min 16 (a + b)
  slice c := (B.params.shape c).witness
  beta c := ch.beta.take (B.params.shape c).witness.vars
  xi c := ch.xi c
  lam c := ch.lam c
  fits c := packed.witness c.val
  width c := (min_le_right ..).trans (packed.size c.val).ge
  size c := by
    rw [Challenges.beta, List.length_take, List.length_ofFn,
      min_eq_left ((B.wellFormed packed).span_fit c c.property).2]
  apart c d ne := packed.separate c.val d.val (fun e => ne (Subtype.ext e.symm))
  check c j hj := LookupTail.lookup_place B.params c c.property
    (fun d ne _ => packed.separate c.val d ne)
    (fun d y => ch.xi d * eqAt (ch.beta.take (B.params.shape d).witness.vars) y) hj
  constant c j hj := LookupTail.lookup_place B.params c c.property
    (fun d ne _ => packed.separate c.val d ne) (fun d _ => ch.lam d) hj
  outside j out := by
    have miss (c) (tab : (B.params.shape c).lookup = true) :
        ¬ ((B.params.shape c).witness.offset ≤ j ∧
          j < (B.params.shape c).witness.offset + 2 ^ (B.params.shape c).witness.vars) := by
      have := out ⟨c, tab⟩
      exact fun h => this.elim (not_lt_of_ge h.1) (not_le_of_gt h.2)
    have zero (f : Fin B.params.claims → ℕ → E) :
        ∑ c, lookupWeight B.params c * (B.params.shape c).witness.place (f c) j = 0 := by
      refine sum_eq_zero fun c _ => ?_
      by_cases tab : (B.params.shape c).lookup = true
      · rw [Slice.place, ite_eq_right (miss c tab), mul_zero]
      · simp [lookupWeight, tab]
    refine ⟨zero (fun d y => ch.xi d * eqAt (ch.beta.take (B.params.shape d).witness.vars) y),
      ?_, zero (fun d _ => ch.lam d)⟩
    change bTable B.params (inverses B.params B.W τ) τ ch j = 0
    refine sum_eq_zero fun k _ => ?_
    rw [inverseTable]
    split
    · rename_i small
      simp only [inverses, Nat.add_comm _ j, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt small,
        Nat.add_mul_div_right _ _ (show 0 < 2 ^ B.params.spanVars by positivity),
        Nat.div_eq_of_lt small, zero_add, dite_eq_left k.isLt]
      rw [ite_eq_right (by rintro ⟨c, tab, inside⟩; exact miss c tab inside), map_zero, mul_zero]
    · rw [mul_zero]

end MainLane.Batch
end ProtogaLattice.Compression.Verifier

namespace ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs

open Circuit Compression.Verifier CompressedTranscript Online CompressedVerifiedFile
open ScheduledFile (pinnedSeed)
attribute [local instance] fact_nonSquare_v1

noncomputable def structuredMain {e k : ℕ} (x : Inputs e k)
    (wr wf : Fin k → Fin (2^19) → RqC ProtogaLattice.Params.v1Modulus 64)
    (ok : x.Honest wr wf)
    (f : Fin k → FreshDraws) (w : Weights (claimCount x.steps) (tableSpan (List.ofFn x.steps))) :
    SumcheckProverC.Replacement ((x.prover wr wf).main f w) :=
  open Classical in
  let B := batch x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf f
  let P := B.params
  let τ := lookupPoint P rfl w
  let ch := mainPoint P rfl w
  if regular : ∀ c, (P.shape c).lookup = true → ∀ j, ∀ v < 2 * (P.shape c).bound + 1,
      τ j ≠ tableValue (P.shape c).bound v then
    let packed := CompressedSchedule.packed x.size pinnedSeed x.blocks x.spans x.steps x.row x.selected
    structuredMain_replacement (B.structuredLayout packed τ ch) (by decide)
      (claimedSum P B.statement ch) (by
        have norm := (witnesses x.size pinnedSeed x.blocks x.spans x.setup x.runs wr wf f
          ok.running ok.fresh).2
        have well := B.wellFormed packed
        let V := MainLane.inverses P B.W τ
        have sum := honest_sum B.statement B.W V τ ch well (B.relation packed norm)
          (B.counts_honest packed) (MainLane.inverses_honest well B.W τ)
          (MainLane.tables_distinct (fun i _ => x.bound_small i)) regular
        exact ((main_truth_nil B.statement B.W V τ ch).trans sum).symm)
  else (x.prover wr wf).unchanged.main f w

theorem structuredMain_file {e k : ℕ} (x : Inputs e k)
    (wr wf : Fin k → Fin (2^19) → RqC ProtogaLattice.Params.v1Modulus 64)
    (ok : x.Honest wr wf) (regular : x.Regular wr wf) :
    let data := x.bytes ((x.prover wr wf).replace { (x.prover wr wf).unchanged with
      main := x.structuredMain wr wf ok })
    data = x.bytes (x.prover wr wf) ∧
      CompressedVerifiedFile.read x.st x.key x.pp data = some (x.file wr wf) ∧
      x.Passes (x.file wr wf) :=
  ⟨x.bytes_eq wr wf _, x.read_passing wr wf _ ok regular⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedArgument.Registered.Inputs
