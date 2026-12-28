import tests.Whiteout.NativeExecution

/-! # Bit-plane transpose at a little-endian evaluation point -/

namespace Whiteout.Gadget

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir Finset
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

-- crates/akita-zk-common/src/completion/adjoint.rs, eval_g1_transpose_mle_le.
private def lowBits (arity start width : ℕ) : ℕ :=
  Nat.findGreatest (fun k => (start ||| width) % 2^k = 0) arity

private theorem aligned (arity start width : ℕ) :
    2^lowBits arity start width ∣ start ∧ 2^lowBits arity start width ∣ width := by
  have h := Nat.findGreatest_spec (P := fun k => (start ||| width) % 2^k = 0)
    (Nat.zero_le arity) (by rw [pow_zero, Nat.mod_one])
  rw [Nat.or_mod_two_pow, Nat.or_eq_zero_iff] at h
  exact ⟨Nat.dvd_iff_mod_eq_zero.mpr h.1, Nat.dvd_iff_mod_eq_zero.mpr h.2⟩

private theorem tensor_index_fits (arity start width b g : ℕ)
    (fits : start + 64 * width ≤ 2^arity) (hb : b < 64)
    (hg : g < width / 2^lowBits arity start width) :
    let k := lowBits arity start width
    start / 2^k + b * (width / 2^k) + g < 2^(arity - k) := by
  let k := lowBits arity start width
  have hk : k ≤ arity := Nat.findGreatest_le _
  obtain ⟨hs, hw⟩ := aligned arity start width
  have bound : start / 2^k + 64 * (width / 2^k) ≤ 2^(arity - k) := by
    apply Nat.le_of_mul_le_mul_left _ (Nat.two_pow_pos k)
    rw [Nat.mul_add, Nat.mul_left_comm _ 64 _, Nat.mul_div_cancel' hs, Nat.mul_div_cancel' hw,
      ← pow_add, Nat.add_sub_of_le hk]
    exact fits
  have last := Nat.mul_le_mul_right (width / 2^k) hb
  rw [Nat.succ_mul] at last
  apply lt_of_lt_of_le _ bound
  rw [Nat.add_assoc]
  exact Nat.add_lt_add_left (lt_of_lt_of_le (Nat.add_lt_add_left hg _) last) _

private theorem eqAt_block (point : List E) (k g j : ℕ) (hj : j < 2^k) :
    eqAt point (2^k * g + j) = eqAt (point.take k) j * eqAt (point.drop k) g := by
  rw [← ProtogaLattice.Compression.Verifier.eqAt_split k point,
    Nat.mul_add_mod_self_left, Nat.mod_eq_of_lt hj, Nat.mul_add_div (Nat.two_pow_pos k),
    Nat.div_eq_of_lt hj, Nat.add_zero]

-- crates/akita-algebra/src/eq.rs, tensor_eq_table.
private def tensor (point : List E) (index : ℕ) : E :=
  let inner := point.length / 2
  eqAt (point.take inner) (index % 2^inner) * eqAt (point.drop inner) (index / 2^inner)

private theorem tensor_eq (point : List E) (index : ℕ) :
    tensor point index = eqAt point index :=
  ProtogaLattice.Compression.Verifier.eqAt_split _ _ _

private def doubled (b : ℕ) : E := (fun x : E => x + x)^[b] 1

private theorem doubled_eq (b : ℕ) : doubled b = (2 : E)^b := by
  unfold doubled
  induction b with
  | zero => simp
  | succ n ih => rw [Function.iterate_succ_apply', ih, ← two_mul, pow_succ']

private def planeStep (state : E × E) (coordinate : E) : E × E :=
  (state.1 * state.1, state.2 * ((state.1 - 1) * coordinate + 1))

private theorem planeStep_bind (state : E × E) (c : E) :
    (fun i : ℕ => (planeStep state c).2 * (planeStep state c).1 ^ i) =
      bindLow c (fun i => state.2 * state.1 ^ i) := by
  funext i
  simp only [planeStep, bindLow, pow_succ, pow_mul]
  ring

private theorem planeFold (point : List E) (state : E × E) :
    (point.foldl planeStep state).2 = mle point (fun i => state.2 * state.1 ^ i) := by
  induction point generalizing state with
  | nil => simp [mle, ProtogaLattice.Compression.Lib.fold]
  | cons c tail ih => rw [List.foldl_cons, ih, planeStep_bind, mle_cons]

private def planeEval (point : List E) : E := (point.foldl planeStep (1 + 1, 1)).2

private theorem planeEval_eq (point : List E) (len : point.length = 6) :
    planeEval point = ∑ b ∈ range 64, (2 : E)^b * eqAt point b := by
  rw [planeEval, planeFold, mle_eq_cubeSum, cubeSum_eq_sum_range, len]
  refine sum_congr rfl fun b _ => ?_
  simp [one_add_one_eq_two, mul_comm]

private def highDot (point : List E) (offset groups g : ℕ) : E :=
  ∑ b ∈ range 64, doubled b * tensor point (offset + b * groups + g)

private theorem highDot_fast (point : List E) (offset : ℕ) (align : offset % 64 = 0)
    (fits : 6 ≤ point.length) :
    highDot point offset 1 0 = planeEval (point.take 6) * eqAt (point.drop 6) (offset / 64) := by
  rw [highDot, planeEval_eq _ (by rw [List.length_take, min_eq_left fits]), sum_mul]
  refine sum_congr rfl fun b hb => ?_
  have addr : offset + b * 1 + 0 = 2^6 * (offset / 64) + b := by
    have h : 2^6 * (offset / 64) = offset :=
      Nat.mul_div_cancel' (Nat.dvd_iff_mod_eq_zero.mpr align)
    rw [h, Nat.mul_one, Nat.add_zero]
  rw [doubled_eq, tensor_eq, addr, eqAt_block _ _ _ _ (mem_range.mp hb), mul_assoc]

private theorem factor (point : List E) (k offset groups g i : ℕ) (hi : i < 2^k) :
    eqAt (point.take k) i * highDot (point.drop k) offset groups g =
      ∑ b ∈ range 64, (2 : E)^b * eqAt point
        (2^k * offset + b * (2^k * groups) + (2^k * g + i)) := by
  rw [highDot, mul_sum]
  refine sum_congr rfl fun b _ => ?_
  have addr : 2^k * offset + b * (2^k * groups) + (2^k * g + i) =
      2^k * (offset + b * groups + g) + i := by ring
  rw [doubled_eq, tensor_eq, addr, eqAt_block _ _ _ _ hi, mul_left_comm]

private def word (point : List E) (start width j : ℕ) : E :=
  if j < width then
    let k := lowBits point.length start width
    let d := 2^k
    eqAt (point.take k) (j % d) * highDot (point.drop k) (start / d) (width / d) (j / d)
  else 0

private theorem word_eq (point : List E) (start width j : ℕ) (hj : j < width) :
    word point start width j = ∑ b ∈ range 64, (2 : E)^b * eqAt point (start + b * width + j) := by
  let k := lowBits point.length start width
  obtain ⟨hs, hw⟩ := aligned point.length start width
  rw [word, ite_eq_left hj, factor point k _ _ _ _ (Nat.mod_lt j (Nat.two_pow_pos k)),
    Nat.mul_div_cancel' hs, Nat.mul_div_cancel' hw, Nat.div_add_mod]

private def lowDot (point : List E) (k g : ℕ) (w : ℕ → E) : E :=
  ∑ i ∈ range (2^k), w (2^k * g + i) * eqAt (point.take k) i

private def grouped (point : List E) (k offset groups : ℕ) (w : ℕ → E) : E :=
  ∑ g ∈ range groups, lowDot point k g w * highDot (point.drop k) offset groups g

private theorem grouped_eq (point : List E) (k offset groups : ℕ) (w : ℕ → E) :
    grouped point k offset groups w =
      ∑ j ∈ range (2^k * groups), w j *
        ∑ b ∈ range 64, (2 : E)^b * eqAt point (2^k * offset + b * (2^k * groups) + j) := by
  rw [grouped, ProtogaLattice.Compression.Algebra.sum_range_mul]
  refine sum_congr rfl fun g _ => ?_
  rw [lowDot, sum_mul]
  refine sum_congr rfl fun i hi => ?_
  rw [mul_assoc, factor point k _ _ _ _ (mem_range.mp hi)]

private def fast (arity offset groups : ℕ) : Bool :=
  decide (groups = 1 ∧ offset % 64 = 0 ∧ 6 ≤ arity)

private def dispatch (point : List E) (k offset groups : ℕ) (w : ℕ → E) : E :=
  let high := point.drop k
  if fast high.length offset groups then
    lowDot point k 0 w * planeEval (high.take 6) * eqAt (high.drop 6) (offset / 64)
  else grouped point k offset groups w

private theorem dispatch_eq (point : List E) (k offset groups : ℕ) (w : ℕ → E) :
    dispatch point k offset groups w = grouped point k offset groups w := by
  dsimp only [dispatch]
  split
  · rename_i h
    obtain ⟨rfl, align, fits⟩ := of_decide_eq_true h
    rw [grouped, sum_range_one, highDot_fast _ _ align fits, mul_assoc]
  · rfl

private def eval (point : List E) (start width : ℕ) (w : ℕ → E) : E :=
  if width = 0 then 0
  else
    let k := lowBits point.length start width
    dispatch point k (start / 2^k) (width / 2^k) w

private theorem eval_eq (point : List E) (start width : ℕ) (w : ℕ → E) :
    eval point start width w =
      ∑ j ∈ range width, w j * ∑ b ∈ range 64, (2 : E)^b * eqAt point (start + b * width + j) := by
  obtain ⟨hs, hw⟩ := aligned point.length start width
  unfold eval
  split
  · subst width
    rw [sum_range_zero]
  · rw [dispatch_eq, grouped_eq, Nat.mul_div_cancel' hw, Nat.mul_div_cancel' hs]

private theorem eval_words (point : List E) (start width : ℕ) (w : ℕ → E) :
    eval point start width w = ∑ j ∈ range width, w j * word point start width j := by
  rw [eval_eq]
  exact sum_congr rfl fun j hj => congrArg (w j * ·) (word_eq point start width j (mem_range.mp hj)).symm

private def layout (start width : ℕ) : ℕ × ℕ × Bool × Bool :=
  let k := lowBits 21 start width
  let groups := width / 2^k
  (k, groups, fast (21 - k) (start / 2^k) groups,
    decide (start + 64 * width ≤ 2^21))

-- crates/akita-zk-common/src/sigma/layout.rs, SigmaWitnessLayout::compute.
private theorem create_layout :
    layout 0 22144 = (7, 173, false, true) ∧
    layout 1417216 126 = (1, 63, false, true) ∧
    layout 1425280 1280 = (7, 10, false, true) ∧
    layout 1507200 64 = (6, 1, false, true) ∧
    layout 1511296 1280 = (7, 10, false, true) ∧
    layout 1593216 64 = (6, 1, false, true) ∧
    layout 1597312 1024 = (7, 8, false, true) ∧
    layout 1662848 64 = (6, 1, false, true) := by decide

private theorem fast_layout : layout 65536 1024 = (10, 1, true, true) := by decide

end

end Whiteout.Gadget
