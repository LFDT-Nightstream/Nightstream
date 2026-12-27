import tests.Whiteout.ForkProcedure

/-! # Constant coefficient of the native residual witness evaluation -/

namespace Whiteout.Native.Cut

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Math ProtogaLattice.Compression.Lib Finset
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

open ProtogaLattice.Compression.Algebra

def position (s b r t : ℕ) := b * (64 * s) + t * s + r

def slice (s i : ℕ) := i / (64 * s) * s + i % s

def lane (s i : ℕ) : Fin 64 := ⟨i / s % 64, Nat.mod_lt _ (by decide)⟩

theorem position_parts (s b r t : ℕ) :
    position s b r t = r + s * (t + 64 * b) := by
  unfold position
  ring

theorem layout {s r : ℕ} (hr : r < s) (b : ℕ) (t : Fin 64) :
    slice s (position s b r t.val) = b * s + r ∧ lane s (position s b r t.val) = t := by
  have hs : 0 < s := lt_of_le_of_lt (Nat.zero_le _) hr
  rw [Fin.ext_iff]
  simp only [slice, lane]
  rw [position_parts, Nat.mul_comm 64 s, ← Nat.div_div_eq_div_mul,
    Nat.add_mul_div_left _ _ hs, Nat.div_eq_of_lt hr, zero_add,
    Nat.add_mul_div_left _ _ (by decide), Nat.div_eq_of_lt t.isLt, zero_add,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt t.isLt]
  exact ⟨rfl, rfl⟩

theorem position_inverse (s i : ℕ) :
    position s (i / (64 * s)) (i % s) (lane s i).val = i := by
  rw [position_parts, Nat.mul_comm 64 s, ← Nat.div_div_eq_div_mul]
  exact (congrArg (fun j => i % s + s * j) (Nat.mod_add_div (i / s) 64)).trans
    (Nat.mod_add_div i s)

def flatten (s live : ℕ) (blocks : ℕ → Nega E 64) (i : ℕ) : E :=
  if i < live then Nega.cf E 64 (blocks (slice s i)) (lane s i) else 0

theorem flatten_position {s r : ℕ} (hr : r < s) (live b : ℕ) (blocks : ℕ → Nega E 64)
    (t : Fin 64) :
    flatten s live blocks (position s b r t.val) =
      if position s b r t.val < live then Nega.cf E 64 (blocks (b * s + r)) t else 0 := by
  rw [flatten, (layout hr b t).1, (layout hr b t).2]

def ringCount (s cutoff : ℕ) :=
  cutoff / (64 * s) + if cutoff % (64 * s) = 0 then 0 else 1

theorem ringCount_covers {s : ℕ} (hs : 0 < s) (cutoff : ℕ) :
    cutoff ≤ (64 * s) * ringCount s cutoff := by
  unfold ringCount
  split
  · rename_i h
    have eq := Nat.div_add_mod cutoff (64 * s)
    rw [h, add_zero] at eq
    exact eq.ge
  · exact (Nat.lt_mul_div_succ _ (by positivity)).le

def weight (s cutoff : ℕ) (pointLE : List E) (b r : ℕ) (t : Fin 64) : E :=
  let i := position s b r t.val
  if i < cutoff then eqAt pointLE i else 0

def lift (s live : ℕ) (pointHTL : List E) : (ℕ → Nega E 64) →ₗ[Nega E 64] Nega E 64 :=
  let cutoff := min live (2 ^ pointHTL.length)
  ∑ b ∈ range (ringCount s cutoff), ∑ r ∈ range s,
    negaTwR (weight s cutoff pointHTL.reverse b r) • LinearMap.proj (b * s + r)

theorem lift_apply (s live : ℕ) (pointHTL : List E) (blocks : ℕ → Nega E 64) :
    lift s live pointHTL blocks =
      let cutoff := min live (2 ^ pointHTL.length)
      ∑ b ∈ range (ringCount s cutoff), ∑ r ∈ range s,
        negaTwR (weight s cutoff pointHTL.reverse b r) * blocks (b * s + r) := by
  simp only [lift, LinearMap.sum_apply, LinearMap.smul_apply, LinearMap.proj_apply, smul_eq_mul]

private theorem sum_layout (s n : ℕ) (f : ℕ → E) :
    ∑ i ∈ range (64 * s * n), f i =
      ∑ b ∈ range n, ∑ r ∈ range s, ∑ t : Fin 64, f (position s b r t.val) := by
  rw [sum_range_mul]
  apply sum_congr rfl
  intro b _
  rw [Nat.mul_comm 64 s, sum_range_mul s _ 64, sum_comm]
  apply sum_congr rfl
  intro r _
  rw [← Fin.sum_univ_eq_sum_range]
  apply sum_congr rfl
  intro t _
  congr 1
  unfold position
  ring

private theorem mle_prefix (s live : ℕ) (point : List E) (blocks : ℕ → Nega E 64) :
    mle point (flatten s live blocks) =
      ∑ i ∈ range (min live (2 ^ point.length)),
        eqAt point i * Nega.cf E 64 (blocks (slice s i)) (lane s i) := by
  rw [mle_eq_cubeSum, cubeSum_eq_sum_range, ← sum_range_ite _ _ (min_le_right live (2 ^ point.length))]
  apply sum_congr rfl
  intro i hi
  simp [flatten, lt_min_iff, mem_range.mp hi, mul_ite]

theorem projection {s : ℕ} (hs : 0 < s) (live : ℕ) (pointHTL : List E)
    (blocks : ℕ → Nega E 64) :
    Nega.cf E 64 (lift s live pointHTL blocks) 0 =
      mle pointHTL.reverse (flatten s live blocks) := by
  rw [lift_apply, mle_prefix, List.length_reverse]
  simp only [map_sum]
  rw [Finset.sum_apply]
  simp only [Finset.sum_apply, cf_negaTwR_mul]
  rw [← sum_range_ite _ _ (ringCount_covers hs (min live (2 ^ pointHTL.length))), sum_layout]
  apply sum_congr rfl
  intro b _
  apply sum_congr rfl
  intro r hr
  apply sum_congr rfl
  intro t _
  obtain ⟨block, coeff⟩ := layout (mem_range.mp hr) b t
  simp only [weight, block, coeff, ite_mul, zero_mul]

theorem projection_le {s : ℕ} (hs : 0 < s) (live : ℕ) (point : List E)
    (blocks : ℕ → Nega E 64) :
    Nega.cf E 64 (lift s live point.reverse blocks) 0 = mle point (flatten s live blocks) := by
  rw [projection hs, List.reverse_reverse]

theorem projection_padded {s : ℕ} (hs : 0 < s) (live zeros : ℕ) (pointHTL : List E)
    (blocks : ℕ → Nega E 64) :
    Nega.cf E 64 (lift s live (List.replicate zeros 0 ++ pointHTL) blocks) 0 =
      mle pointHTL.reverse (flatten s live blocks) := by
  rw [projection hs, List.reverse_append, List.reverse_replicate, mle_append_zeros]

private theorem tensor_eqAt {k r : ℕ} (hr : r < 2 ^ k) (point : List E) (b : ℕ) (t : Fin 64) :
    eqAt point (position (2 ^ k) b r t.val) =
      eqAt (point.drop (k + 6)) b * eqAt ((point.drop k).take 6) t.val *
        eqAt (point.take k) r := by
  rw [position_parts, ← ProtogaLattice.Compression.Verifier.eqAt_split k,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr, Nat.add_mul_div_left _ _ (by positivity),
    Nat.div_eq_of_lt hr, zero_add,
    ← ProtogaLattice.Compression.Verifier.eqAt_split 6 (point.drop k),
    show (2 : ℕ) ^ 6 = 64 by decide,
    Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt t.isLt, Nat.add_mul_div_left _ _ (by decide),
    Nat.div_eq_of_lt t.isLt, zero_add, List.drop_drop]
  ring

def paddedPoint (k : ℕ) (pointHTL : List E) :=
  pointHTL.reverse ++ List.replicate (k + 6 - pointHTL.length) 0

def tensor (k : ℕ) (pointHTL : List E) (b r : ℕ) (t : Fin 64) : E :=
  let p := paddedPoint k pointHTL
  eqAt (p.drop (k + 6)) b * eqAt ((p.drop k).take 6) t.val * eqAt (p.take k) r

theorem weight_tensor {k r : ℕ} (hr : r < 2 ^ k) (pointHTL : List E) (live b : ℕ)
    (t : Fin 64) :
    weight (2 ^ k) (min live (2 ^ pointHTL.length)) pointHTL.reverse b r t =
      if position (2 ^ k) b r t.val < min live (2 ^ pointHTL.length)
      then tensor k pointHTL b r t else 0 := by
  unfold weight tensor
  dsimp only
  split
  · rename_i inside
    have fit : position (2 ^ k) b r t.val < 2 ^ pointHTL.reverse.length := by
      rw [List.length_reverse]
      exact lt_of_lt_of_le inside (min_le_right ..)
    rw [← tensor_eqAt hr, paddedPoint, eqAt_append_low _ _ _ fit]
    simp
  · rfl

theorem weight_full {k r : ℕ} (hr : r < 2 ^ k) (pointHTL : List E) (live b : ℕ)
    (full : b < min live (2 ^ pointHTL.length) / (64 * 2 ^ k)) (t : Fin 64) :
    weight (2 ^ k) (min live (2 ^ pointHTL.length)) pointHTL.reverse b r t =
      tensor k pointHTL b r t := by
  rw [weight_tensor hr, ite_eq_left]
  have endOfRing := (Nat.mul_le_mul_right (64 * 2 ^ k) full).trans (Nat.div_mul_le_self _ _)
  have laneEnd := Nat.mul_le_mul_right (2 ^ k) (show t.val + 1 ≤ 64 from t.isLt)
  rw [Nat.succ_mul] at endOfRing laneEnd
  unfold position
  omega

theorem weight_tail {k r : ℕ} (hr : r < 2 ^ k) (pointHTL : List E) (live : ℕ)
    (t : Fin 64) :
    let cutoff := min live (2 ^ pointHTL.length)
    let full := cutoff / (64 * 2 ^ k)
    weight (2 ^ k) cutoff pointHTL.reverse full r t =
      if t.val * 2 ^ k + r < cutoff % (64 * 2 ^ k)
      then tensor k pointHTL full r t else 0 := by
  dsimp only
  rw [weight_tensor hr]
  have eq := Nat.mod_add_div' (min live (2 ^ pointHTL.length)) (64 * 2 ^ k)
  unfold position
  split <;> split <;> first | rfl | omega

private theorem twist_scale (a : E) (v : Fin 64 → E) :
    negaTwR (fun t => a * v t) = a • negaTwR v := by
  apply (Nega.cf E 64).injective
  rw [map_smul]
  funext j
  simp only [negaTwR, Pi.smul_apply, smul_eq_mul,
    Nega.cf_mk_of_natDegree_lt (natDegree_negaTwist_lt (by decide : 0 < 64) _),
    coeff_negaTwist, j.isLt, ite_true, negaTwistCoeff]
  split_ifs <;> simp

def contracted (k : ℕ) (pointHTL : List E) (full : ℕ) (blocks : ℕ → Nega E 64) : Nega E 64 :=
  let p := paddedPoint k pointHTL
  ∑ b ∈ range full, ∑ r ∈ range (2 ^ k),
    (eqAt (p.take k) r * eqAt (p.drop (k + 6)) b) • blocks (b * 2 ^ k + r)

def beta (k : ℕ) (pointHTL : List E) : Nega E 64 :=
  negaTwR (fun t => eqAt (((paddedPoint k pointHTL).drop k).take 6) t.val)

theorem contract_full (k live : ℕ) (pointHTL : List E) (blocks : ℕ → Nega E 64) :
    let cutoff := min live (2 ^ pointHTL.length)
    let full := cutoff / (64 * 2 ^ k)
    ∑ b ∈ range full, ∑ r ∈ range (2 ^ k),
      negaTwR (weight (2 ^ k) cutoff pointHTL.reverse b r) * blocks (b * 2 ^ k + r) =
      beta k pointHTL * contracted k pointHTL full blocks := by
  dsimp only [contracted]
  simp only [mul_sum]
  apply sum_congr rfl
  intro b hb
  apply sum_congr rfl
  intro r hr
  let p := paddedPoint k pointHTL
  have weights : weight (2 ^ k) (min live (2 ^ pointHTL.length)) pointHTL.reverse b r =
      fun t => (eqAt (p.take k) r * eqAt (p.drop (k + 6)) b) *
        eqAt ((p.drop k).take 6) t.val := by
    funext t
    rw [weight_full (mem_range.mp hr) _ _ _ (mem_range.mp hb)]
    dsimp only [tensor, p]
    ring
  rw [weights, twist_scale, smul_mul_assoc, mul_smul_comm]
  rfl

def evalResidual (k live : ℕ) (pointHTL : List E) (blocks : ℕ → Nega E 64) : Nega E 64 :=
  let cutoff := min live (2 ^ pointHTL.length)
  let full := cutoff / (64 * 2 ^ k)
  let rem := cutoff % (64 * 2 ^ k)
  let acc := beta k pointHTL * contracted k pointHTL full blocks
  if rem = 0 then acc else
    acc + ∑ r ∈ range (2 ^ k), negaTwR (fun t : Fin 64 =>
      if t.val * 2 ^ k + r < rem then tensor k pointHTL full r t else 0) *
      blocks (full * 2 ^ k + r)

theorem lift_evalResidual (k live : ℕ) (pointHTL : List E) (blocks : ℕ → Nega E 64) :
    lift (2 ^ k) live pointHTL blocks = evalResidual k live pointHTL blocks := by
  rw [lift_apply]
  dsimp only [evalResidual, ringCount]
  split
  · rw [Nat.add_zero, contract_full]
  · rw [sum_range_succ, contract_full]
    refine congrArg₂ (· + ·) rfl ?_
    apply sum_congr rfl
    intro r hr
    refine congrArg₂ (· * ·) (congrArg negaTwR ?_) rfl
    exact funext (weight_tail (mem_range.mp hr) pointHTL live)

theorem evalResidual_projection (k live : ℕ) (pointHTL : List E) (blocks : ℕ → Nega E 64) :
    Nega.cf E 64 (evalResidual k live pointHTL blocks) 0 =
      mle pointHTL.reverse (flatten (2 ^ k) live blocks) := by
  rw [← lift_evalResidual, projection (by positivity)]

end
end Whiteout.Native.Cut
