import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# Norm bounds of the two-slot schedule at `T = 128` and cap `64`

`K` is the number of balanced ternary digits of a refresh and stays a parameter.

* `digitRange K = (3^K − 1) / 2`: the largest norm that `K` digits hold.
* `limit K d = (K + 1) · 128 + 128 · d`: the honest bound of an accumulator at depth `d`.
* `gamma K d = digitRange K + (64 − d) · 128`: the extraction bound at depth `d`. A light fold
  extracted backwards loosens it by `128` (`gamma_light`), and a refresh extracted backwards takes
  `gamma K 0` to `gamma K 64 = digitRange K` (`gamma_cap`).
* `limit_le_gamma`: when the honest bound at the cap fits the digit range, the honest bound of each
  depth up to the cap is inside the extraction bound. `fits_nine` and `fits_ten` show the premise
  for `K = 9` and `K = 10`.
* `lightNode K d = 6 · 128 · gamma K (d + 1)`: the Module-SIS norm of a break at a light node that
  folds a slot at depth `d`. Its output is at depth `d + 1`. The largest is `lightNode K 0`
  (`lightNode_le`).
* `refreshNode K = 8 · 128 · gamma K 0`: the Module-SIS norm of a break at a refresh node, whose
  output is at depth `0`. It is the largest norm of a run (`lightNode_le_refreshNode`).
* `nodes_nine`, `nodes_ten`: the two norms at `K = 9` and `K = 10`.

`Proofs.Folding.Lane.TwoSlotChain` proves that these are the norms of `TwoSlotChain.extract` at
`T = 128`, `b = 2`, radix `3` and cap `64` (`TwoSlotChain.bounds_eq_params`,
`TwoSlotChain.extract_params`).
-/

namespace ProtogaLattice.Params.TwoSlot

/-- The expansion `T (b − 1)` of one fold at `T = 128` and `b = 2`. -/
def expansion : ℕ := 128

/-- The depth at which a slot is refreshed. -/
def cap : ℕ := 64

/-- The largest norm that `K` balanced ternary digits hold. -/
def digitRange (K : ℕ) : ℕ := (3 ^ K - 1) / 2

/-- The honest bound of an accumulator at depth `d`. -/
def limit (K d : ℕ) : ℕ := (K + 1) * expansion + expansion * d

/-- The extraction bound of an accumulator at depth `d`. -/
def gamma (K d : ℕ) : ℕ := digitRange K + (cap - d) * expansion

/-- The Module-SIS norm of a break at a light node that folds a slot at depth `d`: `6 T γ(d + 1)`
at `T = 128`. -/
def lightNode (K d : ℕ) : ℕ := 6 * expansion * gamma K (d + 1)

/-- The Module-SIS norm of a break at a refresh node: `8 T γ(0)` at `T = 128`. -/
def refreshNode (K : ℕ) : ℕ := 8 * expansion * gamma K 0

theorem gamma_zero (K : ℕ) : gamma K 0 = digitRange K + 8192 := rfl

theorem gamma_cap (K : ℕ) : gamma K cap = digitRange K := by
  simp [gamma]

/-- A light fold extracted backwards loosens the bound by one expansion. -/
theorem gamma_light (K : ℕ) {d : ℕ} (below : d < cap) : gamma K d = gamma K (d + 1) + expansion := by
  have split : cap - d = cap - (d + 1) + 1 := by omega
  simp only [gamma, split]
  ring

theorem gamma_le_zero (K d : ℕ) : gamma K d ≤ gamma K 0 :=
  Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.sub_le _ _)) _

/-- When the honest bound at the cap fits the digit range, the honest bound of each depth up to
the cap is inside the extraction bound. -/
theorem limit_le_gamma {K : ℕ} (fits : limit K cap ≤ digitRange K) {d : ℕ} (within : d ≤ cap) :
    limit K d ≤ gamma K d := by
  have mono : limit K d ≤ limit K cap :=
    Nat.add_le_add_left (Nat.mul_le_mul_left _ within) _
  exact (mono.trans fits).trans (Nat.le_add_right _ _)

theorem fits_nine : limit 9 cap ≤ digitRange 9 := by decide

theorem fits_ten : limit 10 cap ≤ digitRange 10 := by decide

/-- At `K = 9`: the digit range, the honest bound at the cap and the loosest extraction bound. -/
theorem table_nine : digitRange 9 = 9841 ∧ limit 9 cap = 9472 ∧ gamma 9 0 = 18033 := by decide

/-- At `K = 10`: the digit range, the honest bound at the cap and the loosest extraction bound. -/
theorem table_ten : digitRange 10 = 29524 ∧ limit 10 cap = 9600 ∧ gamma 10 0 = 37716 := by decide

/-- The extraction bound does not grow with the depth. -/
theorem gamma_anti (K : ℕ) {d d' : ℕ} (h : d ≤ d') : gamma K d' ≤ gamma K d :=
  Nat.add_le_add_left (Nat.mul_le_mul_right _ (Nat.sub_le_sub_left h _)) _

/-- The largest light node folds a slot at depth `0`. -/
theorem lightNode_le (K d : ℕ) : lightNode K d ≤ lightNode K 0 :=
  Nat.mul_le_mul_left _ (gamma_anti K (Nat.succ_le_succ (Nat.zero_le d)))

/-- A light node's norm is at most the refresh node's. -/
theorem lightNode_le_refreshNode (K d : ℕ) : lightNode K d ≤ refreshNode K :=
  Nat.mul_le_mul (Nat.mul_le_mul_right _ (by decide)) (gamma_le_zero K (d + 1))

/-- At `K = 9`: the refresh node's norm and the largest light node's. -/
theorem nodes_nine : refreshNode 9 = 18465792 ∧ lightNode 9 0 = 13751040 := by decide

/-- At `K = 10`: the refresh node's norm and the largest light node's. -/
theorem nodes_ten : refreshNode 10 = 38621184 ∧ lightNode 10 0 = 28867584 := by decide

end ProtogaLattice.Params.TwoSlot
