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
* `lightNode`, `refreshNode`: the norm of a collision at a light node and at a refresh node, as a
  factor times the extraction bound that the node opens at. The factors are parameters: this
  module fixes neither.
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

/-- The norm of a collision at a light node that opens at depth `d`, for a factor. -/
def lightNode (factor K d : ℕ) : ℕ := factor * gamma K d

/-- The norm of a collision at a refresh node, which opens at depth `0`, for a factor. -/
def refreshNode (factor K : ℕ) : ℕ := factor * gamma K 0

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

/-- Every light node's norm is at most the factor times the loosest extraction bound. -/
theorem lightNode_le (factor K d : ℕ) : lightNode factor K d ≤ factor * gamma K 0 :=
  Nat.mul_le_mul_left _ (gamma_le_zero K d)

/-- The node norms at `K = 9` as functions of their factors. -/
theorem nodes_nine (light refresh : ℕ) :
    lightNode light 9 0 = light * 18033 ∧ refreshNode refresh 9 = refresh * 18033 :=
  ⟨rfl, rfl⟩

/-- The node norms at `K = 10` as functions of their factors. -/
theorem nodes_ten (light refresh : ℕ) :
    lightNode light 10 0 = light * 37716 ∧ refreshNode refresh 10 = refresh * 37716 :=
  ⟨rfl, rfl⟩

end ProtogaLattice.Params.TwoSlot
