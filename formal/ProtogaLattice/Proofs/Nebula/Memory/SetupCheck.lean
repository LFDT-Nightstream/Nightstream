import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Nat.Log
import Mathlib.Data.Nat.Size
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Positivity
import ProtogaLattice.Spec.Nebula.Memory.Plan

/-!
# The memory setup check at the 120-bit target, and the gate's bits

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. Adapted from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/SetupCheck.lean` and
`Spec/Nebula/SegmentGate.lean` (Apache-2.0; see `NOTICE`). SuperNeo's rule 6 bounds one
fingerprint check with one pair over `K` by its floor `2^−109.91`, `m_mem ≤ 139,509`, and its gate
certifies `S_max · 2 m_mem / q²` for all `S_max` segments. Here rule 6 is DR-012's 120-bit target
with three independent copies over `F` (`|F| = q`) for all `S_max` segments,
`S_max · m_mem³ · 2^120 ≤ q³` (`Secure`), and the gate's bits are the largest `k` with
`S_max · m_mem³ · 2^k ≤ q³` (`segmentBits`).

* `Geometry.secure_iff`: rule 6 holds exactly when `S_max (m_mem / q)^3 ≤ 2^−120`.
* `Geometry.ofCounts`: Rust `Geometry::new`, `W_ts` the fewest bits that hold `S_max · N · B_ops`
  and `B_scan` the cells over `N`.
* `segmentBits_eq_iff`, `segmentError_le`: the gate's bits are exactly the largest `k` with
  `segmentError · 2^k ≤ q³`, and the error of all segments is at most `2^−segmentBits`.
-/

namespace ProtogaLattice.Protocols.Memory

namespace Geometry

/-- Rule 6 at the 120-bit target with three copies: `S_max · m_mem³ · 2^120 ≤ q³`. -/
def Secure (q : ℕ) (p : Geometry) : Prop :=
  p.sMax * p.maxTuples ^ 3 * 2 ^ 120 ≤ q ^ 3

instance (q : ℕ) (p : Geometry) : Decidable (p.Secure q) := Nat.decLe _ _

/-- Rule 6 holds exactly when the `S_max` segments' error with three copies over `F` is at most
`2^−120`. -/
theorem secure_iff {q : ℕ} (positive : 0 < q) (p : Geometry) :
    p.Secure q ↔ (p.sMax : ℝ) * ((p.maxTuples : ℝ) / (q : ℝ)) ^ 3 ≤ 1 / 2 ^ 120 := by
  have q3 : (0 : ℝ) < (q : ℝ) ^ 3 := by positivity
  rw [div_pow, mul_div_assoc', div_le_div_iff₀ q3 (by positivity), one_mul, Secure]
  norm_cast

/-- Rust `Geometry::new`: `w_ts` is the fewest bits that hold `S_max · N · B_ops`, and `B_scan`
is the cells over `N`. -/
def ofCounts (r μ bOps n sMax : ℕ) : Geometry where
  r := r
  μ := μ
  wTs := (sMax * n * bOps).size
  bOps := bOps
  bScan := (2 ^ r + 2 ^ μ) / n
  n := n
  sMax := sMax

/-- The error of all `S_max` segments of a proof with three copies is `segmentError / q³`. -/
def segmentError (p : Geometry) : ℕ := p.sMax * p.maxTuples ^ 3

/-- The gate's bits: the largest `k` with `S_max · m_mem³ · 2^k ≤ q³`. -/
def segmentBits (q : ℕ) (p : Geometry) : ℕ := (q ^ 3 / p.segmentError).log2

/-- The gate's bits are exactly the largest `k` with `segmentError · 2^k ≤ q³`. -/
theorem segmentBits_eq_iff {q : ℕ} (p : Geometry) (bits : ℕ) (positive : 0 < p.segmentError)
    (below : p.segmentError ≤ q ^ 3) :
    p.segmentBits q = bits ↔
      p.segmentError * 2 ^ bits ≤ q ^ 3 ∧ q ^ 3 < p.segmentError * 2 ^ (bits + 1) := by
  have nonzero : q ^ 3 / p.segmentError ≠ 0 := (Nat.div_pos below positive).ne'
  rw [segmentBits, Nat.log2_eq_log_two, Nat.log_eq_iff (Or.inr ⟨Nat.one_lt_two, nonzero⟩),
    Nat.le_div_iff_mul_le positive, Nat.div_lt_iff_lt_mul positive, Nat.mul_comm (2 ^ bits),
    Nat.mul_comm (2 ^ (bits + 1))]

/-- The gate is sound: the error of all segments is at most `2^−segmentBits`. -/
theorem segmentError_le {q : ℕ} (p : Geometry) (positive : 0 < p.segmentError)
    (below : p.segmentError ≤ q ^ 3) : p.segmentError * 2 ^ p.segmentBits q ≤ q ^ 3 :=
  ((p.segmentBits_eq_iff _ positive below).mp rfl).1

end Geometry

end ProtogaLattice.Protocols.Memory
