import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Nat.Log
import Mathlib.Data.Nat.Size
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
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

set_option exponentiation.threshold 400 in
/-- A geometry that passes SuperNeo's 109-bit gate, `S_max · 2 m_mem · 2^109 ≤ q²`, with
`q ≤ 2^64` has `S_max · m_mem³ · 2^138 ≤ q³`: with three copies over `F` its `S_max` segments go
wrong with probability at most `2^−138`. -/
theorem gate_three_copies {S m q : ℕ} (small : q ≤ 2 ^ 64) (gate : S * (2 * m) * 2 ^ 109 ≤ q ^ 2) :
    S * m ^ 3 * 2 ^ 138 ≤ q ^ 3 := by
  have once : S * m * 2 ^ 110 ≤ q ^ 2 := by
    calc S * m * 2 ^ 110 = S * (2 * m) * 2 ^ 109 := by ring
      _ ≤ q ^ 2 := gate
  have cube : S ≤ S ^ 3 := by
    rcases Nat.eq_zero_or_pos S with rfl | pos
    · simp
    · exact Nat.le_self_pow (by norm_num) S
  have cubeQ : q ^ 3 ≤ 2 ^ 192 := by
    calc q ^ 3 ≤ (2 ^ 64) ^ 3 := Nat.pow_le_pow_left small 3
      _ = 2 ^ 192 := by norm_num
  refine Nat.le_of_mul_le_mul_right (c := 2 ^ 192) ?_ (by positivity)
  calc S * m ^ 3 * 2 ^ 138 * 2 ^ 192 ≤ S ^ 3 * m ^ 3 * 2 ^ 330 := by
        rw [show S * m ^ 3 * 2 ^ 138 * 2 ^ 192 = S * m ^ 3 * 2 ^ 330 by ring]
        gcongr
    _ = (S * m * 2 ^ 110) ^ 3 := by ring
    _ ≤ (q ^ 2) ^ 3 := by gcongr
    _ = q ^ 3 * q ^ 3 := by ring
    _ ≤ q ^ 3 * 2 ^ 192 := by gcongr

/-- A geometry with at least one segment that passes the gate, with `q ≤ 2^64`, has
`m_mem³ · 2^138 ≤ q³`: with three copies over `F` each query of a prover breaks the round with
probability at most `2^−138`. -/
theorem gate_per_query {S m q : ℕ} (small : q ≤ 2 ^ 64) (pos : 1 ≤ S)
    (gate : S * (2 * m) * 2 ^ 109 ≤ q ^ 2) : m ^ 3 * 2 ^ 138 ≤ q ^ 3 := by
  have once : 1 * (2 * m) * 2 ^ 109 ≤ q ^ 2 := by
    calc 1 * (2 * m) * 2 ^ 109 ≤ S * (2 * m) * 2 ^ 109 := by gcongr
      _ ≤ q ^ 2 := gate
  simpa using gate_three_copies small once

/-- The round's error at a gate-passing geometry with three copies over `F` (`|K| = q`):
`S_max (m_mem / |K|)^3 ≤ 2^−138` for its `S_max` segments with independent challenges, and
`(m_mem / |K|)^3 ≤ 2^−138` for each query of a prover. -/
theorem gate_round_error {S m q k : ℕ} (card : k = q) (pos : 1 ≤ S) (positive : 0 < q)
    (small : q ≤ 2 ^ 64) (gate : S * (2 * m) * 2 ^ 109 ≤ q ^ 2) :
    (S : ℝ) * ((m : ℝ) / k) ^ 3 ≤ 1 / 2 ^ 138 ∧ ((m : ℝ) / k) ^ 3 ≤ 1 / 2 ^ 138 := by
  subst card
  have q3 : (0 : ℝ) < (k : ℝ) ^ 3 := by positivity
  have three : ((S * m ^ 3 * 2 ^ 138 : ℕ) : ℝ) ≤ ((k ^ 3 : ℕ) : ℝ) := by
    exact_mod_cast gate_three_copies small gate
  have per : ((m ^ 3 * 2 ^ 138 : ℕ) : ℝ) ≤ ((k ^ 3 : ℕ) : ℝ) := by
    exact_mod_cast gate_per_query small pos gate
  push_cast at three per
  rw [div_pow]
  constructor
  · rw [mul_div_assoc', div_le_div_iff₀ q3 (by positivity)]
    linarith
  · rw [div_le_div_iff₀ q3 (by positivity)]
    linarith

end ProtogaLattice.Protocols.Memory
