import ProtogaLattice.Spec.Parameters.Modulus
import ProtogaLattice.Proofs.Nebula.Memory.SetupCheck

/-!
# The memory geometries of the WASM sizes and their fingerprint bits at v1

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 2. The four fixed WASM sizes of
Starstream's runs on SuperNeo, ported from SuperNeo at `730c07e9b`
(`formal/nightstream-fprime/NightstreamFPrime/Spec/Nebula/SegmentGate.lean`, `WasmSize`; Apache-2.0,
see `NOTICE`): their counts, `log₂` of the ROM and RAM cells, the trace rows of one step at 8 slots
each, the steps of one segment and the most segments, and the geometry that Rust's
`Geometry::new` builds from them (`Geometry.ofCounts`). SuperNeo's `segmentBits_eq` certifies its
109-bit gate on each. Here each keeps DR-012's 120-bit rule 6 with three copies over `F`, and its
bits are 143 to 147 (`WasmSize.secure`, `WasmSize.segmentBits_eq`). Starstream's interleaving step
(DR-029, S4) is a fifth geometry, with 149 bits (`interleaving_segmentBits`).

* `WasmSize.valid`, `WasmSize.maxTuples_eq`: each geometry keeps rules 1 to 5, and its `m_mem` is
  8,704, 13,312, 20,864 or 41,728.
* `WasmSize.gate`: each passes SuperNeo's 109-bit gate at `q = 2^64 − 59`,
  `S_max · 2 m_mem · 2^109 ≤ q²`.
* `WasmSize.two_copies_short`: two copies fall short of the 120-bit target,
  `S_max · m_mem² · 2^120 > q²`, so DR-033 takes three.
* `WasmSize.three_copies`: with three copies each keeps `S_max · m_mem³ · 2^143 ≤ q³`, at least
  143 bits for its `S_max` segments (Large's 143.37 is the least).
* `WasmSize.fits`: each size's tuple words are below `q` (`Geometry.FitsWord`), as the fingerprint
  bound asks.
* `WasmSize.secure`, `WasmSize.segmentBits_eq`: each keeps rule 6 at the 120-bit target, and the
  gate certifies 147, 146, 145 and 143 bits.
* `WasmSize.steps_le_cap`: a proof of a size has at most `S_max · N ≤ 64` steps, DR-027's cap.
* `interleaving`: the interleaving step's geometry keeps rules 1 to 5 and rule 6, its words are
  below `q`, and the gate certifies 149 bits.
* `wholeRun_query_error`, `WasmSize.small_runMaxTuples`: DR-037's whole run of at most 87,040
  tuples a side breaks each query with probability at most `2^−142` with three copies over `F`,
  and a maximal Small run has 87,040.
* `segment_query_error`, `WasmSize.small_segmentCap`: DR-038's segments on Small. With `S_max = 63`
  the geometry keeps rules 1 to 5 and its words below `q`, where `64` does not fit. A segment then
  has at most 267,264 tuples a side and breaks each query with probability at most `2^−137`.
-/

namespace ProtogaLattice.Params

open ProtogaLattice.Protocols.Memory

/-- The four fixed WASM sizes. -/
inductive WasmSize where
  | micro
  | small
  | medium
  | large
  deriving DecidableEq, Repr

/-- The counts of a WASM size: `log2` of the ROM cells and of the RAM cells, the trace rows of
one step, the steps of one segment and the most segments. -/
structure WasmShape where
  r : ℕ
  μ : ℕ
  rows : ℕ
  n : ℕ
  sMax : ℕ

namespace WasmSize

/-- The slots of one trace row. -/
def rowSlots : ℕ := 8

/-- The counts of each size. Micro and Small have one RAM cell per eight ROM cells. Medium and Large have one per four. -/
def shape : WasmSize → WasmShape
  | micro => ⟨11, 8, 800, 1, 30⟩
  | small => ⟨13, 10, 512, 1, 19⟩
  | medium => ⟨13, 11, 664, 2, 12⟩
  | large => ⟨14, 12, 664, 4, 6⟩

/-- The geometry with `sMax` segments. -/
def geometryWith (size : WasmSize) (sMax : ℕ) : Geometry :=
  Geometry.ofCounts size.shape.r size.shape.μ (size.shape.rows * rowSlots) size.shape.n sMax

/-- The geometry of a size. -/
def geometry (size : WasmSize) : Geometry := size.geometryWith size.shape.sMax

/-- The geometries are SuperNeo's: `r`, `μ`, `W_ts`, `B_ops`, `B_scan`, `N`, `S_max`. -/
theorem geometry_eq :
    micro.geometry = ⟨11, 8, 18, 6400, 2304, 1, 30⟩ ∧
      small.geometry = ⟨13, 10, 17, 4096, 9216, 1, 19⟩ ∧
      medium.geometry = ⟨13, 11, 17, 5312, 5120, 2, 12⟩ ∧
      large.geometry = ⟨14, 12, 17, 5312, 5120, 4, 6⟩ := by
  decide +kernel

/-- Each geometry keeps rules 1 to 5. -/
theorem valid (size : WasmSize) : size.geometry.Valid := by
  cases size <;> exact
    { exactCover := by decide +kernel
      timestampRange := by decide +kernel
      fieldEncoding := by decide +kernel
      positive := by decide +kernel }

/-- `m_mem` of each size. -/
theorem maxTuples_eq :
    micro.geometry.maxTuples = 8704 ∧ small.geometry.maxTuples = 13312 ∧
      medium.geometry.maxTuples = 20864 ∧ large.geometry.maxTuples = 41728 := by
  decide +kernel

/-- Each size passes SuperNeo's 109-bit gate, `S_max · 2 m_mem · 2^109 ≤ q²`. -/
theorem gate (size : WasmSize) :
    size.geometry.sMax * (2 * size.geometry.maxTuples) * 2 ^ 109 ≤ v1Modulus ^ 2 := by
  cases size <;> decide +kernel

/-- Two copies fall short of 120 bits on every size: `S_max · m_mem² · 2^120 > q²`. -/
theorem two_copies_short (size : WasmSize) :
    v1Modulus ^ 2 < size.geometry.sMax * size.geometry.maxTuples ^ 2 * 2 ^ 120 := by
  cases size <;> decide +kernel

/-- With three copies every size keeps `S_max · m_mem³ · 2^143 ≤ q³`. -/
theorem three_copies (size : WasmSize) :
    size.geometry.sMax * size.geometry.maxTuples ^ 3 * 2 ^ 143 ≤ v1Modulus ^ 3 := by
  cases size <;> decide +kernel

/-- Each size's tuple words are below `q`. -/
theorem fits (size : WasmSize) : size.geometry.FitsWord v1Modulus := by
  cases size <;> decide +kernel

/-- Each size keeps rule 6 at the 120-bit target with three copies. -/
theorem secure (size : WasmSize) : size.geometry.Secure v1Modulus := by
  cases size <;> (unfold Geometry.Secure; decide +kernel)

/-- The gate certifies 147, 146, 145 and 143 bits for the sizes' `S_max` segments. -/
theorem segmentBits_eq :
    micro.geometry.segmentBits v1Modulus = 147 ∧ small.geometry.segmentBits v1Modulus = 146 ∧
      medium.geometry.segmentBits v1Modulus = 145 ∧
      large.geometry.segmentBits v1Modulus = 143 := by
  refine ⟨?_, ?_, ?_, ?_⟩ <;>
    exact (Geometry.segmentBits_eq_iff _ _ (by decide +kernel) (by decide +kernel)).mpr
      ⟨by decide +kernel, by decide +kernel⟩

/-- A proof of a size has at most `S_max · N ≤ 64` steps, DR-027's cap. -/
theorem steps_le_cap (size : WasmSize) : size.geometry.sMax * size.geometry.n ≤ 64 := by
  cases size <;> decide +kernel

end WasmSize

/-- DR-037's per-query bound at `q = 2^64 − 59`: with three copies over `F`, a whole run of at most
87,040 tuples a side has `(m_run / q)^3 ≤ 2^−142`. -/
theorem wholeRun_query_error {m : ℕ} (le : m ≤ 87040) :
    ((m : ℝ) / v1Modulus) ^ 3 ≤ 1 / 2 ^ 142 := by
  have bound : m ^ 3 * 2 ^ 142 ≤ v1Modulus ^ 3 :=
    (Nat.mul_le_mul_right _ (Nat.pow_le_pow_left le 3)).trans (by decide +kernel)
  have positive : 0 < v1Modulus := by decide +kernel
  have cast : ((m ^ 3 * 2 ^ 142 : ℕ) : ℝ) ≤ ((v1Modulus ^ 3 : ℕ) : ℝ) := by exact_mod_cast bound
  push_cast at cast
  rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
  linarith

/-- A maximal Small run has `m_run = 87,040` tuples a side, `R + M = 9,216` cells and
`S_max · N · B_ops = 19 · 4,096` operation slots, so each query breaks its round with probability
at most `2^−142`. -/
theorem WasmSize.small_runMaxTuples :
    small.geometry.runMaxTuples = 87040 ∧
      ((small.geometry.runMaxTuples : ℝ) / v1Modulus) ^ 3 ≤ 1 / 2 ^ 142 := by
  have count : small.geometry.runMaxTuples = 87040 := by decide +kernel
  exact ⟨count, wholeRun_query_error count.le⟩

/-- DR-038's per-query bound for a segment at Small's cap: with three copies over `F`, a segment of
at most 267,264 tuples a side has `(m_run / q)^3 ≤ 2^−137`. -/
theorem segment_query_error {m : ℕ} (le : m ≤ 267264) :
    ((m : ℝ) / v1Modulus) ^ 3 ≤ 1 / 2 ^ 137 := by
  have bound : m ^ 3 * 2 ^ 137 ≤ v1Modulus ^ 3 :=
    (Nat.mul_le_mul_right _ (Nat.pow_le_pow_left le 3)).trans (by decide +kernel)
  have positive : 0 < v1Modulus := by decide +kernel
  have cast : ((m ^ 3 * 2 ^ 137 : ℕ) : ℝ) ≤ ((v1Modulus ^ 3 : ℕ) : ℝ) := by exact_mod_cast bound
  push_cast at cast
  rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
  linarith

/-- DR-038's segment cap on Small. Small's geometry with `S_max = 63` keeps rules 1 to 5 and its
tuple words below `q`, and with `S_max = 64` its words no longer fit. A segment of 63 steps has
`m_run = 267,264` tuples a side, `R + M = 9,216` cells and `63 · 4,096` operation slots, so each query
breaks its round with probability at most `2^−137`. -/
theorem WasmSize.small_segmentCap :
    (small.geometryWith 63).Valid ∧ (small.geometryWith 63).FitsWord v1Modulus ∧
      ¬ (small.geometryWith 64).FitsWord v1Modulus ∧
      (small.geometryWith 63).sMax * (small.geometryWith 63).n = 63 ∧
      (small.geometryWith 63).runMaxTuples = 267264 ∧
      (((small.geometryWith 63).runMaxTuples : ℝ) / v1Modulus) ^ 3 ≤ 1 / 2 ^ 137 := by
  have count : (small.geometryWith 63).runMaxTuples = 267264 := by decide +kernel
  exact ⟨{ exactCover := by decide +kernel
           timestampRange := by decide +kernel
           fieldEncoding := by decide +kernel
           positive := by decide +kernel },
    by decide +kernel, by decide +kernel, by decide +kernel, count,
    segment_query_error count.le⟩

/-- Starstream's interleaving step (DR-029, S4): `2^8` ROM and `2^12` RAM cells, 496 slots a step,
segments of eight steps and at most eight segments. -/
def interleaving : Geometry := Geometry.ofCounts 8 12 496 8 8

/-- The interleaving geometry, as Rust's `Geometry::new` builds it. -/
theorem interleaving_eq : interleaving = ⟨8, 12, 15, 496, 544, 8, 8⟩ := by decide +kernel

/-- The interleaving geometry keeps rules 1 to 5, its `m_mem` is 8,320, and its words are below `q`.
-/
theorem interleaving_valid :
    interleaving.Valid ∧ interleaving.maxTuples = 8320 ∧ interleaving.FitsWord v1Modulus :=
  ⟨{ exactCover := by decide +kernel
     timestampRange := by decide +kernel
     fieldEncoding := by decide +kernel
     positive := by decide +kernel }, by decide +kernel, by decide +kernel⟩

/-- The interleaving geometry keeps rule 6 with three copies, and the gate certifies 149 bits. -/
theorem interleaving_segmentBits :
    interleaving.Secure v1Modulus ∧ interleaving.segmentBits v1Modulus = 149 :=
  ⟨by unfold Geometry.Secure; decide +kernel,
    (Geometry.segmentBits_eq_iff _ _ (by decide +kernel) (by decide +kernel)).mpr
      ⟨by decide +kernel, by decide +kernel⟩⟩

end ProtogaLattice.Params
