import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# `F'` on the lane cube, its IVC and its package: DR-030's unit H4

DR-030 (`paper/decisions/DR-030-hybrid-encoding.md`, unit H4) regenerates `F'` for the step on the
lane cube. `Implementation.FPrime.Transition`, `LaneFPrimeSize`, `LaneFPrimeCCS`, `LaneFPrimeV1` and
`LanePackage` write `F'`, its size, its CCS and layout, v1's instance and its package, and
`Spec.IVC.Scheme.Targets`, `LaneKnowledge` and `LaneComplete` the IVC's targets and their proofs. Each
`def … : Prop` states one part, and the `theorem` after it proves it from the library.

* `CompileCells`, `PermuteFast`, `AppBlock`: the CCS compiled cell by cell is `compile`'s,
  Poseidon2's permutation is `permuteFast`, and a Lean application circuit is a block of rows that
  gives `z_{i+1} = F z_i` with a valid witness at every `z_i`.
* `LaneFPrimeV1`: at v1 (`κ = 17`, `2^19` ring elements, `2^25` rows) on a state of 4, for every
  seed, block and spans and every `2^{ℓz}` columns above 8: `F'` takes 93,783 columns and 93,854
  rows and its inputs 3,843 columns, so a block's rows start at 93,862 and its own columns at
  97,635. A block fits exactly when it has at most 33,460,570 rows, its own columns end within
  `2^{ℓz}`, it has one span an own column and its spans take at most 29,551,438 lanes, one a
  `lane` span and 41 a `field` span; `F'` is sound for every block that fits; every block that
  fits and fits its spans satisfies `V1LaneFPrimeEncodes`; and from `2^17` columns the reference
  Poseidon2 hash chain fits on its `field` spans and its first step takes the transition with the
  prover's assignment satisfying the assembled CCS.
* `V1LaneSpanStep`: non-vacuity of a `lane` span at `2^23` columns, above `2^19`: a block of one
  own column, which its row holds at `−1`, `0` or `1`, on one `lane` span, fits v1 and its spans,
  that column takes one digit, and its first step from any `z_0` takes the transition with the
  prover's assignment satisfying the assembled CCS, which the span layout encodes.
* `V1FieldSpanStep`: non-vacuity of a `field` span across two ring elements (DR-033, item 4): the
  same block with its column on one `field` span fits v1 and its spans, that column takes 41
  digits from coefficient 50 of element 62,546 to coefficient 26 of element 62,547, and its first
  step takes the transition with the prover's assignment satisfying the assembled CCS, which the
  span layout encodes.
* `IVCLemma17`: Lemma 17's statement for every scheme (`Scheme.knowledgeSound`).
* `LaneIVCTargets`: `V1LaneCircuitSound`, `V1LaneFinalCheckRelaxes`, `V1LaneStateHashBinds`,
  `V1LaneVerifyAccepts`, `V1LaneIVCComplete` and `V1LaneIVCNonVacuous` hold.
* `V1LaneKnowledge`: at v1, for every block that fits on its spans, Lemma 17's conclusion from (A1)
  and `Closed` alone, at the bounds of v1's chain on the lane cube (`V1LaneFoldChain`).
* `V1LaneComplete`: at v1, for every block that fits and fits its spans, IVC completeness and
  non-vacuity.
* `V1LaneAssembly`: Rust's assembly at v1 of the package, `F'` alone on `2^17` columns widened to
  `2^{ℓz} ≥ 2^17`, and a block's cells that meet the assembler's invariants and fit, on spans that
  fit, is the assembled CCS of v1's IVC with the block they define and those spans.
* `V1LaneAssembly22`: non-vacuity at `2^22` columns: a block of `2^21` own columns on `lane` spans,
  whose own columns end past `2^21`, meets every hypothesis of `V1LaneAssembly`.

The theorems of `Export.LanePackage`, which `vectors/lane_package/` names with these targets, are
audited here too.
-/

namespace ProtogaLattice.Tests.ExecLaneFPrime

open ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Exec ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.IVC

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_nonSquare_v1

/-- `F'` on the lane cube at v1, for every seed, block and spans, and every `ℓz` with `8 < 2^{ℓz}`:
its size and its inputs', a block's first row and own column, the fit, soundness, the target, and
from `2^17` columns the reference block's fit on its `field` spans and first step. -/
def LaneFPrimeV1 : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    (laneFprimeOn (v1LaneBase h8 seed B spans) h8 6 v1_hk).Sized 93783 93854 ∧
    (laneInSlot (laneFprimeShape (v1LaneBase h8 seed B spans) h8)).width = 3843 ∧
    4 + 4 + (laneFprimeRowsOf (v1LaneBase h8 seed B spans) h8 6 v1_hk).length = 93862 ∧
    1 + 4 + 4 + laneFprimeEnd (v1LaneBase h8 seed B spans) h8 6 v1_hk = 97635 ∧
    (V1LaneFits h8 B spans ↔ B.rows.length ≤ 33460570 ∧ 97635 + B.k ≤ 2 ^ ℓz ∧
      spans.length = B.k ∧ spans.count .lane + 41 * spans.count .field ≤ 29551438) ∧
    (V1LaneFits h8 B spans →
      (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk).FPrimeSound
        (laneFprimeLayout (v1LaneBase h8 seed B spans) h8 6 v1_hk)) ∧
    (V1LaneFits h8 B spans → B.FitsSpans spans →
      V1LaneFPrimeEncodes (laneFprimeIVC (v1LaneBase h8 seed B spans) h8 6 v1_hk)
        (laneFprimeLayout (v1LaneBase h8 seed B spans) h8 6 v1_hk)) ∧
    (17 ≤ ℓz → V1LaneFits h8 chainApp.block chainApp.block.fields ∧ ∀ z0 : Fin 4 → Fin Q,
      (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).scheme.Transition
          (v1LaneBaseInput h8 seed z0) (v1LaneBaseOutput h8 seed z0) ∧
        (laneFprimeIVC (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).dk.cs.satC
          ((laneFprimeLayout (v1LaneBase h8 seed chainApp.block chainApp.block.fields) h8 6 v1_hk).write
            (v1LaneBaseInput h8 seed z0) (v1LaneBaseOutput h8 seed z0)) = true)

theorem laneFPrimeV1 : LaneFPrimeV1 := fun _ h8 seed B spans =>
  ⟨laneFprimeOn_v1_sized h8 seed B spans, laneInSlot_width_v1 h8 seed B spans,
    v1_laneFirstRow h8 seed B spans, v1_laneFirstColumn h8 seed B spans, v1LaneFits_room h8 B spans,
    laneFprime_v1_sound h8 seed B spans, laneFprime_v1_encodes h8 seed B spans, fun h17 =>
      ⟨laneFprimeOn_v1_fits h8 h17, fun z0 => laneFprime_v1_base h8 h17 seed z0⟩⟩

open ProtogaLattice.Exec.Circuit.CompactLane in
/-- The v2 slot has 88,119 rows; a fitting block gives a sound assembly, complete when the block fits its spans. -/
def CompactFPrimeV2 : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    let X := base h8 seed B spans
    (slotOn X h8).Sized 88048 88119 ∧ (inputSlot (laneFprimeShape X h8)).width = 3715 ∧
    8 + (rowsOf X h8).length = 88127 ∧ 1 + 4 + 4 + slotEnd X h8 = 91772 ∧
    (Fits (ℓz := ℓz) B spans →
      Exec.IVC.CompactLane.FPrimeSound (assembled X h8) (layout X h8)) ∧
    (Fits (ℓz := ℓz) B spans → B.FitsSpans spans →
      FPrimeComplete (assembled X h8) (layout X h8))

open ProtogaLattice.Exec.Circuit.CompactLane in
theorem compactFPrimeV2 : CompactFPrimeV2 := fun _ h8 seed B spans =>
  ⟨slotOn_sized _ _ rfl rfl, inputWidth _ _ rfl rfl, firstRow_eq _ _ rfl rfl,
    firstColumn_eq _ _ rfl rfl, sound h8 seed B spans, complete h8 seed B spans⟩

/-! ## A `lane` span at `2^23` columns -/

/-- `2^23` columns hold the state of 4 in and out. -/
theorem h23 : 4 + 4 < 2 ^ 23 := by norm_num

/-- A block of one own column `x` on a state of 4: `z_{i+1} = z_i`, and `x` a bit, so it holds
`−1`, `0` or `1` and fits one `lane` span. -/
def bitBlock : Block Q 4 :=
  ⟨1, (List.range 4).map (fun j => Row.equal (Lin.var (5 + j)) (Lin.var (1 + j))) ++
    [Row.bit (Lin.var 9)]⟩

/-- The block's witness at `z`: `z_{i+1} = z`, and `x = 0`. -/
def bitWitness (z : Fin 4 → Fin Q) : Fin (4 + bitBlock.k) → Fin Q :=
  fun j => if h : j.val < 4 then z ⟨j.val, h⟩ else 0

theorem bitBlock_valid (z : Fin 4 → Fin Q) : bitBlock.valid z (bitWitness z) := by
  have hrows : bitBlock.rows = (List.range 4).map (fun j => Row.equal (Lin.var (5 + j)) (Lin.var (1 + j))) ++
      [Row.bit (Lin.var 9)] := rfl
  unfold Block.valid
  rw [hrows]
  simp only [rowsHold_append, rowsHold_cons, rowsHold_nil, and_true]
  refine ⟨fun r hr => ?_, ?_⟩
  · simp only [List.mem_map, List.mem_range] at hr
    obtain ⟨j, hj, rfl⟩ := hr
    rw [Row.equal_holds, Lin.eval_var, Lin.eval_var]
    have h1 := bitBlock.env_witness z (bitWitness z) ⟨j, by show j < 4 + 1; omega⟩
    have h2 := bitBlock.env_state z (bitWitness z) ⟨j, hj⟩
    rw [show 1 + 4 + j = 5 + j by omega] at h1
    rw [h1, h2]
    simp [bitWitness, hj]
  · rw [Row.bit_holds, Lin.eval_var]
    left
    have h1 := bitBlock.env_witness z (bitWitness z) ⟨4, by show 4 < 4 + 1; omega⟩
    rw [show 1 + 4 + 4 = 9 by omega] at h1
    rw [h1]
    simp [bitWitness]

/-- The block fits one `lane` span: in every valid witness its column is a bit. -/
theorem bitBlock_fitsSpans : bitBlock.FitsSpans [.lane] := by
  intro z ω hv j hj _
  have hj0 : j = 0 := by
    have : j < 1 := hj
    omega
  subst hj0
  have hb : (Row.bit (Lin.var 9) : Row Q).Holds (bitBlock.env z ω) :=
    hv _ (List.mem_append_right _ (List.mem_singleton_self _))
  rw [Row.bit_holds, Lin.eval_var] at hb
  have h1 := bitBlock.env_witness z ω ⟨4, by show 4 < 4 + 1; omega⟩
  rw [show 1 + 4 + 4 = 9 by omega] at h1
  rw [h1] at hb
  rcases hb with h | h <;> rw [show (⟨4 + 0, _⟩ : Fin (4 + bitBlock.k)) = ⟨4, _⟩ from rfl, h] <;>
    norm_num [centre, Params.v1Modulus]

/-- A block's first own column on one span: from lane 4,002,994, after `F'`'s 97,634 columns of
41 lanes, on the span's lanes. -/
theorem spanPlace_first (s : Span) : spanPlace 41 v1LaneFirstColumn [s] 97635 = (4002994, s.width 41) := by
  simp [spanPlace, v1LaneFirstColumn, spanLanes]

/-- The first step from `z_0` with the block: `i = 0` with the zero key, the start accumulator,
the zero fresh instance, the block's witness and the zero proof. -/
def bitInput (seed : List UInt8) (z0 : Fin 4 → Fin Q) :
    Protocols.IVC.Input (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).types :=
  ⟨fun _ => 0, 0, z0, z0, laneInitAcc, (fun _ => 0, fun _ => 0), bitWitness z0,
    (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).zeroProof⟩

/-- Its output: `z_1`, the start accumulator, and `x = h_1`. -/
def bitOutput (seed : List UInt8) (z0 : Fin 4 → Fin Q) :
    Protocols.IVC.Output (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).types :=
  ⟨(laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).F z0 (bitWitness z0),
    laneInitAcc, (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).stateHash
      ⟨fun _ => 0, 1, z0,
        (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).F z0 (bitWitness z0),
        laneInitAcc⟩⟩

/-- Non-vacuity of a `lane` span at `2^23` columns, more than `2^19`: the block of one bit on one
`lane` span fits v1 and its spans, its column `97,635` takes one digit, and its first step from
any `z_0` takes the augmented transition with the prover's assignment satisfying the assembled CCS,
which the span layout encodes. -/
def V1LaneSpanStep : Prop :=
  V1LaneFits h23 bitBlock [.lane] ∧ bitBlock.FitsSpans [.lane] ∧
  ∀ (seed : List UInt8) (z0 : Fin 4 → Fin Q),
    (v1LaneBase h23 seed bitBlock [.lane]).lay.span.width
        ((binEquiv 23).symm ⟨97635, by norm_num⟩) = 1 ∧
      (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).scheme.Transition
        (bitInput seed z0) (bitOutput seed z0) ∧
      (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).dk.cs.satC
        ((laneFprimeLayout (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).write
          (bitInput seed z0) (bitOutput seed z0)) = true ∧
      (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).LaneEncodes
        ((laneFprimeLayout (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).write
          (bitInput seed z0) (bitOutput seed z0))

theorem v1LaneSpanStep : V1LaneSpanStep := by
  have hB : V1LaneFits h23 bitBlock [.lane] := by
    rw [v1LaneFits_room]
    refine ⟨by simp [bitBlock], by simp [bitBlock], rfl, by decide⟩
  refine ⟨hB, bitBlock_fitsSpans, fun seed z0 => ⟨?_, ?_⟩⟩
  · rw [show (v1LaneBase h23 seed bitBlock [.lane]).lay =
      spanLayoutC 23 (2 ^ 19) 64 41 v1LaneFirstColumn [.lane] from rfl, spanLayoutC_width_apply]
    unfold spanWidth
    rw [Equiv.apply_symm_apply]
    simp only [spanPlace_first]
    norm_num [Span.width]
  · have htr := LaneIVC.transition_base
      (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk) (fun _ => 0) z0
      laneInitAcc (fun _ => 0, fun _ => 0) (bitWitness z0)
      (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.lane]) h23 6 v1_hk).zeroProof
      (bitBlock_valid z0)
    have hc := (laneFprime_v1_encodes h23 seed bitBlock [.lane] hB bitBlock_fitsSpans).2.2 _ _ htr
      (by norm_num [Params.v1Modulus])
    exact ⟨htr, hc.2.1, hc.2.2.2.2.2⟩

/-! ## A `field` span across two ring elements -/

/-- The first step from `z_0` with the block on one `field` span. -/
def fieldInput (seed : List UInt8) (z0 : Fin 4 → Fin Q) :
    Protocols.IVC.Input (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).types :=
  ⟨fun _ => 0, 0, z0, z0, laneInitAcc, (fun _ => 0, fun _ => 0), bitWitness z0,
    (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).zeroProof⟩

/-- Its output: `z_1`, the start accumulator, and `x = h_1`. -/
def fieldOutput (seed : List UInt8) (z0 : Fin 4 → Fin Q) :
    Protocols.IVC.Output (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).types :=
  ⟨(laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).F z0 (bitWitness z0),
    laneInitAcc, (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).stateHash
      ⟨fun _ => 0, 1, z0,
        (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).F z0 (bitWitness z0),
        laneInitAcc⟩⟩

/-- Non-vacuity of a `field` span across two ring elements (DR-033, item 4): the block with its
column on one `field` span fits v1 and its spans, and v1's layout on it is the span layout;
`F'`'s 97,634 columns take 4,002,994 lanes, so the column takes 41 digits from lane 4,002,994,
coefficient 50 of element 62,546, to coefficient 26 of element 62,547; and its first step from any
`z_0` takes the augmented transition with the prover's assignment satisfying the assembled CCS,
which the span layout encodes. -/
def V1FieldSpanStep : Prop :=
  V1LaneFits h23 bitBlock [.field] ∧ bitBlock.FitsSpans [.field] ∧
  (∀ seed : List UInt8, (v1LaneBase h23 seed bitBlock [.field]).lay =
    spanLayoutC 23 (2 ^ 19) 64 41 v1LaneFirstColumn [.field]) ∧
  (spanLayoutC 23 (2 ^ 19) 64 41 v1LaneFirstColumn [.field]).span.width
    ((binEquiv 23).symm ⟨97635, by norm_num⟩) = 41 ∧
  (∀ i : Fin ((spanLayoutC 23 (2 ^ 19) 64 41 v1LaneFirstColumn [.field]).span.width
      ((binEquiv 23).symm ⟨97635, by norm_num⟩)),
    ((((spanLayoutC 23 (2 ^ 19) 64 41 v1LaneFirstColumn [.field]).span.lane ⟨_, i⟩).1 : ℕ),
      (((spanLayoutC 23 (2 ^ 19) 64 41 v1LaneFirstColumn [.field]).span.lane ⟨_, i⟩).2 : ℕ)) =
      ((4002994 + i.val) / 64, (4002994 + i.val) % 64)) ∧
  (4002994 / 64, 4002994 % 64) = (62546, 50) ∧
  ((4002994 + 40) / 64, (4002994 + 40) % 64) = (62547, 26) ∧
  ∀ (seed : List UInt8) (z0 : Fin 4 → Fin Q),
    (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).scheme.Transition
        (fieldInput seed z0) (fieldOutput seed z0) ∧
      (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).dk.cs.satC
        ((laneFprimeLayout (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).write
          (fieldInput seed z0) (fieldOutput seed z0)) = true ∧
      (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).LaneEncodes
        ((laneFprimeLayout (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).write
          (fieldInput seed z0) (fieldOutput seed z0))

theorem v1FieldSpanStep : V1FieldSpanStep := by
  have hB : V1LaneFits h23 bitBlock [.field] := by
    rw [v1LaneFits_room]
    refine ⟨by simp [bitBlock], by simp [bitBlock], rfl, by decide⟩
  have hS : bitBlock.FitsSpans [.field] := bitBlock.fitsSpans_fields
  refine ⟨hB, hS, fun _ => rfl, ?_, fun i => ?_, by decide, by decide, fun seed z0 => ?_⟩
  · rw [spanLayoutC_width_apply]
    unfold spanWidth
    rw [Equiv.apply_symm_apply]
    simp only [spanPlace_first]
    norm_num [Span.width]
  · rw [(spanLayoutC_lane _).1, (spanLayoutC_lane _).2]
    simp only [Equiv.apply_symm_apply, spanPlace_first]
  · have htr := LaneIVC.transition_base
      (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk) (fun _ => 0) z0
      laneInitAcc (fun _ => 0, fun _ => 0) (bitWitness z0)
      (laneFprimeIVC (v1LaneBase h23 seed bitBlock [.field]) h23 6 v1_hk).zeroProof
      (bitBlock_valid z0)
    have hc := (laneFprime_v1_encodes h23 seed bitBlock [.field] hB hS).2.2 _ _ htr
      (by norm_num [Params.v1Modulus])
    exact ⟨htr, hc.2.1, hc.2.2.2.2.2⟩

/-- Lemma 17's statement holds for every scheme of one function, every relation, every decider part
with its decider and extractor, every admission and efficiency predicate, and both errors
(`Exec.IVC.IVCLemma17`). -/
def IVCLemma17 : Prop :=
  IVC.IVCLemma17

theorem ivcLemma17 : IVCLemma17 :=
  fun _ S R _ _ _ _ _ _ _ _ => Scheme.knowledgeSound S R

/-- The IVC's targets over the step on the lane cube. -/
def LaneIVCTargets : Prop :=
  V1LaneCircuitSound ∧ V1LaneFinalCheckRelaxes ∧ V1LaneStateHashBinds ∧ V1LaneVerifyAccepts ∧
    V1LaneIVCComplete ∧ V1LaneIVCNonVacuous

theorem laneIVCTargets : LaneIVCTargets :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ X lay γ βf β h => X.circuitSound lay γ βf β h,
    fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ X γ hγ _ _ _ h => X.finalCheck_relaxes γ hγ h,
    fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ X a b hab ha hb h => X.stateHash_binds a b hab ha hb h,
    fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ X => X.verifyAccepts,
    fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ lay Ch hq h5 hM hb hC hT hLq hlay =>
      LaneIVC.complete hq h5 hM hb Ch hC hLq lay hlay hT,
    fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ lay Ch γ hq h5 hM hb hC hT hLq hL hγ hlay =>
      LaneIVC.nonVacuous hq h5 hM hb Ch hC hLq lay hlay hT hL γ hγ⟩

/-- IVC knowledge soundness at v1 in Lemma 17's shape at the bounds of v1's chain on the lane cube
(`V1LaneFoldChain`), `γ(k) = foldOut + (64 − k) · 128` after `k` folds with `foldOut = 8192`, and
Module-SIS solutions at `chainMSIS = 16777216`, above a node's largest bound
`6 · 128 · γ(1) = 12484608`, in the chain's instance `(17, 2^19, 64, q, 16777216)`: at `2^19` ring
elements, for every `ℓz` with `8 < 2^{ℓz}` columns, every seed of the decider key and every
block that fits on its spans, the reference block on its `field` spans among them from `2^17`
columns, the final check after
`k ≤ L = 64` folds is at `k T (b − 1) = k · 128`, within `γ(k)`, and with `F'` and its layout,
those bounds and fresh witnesses at `1`, (A1) for the scheme's `NIFS.V`, the light fold on the lane
cube below the cap, and `Closed` give every admitted adversary whose final proofs carry the witness
of `U_{n+1}` and whose claims take at most `n` steps `n` stages of efficient extractors, after
which at most an `n ε` share of its tapes and coins carry an accepted claim without the witnesses
of a valid run, a collision of the state hash or a Module-SIS solution. -/
def V1LaneKnowledge : Prop :=
  ((∀ k, v1LaneGamma k = Params.v1.foldOut + (64 - k) * 128) ∧ Params.v1.foldOut = 8192 ∧
    6 * 128 * v1LaneGamma 1 = 12484608 ∧ 12484608 ≤ Params.v1.chainMSIS ∧
    Params.v1.chainMSIS = 16777216 ∧
    Params.v1.msis .chain = ⟨17, 2 ^ 19, 64, 2 ^ 64 - 59, 16777216⟩) ∧
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz),
    (17 ≤ ℓz → V1LaneFits h8 chainApp.block chainApp.block.fields) ∧
    ∀ (seed : List UInt8) (B : Block Q 4) (spans : List Span), V1LaneFits h8 B spans →
      ((v1LaneIVC h8 seed B spans).L = 64 ∧
        (v1LaneIVC h8 seed B spans).T * ((v1LaneIVC h8 seed B spans).b - 1) = 128 ∧
        ∀ k ≤ 64, k * 128 ≤ v1LaneGamma k) ∧
      ∀ (Admitted : NifsAdversary (v1LaneIVC h8 seed B spans).types → Prop)
        (StageAdmitted : Stage (v1LaneIVC h8 seed B spans).types
          (v1LaneIVC h8 seed B spans).types.RunningWitness → Prop)
        (Efficient :
          (A : NifsAdversary (v1LaneIVC h8 seed B spans).types) → NifsExtractor A → Prop)
        (ε : ℝ),
        Assumption1 (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans) Admitted
          Efficient ε →
        Closed (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans) Admitted
          StageAdmitted Efficient →
        ∀ (A : Adversary (v1LaneIVC h8 seed B spans).types
            (v1LaneIVC h8 seed B spans).types.RunningWitness) (n : ℕ),
          StageAdmitted (A.stage (v1LaneIVC h8 seed B spans).scheme fun _ _ W => W) →
          (∀ t, (A.claim t).steps ≤ n) →
          ∃ ch : Chain (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans)
              (A.stage (v1LaneIVC h8 seed B spans).scheme fun _ _ W => W) n,
            ch.Efficient Efficient ∧
              ((ch.last.failures (v1LaneIVC h8 seed B spans).scheme (v1LaneRelations h8 seed B spans)
                (v1LaneIVC h8 seed B spans).finalCheck).card : ℝ) ≤
                n * ε * Fintype.card ch.last.Tape

theorem v1LaneKnowledge : V1LaneKnowledge :=
  ⟨⟨fun _ => rfl, Params.v1_bounds.2.2.2.1, by decide, by decide, by decide, by decide⟩,
    fun _ h8 =>
    ⟨fun h17 => laneFprimeOn_v1_fits h8 h17, fun seed B spans hB =>
      ⟨⟨rfl, rfl, fun k hk => by
          have := v1LaneGamma_ge h8 seed B spans k hk
          change k * 128 * (2 - 1) ≤ _ at this
          omega⟩,
        fun _ _ _ _ hA hcl A n hs hn => v1Lane_knowledgeSound h8 seed B spans hB hA hcl A n hs hn⟩⟩⟩

/-- At v1, for every seed, every `ℓz` with `8 < 2^{ℓz}` and every block that fits and fits its
spans: IVC completeness and non-vacuity at `v1LaneGamma`. Lemma 17's conclusion at v1 is
`V1LaneKnowledge`. -/
def V1LaneComplete : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span),
    V1LaneFits h8 B spans → B.FitsSpans spans →
    (v1LaneIVC h8 seed B spans).Complete (v1LaneLayout h8 seed B spans) ∧
      (v1LaneIVC h8 seed B spans).NonVacuous (v1LaneLayout h8 seed B spans) v1LaneGamma

theorem v1LaneComplete : V1LaneComplete := fun _ h8 seed B spans hB hS =>
  v1Lane_complete h8 seed B spans hB hS

/-- Rust's assembly at v1: for a block's cells that meet the assembler's invariants on a state of 4
and whose rows from 93,862 end within `2^25` and own columns from 97,635 within `2^{ℓz}`, so
`2^{ℓz} ≥ 2^17`, and spans, one an own column, whose layout from 97,635 on 41 digits a field
value takes at most `2^19` elements, the block they define fits, and the assembly of the package, `F'` alone on `2^17`
columns widened to `2^{ℓz}`, and the cells, with `z_i` from CCS column 26, is the assembled CCS of
v1's IVC with that block and those spans. -/
def V1LaneAssembly : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (C : CellBlock Q) (spans : List Span),
    C.WellFormed 4 → v1LaneFirstRow + C.used ≤ 2 ^ (6 + 19) →
    ∀ hK : v1LaneFirstColumn + C.k ≤ 2 ^ ℓz,
    spans.length = C.k → spanElements 64 41 v1LaneFirstColumn spans ≤ 2 ^ 19 →
    V1LaneFits h8 (Block.ofCells C) spans ∧
      assembleCells 4 26 v1LaneFirstRow v1LaneFirstColumn
          ((v1LaneAlone (ℓz := 17) (by norm_num)).padCols (v1_lane17_le hK)) C =
        laneFprimeCCS (v1LaneBase h8 seed (Block.ofCells C) spans) h8 6 v1_hk

theorem v1LaneAssembly : V1LaneAssembly := fun _ h8 seed C spans hC hR hK hS hE =>
  v1_laneAssembleCells h8 seed C spans hC hR hK hS hE

theorem lane_h22 : 4 + 4 < 2 ^ 22 := by norm_num

/-- A block of `2^21` own columns, each on a `lane` span, with one row `x · 1 · 1 = x` on its last
own column. Its own columns end at 2,195,378, past `2^21`, so Rust's assembly takes `2^22`
columns, and their lanes with `F'`'s take 95,694 of the key's `2^19` ring elements. -/
def wideCells : CellBlock Q :=
  ⟨2 ^ 21, 1, ![[(0, 8 + 2 ^ 21, 1)], [(0, 0, 1)], [(0, 8 + 2 ^ 21, 1)], []]⟩

/-- Non-vacuity of `V1LaneAssembly` at `2^22` columns: the block of `2^21` own columns on `lane`
spans, whose own columns end past `2^21` and within `2^22`, meets every hypothesis, so Rust's
assembly of the package widened to `2^22` columns and its cells is the assembled CCS of v1's IVC
with that block. -/
def V1LaneAssembly22 : Prop :=
  2 ^ 21 < v1LaneFirstColumn + wideCells.k ∧ v1LaneFirstColumn + wideCells.k ≤ 2 ^ 22 ∧
  ∀ seed : List UInt8,
    V1LaneFits lane_h22 (Block.ofCells wideCells) (List.replicate (2 ^ 21) .lane) ∧
      assembleCells 4 26 v1LaneFirstRow v1LaneFirstColumn
          ((v1LaneAlone (ℓz := 17) (by norm_num)).padCols (by norm_num : 2 ^ 17 ≤ 2 ^ 22))
          wideCells =
        laneFprimeCCS (v1LaneBase lane_h22 seed (Block.ofCells wideCells)
          (List.replicate (2 ^ 21) .lane)) lane_h22 6 v1_hk

theorem v1LaneAssembly22 : V1LaneAssembly22 := by
  have hk : wideCells.k = 2 ^ 21 := rfl
  have hC : wideCells.WellFormed 4 := by
    have h1 : (1 : Fin Q) ≠ 0 := by decide
    intro l
    fin_cases l <;> simp [wideCells, h1]
  have h0 : (List.replicate (2 ^ 21) Span.lane).count .field = 0 :=
    List.count_eq_zero.mpr fun h => nomatch List.eq_of_mem_replicate h
  have hE : spanElements 64 41 v1LaneFirstColumn (List.replicate (2 ^ 21) .lane) ≤ 2 ^ 19 := by
    rw [spanElements, spanLanes, h0, List.count_replicate_self, v1LaneFirstColumn]
    norm_num
  refine ⟨by rw [hk, v1LaneFirstColumn]; norm_num, by rw [hk, v1LaneFirstColumn]; norm_num,
    fun seed => v1LaneAssembly 22 lane_h22 seed wideCells _ hC
      (by show 93862 + 1 ≤ 2 ^ (6 + 19); norm_num) (by rw [hk, v1LaneFirstColumn]; norm_num)
      (by rw [List.length_replicate, hk]) hE⟩

/-! ## The assembly's pieces -/

/-- The CCS compiled from rows over `M` columns, with every cell read off its form's own terms
(`compileCells`), is the CCS `compile` builds from dense forms, for every modulus, size and state
width. -/
def CompileCells : Prop :=
  ∀ (q : ℕ) [NeZero q] (n M w : ℕ) (rows : List (Row q)), compile n M w rows = compileCells n M w rows

theorem compileCells_target : CompileCells :=
  fun _ _ n M w rows => compile_eq n M w rows

/-- Poseidon2's permutation, for every modulus, parameters and state, is `permuteFast`: on 16
machine words with `Foundations.Ring.Rq.Native`'s arithmetic when the modulus is `2^64 − 59` and the state
has 16 elements, `permute` itself otherwise. -/
def PermuteFast : Prop :=
  ∀ (q : ℕ) [NeZero q] (P : Poseidon2.Params) (s : List (Fin q)),
    Poseidon2.permute P s = Poseidon2.Fast.permuteFast P s

theorem permuteFast_target : PermuteFast :=
  fun _ _ P s => congrFun (congrFun (congrFun (congrFun Poseidon2.Fast.permute_eq_permuteFast _) _) P) s

/-- A Lean application circuit as a block of rows in `StepBuilder`'s layout: its rows give
`z_{i+1} = F z_i`, and the circuit's own fill is a valid witness at every `z_i`. -/
def AppBlock : Prop :=
  ∀ (q zw : ℕ) [NeZero q] (F : (Fin zw → Fin q) → Fin zw → Fin q) (A : AppCircuit q zw F),
    (∀ z ω, A.block.valid z ω → A.block.step z ω = F z) ∧
      ∀ z, A.block.valid z (A.witness z) ∧ A.block.step z (A.witness z) = F z

theorem appBlock : AppBlock :=
  fun _ _ _ _ A => ⟨A.block_sound, A.block_complete⟩

/-! ## Axiom audit: targets and the library theorems of `Implementation.FPrime.Transition` and `Proofs.FPrime.Transition`,
`LaneFPrimeSize`, `LaneFPrimeCCS`, `LaneFPrimeV1` and `LanePackage`, of `Proofs.IVC.Scheme.Knowledge`
and `LaneComplete`, and of `Export.LanePackage` -/

#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.compileCells_target
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.permuteFast_target
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.appBlock
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.laneFPrimeV1
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.slotEnd_encoded
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.basisChange_congr
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.basisChange_outside
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.decode_appRows
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.decode_blockColumn
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.backEnc
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.change_congr
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.change_inverts
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.change_outside
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.checkOp_sound
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.checked_coherent
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.checked_outside
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.circuit_iff
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.constraints_preserved
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.decodeForms_eval
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.encodedFill
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.encoded_depends
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.evalMap
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.fill_op
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.fill_ops
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.forwardExpr_eval
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.normalize_eval
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.ofOps_outside
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.recipeMap
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.rewriteRows
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.rewriteWidth
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.roundtrip
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.row_iff
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.rows_iff
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.subExpr_eval
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.subRecipe_eval
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.sub_eval
#audit_axioms ProtogaLattice.Exec.Circuit.KaratsubaBasis.encodedRows
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.encodedSlotFill_eq
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.compactFPrimeV2
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.h23
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.bitBlock_valid
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.bitBlock_fitsSpans
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.spanPlace_first
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.v1LaneSpanStep
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.v1FieldSpanStep
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.ivcLemma17
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.laneIVCTargets
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.v1LaneKnowledge
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.v1LaneComplete
#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.v1LaneAssembly
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScale_one
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScale_zero
#audit_axioms ProtogaLattice.Exec.Circuit.eMatScaleFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.eMatScaleFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.eMatScaleFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScaleFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScaleFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScaleFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFInput.stmt_depends
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFInput.stmt_eval
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFInput.DependsBelow.mono
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFInput.prior_agree
#audit_axioms ProtogaLattice.Exec.Circuit.laneXof_digest
#audit_axioms ProtogaLattice.Exec.Circuit.laneXof_eq
#audit_axioms ProtogaLattice.Exec.Circuit.laneStateHash_forms
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldStepFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneHashesFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldStepFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneHashesFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldStepFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.laneHashesFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.eMatScaleFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccScaleFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccDigestFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.laneAccDigestFC_sized'
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldStepFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneFoldStepFC_length
#audit_axioms ProtogaLattice.Exec.Circuit.laneHashesFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_v1
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrime_v1_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneFinalVC_linkedCCS
#audit_axioms ProtogaLattice.Exec.Circuit.laneHolds_linkedCCS
#audit_axioms ProtogaLattice.Exec.Circuit.laneFsVerify_linkedCCS
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.scheme_verify_linkedCCS
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.transition_linkedCCS
#audit_axioms ProtogaLattice.Exec.Circuit.laneInputForms_eval
#audit_axioms ProtogaLattice.Exec.Circuit.laneInputForms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFInput.eval_agree
#audit_axioms ProtogaLattice.Exec.Circuit.LaneFOutput.eval_agree
#audit_axioms ProtogaLattice.Exec.Circuit.laneInSlot_width
#audit_axioms ProtogaLattice.Exec.Circuit.laneInSlot_le_end
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprimeRowsOf_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.laneSIn_eval
#audit_axioms ProtogaLattice.Exec.Circuit.laneSOut_eval
#audit_axioms ProtogaLattice.Exec.Circuit.laneZi_eval
#audit_axioms ProtogaLattice.Exec.Circuit.laneZNext_eval
#audit_axioms ProtogaLattice.Exec.Circuit.laneBlock_zi
#audit_axioms ProtogaLattice.Exec.Circuit.laneWitnessOf_step
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprimeFill_spec
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprime_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprime_complete
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprime_encodes
#audit_axioms ProtogaLattice.Exec.Circuit.abs_centre_le_balReach41
#audit_axioms ProtogaLattice.Exec.Circuit.Block.length_fields
#audit_axioms ProtogaLattice.Exec.Circuit.Block.fitsSpans_fields
#audit_axioms ProtogaLattice.Exec.Circuit.spanLayout_laneEncodes
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprime_v1_sound
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprimeOn_v1_seed
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprimeOn_v1_sized
#audit_axioms ProtogaLattice.Exec.Circuit.laneInSlot_width_v1
#audit_axioms ProtogaLattice.Exec.Circuit.v1_laneFirstRow
#audit_axioms ProtogaLattice.Exec.Circuit.v1_laneFirstColumn
#audit_axioms ProtogaLattice.Exec.Circuit.v1LaneFits_iff
#audit_axioms ProtogaLattice.Exec.Circuit.v1LaneFits_iff_first
#audit_axioms ProtogaLattice.Exec.Circuit.v1LaneFits_room
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprimeOn_v1_fits
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprime_v1_encodes
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprime_v1_base
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprimeShape_eq
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprimeCCS_eq
#audit_axioms ProtogaLattice.Exec.Circuit.pp_laneFprimeIVC
#audit_axioms ProtogaLattice.Exec.Circuit.laneZiColumn_le_end
#audit_axioms ProtogaLattice.Exec.Circuit.assembleCells_laneFprimeCCS
#audit_axioms ProtogaLattice.Exec.Circuit.v1LaneAlone_eq
#audit_axioms ProtogaLattice.Exec.Circuit.pubCellsFC_castLE
#audit_axioms ProtogaLattice.Exec.Circuit.pubValFC_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.laneFinalVFC_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.laneValuesFC_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.laneCheckFC_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.laneVerifierFC_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.laneFPrimeFC_v1_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.laneFprimeRowsOf_v1_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.v1LaneAlone_eq_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.v1_lane17_le
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.slotFC_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.rowsOf_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.packageAlone_eq_padCols
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.columns_ge_17
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.packageAssembly
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.packagePp
#audit_axioms ProtogaLattice.Exec.Circuit.v1_laneAssembleCells
#audit_axioms ProtogaLattice.Exec.Circuit.v1_lanePp
#audit_axioms ProtogaLattice.Exec.IVC.pubOf_pubZC
#audit_axioms ProtogaLattice.Exec.IVC.pubZC_zero
#audit_axioms ProtogaLattice.Exec.IVC.laneDecide_mono
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.circuitSound
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.finalCheck_relaxes
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.stateHash_binds
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.knowledgeSound
#audit_axioms ProtogaLattice.Exec.IVC.v1LaneGamma_ge
#audit_axioms ProtogaLattice.Exec.IVC.v1Lane_knowledgeSound
#audit_axioms ProtogaLattice.Exec.IVC.index_lt_of_laneFsCheck
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.bytesOfElems_ppElems
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.scheme_verify
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.verifyAccepts
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.pubZC_encodeLaneC
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.infNorm_encodeLaneC
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.fold_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.honest_write
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.proveStep_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.proveStep_zero_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.proveSteps_honest
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.complete
#audit_axioms ProtogaLattice.Exec.IVC.LaneIVC.nonVacuous
#audit_axioms ProtogaLattice.Exec.IVC.v1Lane_complete
#audit_axioms ProtogaLattice.Export.LanePackage.laneShape_eq
#audit_axioms ProtogaLattice.Export.LanePackage.lfOps_app
#audit_axioms ProtogaLattice.Export.LanePackage.laneFprimeRowsOf_v1Base
#audit_axioms ProtogaLattice.Export.LanePackage.xc_eq
#audit_axioms ProtogaLattice.Export.LanePackage.compactAlone_eq
#audit_axioms ProtogaLattice.Export.LanePackage.xc_alone
#audit_axioms ProtogaLattice.Export.LanePackage.xc_alone_v1
#audit_axioms ProtogaLattice.Export.LanePackage.ppDigestS_pp
#audit_axioms ProtogaLattice.Export.LanePackage.lane_h8


-- Library theorems the deleted stacked tests audited (DR-030's unit H6e)
-- Proofs.Transcript.Encoding.SpongeOutput
#audit_axioms ProtogaLattice.Exec.IVC.bytesOfElems_elemsOfBytes_bytesOfElems
#audit_axioms ProtogaLattice.Exec.IVC.length_hash
#audit_axioms ProtogaLattice.Exec.IVC.length_squeeze_run
#audit_axioms ProtogaLattice.Exec.IVC.wordBytes_mod
-- Export.PackageCommon
#audit_axioms ProtogaLattice.Export.Package.ccsBytes_eq
#audit_axioms ProtogaLattice.Export.Package.ccsWordCount_eq
#audit_axioms ProtogaLattice.Export.Package.foldWords_eq
#audit_axioms ProtogaLattice.Export.Package.ppDigestS_eq
-- Spec.IVC.Scheme.Construction2
#audit_axioms ProtogaLattice.Protocols.IVC.Scheme.transition_unique
-- Spec.IVC.Scheme.Experiment
#audit_axioms ProtogaLattice.Protocols.IVC.Draws.finite
#audit_axioms ProtogaLattice.Protocols.IVC.Draws.nonempty
#audit_axioms ProtogaLattice.Protocols.IVC.card_filter_play
#audit_axioms ProtogaLattice.Protocols.IVC.deciderSoundSplit_ofGame
#audit_axioms ProtogaLattice.Protocols.IVC.natCard_pi_eval
#audit_axioms ProtogaLattice.Protocols.IVC.natCard_play
#audit_axioms ProtogaLattice.Protocols.IVC.play_ends
#audit_axioms ProtogaLattice.Protocols.IVC.restore_ends
#audit_axioms ProtogaLattice.Protocols.IVC.walk_ends
-- Proofs.IVC.Scheme.Lemma17
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.card_claim
#audit_axioms ProtogaLattice.Protocols.IVC.DeciderSound.mono
#audit_axioms ProtogaLattice.Protocols.IVC.DeciderSoundSplit.mono
#audit_axioms ProtogaLattice.Protocols.IVC.Pending.Good.valid
#audit_axioms ProtogaLattice.Protocols.IVC.Pending.advance_good
#audit_axioms ProtogaLattice.Protocols.IVC.Pending.good_advance
#audit_axioms ProtogaLattice.Protocols.IVC.Pending.good_start
#audit_axioms ProtogaLattice.Protocols.IVC.Pending.good_startSplit
#audit_axioms ProtogaLattice.Protocols.IVC.Pending.start_fold
#audit_axioms ProtogaLattice.Protocols.IVC.Scheme.accepts_mono
#audit_axioms ProtogaLattice.Protocols.IVC.Scheme.knowledgeSound
#audit_axioms ProtogaLattice.Protocols.IVC.Scheme.knowledgeSoundSplit
#audit_axioms ProtogaLattice.Protocols.IVC.Stage.card_bad_next
#audit_axioms ProtogaLattice.Protocols.IVC.Stage.failures_subset_bad
#audit_axioms ProtogaLattice.Protocols.IVC.card_unreached_le
#audit_axioms ProtogaLattice.Protocols.IVC.chain_exists
#audit_axioms ProtogaLattice.Protocols.IVC.deciderSound_clear

end ProtogaLattice.Tests.ExecLaneFPrime
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.assembledSound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.block_zi
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.complete
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.evalInput_agree
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.evalOutput_agree
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.fill_spec
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.firstColumn_eq
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.firstRow_eq
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.first_power
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.foldFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.hashSizes
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.hashesFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.inputForms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.inputForms_eval
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.inputWidth
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.rowsOf_dependsBelow
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.sIn_eval
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.sOut_eval
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.selectedDigest_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.slotFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.slotOn_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.slotOn_sized
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.spanEncodes
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.stateForms_eq
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.transition_assembled
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.witnessOf_step
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.zNext_eval
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.zi_eval
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.RowBinding.assignment
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate.registered_ideal_of_checks

#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.lane_h22

#audit_axioms ProtogaLattice.Tests.ExecLaneFPrime.v1LaneAssembly22
