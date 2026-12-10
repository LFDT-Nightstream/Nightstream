import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# DR-037's spans: their targets and the axiom audit of every theorem of the spans

DR-037 (`paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R0): the spans on which
Rust attaches the whole-run step block, joined to an application's cells, and the close block to
`F'` on v1's lane cube, a `lane` for each own column that holds a bit in every valid witness. Each
target states theorems of the library as they are.

* `RunBlockSpans`: the step block's spans, its `lane` columns bits in every valid witness, and the
  joined block's fit on them and the cells' spans.
* `V1LaneRunSpans`: the fit at v1 of the step block and of the joined block on these spans, in the
  form `V1LaneRunJoined` takes.
* `CloseBlockSpans`: the close block's spans, its `lane` columns bits in every valid witness, and
  its fit at v1 on them.
* `RunBlockSmallFits`, `CloseBlockSmallFits`: on Starstream's Small geometry, the step block of one
  step and the close block in v1's `2^19` ring elements.
* `SegmentCloseSmallFits`: on Starstream's Small geometry, DR-038's segment close block in v1's
  `2^19` ring elements.
-/

namespace ProtogaLattice.Tests.ExecMemorySpans

open ProtogaLattice.Protocols.Memory ProtogaLattice.Exec

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's whole-run block of `n` steps has one span an own column, `n · bitWords` of them
`lane`s: each step's operation slots' words and timestamp bits, each a bit in every valid witness.
Joined to `n` copies of an application's cells, it fits its spans and then the cells' spans, when
in every valid joined witness each of the copies' own columns on a `lane` span is `−1`, `0` or
`1`. -/
def RunBlockSpans : Prop :=
  ∀ (p : Geometry) (app : PortApp p) (n : ℕ),
    (RunBlock.spans p app n).length = (RunBlock.block p app n).k ∧
      (RunBlock.spans p app n).count .lane = n * RunBlock.bitWords p ∧
      (RunBlock.spans p app n).count .field = (RunBlock.block p app n).k - n * RunBlock.bitWords p ∧
      (RunBlock.block p app n).FitsSpans (RunBlock.spans p app n) ∧
      ∀ (C : Circuit.CellBlock fieldModulus) (appSpans : List Span),
        (∀ z ω, (RunBlock.joined p app n C).valid z ω → ∀ j (hj : j < (RunBlock.copies p app n C).k),
          appSpans[j]? = some .lane →
          |centre (ω ⟨4 + (RunBlock.block p app n).k + j, by
            show _ < 4 + ((RunBlock.block p app n).k + _); omega⟩)| ≤ 1) →
        (RunBlock.joined p app n C).FitsSpans (RunBlock.spans p app n ++ appSpans)

theorem runBlockSpans : RunBlockSpans := fun p app n =>
  have counts := Exec.Memory.WholeRun.RunBlock.spans_counts p app n
  ⟨counts.1, counts.2.1, counts.2.2, Exec.Memory.WholeRun.RunBlock.spans_fit p app n,
    Exec.Memory.WholeRun.RunBlock.joined_fitsSpans p app n⟩

open Exec.Memory Exec.Memory.WholeRun in
/-- The fit at v1 of DR-037's whole-run block of `n` steps on its spans, and of the block joined to
`n` copies of an application's cells on its spans and then the cells': the rows within `F'`'s room
of 33,460,570, the own columns after `F'`'s 97,635 within `2^{ℓz}`, one span each, and the lanes
of the `lane` spans, one each, and of the `field` spans, 41 each, within `F'`'s room of
29,551,438. -/
def V1LaneRunSpans : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (p : Geometry) (app : PortApp p) (n : ℕ)
    (C : Circuit.CellBlock fieldModulus) (appSpans : List Span),
    (Circuit.V1LaneFits h8 (RunBlock.block p app n) (RunBlock.spans p app n) ↔
      (RunBlock.block p app n).rows.length ≤ 33460570 ∧ 97635 + (RunBlock.block p app n).k ≤ 2 ^ ℓz ∧
      n * RunBlock.bitWords p + 41 * ((RunBlock.block p app n).k - n * RunBlock.bitWords p) ≤
        29551438) ∧
    (Circuit.V1LaneFits h8 (RunBlock.joined p app n C) (RunBlock.spans p app n ++ appSpans) ↔
      (RunBlock.block p app n).rows.length + n * C.used ≤ 33460570 ∧
      97635 + (RunBlock.block p app n).k + n * C.k ≤ 2 ^ ℓz ∧ appSpans.length = n * C.k ∧
      n * RunBlock.bitWords p + appSpans.count .lane +
        41 * ((RunBlock.block p app n).k - n * RunBlock.bitWords p + appSpans.count .field) ≤
        29551438)

theorem v1LaneRunSpans : V1LaneRunSpans := fun h8 p app n C appSpans =>
  ⟨Exec.Memory.WholeRun.RunBlock.v1LaneFits_spans p app n h8,
    Exec.Memory.WholeRun.RunBlock.v1LaneFits_joined p app n h8 C appSpans⟩

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's close block has one span an own column, `bitWords` of them `lane`s: every word of both
scans' slots, each a bit in every valid witness. It fits v1 on them exactly when its rows are within
`F'`'s room of 33,460,570, its own columns after `F'`'s 97,635 within `2^{ℓz}`, and the lanes of
its `lane` spans, one each, and of its `field` spans, 41 each, within `F'`'s room of 29,551,438. -/
def CloseBlockSpans : Prop :=
  ∀ (p : Geometry) (app : PortApp p),
    (CloseBlock.spans p app).length = (CloseBlock.block p app).k ∧
      (CloseBlock.spans p app).count .lane = CloseBlock.bitWords p ∧
      (CloseBlock.spans p app).count .field = (CloseBlock.block p app).k - CloseBlock.bitWords p ∧
      (CloseBlock.block p app).FitsSpans (CloseBlock.spans p app) ∧
      ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz),
        Circuit.V1LaneFits h8 (CloseBlock.block p app) (CloseBlock.spans p app) ↔
          (CloseBlock.block p app).rows.length ≤ 33460570 ∧
          97635 + (CloseBlock.block p app).k ≤ 2 ^ ℓz ∧
          CloseBlock.bitWords p + 41 * ((CloseBlock.block p app).k - CloseBlock.bitWords p) ≤
            29551438

theorem closeBlockSpans : CloseBlockSpans := fun p app =>
  have counts := Exec.Memory.WholeRun.CloseBlock.spans_counts p app
  ⟨counts.1, counts.2.1, counts.2.2, Exec.Memory.WholeRun.CloseBlock.spans_fit p app,
    fun h8 => Exec.Memory.WholeRun.CloseBlock.v1LaneFits_spans p app h8⟩

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's whole-run block of one step on Starstream's Small geometry, with the free application
of 47 state words, takes 144,663 of v1's `2^19` ring elements on its spans with `F'`'s and fits v1
from `2^20` columns; joined to a copy of cells it fits v1 while the cells take at most 32,848,267
rows, `2^{ℓz} − 681,387` own columns, one span each, and 24,296,046 lanes. -/
def RunBlockSmallFits : Prop :=
  spanElements 64 41 Circuit.v1LaneFirstColumn
      (RunBlock.spans Params.WasmSize.small.geometry RunBlock.smallApp 1) = 144663 ∧
    ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz), 20 ≤ ℓz →
      Circuit.V1LaneFits h8 (RunBlock.block Params.WasmSize.small.geometry RunBlock.smallApp 1)
          (RunBlock.spans Params.WasmSize.small.geometry RunBlock.smallApp 1) ∧
        ∀ (C : Circuit.CellBlock fieldModulus) (appSpans : List Span), C.used ≤ 32848267 →
          681387 + C.k ≤ 2 ^ ℓz → appSpans.length = C.k →
          appSpans.count .lane + 41 * appSpans.count .field ≤ 24296046 →
          Circuit.V1LaneFits h8
            (RunBlock.joined Params.WasmSize.small.geometry RunBlock.smallApp 1 C)
            (RunBlock.spans Params.WasmSize.small.geometry RunBlock.smallApp 1 ++ appSpans)

theorem runBlockSmallFits : RunBlockSmallFits := Exec.Memory.WholeRun.RunBlock.small_fits

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's close block on Starstream's Small geometry, with the free application of 47 state
words, takes 229,759 of v1's `2^19` ring elements on its spans with `F'`'s, and fits v1 from `2^21`
columns. -/
def CloseBlockSmallFits : Prop :=
  spanElements 64 41 Circuit.v1LaneFirstColumn
      (CloseBlock.spans Params.WasmSize.small.geometry RunBlock.smallApp) = 229759 ∧
    ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz), 21 ≤ ℓz →
      Circuit.V1LaneFits h8 (CloseBlock.block Params.WasmSize.small.geometry RunBlock.smallApp)
        (CloseBlock.spans Params.WasmSize.small.geometry RunBlock.smallApp)

theorem closeBlockSmallFits : CloseBlockSmallFits := Exec.Memory.WholeRun.CloseBlock.small_fits

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-038's segment close block on Starstream's Small geometry, with the free application of 47
state words, takes 287,632 of v1's `2^19` ring elements on its spans with `F'`'s, and fits v1 from
`2^21` columns. -/
def SegmentCloseSmallFits : Prop :=
  spanElements 64 41 Circuit.v1LaneFirstColumn
      (SegmentClose.spans Params.WasmSize.small.geometry RunBlock.smallApp) = 287632 ∧
    ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz), 21 ≤ ℓz →
      Circuit.V1LaneFits h8 (SegmentClose.block Params.WasmSize.small.geometry RunBlock.smallApp)
        (SegmentClose.spans Params.WasmSize.small.geometry RunBlock.smallApp)

theorem segmentCloseSmallFits : SegmentCloseSmallFits :=
  Exec.Memory.WholeRun.SegmentClose.small_fits

/-! ### Axiom audit: the spans' targets -/

#audit_axioms ProtogaLattice.Tests.ExecMemorySpans.runBlockSpans
#audit_axioms ProtogaLattice.Tests.ExecMemorySpans.v1LaneRunSpans
#audit_axioms ProtogaLattice.Tests.ExecMemorySpans.closeBlockSpans
#audit_axioms ProtogaLattice.Tests.ExecMemorySpans.runBlockSmallFits
#audit_axioms ProtogaLattice.Tests.ExecMemorySpans.closeBlockSmallFits
#audit_axioms ProtogaLattice.Tests.ExecMemorySpans.segmentCloseSmallFits

/-! ### Axiom audit: every theorem of the spans -/

#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.opWord_isBit
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.bitWords_le
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.chainCount_ge
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.spans_counts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.spansOf_lane
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.pull_tsBits
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.bitWord_isBit
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.spans_fit
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joined_fitsSpans
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.copies_sizes
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.v1LaneFits_spans
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.v1LaneFits_joined
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.small_bitWords
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.small_fits
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.bitWords_le
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.spans_counts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.spansOf_lane
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.bitWord_isBit
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.spans_fit
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.v1LaneFits_spans
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.small_bitWords
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.CloseBlock.small_fits
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.nextForms_eval
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.memoryCount_le
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.spans_counts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.spans_fit
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.v1LaneFits_spans
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.SegmentClose.small_fits

end ProtogaLattice.Tests.ExecMemorySpans
