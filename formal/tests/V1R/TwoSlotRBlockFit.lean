import tests.V1R.TwoSlotRSteps

/-!
# The measured dimensions of the application blocks and the light step circuit of variant R

Decision record: `paper/decisions/DR-046-application-free-refresh.md`. A refresh step of variant
R holds the rest block, so the application's block has to fit the light circuit alone, from row
120,278 and column 126,071. The dimensions here are those measured on the live benchmark: rows,
own columns, and the own columns on `lane` and on `field` spans. They are numbers: no block
with these dimensions is defined in Lean, so nothing here says that a measured block fits. What
is proved is that the numbers satisfy the light circuit's bounds, and that a block with them
fits if its `lane` columns hold `−1`, `0` or `1`.

* `BlockShape`, `ShapeFits`, `ShapeFits.rStepFits`: a block's dimensions, what it is for them to
  fit a circuit, and **every block with these dimensions whose `lane` columns hold `−1`, `0` or
  `1` fits** (`RStepFits`).
* `wasmShape`, `interleavingShape`, `jointShape`: the measured dimensions, and those of one
  WASM block and the interleaving block side by side with 16 more rows and 16 more columns on
  `field` spans.
* `shapes_fit_light`: **the three shapes satisfy the light circuit's bounds**, with the ring
  elements each takes of the key's `2^20`.
* `jointShape_columns`, `three_blocks_exceed_columns`, `selector_column_a_row_exceeds`: the
  joint shape holds one WASM block. **Three blocks side by side, two WASM and the
  interleaving, pass the `2^21` columns.** So the joint shape covers the benchmark's three
  runs only if each step selects one sub-block and one WASM circuit serves both WASM runs.
  **A selector that takes one own column for each gated row also passes the `2^21` columns**,
  even gating the interleaving block's rows alone. The cost of a selector is not measured.
* `wasmShape_not_fits_refresh`, `interleavingShape_not_fits_refresh`,
  `jointShape_not_fits_refresh`: **none of the three fits the refresh circuit with 9 children**,
  from row 1,374,051 and column 1,445,848: the first and the third pass the `2^21` columns, and
  the second passes the key's `2^20` elements.
-/

namespace ProtogaLattice.Tests.TwoSlotRBlockFit

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Tests.TwoSlotRSteps

local notation "Q" => Params.v1Modulus

/-- A block's dimensions: its rows, its own columns, and how many of them are on `lane` spans
and on `field` spans. -/
structure BlockShape where
  rows : ℕ
  own : ℕ
  lanes : ℕ
  fields : ℕ

/-- Dimensions fit a step circuit of variant R from `firstRow` and `firstCol`: the rows end
within `2^26`, the own columns within `2^21`, every own column has a span, and the span layout
on 41 digits takes at most the key's `2^20` ring elements of 64 coefficients. -/
def ShapeFits (firstRow firstCol : ℕ) (d : BlockShape) : Prop :=
  firstRow + d.rows ≤ 2 ^ 26 ∧ firstCol + d.own ≤ 2 ^ 21 ∧ d.lanes + d.fields = d.own ∧
    (41 * (firstCol - 1) + (d.lanes + 41 * d.fields) + 64 - 1) / 64 ≤ 2 ^ 20

/-- **A block with dimensions that fit fits** (`RStepFits`): a block on a state of 4 with the
shape's rows and own columns, spans with the shape's counts, one an own column, and `−1`, `0`
or `1` in every own column on a `lane` span of every valid witness. -/
theorem ShapeFits.rStepFits {firstRow firstCol : ℕ} {d : BlockShape}
    (h : ShapeFits firstRow firstCol d) {B : Block Q 4} {spans : List Span}
    (hrows : B.rows.length = d.rows) (hk : B.k = d.own) (hlen : spans.length = B.k)
    (hlane : spans.count .lane = d.lanes) (hfield : spans.count .field = d.fields)
    (hS : B.FitsSpans spans) : RStepFits firstRow firstCol B spans := by
  obtain ⟨hr, hc, -, he⟩ := h
  refine ⟨hrows ▸ hr, hk ▸ hc, hlen, ?_, hS⟩
  unfold spanElements spanLanes
  rw [hlane, hfield]
  exact he

/-- The measured block of a WASM run: 1,132,258 rows and 914,801 own columns, 771,720 on `lane`
spans and 143,081 on `field` spans. -/
def wasmShape : BlockShape := ⟨1132258, 914801, 771720, 143081⟩

/-- The measured block of the interleaving run: 606,748 rows and 584,903 own columns, 393,842 on
`lane` spans and 191,061 on `field` spans. -/
def interleavingShape : BlockShape := ⟨606748, 584903, 393842, 191061⟩

/-- One WASM block and the interleaving block side by side with 16 more rows and 16 more own
columns, the 16 counted on `field` spans, the wider kind. It holds one WASM block, not the
benchmark's two WASM runs side by side (`three_blocks_exceed_columns`). -/
def jointShape : BlockShape :=
  ⟨wasmShape.rows + interleavingShape.rows + 16, wasmShape.own + interleavingShape.own + 16,
    wasmShape.lanes + interleavingShape.lanes, wasmShape.fields + interleavingShape.fields + 16⟩

/-- **The three measured shapes satisfy the light circuit's bounds**, from row 120,278 and
column 126,071. Their span layouts take 184,483, 209,316 and 313,046 of the key's 1,048,576
ring elements. A block with one of these shapes fits if its `lane` columns are ternary
(`ShapeFits.rStepFits`). No block with these shapes is defined here. -/
theorem shapes_fit_light :
    ShapeFits 120278 126071 wasmShape ∧ ShapeFits 120278 126071 interleavingShape ∧
      ShapeFits 120278 126071 jointShape ∧
      (41 * (126071 - 1) + (771720 + 41 * 143081) + 64 - 1) / 64 = 184483 ∧
      (41 * (126071 - 1) + (393842 + 41 * 191061) + 64 - 1) / 64 = 209316 ∧
      (41 * (126071 - 1) + (1165562 + 41 * 334158) + 64 - 1) / 64 = 313046 := by
  unfold ShapeFits jointShape wasmShape interleavingShape
  norm_num

/-- **The WASM shape does not fit the refresh circuit with 9 children**, whose first block
column is 1,445,848: its own columns end at 2,360,649, past `2^21 = 2,097,152`. -/
theorem wasmShape_not_fits_refresh : ¬ ShapeFits 1374051 1445848 wasmShape ∧
    1445848 + 914801 = 2360649 ∧ 2 ^ 21 = 2097152 := by
  unfold ShapeFits wasmShape
  norm_num

/-- **The interleaving shape does not fit the refresh circuit with 9 children**: its columns end
within `2^21`, and its span layout takes 1,054,798 ring elements, more than the key's
`2^20 = 1,048,576`. -/
theorem interleavingShape_not_fits_refresh : ¬ ShapeFits 1374051 1445848 interleavingShape ∧
    (41 * (1445848 - 1) + (393842 + 41 * 191061) + 64 - 1) / 64 = 1054798 ∧
      2 ^ 20 = 1048576 := by
  unfold ShapeFits interleavingShape
  norm_num

/-- **The joint shape does not fit the refresh circuit with 9 children**: its own columns end at
2,945,568, past `2^21`. -/
theorem jointShape_not_fits_refresh : ¬ ShapeFits 1374051 1445848 jointShape ∧
    1445848 + 1499720 = 2945568 := by
  unfold ShapeFits jointShape wasmShape interleavingShape
  norm_num

/-- **One WASM block and the interleaving block side by side are within the columns**: from
column 126,071 they end at 1,625,791, within `2^21 = 2,097,152`. -/
theorem jointShape_columns : 126071 + (914801 + 584903 + 16) ≤ 2 ^ 21 ∧
    126071 + (914801 + 584903 + 16) = 1625791 ∧ jointShape.own = 914801 + 584903 + 16 := by
  unfold jointShape wasmShape interleavingShape
  norm_num

/-- **Three blocks side by side pass the columns**: two WASM blocks and the interleaving block
with 16 more columns end at 2,540,592 from column 126,071, past `2^21 = 2,097,152`. So no
light circuit holds the benchmark's coordinator run, UTXO run and interleaving run side by
side, and the joint shape covers them only if each step selects one sub-block and one WASM
circuit serves both WASM runs. -/
theorem three_blocks_exceed_columns : ¬ (126071 + (914801 + 914801 + 584903 + 16) ≤ 2 ^ 21) ∧
    126071 + (914801 + 914801 + 584903 + 16) = 2540592 := by
  norm_num

/-- **A selector that takes one own column for each gated row passes the columns.** With one
more own column for each row of both sub-blocks of the joint shape the columns end at
3,364,797, and with one for each row of the interleaving block alone at 2,232,539, both past
`2^21 = 2,097,152`. A selector has to cost less than one own column a gated row. No selector
is defined here and its cost is not measured. -/
theorem selector_column_a_row_exceeds :
    ¬ (126071 + (914801 + 584903 + 16) + (1132258 + 606748) ≤ 2 ^ 21) ∧
      ¬ (126071 + (914801 + 584903 + 16) + 606748 ≤ 2 ^ 21) ∧
      126071 + (914801 + 584903 + 16) + (1132258 + 606748) = 3364797 ∧
      126071 + (914801 + 584903 + 16) + 606748 = 2232539 := by
  norm_num

end ProtogaLattice.Tests.TwoSlotRBlockFit

#audit_axioms ProtogaLattice.Tests.TwoSlotRBlockFit.ShapeFits.rStepFits
#audit_axioms ProtogaLattice.Tests.TwoSlotRBlockFit.shapes_fit_light
#audit_axioms ProtogaLattice.Tests.TwoSlotRBlockFit.wasmShape_not_fits_refresh
#audit_axioms ProtogaLattice.Tests.TwoSlotRBlockFit.interleavingShape_not_fits_refresh
#audit_axioms ProtogaLattice.Tests.TwoSlotRBlockFit.jointShape_not_fits_refresh
#audit_axioms ProtogaLattice.Tests.TwoSlotRBlockFit.jointShape_columns
#audit_axioms ProtogaLattice.Tests.TwoSlotRBlockFit.three_blocks_exceed_columns
#audit_axioms ProtogaLattice.Tests.TwoSlotRBlockFit.selector_column_a_row_exceeds
