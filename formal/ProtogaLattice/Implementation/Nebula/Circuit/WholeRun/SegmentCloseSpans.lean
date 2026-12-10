import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.SegmentCloseSize
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Spans
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Next

/-!
# The segment close's next state and spans

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A, item 5. Rust reads the
segment close's `z_{i+1}` from four forms of its local columns, and attaches the block to `F'` on
v1's lane cube on DR-037's close spans: a `lane` for each word of both scans' slots, which the rows
make bits, and a `field` for every other column.

* `SegmentClose.nextForms_eval`: on a witness whose rows hold, the forms give `z_{i+1}`.
* `SegmentClose.spans_fit`: every own column on a `lane` span is a bit in every valid witness.
* `SegmentClose.small_fits`: on Small the block takes 287,632 of v1's `2^19` ring elements with
  `F'`'s, and fits v1 from `2^21` columns.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit

local notation "Q" => fieldModulus

namespace SegmentClose

variable (p : Geometry) (app : PortApp p)

/-! ### The next state's forms -/

/-- Where the second check, the output state digest's, starts: after the first, `z_i`'s. -/
def nextStart : ℕ :=
  (digestCheck (wire p app) (CloseBlock.stateBlocks p app) fun i => .var (1 + i)).main.next
    (checksStart p app)

/-- The four forms of `z_{i+1}` on the block's local columns: the lanes of the state that the
second check absorbs the next start carry into. -/
def nextForms (k : Fin 4) : Lin Q :=
  (digestState (wire p app) (nextBlocks p app) (nextStart p app)).1 (lane k)

/-- On a witness whose rows hold, the forms give `z_{i+1}`. -/
theorem nextForms_eval (z : Fin 4 → F) (ω : Fin (4 + (block p app).k) → F)
    (hv : (block p app).valid z ω) (k : Fin 4) :
    (nextForms p app k).eval ((block p app).env z ω) = (block p app).step z ω k := by
  have spec := (program p app).sound (checksStart p app) ((block p app).env z ω)
    (program_assumptions p app) hv
  rw [program, checks] at spec
  rw [nextForms, nextStart, digestCheck_lanes _ _ _ (MemoryApp.listFC_second _ _ _ spec) k,
    Lin.eval_var, show 5 + k.val = 1 + 4 + (Fin.castAdd (block p app).k k).val from by simp,
    (block p app).env_witness z ω]
  rfl

/-! ### The spans -/

/-- The segment close block's spans: DR-037's close spans on its own columns. -/
def spans : List Span := CloseBlock.spansOf p (block p app).k

theorem memoryCount_le : CloseWords.memoryCount p ≤ (block p app).k := by
  show CloseWords.memoryCount p ≤ SegmentWords.count p app.width + _
  unfold SegmentWords.count CloseWords.count
  omega

/-- The segment close's spans: one an own column, `bitWords` of them `lane`s and the others
`field`s. -/
theorem spans_counts : (spans p app).length = (block p app).k ∧
    (spans p app).count .lane = CloseBlock.bitWords p ∧
    (spans p app).count .field = (block p app).k - CloseBlock.bitWords p := by
  have hm := CloseBlock.bitWords_le p
  have hk := memoryCount_le p app
  simp only [spans, CloseBlock.spansOf, List.length_append, List.length_replicate,
    List.count_append, List.count_replicate]
  refine ⟨by omega, by simp, by simp; omega⟩

/-- In every valid witness of the segment close block, each own column on a `lane` span is a bit:
a word of a slot of the initial or the final scan. -/
theorem spans_fit : (block p app).FitsSpans (spans p app) := by
  intro z ω hv j hj hs
  obtain ⟨i, hi, rfl⟩ := CloseBlock.spansOf_lane p hs
  have hm := CloseBlock.bitWords_le p
  have hc : 28 + i < SegmentWords.count p app.width := by
    unfold SegmentWords.count CloseWords.count
    omega
  have hold := (block_sound p app z ω hv).2.2.1
  rw [polyRows, hold_append, hold_append, CloseBlock.polyRows, hold_append, hold_append] at hold
  have bit := CloseBlock.bitWord_isBit p hold.1.1.1.1 hi
  have e : view p app ω (28 + i) = ω ⟨4 + (28 + i), by omega⟩ := by
    unfold view MemoryApp.wordOf
    rw [List.getD_eq_getElem _ _ (by simpa [words] using hc)]
    simp only [words, List.getElem_ofFn]
  rw [← e]
  rcases bit with h | h <;> rw [h] <;> decide

/-- The fit at v1 of the segment close block on its spans: its rows within `F'`'s room, its own
columns within `2^{ℓz}`, one span each, and the lanes of its `lane` spans, one each, and of its
`field` spans, 41 each, within `F'`'s room. -/
theorem v1LaneFits_spans {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) :
    V1LaneFits h8 (block p app) (spans p app) ↔ (block p app).rows.length ≤ 33460570 ∧
      97635 + (block p app).k ≤ 2 ^ ℓz ∧
      CloseBlock.bitWords p + 41 * ((block p app).k - CloseBlock.bitWords p) ≤ 29551438 := by
  obtain ⟨hl, hlane, hel⟩ := spans_counts p app
  rw [v1LaneFits_room, hl, hlane, hel]
  exact ⟨fun ⟨a, b, _, d⟩ => ⟨a, b, d⟩, fun ⟨a, b, d⟩ => ⟨a, b, rfl, d⟩⟩

/-- The segment close block on Starstream's Small geometry, with the free application of 47 state
words, takes 287,632 of v1's `2^19` ring elements on its spans with `F'`'s, and fits v1 from `2^21`
columns. -/
theorem small_fits :
    spanElements 64 41 v1LaneFirstColumn (spans Params.WasmSize.small.geometry RunBlock.smallApp) =
        287632 ∧
      ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz), 21 ≤ ℓz →
        V1LaneFits h8 (block Params.WasmSize.small.geometry RunBlock.smallApp)
          (spans Params.WasmSize.small.geometry RunBlock.smallApp) := by
  obtain ⟨-, hlane, hel⟩ := spans_counts Params.WasmSize.small.geometry RunBlock.smallApp
  rw [CloseBlock.small_bitWords] at hlane hel
  rw [small_sized.1] at hel
  refine ⟨?_, fun h8 h21 => ?_⟩
  · rw [spanElements, spanLanes, hlane, hel, v1LaneFirstColumn]
  · rw [v1LaneFits_spans, small_sized.1, small_sized.2, CloseBlock.small_bitWords]
    exact ⟨by norm_num, le_trans (by norm_num) (Nat.pow_le_pow_right (by norm_num) h21),
      by norm_num⟩

end SegmentClose

end ProtogaLattice.Exec.Memory.WholeRun
