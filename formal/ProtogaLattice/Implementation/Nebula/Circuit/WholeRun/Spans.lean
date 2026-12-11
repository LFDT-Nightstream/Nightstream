import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Joined
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Close
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Size
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.CloseSize
import ProtogaLattice.Proofs.FPrime.V1

/-!
# The spans of the whole-run step and close blocks

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R0. The spans
(`Exec.Span`) of DR-037's two blocks: a `lane` for each own column shown a bit in every valid
witness, and a `field` for every other own column. Rust reads them
from the emitter's metadata and attaches each block to `F'` on them.

* `opWord_isBit`: an operation slot's word of a full step's word vector is a bit wherever its
  operation rows hold.
* `RunBlock.spans`, `RunBlock.spans_fit`: the whole-run block's spans, a `lane` for each step's
  operation slots' words and timestamp bits, and each of those a bit in every valid witness.
  `RunBlock.joined_fitsSpans`: the joined block fits the whole-run block's spans and then the
  copies', when the copies' `lane` columns are small.
* `RunBlock.v1LaneFits_spans`, `RunBlock.v1LaneFits_joined`: the fit at v1 of the whole-run block
  and of the joined block on these spans, the form `V1LaneRunJoined` takes, from the bit words and
  the blocks' sizes.
* `CloseBlock.spans`, `CloseBlock.spans_fit`, `CloseBlock.v1LaneFits_spans`: the close block's
  spans, a `lane` for each word of both scans' slots, each a bit in every valid witness, and the
  close block's fit at v1 on them.
* `RunBlock.small_fits`, `CloseBlock.small_fits`: on Starstream's Small geometry with 47 state
  words, the step block of one step takes 144,464 of v1's `2^19` ring elements with `F'`'s and the
  close block 229,660; the close fits from `2^21` columns, and the step block joined to a copy of
  cells fits from `2^20` columns while the cells take at most 32,848,572 rows and 24,308,756 lanes.
* `RunBlock.extend`, `RunBlock.padCells_holds`: a block witness extended by zeros on the copies'
  columns, on which every valid block witness makes the joined block of the pad's row valid.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit
open Fin.CommRing

local notation "Q" => fieldModulus

/-! ### Bits of a full step's word vector -/

/-- Word `k` of operation slot `j` is a bit wherever the operation rows hold: a lane bit (row O1)
or a difference bit. -/
theorem opWord_isBit {p : Geometry} {a : AppShape} {v : ℕ → F}
    (rows : (StepWitness.ofWords p a v).OpRows) {j k : ℕ} (hj : j < p.bOps)
    (hk : k < Words.opWords p) : IsBit (v (Words.op p j k)) := by
  rw [← OpSlotBits.word_ofWords v j hk]
  have hl : ∀ x ∈ (OpSlotBits.ofWords p v j).lane, IsBit x := rows.opsBits ⟨j, hj⟩
  have hd : ∀ k, IsBit ((OpSlotBits.ofWords p v j).diff k) := rows.diffBits ⟨j, hj⟩
  unfold OpSlotBits.word
  have L := @List.mem_append_left F
  have R := @List.mem_append_right F
  have C := @List.mem_cons_of_mem F
  split_ifs
  · exact hl _ (L _ (L _ (L _ (L _ (List.mem_cons_self ..)))))
  · exact hl _ (L _ (L _ (L _ (L _ (C _ (List.mem_cons_self ..))))))
  · exact hl _ (L _ (L _ (L _ (L _ (C _ (C _ (List.mem_cons_self ..)))))))
  · exact hl _ (L _ (L _ (L _ (R _ (List.mem_ofFn.mpr ⟨_, rfl⟩)))))
  · exact hl _ (L _ (L _ (R _ (List.mem_ofFn.mpr ⟨_, rfl⟩))))
  · exact hl _ (L _ (R _ (List.mem_ofFn.mpr ⟨_, rfl⟩)))
  · exact hl _ (R _ (List.mem_ofFn.mpr ⟨_, rfl⟩))
  · exact hd _
  · exact Or.inl rfl

/-! ### The whole-run block's spans -/

namespace RunBlock

variable (p : Geometry) (app : PortApp p) (n : ℕ)

/-- The bit words of a step: every operation slot's words, then the timestamp bits. -/
def bitWords : ℕ := p.bOps * Words.opWords p + p.wTs

/-- The spans of a step's memory words past its two carries: a `field` for each word before the
first operation slot, a `lane` for each bit word, and a `field` for each later memory word. -/
def stepSpans : List Span :=
  List.replicate (RunWords.op p 0 0 - 46) .field ++ List.replicate (bitWords p) .lane ++
    List.replicate (RunWords.memoryCount p - RunWords.op p 0 0 - bitWords p) .field

/-- The spans of `k` own columns of a block of `n` steps from the first witness word: a `field`
for each carry word, each step's memory words past its carries as `stepSpans`, and a `field` for
every later column. -/
def spansOf (k : ℕ) : List Span :=
  List.replicate (23 * (n + 1)) .field ++ (List.replicate n (stepSpans p)).flatten ++
    List.replicate (k - 23 * (n + 1) - n * (RunWords.memoryCount p - 46)) .field

/-- The whole-run block's spans. -/
def spans : List Span := spansOf p n (block p app n).k

/-- The bit words start at word 63, the first operation slot's, and end within the memory words;
a step's spans have one span each of those words past the carries, a `lane` each bit word. -/
theorem bitWords_le :
    RunWords.op p 0 0 = 63 ∧ RunWords.op p 0 0 + bitWords p ≤ RunWords.memoryCount p ∧
    (stepSpans p).length = RunWords.memoryCount p - 46 ∧ (stepSpans p).count .lane = bitWords p ∧
    (stepSpans p).count .field = RunWords.memoryCount p - 46 - bitWords p := by
  have e63 : RunWords.op p 0 0 = 63 := by simp [RunWords.op]
  have hm : RunWords.op p 0 0 + bitWords p ≤ RunWords.memoryCount p := by
    have := RunWords.run_offsets p
    rw [e63]
    unfold bitWords
    omega
  simp only [stepSpans, List.length_append, List.length_replicate, List.count_append,
    List.count_replicate]
  refine ⟨e63, hm, by omega, by simp, by simp; omega⟩

/-- A block's words hold every carry and every step's memory words past its carries. -/
theorem chainCount_ge : 23 * (n + 1) + n * (RunWords.memoryCount p - 46) ≤ wordCount p app n := by
  have := RunWords.memoryCount_ge p
  have hc : RunWords.count p app.toAppShape =
      RunWords.memoryCount p + 2 * app.toAppShape.width + app.toAppShape.aux := rfl
  cases n with
  | zero => simp only [wordCount, RunWords.chainCount, Nat.zero_sub, Nat.zero_mul]; omega
  | succ m =>
    obtain ⟨-, -, -, -, h5⟩ :=
      RunWords.chained_le p app.toAppShape (n := m + 1) (k := 0) (Nat.zero_le _)
    simp only [wordCount, RunWords.chainCount]
    rw [h5]
    simp only [Nat.add_sub_cancel]
    rw [show (RunWords.memoryCount p - 46) * m = m * (RunWords.memoryCount p - 46) from
      Nat.mul_comm _ _, Nat.add_mul, Nat.one_mul]
    omega

/-- The whole-run block's spans: one an own column, `n · bitWords` of them `lane`s and the others
`field`s. -/
theorem spans_counts : (spans p app n).length = (block p app n).k ∧
    (spans p app n).count .lane = n * bitWords p ∧
    (spans p app n).count .field = (block p app n).k - n * bitWords p := by
  obtain ⟨e63, hm, hl, hlane, hel⟩ := bitWords_le p
  have hk : 23 * (n + 1) + n * (RunWords.memoryCount p - 46) ≤ (block p app n).k :=
    le_trans (chainCount_ge p app n) (Nat.le_add_right _ _)
  have hsplit : n * (RunWords.memoryCount p - 46 - bitWords p) + n * bitWords p =
      n * (RunWords.memoryCount p - 46) := by
    rw [← Nat.mul_add]; congr 1; omega
  have hle : n * bitWords p ≤ n * (RunWords.memoryCount p - 46) := Nat.mul_le_mul_left _ (by omega)
  simp only [spans, spansOf, List.length_append, List.length_replicate, List.count_append,
    List.count_replicate, List.length_flatten, List.count_flatten, List.map_replicate,
    List.sum_replicate, smul_eq_mul, hl, hlane, hel]
  refine ⟨by omega, by simp, by simp; omega⟩

/-- A `lane` span of a block's spans is a step's bit word. -/
theorem spansOf_lane {k j : ℕ} (h : (spansOf p n k)[j]? = some .lane) :
    ∃ s < n, ∃ i < bitWords p, j = 23 * (n + 1) + s * (RunWords.memoryCount p - 46) + 17 + i := by
  obtain ⟨e63, hm, hl, -, -⟩ := bitWords_le p
  unfold spansOf at h
  rw [List.append_assoc] at h
  by_cases h1 : j < 23 * (n + 1)
  · rw [List.getElem?_append_left (by simpa using h1), List.getElem?_replicate, ite_eq_left h1] at h
    cases h
  rw [List.getElem?_append_right (by simp; omega), List.length_replicate] at h
  by_cases h2 : j - 23 * (n + 1) < ((List.replicate n (stepSpans p)).flatten).length
  · rw [List.getElem?_append_left h2] at h
    obtain ⟨s, hs, i, hi, heq, hx⟩ := MemoryApp.getElem?_flatten_replicate (stepSpans p) h
    rw [hl] at heq hi
    unfold stepSpans at hx
    rw [e63, List.append_assoc] at hx
    by_cases i1 : i < 63 - 46
    · rw [List.getElem?_append_left (by simpa using i1), List.getElem?_replicate,
        ite_eq_left i1] at hx
      cases hx
    rw [List.getElem?_append_right (by simp; omega), List.length_replicate] at hx
    by_cases i2 : i - (63 - 46) < bitWords p
    · exact ⟨s, hs, i - 17, by omega, by omega⟩
    · rw [List.getElem?_append_right (by simp; omega), List.length_replicate,
        List.getElem?_replicate] at hx
      split_ifs at hx
      cases hx
  · rw [List.getElem?_append_right (by omega), List.getElem?_replicate] at h
    split_ifs at h
    cases h

/-- Segment word `Words.tsBits p k` is the step's timestamp bit `k`. -/
theorem pull_tsBits (a : AppShape) {k : ℕ} (hk : k < p.wTs) :
    RunWords.pull p a (Words.tsBits p k) = RunWords.tsBits p k := by
  have := RunWords.full_offsets p
  have := RunWords.run_offsets p
  have e : Words.tsBits p k = Words.tsBits p 0 + k := by simp only [Words.tsBits]; omega
  have e' : RunWords.tsBits p k = RunWords.tsBits p 0 + k := by simp only [RunWords.tsBits]; omega
  rw [e, e']
  simp (disch := omega) only [RunWords.pull, ite_eq_left, ite_eq_right]
  omega

/-- Bit word `i` of a step, word `63 + i`, is a bit wherever the step's operation rows hold on its
decoded witness. -/
theorem bitWord_isBit {i : ℕ} (hi : i < bitWords p) (ws : List F)
    (rows : (RunApp.decode p app ws).OpRows) :
    IsBit (MemoryApp.wordOf ws (RunWords.op p 0 0 + i)) := by
  have e63 : RunWords.op p 0 0 = 63 := by simp [RunWords.op]
  have hpos := Words.opWords_pos (p := p)
  unfold bitWords at hi
  rw [e63]
  by_cases r1 : i < p.bOps * Words.opWords p
  · have hj : i / Words.opWords p < p.bOps := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; omega)
    have hk : i % Words.opWords p < Words.opWords p := Nat.mod_lt _ hpos
    have bit := opWord_isBit rows hj hk
    have e : RunWords.pull p app.toAppShape
        (Words.op p (i / Words.opWords p) (i % Words.opWords p)) = 63 + i := by
      rw [RunWords.pull_op p _ hj hk]
      unfold RunWords.op
      have := Nat.div_add_mod' i (Words.opWords p)
      omega
    rwa [show RunApp.view p app ws (Words.op p (i / Words.opWords p) (i % Words.opWords p)) =
      MemoryApp.wordOf ws (63 + i) by rw [RunApp.view, Function.comp_apply, e]] at bit
  · have hk : i - p.bOps * Words.opWords p < p.wTs := by omega
    have bit : IsBit (RunApp.view p app ws (Words.tsBits p (i - p.bOps * Words.opWords p))) :=
      rows.tsBits ⟨_, hk⟩
    have e : RunWords.pull p app.toAppShape (Words.tsBits p (i - p.bOps * Words.opWords p)) =
        63 + i := by
      rw [pull_tsBits p _ hk]
      unfold RunWords.tsBits
      omega
    rwa [show RunApp.view p app ws (Words.tsBits p (i - p.bOps * Words.opWords p)) =
      MemoryApp.wordOf ws (63 + i) by rw [RunApp.view, Function.comp_apply, e]] at bit

/-- In every valid witness of the whole-run block, each own column on a `lane` span is a bit: a
step's operation slot word or timestamp bit. -/
theorem spans_fit : (block p app n).FitsSpans (spans p app n) := by
  intro z ω hv j hj hs
  obtain ⟨s, hs', i, hi, rfl⟩ := spansOf_lane p n hs
  obtain ⟨e63, hm, -, -, -⟩ := bitWords_le p
  rw [e63] at hm
  have hw : 63 + i < RunWords.count p app.toAppShape := by simp only [RunWords.count]; omega
  have hchain : RunWords.chained p app.toAppShape n s (63 + i) =
      23 * (n + 1) + s * (RunWords.memoryCount p - 46) + 17 + i := by
    unfold RunWords.chained
    rw [ite_eq_right (show ¬ 63 + i < 46 by omega),
      ite_eq_left (show 63 + i < RunWords.memoryCount p by omega)]
    rw [Nat.mul_comm (RunWords.memoryCount p - 46) s]
    omega
  have hg : RunWords.chained p app.toAppShape n s (63 + i) < wordCount p app n :=
    RunWords.chained_lt p app.toAppShape (by omega) hw
  have e : ω ⟨4 + (23 * (n + 1) + s * (RunWords.memoryCount p - 46) + 17 + i), by omega⟩ =
      MemoryApp.wordOf (stepWords p app n ω s) (63 + i) := by
    rw [wordOf_stepOf _ _ _ _ _ hw, hchain, List.getD_eq_getElem _ _ (by rw [words_length]; omega)]
    simp only [words, List.getElem_ofFn]
  rw [e]
  have bit := bitWord_isBit p app hi (stepWords p app n ω s)
    ((block_sound p app n z ω hv).1 s hs').1.toRunPolyRows.toOpRows
  rw [e63] at bit
  rcases bit with h | h <;> rw [h] <;> decide

def extend (C : CellBlock Q) (ω : Fin (4 + (block p app n).k) → F) :
    Fin (4 + (joined p app n C).k) → F :=
  fun i => if h : i.val < 4 + (block p app n).k then ω ⟨i.val, h⟩ else 0

/-- With a slot, the pad's row holds on every valid whole-run block witness extended by zeros. -/
theorem padCells_holds (h : 0 < p.bOps) (z : Fin 4 → F) (ω : Fin (4 + (block p app n).k) → F)
    (hv : (block p app n).valid z ω) :
    (joined p app n (MemoryApp.padCells p)).valid z (extend p app n (MemoryApp.padCells p) ω) := by
  have mp : memoryPart p app n (MemoryApp.padCells p) (extend p app n (MemoryApp.padCells p) ω) =
      ω := by
    funext i
    show (if h : i.val < 4 + (block p app n).k then ω ⟨i.val, h⟩ else 0) = ω i
    rw [dite_eq_left i.isLt]
  have rowsC : ∀ l, ∀ t ∈ (MemoryApp.padCells p).mats l, t.1 < (MemoryApp.padCells p).used :=
    fun l t ht => (MemoryApp.padCells_reads p app h l t ht).1
  refine (joined_valid_iff p app n (MemoryApp.padCells p) z _).mpr ⟨by rw [mp]; exact hv,
    (MemoryApp.copiesBy_holds _ (MemoryApp.padCells p) rowsC _ n).1.mpr fun k hk r hr => ?_⟩
  have r0 : r = 0 := by simpa [MemoryApp.padCells] using hr
  subst r0
  have hpos := Words.opWords_pos (p := p)
  have hpull := RunWords.pull_op p app.toAppShape h hpos
  have e63 : RunWords.op p 0 0 = 63 := by simp [RunWords.op]
  have hb : 0 < bitWords p := by
    unfold bitWords
    have := Nat.mul_pos h hpos
    omega
  have hw : RunWords.op p 0 0 < RunWords.count p app.toAppShape := by
    have := (bitWords_le p).2.1
    simp only [RunWords.count]
    omega
  have hg : RunWords.chained p app.toAppShape n k (RunWords.op p 0 0) < wordCount p app n :=
    RunWords.chained_lt p app.toAppShape (show k ≤ n - 1 by omega) hw
  have hwk : wordCount p app n ≤ (block p app n).k := Nat.le_add_right _ _
  have hop : Words.op p 0 0 < Words.count p app.toAppShape := by
    have reads := MemoryApp.padCells_reads p app h 0 (0, 9 + Words.op p 0 0, 1)
      (by simp [MemoryApp.padCells])
    dsimp only at reads
    rw [Nat.add_sub_cancel_left] at reads
    rcases reads.2 with h0 | ⟨-, hsome⟩ | ⟨hlo, hhi⟩
    · omega
    · obtain ⟨m, hm⟩ := Option.isSome_iff_exists.mp hsome
      exact (MemoryApp.viewVar_spec p app hm).1
    · have : (MemoryApp.padCells p).k = 0 := rfl
      omega
  have bit := bitWord_isBit p app (i := 0) hb
    (stepWords p app n ω k) ((block_sound p app n z ω hv).1 k hk).1.toRunPolyRows.toOpRows
  rw [Nat.add_zero] at bit
  have e : (joined p app n (MemoryApp.padCells p)).env z (extend p app n (MemoryApp.padCells p) ω)
      (cellPlace p app n (MemoryApp.padCells p) k (9 + Words.op p 0 0)) =
      MemoryApp.wordOf (stepWords p app n ω k) (RunWords.op p 0 0) := by
    rw [cellPlace, ite_eq_right (show ¬ 9 + Words.op p 0 0 < 9 by omega),
      ite_eq_left (show 9 + Words.op p 0 0 < 9 + Words.count p app.toAppShape by omega),
      Nat.add_sub_cancel_left, hpull]
    have e1 := (joined p app n (MemoryApp.padCells p)).env_witness z
      (extend p app n (MemoryApp.padCells p) ω)
      ⟨4 + RunWords.chained p app.toAppShape n k (RunWords.op p 0 0), by
        show _ < 4 + ((block p app n).k + _); omega⟩
    rw [show 1 + 4 + (4 + RunWords.chained p app.toAppShape n k (RunWords.op p 0 0)) =
      9 + RunWords.chained p app.toAppShape n k (RunWords.op p 0 0) by omega] at e1
    rw [e1]
    show (if h : 4 + RunWords.chained p app.toAppShape n k (RunWords.op p 0 0) <
        4 + (block p app n).k then
      ω ⟨4 + RunWords.chained p app.toAppShape n k (RunWords.op p 0 0), h⟩ else 0) = _
    rw [dite_eq_left (by omega), wordOf_stepOf _ _ _ _ _ hw,
      List.getD_eq_getElem _ _ (by rw [words_length]; exact hg)]
    simp only [words, List.getElem_ofFn]
  have r1 : ∀ (E : Circuit.Env Q) (l : Fin 4), l ≠ 3 →
      (MemoryApp.padCells p).rowValue l 0 E = E (9 + Words.op p 0 0) := by
    intro E l hl
    simp [CellBlock.rowValue, MemoryApp.padCells, hl]
  have r3 : ∀ E : Circuit.Env Q, (MemoryApp.padCells p).rowValue 3 0 E = 0 := by
    intro E
    simp [CellBlock.rowValue, MemoryApp.padCells]
  rw [r1 _ 0 (by decide), r1 _ 1 (by decide), r1 _ 2 (by decide), r3, e]
  rcases bit with b | b <;> rw [b] <;> decide

/-- The joined block fits the whole-run block's spans, then the copies', when in every valid
joined witness each of the copies' own columns on a `lane` span is `−1`, `0` or `1`. -/
theorem joined_fitsSpans (C : CellBlock Q) (appSpans : List Span)
    (hA : ∀ z ω, (joined p app n C).valid z ω → ∀ j (hj : j < (copies p app n C).k),
      appSpans[j]? = some .lane →
      |centre (ω ⟨4 + (block p app n).k + j, by
        show _ < 4 + ((block p app n).k + _); omega⟩)| ≤ 1) :
    (joined p app n C).FitsSpans (spans p app n ++ appSpans) := by
  intro z ω hv j hj hs
  have hl := (spans_counts p app n).1
  by_cases hm : j < (block p app n).k
  · rw [List.getElem?_append_left (show j < (spans p app n).length by omega)] at hs
    exact spans_fit p app n z _ ((joined_valid_iff p app n C z ω).mp hv).1 j hm hs
  · change j < (block p app n).k + (copies p app n C).k at hj
    rw [List.getElem?_append_right (show (spans p app n).length ≤ j by omega), hl] at hs
    have := hA z ω hv (j - (block p app n).k) (by omega) hs
    have e : (⟨4 + j, by show 4 + j < 4 + ((block p app n).k + _); omega⟩ :
        Fin (4 + (joined p app n C).k)) =
        ⟨4 + (block p app n).k + (j - (block p app n).k), by
          show _ < 4 + ((block p app n).k + _); omega⟩ :=
      Fin.ext (show 4 + j = 4 + (block p app n).k + (j - (block p app n).k) by omega)
    rw [e]
    exact this

/-- The `n` copies of the cells take `n` times their own columns and used rows. -/
theorem copies_sizes (C : CellBlock Q) :
    (copies p app n C).k = n * C.k ∧ (copies p app n C).used = n * C.used :=
  MemoryApp.copiesBy_sizes (cellPlace p app n C) C n

/-- The fit at v1 of the whole-run block on its spans: its rows within `F'`'s room, its own
columns within `2^{ℓz}`, one span each, and the lanes of its `lane` spans, one each, and of its
`field` spans, 41 each, within `F'`'s room. -/
theorem v1LaneFits_spans {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) :
    V1LaneFits h8 (block p app n) (spans p app n) ↔ (block p app n).rows.length ≤ 33460570 ∧
      97635 + (block p app n).k ≤ 2 ^ ℓz ∧
      n * bitWords p + 41 * ((block p app n).k - n * bitWords p) ≤ 29551438 := by
  obtain ⟨hl, hlane, hel⟩ := spans_counts p app n
  rw [v1LaneFits_room, hl, hlane, hel]
  exact ⟨fun ⟨a, b, _, d⟩ => ⟨a, b, d⟩, fun ⟨a, b, d⟩ => ⟨a, b, rfl, d⟩⟩

/-- The fit at v1 of the joined block on the whole-run block's spans and then the copies': the
rows of the block and the copies within `F'`'s room, their own columns within `2^{ℓz}`, one span
each, and the lanes of the `lane` spans, one each, and of the `field` spans, 41 each, within
`F'`'s room. -/
theorem v1LaneFits_joined {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (C : CellBlock Q) (appSpans : List Span) :
    V1LaneFits h8 (joined p app n C) (spans p app n ++ appSpans) ↔
      (block p app n).rows.length + n * C.used ≤ 33460570 ∧
      97635 + (block p app n).k + n * C.k ≤ 2 ^ ℓz ∧ appSpans.length = n * C.k ∧
      n * bitWords p + appSpans.count .lane +
        41 * ((block p app n).k - n * bitWords p + appSpans.count .field) ≤ 29551438 := by
  obtain ⟨hl, hlane, hel⟩ := spans_counts p app n
  obtain ⟨hck, hcu⟩ := copies_sizes p app n C
  have hrows : (joined p app n C).rows.length = (block p app n).rows.length + n * C.used := by
    simp [joined, Block.ofCells, hcu]
  have hk : (joined p app n C).k = (block p app n).k + n * C.k := by
    show (block p app n).k + (copies p app n C).k = _
    rw [hck]
  rw [v1LaneFits_room, hrows, hk, List.length_append, List.count_append, List.count_append, hl,
    hlane, hel]
  constructor
  · rintro ⟨a, b, c, d⟩
    exact ⟨a, by omega, by omega, by omega⟩
  · rintro ⟨a, b, c, d⟩
    exact ⟨a, by omega, by omega, by omega⟩

end RunBlock

/-! ### The close block's spans -/

namespace CloseBlock

variable (p : Geometry) (app : PortApp p)

/-- The bit words of the close: every word of both scans' slots. -/
def bitWords : ℕ := 2 * (CloseWords.slots p * p.scanWidth)

/-- The spans of `k` own columns of the close block: a `field` for each carry word, a `lane` for
each bit word, and a `field` for every later column. -/
def spansOf (k : ℕ) : List Span :=
  List.replicate 23 .field ++ List.replicate (bitWords p) .lane ++
    List.replicate (k - 23 - bitWords p) .field

/-- The close block's spans. -/
def spans : List Span := spansOf p (block p app).k

/-- The bit words follow the carry and end within the memory words. -/
theorem bitWords_le : 23 + bitWords p ≤ CloseWords.memoryCount p := by
  unfold bitWords CloseWords.memoryCount CloseWords.seen
  rw [Nat.mul_assoc 2]
  omega

/-- The close block's spans: one an own column, `bitWords` of them `lane`s and the others
`field`s. -/
theorem spans_counts : (spans p app).length = (block p app).k ∧
    (spans p app).count .lane = bitWords p ∧
    (spans p app).count .field = (block p app).k - bitWords p := by
  have hm := bitWords_le p
  have hk : CloseWords.memoryCount p ≤ (block p app).k := by
    show CloseWords.memoryCount p ≤ CloseWords.count p app.width + _
    unfold CloseWords.count
    omega
  simp only [spans, spansOf, List.length_append, List.length_replicate, List.count_append,
    List.count_replicate]
  refine ⟨by omega, by simp, by simp; omega⟩

/-- A `lane` span of the close's spans is a bit word. -/
theorem spansOf_lane {k j : ℕ} (h : (spansOf p k)[j]? = some .lane) :
    ∃ i < bitWords p, j = 23 + i := by
  unfold spansOf at h
  rw [List.append_assoc] at h
  by_cases h1 : j < 23
  · rw [List.getElem?_append_left (by simpa using h1), List.getElem?_replicate, ite_eq_left h1] at h
    cases h
  rw [List.getElem?_append_right (by simp; omega), List.length_replicate] at h
  by_cases h2 : j - 23 < bitWords p
  · exact ⟨j - 23, h2, by omega⟩
  · rw [List.getElem?_append_right (by simp; omega), List.length_replicate,
      List.getElem?_replicate] at h
    split_ifs at h
    cases h

/-- Bit word `i` of the close, word `23 + i`, is a word of slot `g` of scan `s`, a bit wherever
row S1 holds. -/
theorem bitWord_isBit {v : ℕ → F} (hold : ConstraintsHold v (bitRows p)) {i : ℕ}
    (hi : i < bitWords p) : IsBit (v (23 + i)) := by
  have hw : 0 < p.scanWidth := by simp [Geometry.scanWidth]
  have scanMem : ∀ base t, t < p.scanWidth →
      v (base + t) ∈ (ScanSlotBits.ofWords p v base).lane := by
    intro base t ht
    simp only [ScanSlotBits.lane, ScanSlotBits.ofWords, Words.scanValue, Words.scanStamp,
      List.mem_append, List.mem_ofFn]
    by_cases h32 : t < 32
    · exact Or.inl ⟨⟨t, h32⟩, rfl⟩
    · refine Or.inr ⟨⟨t - 32, by simp only [Geometry.scanWidth] at ht; omega⟩, ?_⟩
      show v (base + (32 + (t - 32))) = v (base + t)
      congr 1
      omega
  unfold bitWords at hi
  have hm : i / p.scanWidth < 2 * CloseWords.slots p :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm p.scanWidth, Nat.mul_assoc]; exact hi)
  have hslots : 0 < CloseWords.slots p := Nat.pos_of_ne_zero fun h => by simp [h] at hm
  have hs : i / p.scanWidth / CloseWords.slots p < 2 :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hm)
  have hg : i / p.scanWidth % CloseWords.slots p < CloseWords.slots p := Nat.mod_lt _ hslots
  have e : CloseWords.slot p (i / p.scanWidth / CloseWords.slots p)
      (i / p.scanWidth % CloseWords.slots p) + i % p.scanWidth = 23 + i := by
    unfold CloseWords.slot
    rw [Nat.div_add_mod' (i / p.scanWidth) (CloseWords.slots p)]
    have := Nat.div_add_mod' i p.scanWidth
    omega
  have bit := bits_of_rows p hold hs hg _ (scanMem _ _ (Nat.mod_lt i hw))
  rwa [e] at bit

/-- In every valid witness of the close block, each own column on a `lane` span is a bit: a word
of a slot of the initial or the final scan. -/
theorem spans_fit : (block p app).FitsSpans (spans p app) := by
  intro z ω hv j hj hs
  obtain ⟨i, hi, rfl⟩ := spansOf_lane p hs
  have hm := bitWords_le p
  have hc : 23 + i < CloseWords.count p app.width := by unfold CloseWords.count; omega
  have hold := (block_sound p app z ω hv).2.2.1
  rw [polyRows, hold_append, hold_append] at hold
  have bit := bitWord_isBit p hold.1.1 hi
  have e : view p app ω (23 + i) = ω ⟨4 + (23 + i), by omega⟩ := by
    unfold view MemoryApp.wordOf
    rw [List.getD_eq_getElem _ _ (by simpa [words] using hc)]
    simp only [words, List.getElem_ofFn]
  rw [← e]
  rcases bit with h | h <;> rw [h] <;> decide

/-- The fit at v1 of the close block on its spans: its rows within `F'`'s room, its own columns
within `2^{ℓz}`, one span each, and the lanes of its `lane` spans, one each, and of its `field`
spans, 41 each, within `F'`'s room. -/
theorem v1LaneFits_spans {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) :
    V1LaneFits h8 (block p app) (spans p app) ↔ (block p app).rows.length ≤ 33460570 ∧
      97635 + (block p app).k ≤ 2 ^ ℓz ∧
      bitWords p + 41 * ((block p app).k - bitWords p) ≤ 29551438 := by
  obtain ⟨hl, hlane, hel⟩ := spans_counts p app
  rw [v1LaneFits_room, hl, hlane, hel]
  exact ⟨fun ⟨a, b, _, d⟩ => ⟨a, b, d⟩, fun ⟨a, b, d⟩ => ⟨a, b, rfl, d⟩⟩

/-- The close's bit words on Small: two scans of 9,216 slots of 49 words. -/
theorem small_bitWords : bitWords Params.WasmSize.small.geometry = 903168 := by decide +kernel

/-- The close block on Starstream's Small geometry, with the free application of 47 state words,
takes 229,660 of v1's `2^19` ring elements on its spans with `F'`'s, and fits v1 from `2^21`
columns. -/
theorem small_fits :
    spanElements 64 41 v1LaneFirstColumn (spans Params.WasmSize.small.geometry RunBlock.smallApp) =
        229660 ∧
      ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz), 21 ≤ ℓz →
        V1LaneFits h8 (block Params.WasmSize.small.geometry RunBlock.smallApp)
          (spans Params.WasmSize.small.geometry RunBlock.smallApp) := by
  obtain ⟨-, hlane, hel⟩ := spans_counts Params.WasmSize.small.geometry RunBlock.smallApp
  rw [small_bitWords] at hlane hel
  rw [small_sized.1] at hel
  refine ⟨?_, fun h8 h21 => ?_⟩
  · rw [spanElements, spanLanes, hlane, hel, v1LaneFirstColumn]
  · rw [v1LaneFits_spans, small_sized.1, small_sized.2, small_bitWords]
    exact ⟨by norm_num, le_trans (by norm_num) (Nat.pow_le_pow_right (by norm_num) h21),
      by norm_num⟩

end CloseBlock

namespace RunBlock

/-- A step's bit words on Small: 4,096 operation slots of 114 words and 17 timestamp bits. -/
theorem small_bitWords : bitWords Params.WasmSize.small.geometry = 466961 := by decide +kernel

/-- The whole-run block of one step on Starstream's Small geometry, with the free application of
47 state words, takes 144,464 of v1's `2^19` ring elements on its spans with `F'`'s and fits v1
from `2^20` columns; joined to a copy of cells it fits v1 while the cells take at most 32,848,572
rows, `2^{ℓz} − 681,077` own columns, one span each, and 24,308,756 lanes. -/
theorem small_fits :
    spanElements 64 41 v1LaneFirstColumn (spans Params.WasmSize.small.geometry smallApp 1) =
        144464 ∧
      ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz), 20 ≤ ℓz →
        V1LaneFits h8 (block Params.WasmSize.small.geometry smallApp 1)
            (spans Params.WasmSize.small.geometry smallApp 1) ∧
          ∀ (C : CellBlock Q) (appSpans : List Span), C.used ≤ 32848572 →
            681077 + C.k ≤ 2 ^ ℓz → appSpans.length = C.k →
            appSpans.count .lane + 41 * appSpans.count .field ≤ 24308756 →
            V1LaneFits h8 (joined Params.WasmSize.small.geometry smallApp 1 C)
              (spans Params.WasmSize.small.geometry smallApp 1 ++ appSpans) := by
  obtain ⟨-, hlane, hel⟩ := spans_counts Params.WasmSize.small.geometry smallApp 1
  rw [small_bitWords] at hlane hel
  rw [small_sized.1] at hel
  refine ⟨?_, fun h8 h20 => ⟨?_, fun C appSpans hu hk hs hc => ?_⟩⟩
  · rw [spanElements, spanLanes, hlane, hel, v1LaneFirstColumn]
  · rw [v1LaneFits_spans, small_sized.1, small_sized.2, small_bitWords]
    exact ⟨by norm_num, le_trans (by norm_num) (Nat.pow_le_pow_right (by norm_num) h20),
      by norm_num⟩
  · rw [v1LaneFits_joined, small_sized.1, small_sized.2, small_bitWords]
    exact ⟨by omega, by omega, by omega, by omega⟩

end RunBlock

end ProtogaLattice.Exec.Memory.WholeRun
