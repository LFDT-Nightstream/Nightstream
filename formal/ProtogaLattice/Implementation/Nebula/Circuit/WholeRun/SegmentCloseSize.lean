import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.SegmentClose
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.CloseSize

/-!
# The segment close's size

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A, item 5. The segment close
block's columns and rows, check by check, with DR-037's counts (`CloseSize.lean`): the words, the
input and output state digests', each chunk's two links' and its handoff link's, and the compiled
rows'. The opening rows and the step-count rows are linear or `x · y + z`, so they take no column.

* `SegmentClose.block_sized`: the block's own columns and rows (`SegmentClose.checkColumns`,
  `SegmentClose.checkRows`).
* `SegmentClose.handoffSize_eq`, `SegmentClose.nextSize_eq`: the handoff link's and the output
  state digest's columns.
* `SegmentClose.polySize_eq`, `SegmentClose.polyRows_length`: the compiled rows' columns and count.
* `SegmentClose.small_sized`: the segment close on Starstream's Small geometry with
  `RunBlock.smallApp`.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit FormalCircuit

local notation "Q" => fieldModulus

namespace SegmentClose

variable (p : Geometry) (app : PortApp p)

/-- The columns of one chunk's handoff link: the tag, the index and the previous digest, and the
chunk's handoff lane bits packed `63` to a word. -/
def handoffSize : ℕ :=
  150 * chunkCount [(textWords (chainTag .mem)).length, 5, (p.bScan * p.scanWidth + 62) / 63]

/-- The columns of the compiled polynomial rows. -/
def polySize : ℕ := ((polyRows p app).map zeroCols).sum

/-- The columns of the checks: the input and output state digests', each chunk's two links' and
handoff link's, and the compiled rows'. -/
def checkColumns : ℕ :=
  CloseBlock.digestSize (CloseBlock.stateBlocks p app) + CloseBlock.digestSize (nextBlocks p app) +
    p.n * (2 * CloseBlock.linkSize p + handoffSize p) + polySize p app

/-- The rows of the checks: one more row per assert. -/
def checkRows : ℕ :=
  CloseBlock.digestSize (CloseBlock.stateBlocks p app) + 4 +
    (CloseBlock.digestSize (nextBlocks p app) + 4) +
    p.n * (2 * (CloseBlock.linkSize p + 4) + (handoffSize p + 4)) +
    (polySize p app + (polyRows p app).length)

/-! ### Each check's columns -/

theorem linear_handoffAfter (k : ℕ) (i : Fin 4) : linear (handoffAfter p app k i) = true := by
  unfold handoffAfter
  split <;> rfl

theorem handoffLanes_length (k : ℕ) : (handoffLanes p k).length = p.bScan * p.scanWidth := by
  simp [handoffLanes, handoffLane, List.length_flatten, List.map_ofFn, Function.comp_def,
    Geometry.scanWidth]
  exact Or.inl (by omega)

theorem products_handoffLanes (k : ℕ) : ∀ x ∈ handoffLanes p k, products x = 0 := by
  intro x hx
  obtain ⟨y, hy, hxy⟩ := List.mem_flatten.mp hx
  obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hy
  rcases List.mem_append.mp hxy with h | h
  · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp h
    rfl
  · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp h
    rfl

theorem handoffSize_eq (k : ℕ) :
    blockProducts (handoffBlocks p app k) +
        150 * chunkCount ((handoffBlocks p app k).map List.length) = handoffSize p := by
  rw [Shape.blockProducts_zero, Nat.zero_add]
  · simp [handoffSize, handoffBlocks, MemoryApp.textE, Shape.pack_length, handoffLanes_length]
  · intro b hb e he
    simp only [handoffBlocks, List.mem_cons, List.not_mem_nil, or_false] at hb
    rcases hb with rfl | rfl | rfl
    · obtain ⟨x, -, rfl⟩ := List.mem_map.mp he
      rfl
    · rcases List.mem_cons.mp he with rfl | he
      · rfl
      · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp he
        unfold handoffAfter
        split <;> rfl
    · exact Shape.products_pack _ (products_handoffLanes p k) e he

theorem nextSize_eq :
    CloseBlock.digestSize (nextBlocks p app) =
      150 * chunkCount [(textWords runTag).length, app.width, 28] := by
  rw [CloseBlock.digestSize, Shape.blockProducts_zero, Nat.zero_add]
  · simp [nextBlocks, nextCarry, MemoryApp.textE, MemoryApp.wordsE]
  · intro b hb e he
    simp only [nextBlocks, List.mem_cons, List.not_mem_nil, or_false] at hb
    rcases hb with rfl | rfl | rfl
    · obtain ⟨x, -, rfl⟩ := List.mem_map.mp he
      rfl
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp he
      rfl
    · simp only [nextCarry, List.mem_append, List.mem_cons, List.mem_ofFn, List.not_mem_nil,
        or_false] at he
      have after : ∀ i, products (handoffAfter p app p.n i) = 0 := fun i => by
        unfold handoffAfter
        split <;> rfl
      rcases he with (((((h | h | h | h | h | h | h | h | h | h | h) | ⟨i, rfl⟩) | ⟨i, rfl⟩) |
        ⟨i, rfl⟩) | h) | ⟨i, rfl⟩ <;> first | exact after _ | (subst h; rfl) | rfl

/-! ### The compiled rows -/

theorem bilinear_openingRows : ∀ e ∈ openingRows p, Shape.Bilinear e := by
  intro e he
  obtain ⟨i, -, rfl⟩ := List.mem_map.mp he
  exact Shape.bilinear_of_linear (Shape.linear_sub (CloseBlock.linear_seenAfter p _ _ _) rfl)

theorem bilinear_countRows : ∀ e ∈ countRows p app, Shape.Bilinear e := by
  intro e he
  rcases List.mem_append.mp he with bits | sums
  · obtain ⟨x, hx, rfl⟩ := List.mem_map.mp bits
    refine Shape.bilinear_bitRow ?_
    rcases List.mem_append.mp hx with h | h <;>
    · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp h
      rfl
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at sums
    rcases sums with rfl | rfl
    · exact Shape.bilinear_of_linear
        (Shape.linear_sub (Shape.linear_sub rfl rfl) (Shape.linear_bitsOf _))
    · exact Shape.bilinear_of_linear
        (Shape.linear_sub (Shape.linear_sub rfl rfl) (Shape.linear_bitsOf _))

/-- The segment close's rows take DR-037's close rows' columns and no more, on a geometry with a
scan slot. -/
theorem polySize_eq (slots : CloseWords.slots p ≠ 0) : polySize p app = 6 := by
  rw [polySize, polyRows, List.map_append, List.sum_append, List.map_append, List.sum_append,
    Shape.sum_zeroCols (bilinear_openingRows p), Shape.sum_zeroCols (bilinear_countRows p app)]
  exact CloseBlock.polySize_eq p slots

/-- The polynomial rows: DR-037's close rows, the four opening rows, a bit row for each bit of the
two step-count decompositions and their two sums. -/
theorem polyRows_length :
    (polyRows p app).length = (CloseBlock.polyRows p).length + 4 + (2 * p.wTs + 2) := by
  simp [polyRows, openingRows, countRows, lowBits, highBits]
  omega

/-! ### The block's size -/

theorem tail_sized : ∀ m j : ℕ,
    (listFC (((List.range' j m).flatMap fun k =>
        [linkCheck p app 0 k, linkCheck p app 1 k, handoffCheck p app k]) ++
      [(constraintsCircuit (wire p app) (polyRows p app)).mapOut fun _ => ()])).Sized
      (m * (2 * CloseBlock.linkSize p + handoffSize p) + polySize p app)
      (m * (2 * (CloseBlock.linkSize p + 4) + (handoffSize p + 4)) +
        (polySize p app + (polyRows p app).length))
  | 0, _ => by
    simp only [List.range'_zero, List.flatMap_nil, List.nil_append]
    have last : (listFC ([] : List (FormalCircuit Q Unit))).Sized 0 0 := pureFC_sized _
    exact (MemoryApp.listFC_sized_cons (MemoryApp.constraintsChecks_sized _ _) last).congr
      (by simp [polySize]) (by simp [polySize])
  | m + 1, j => by
    rw [List.range'_succ, List.flatMap_cons]
    simp only [List.cons_append, List.nil_append]
    refine (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _)
      (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _)
        (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _) (tail_sized m (j + 1))))).congr ?_ ?_
    · rw [CloseBlock.linkSize_eq, CloseBlock.linkSize_eq, handoffSize_eq]
      ring
    · rw [CloseBlock.linkSize_eq, CloseBlock.linkSize_eq, handoffSize_eq]
      ring

theorem program_sized :
    (program p app).Sized (checkColumns p app) (checkRows p app) := by
  rw [program, checks, List.range_eq_range']
  refine (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _)
    (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _) (tail_sized p app p.n 0))).congr ?_ ?_
  · simp only [checkColumns, CloseBlock.digestSize]
    ring
  · simp only [checkRows, CloseBlock.digestSize]
    ring

/-- The segment close block's own columns are its words and its checks' columns, and its rows are
its checks' rows. -/
theorem block_sized : (block p app).k = SegmentWords.count p app.width + checkColumns p app ∧
    (block p app).rows.length = checkRows p app :=
  ⟨congrArg (SegmentWords.count p app.width + ·) ((program_sized p app).width _),
    (program_sized p app).rows _⟩

/-! ### Starstream's Small geometry -/

/-- The segment close block on Starstream's Small geometry, with the free application of 47 state
words: 1,232,491 own columns and 1,232,441 rows, DR-037's close and 90,338 more columns. -/
theorem small_sized :
    (block Params.WasmSize.small.geometry RunBlock.smallApp).k = 1232491 ∧
      (block Params.WasmSize.small.geometry RunBlock.smallApp).rows.length = 1232441 := by
  rw [(block_sized _ _).1, (block_sized _ _).2, checkColumns, checkRows, CloseBlock.stateSize_eq,
    nextSize_eq, polySize_eq _ _ (by decide), polyRows_length, CloseBlock.polyRows_length,
    CloseBlock.linkSize, handoffSize]
  decide +kernel

end SegmentClose

end ProtogaLattice.Exec.Memory.WholeRun
