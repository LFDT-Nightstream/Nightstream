import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Close
import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Size

/-!
# The whole-run close's size

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The close block's
columns and rows, check by check, with `MemorySize.lean`'s counts: the words, the input state and
claim digests', each chunk's two links' and the compiled rows'. Every polynomial row except the
three product equations is `x · y + z` and takes no column, and each product equation takes two.

* `CloseBlock.block_sized`: the block's own columns and rows (`CloseBlock.checkColumns`,
  `CloseBlock.checkRows`).
* `CloseBlock.linkSize_eq`, `CloseBlock.stateSize_eq`, `CloseBlock.claimSize_eq`: each digest
  check's columns.
* `CloseBlock.polySize_eq`, `CloseBlock.polyRows_length`: the compiled rows' columns and count.
* `CloseBlock.small_sized`: the close on Starstream's Small geometry with `RunBlock.smallApp`.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open Circuit FormalCircuit

local notation "Q" => fieldModulus

namespace CloseBlock

variable (p : Geometry) (app : PortApp p)

/-- The columns of a digest check over blocks `bs`: their products and `150` per rate chunk. -/
def digestSize (bs : List (List Expr)) : ℕ :=
  blockProducts bs + 150 * chunkCount (bs.map List.length)

/-- The columns of one chunk's link: the tag, the index and the previous digest, and the chunk's
lane bits packed `63` to a word. -/
def linkSize : ℕ :=
  150 * chunkCount [(textWords (chainTag .mem)).length, 5, (p.bScan * p.scanWidth + 62) / 63]

/-- The columns of the compiled polynomial rows. -/
def polySize : ℕ := ((polyRows p).map zeroCols).sum

/-- The columns of the checks: the input state and claim digests', each chunk's two links' and
the compiled rows'. -/
def checkColumns : ℕ :=
  digestSize (stateBlocks p app) + digestSize (claimBlocks p app) + p.n * (2 * linkSize p) +
    polySize p

/-- The rows of the checks: one more row per assert. -/
def checkRows : ℕ :=
  digestSize (stateBlocks p app) + 4 + (digestSize (claimBlocks p app) + 4) +
    p.n * (2 * (linkSize p + 4)) + (polySize p + (polyRows p).length)

/-! ### Each check's columns -/

theorem products_scanLane (base : ℕ) : ∀ x ∈ Sym.scanLane p base, products x = 0 := by
  simp [Sym.scanLane, List.mem_ofFn, or_imp, forall_and, Sym.scanValueBit, Sym.scanStampBit,
    Sym.word, products]

theorem linear_scanLane (base : ℕ) : ∀ x ∈ Sym.scanLane p base, linear x = true := by
  simp [Sym.scanLane, List.mem_ofFn, or_imp, forall_and, Sym.scanValueBit, Sym.scanStampBit,
    Sym.word, linear]

theorem lanes_length (s k : ℕ) : (lanes p s k).length = p.bScan * p.scanWidth := by
  simp [lanes, MemoryApp.scanLanes, List.length_flatten, List.map_ofFn, Function.comp_def,
    Sym.scanLane, Geometry.scanWidth]
  omega

theorem linear_seenAfter (s k : ℕ) (i : Fin 4) : linear (seenAfter p s k i) = true := by
  unfold seenAfter
  split <;> rfl

theorem linear_productAfter (cc g : ℕ) : linear (productAfter p cc g) = true := by
  unfold productAfter
  split <;> rfl

theorem linkSize_eq (s k : ℕ) :
    blockProducts (linkBlocks p s k) + 150 * chunkCount ((linkBlocks p s k).map List.length) =
      linkSize p := by
  rw [Shape.blockProducts_zero, Nat.zero_add]
  · simp [linkSize, linkBlocks, MemoryApp.textE, Shape.pack_length, lanes_length]
  · intro b hb e he
    simp only [linkBlocks, List.mem_cons, List.not_mem_nil, or_false] at hb
    rcases hb with rfl | rfl | rfl
    · obtain ⟨x, -, rfl⟩ := List.mem_map.mp he
      rfl
    · rcases List.mem_cons.mp he with rfl | he
      · rfl
      · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp he
        unfold seenAfter
        split <;> rfl
    · refine Shape.products_pack _ (fun x hx => ?_) e he
      obtain ⟨y, hy, hxy⟩ := List.mem_flatten.mp hx
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hy
      exact products_scanLane p _ x hxy

theorem stateSize_eq :
    digestSize (stateBlocks p app) =
      150 * chunkCount [(textWords runTag).length, app.width, 28] := by
  rw [digestSize, Shape.blockProducts_zero, Nat.zero_add]
  · simp [stateBlocks, MemoryApp.textE, MemoryApp.wordsE]
  · intro b hb e he
    simp only [stateBlocks, List.mem_cons, List.not_mem_nil, or_false] at hb
    rcases hb with rfl | rfl | rfl
    · obtain ⟨x, -, rfl⟩ := List.mem_map.mp he
      rfl
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp he
      rfl
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp he
      rfl

theorem claimSize_eq :
    digestSize (claimBlocks p app) =
      150 * chunkCount [(textWords claimTag).length, app.width, 1, 4, 4] := by
  rw [digestSize, Shape.blockProducts_zero, Nat.zero_add]
  · simp [claimBlocks, MemoryApp.textE, MemoryApp.wordsE]
  · intro b hb e he
    simp only [claimBlocks, List.mem_cons, List.not_mem_nil, or_false] at hb
    rcases hb with rfl | rfl | rfl | rfl | rfl
    · obtain ⟨x, -, rfl⟩ := List.mem_map.mp he
      rfl
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp he
      rfl
    · rcases List.mem_singleton.mp he with rfl
      rfl
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp he
      rfl
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp he
      unfold seenAfter
      split <;> rfl

/-! ### The compiled rows -/

theorem bilinear_bitRows : ∀ e ∈ bitRows p, Shape.Bilinear e := by
  intro e he
  simp only [bitRows, List.mem_flatMap, List.mem_map] at he
  obtain ⟨s, -, g, -, x, hx, rfl⟩ := he
  exact Shape.bilinear_bitRow (linear_scanLane p _ x hx)

theorem bilinear_productRow (s c g : ℕ) : Shape.Bilinear (productRow p s c g) :=
  Shape.bilinear_sub_left (linear_productAfter p _ _)
    (Shape.bilinear_mul (linear_productAfter p _ _)
      (Shape.linear_sub rfl (Shape.linear_add (Shape.linear_add (Shape.linear_bits _ fun _ => rfl)
        (Shape.linear_constMul _ (Shape.linear_bits _ fun _ => rfl))) (Shape.linear_constMul _ rfl))))

theorem bilinear_productRows : ∀ e ∈ productRows p, Shape.Bilinear e := by
  intro e he
  simp only [productRows, List.mem_flatMap, List.mem_map] at he
  obtain ⟨s, -, c, -, g, -, rfl⟩ := he
  exact bilinear_productRow p s c g

theorem zeroCols_balance (slots : CloseWords.slots p ≠ 0) (c : ℕ) :
    zeroCols (productAfter p c (CloseWords.slots p) * Sym.word (8 + c) -
      Sym.word (5 + c) * productAfter p (3 + c) (CloseWords.slots p)) = 2 := by
  simp only [productAfter, slots, ↓reduceIte]
  rfl

/-- The compiled rows take two columns for each of the three product equations, and none for the
others, on a geometry with a scan slot. -/
theorem polySize_eq (slots : CloseWords.slots p ≠ 0) : polySize p = 6 := by
  have ops : ∀ i : Fin 4, zeroCols (Sym.word (19 + i.val) - Sym.word (11 + i.val)) = 0 :=
    fun _ => Shape.zeroCols_eq_zero (Shape.bilinear_of_linear (Shape.linear_sub rfl rfl))
  have fsRoot : ∀ i : Fin 4, zeroCols (seenAfter p 1 p.n i - Sym.word (15 + i.val)) = 0 :=
    fun _ => Shape.zeroCols_eq_zero
      (Shape.bilinear_of_linear (Shape.linear_sub (linear_seenAfter p _ _ _) rfl))
  have balance : ∀ c : Fin 3, zeroCols (productAfter p c.val (CloseWords.slots p) *
      Sym.word (8 + c.val) - Sym.word (5 + c.val) * productAfter p (3 + c.val)
        (CloseWords.slots p)) = 2 :=
    fun c => zeroCols_balance p slots c.val
  rw [polySize, polyRows, List.map_append, List.sum_append, List.map_append, List.sum_append,
    Shape.sum_zeroCols (bilinear_bitRows p), Shape.sum_zeroCols (bilinear_productRows p)]
  simp only [closeRows, List.map_append, List.sum_append, List.map_map, Function.comp_def, ops,
    fsRoot, balance]
  simp

/-- The polynomial rows: S1 on each lane bit of both scans, S2 and S3 on each slot of each copy,
and the close's eleven checks. -/
theorem polyRows_length :
    (polyRows p).length =
      2 * (CloseWords.slots p * p.scanWidth) + 2 * (3 * CloseWords.slots p) + 11 := by
  simp [polyRows, bitRows, productRows, closeRows, List.length_flatMap, Sym.scanLane,
    Geometry.scanWidth]
  ring

/-! ### The block's size -/

theorem tail_sized : ∀ m j : ℕ,
    (listFC (((List.range' j m).flatMap fun k => [linkCheck p app 0 k, linkCheck p app 1 k]) ++
      [(constraintsCircuit (wire p app) (polyRows p)).mapOut fun _ => ()])).Sized
      (m * (2 * linkSize p) + polySize p)
      (m * (2 * (linkSize p + 4)) + (polySize p + (polyRows p).length))
  | 0, _ => by
    simp only [List.range'_zero, List.flatMap_nil, List.nil_append]
    have last : (listFC ([] : List (FormalCircuit Q Unit))).Sized 0 0 := pureFC_sized _
    exact (MemoryApp.listFC_sized_cons (MemoryApp.constraintsChecks_sized _ _) last).congr
      (by simp [polySize]) (by simp [polySize])
  | m + 1, j => by
    rw [List.range'_succ, List.flatMap_cons]
    simp only [List.cons_append, List.nil_append]
    refine (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _)
      (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _) (tail_sized m (j + 1)))).congr ?_ ?_
    · rw [linkSize_eq, linkSize_eq]
      ring
    · rw [linkSize_eq, linkSize_eq]
      ring

theorem program_sized :
    (program p app).Sized (checkColumns p app) (checkRows p app) := by
  rw [program, checks, List.range_eq_range']
  refine (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _)
    (MemoryApp.listFC_sized_cons (digestCheck_sized _ _ _) (tail_sized p app p.n 0))).congr ?_ ?_
  · simp only [checkColumns, digestSize]
    ring
  · simp only [checkRows, digestSize]
    ring

/-- The close block's own columns are its words and its checks' columns, and its rows are its
checks' rows. -/
theorem block_sized : (block p app).k = CloseWords.count p app.width + checkColumns p app ∧
    (block p app).rows.length = checkRows p app :=
  ⟨congrArg (CloseWords.count p app.width + ·) ((program_sized p app).width _),
    (program_sized p app).rows _⟩

/-! ### Starstream's Small geometry -/

/-- The close block on Starstream's Small geometry, with the free application of 47 state words:
1,142,153 own columns and 1,142,097 rows. -/
theorem small_sized :
    (block Params.WasmSize.small.geometry RunBlock.smallApp).k = 1142153 ∧
      (block Params.WasmSize.small.geometry RunBlock.smallApp).rows.length = 1142097 := by
  rw [(block_sized _ _).1, (block_sized _ _).2, checkColumns, checkRows, stateSize_eq,
    claimSize_eq, polySize_eq _ (by decide), polyRows_length, linkSize]
  decide +kernel

end CloseBlock

end ProtogaLattice.Exec.Memory.WholeRun
