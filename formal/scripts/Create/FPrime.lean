import ProtogaLattice.Implementation.Export.Circuits.LanePackageVectors
import ProtogaLattice.Implementation.Compression.Transcript.Replay
import ProtogaLattice.Proofs.Security.StateHash.Lane
import scripts.Create.Types

namespace CreateHistory

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Exec.IVC
open Lane Lane.CompressedPrefix Circuit
open Export.LanePackage (laneShape lane_h8 lfOps)
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

abbrev Shape := laneShape lane_h8 ⟨0, []⟩ []
abbrev Proof := StackProof Q 2 64 6 19 (mergedKh Shape.b Shape.dk.cs.degree)
  (mergedKh Shape.b Shape.dk.cs.degree) (4 + 2) 1
abbrev FoldStatement := LaneStatement Q 2 64 17 6 19 4 3 1 4

structure Step where
  index : Nat
  prior : State
  running : Running
  commitment : Commitment
  publicState : Fin 8 → Fin Q
  proof : Proof

def initial : Step := ⟨0, 0, laneInitAcc, 0, 0, Shape.zeroProof⟩

structure CircuitData where
  ops : List (Circuit.Op Q)
  cells : Matrices
  rows : Nat
  firstColumn : Nat

private def sortedCells (j : Fin (2^25)) (f : Lin Q) : List (FqCell Q (2^25) (2^17)) :=
  let ts := f.terms.mergeSort fun x y => x.1 ≤ y.1
  if ts.IsChain (fun x y : ℕ × Fin Q => x.1 < y.1) ∧ ∀ t ∈ ts, 0 < t.1 ∧ t.2 ≠ 0 then
    (if f.const = 0 then [] else [⟨j, 0, f.const⟩]) ++
      ts.filterMap fun t => if h : t.1 < 2^17 then some ⟨j, ⟨t.1, h⟩, t.2⟩ else none
  else f.cells j

private theorem cells_perm (j : Fin (2^25)) (a : Fin Q) (xs ys : List (ℕ × Fin Q))
    (h : xs.Perm ys) :
    (Lin.mk a xs).cells (M := 2^17) j = (Lin.mk a ys).cells j := by
  have cols : (Lin.mk a xs).cols (2^17) = (Lin.mk a ys).cols (2^17) := by
    refine List.Perm.eq_of_pairwise' (Lin.cols_sorted _) (Lin.cols_sorted _) ?_
    exact List.Perm.filterMap _ ((List.mergeSort_perm _ _).trans
      (((h.map Prod.fst).cons 0).dedup.trans (List.mergeSort_perm _ _).symm))
  have coeff (c : ℕ) : (Lin.mk a xs).coeffAt c = (Lin.mk a ys).coeffAt c := by
    unfold Lin.coeffAt
    exact congrArg (_ + ·) (((h.filter fun t => t.1 = c).map Prod.snd).sum_eq)
  simp only [Lin.cells, cols, coeff]

private theorem sortedCells_eq (j : Fin (2^25)) (f : Lin Q) :
    sortedCells j f = f.cells j := by
  unfold sortedCells
  dsimp only
  split
  · rename_i h
    let before := fun x y : ℕ × Fin Q => x.1 < y.1
    let : Trans before before before := ⟨fun h k => lt_trans h k⟩
    exact (Lin.cells_sorted j f.const _ (by decide : 0 < 2^17) h.1.pairwise h.2).symm.trans
      (cells_perm j f.const _ _ (List.mergeSort_perm _ _))
  · rfl

private def prefixMatrix (rs : List (Row Q)) (i : Fin 4) :=
  (Export.LanePackage.xc lane_h8 ⟨0, []⟩ [] [] rs).dk.cs.mats i

private def prefixMatrixImpl (rs : List (Row Q)) (i : Fin 4) : List (FqCell Q (2^25) (2^17)) :=
  let project : Row Q → Lin Q := ![Row.a, Row.b, Row.c, Row.s] i
  let forms := (linkRows 4).map project ++ rs.map fun r => (project r).shift 9
  forms.zipIdx.flatMap fun (f, j) => if h : j < 2^25 then sortedCells ⟨j, h⟩ f else []

@[csimp] private theorem prefixMatrix_eq : prefixMatrix = prefixMatrixImpl := by
  funext rs i
  simp only [prefixMatrixImpl, sortedCells_eq]
  change (compileCells (2^25) (2^17) 4 (linkRows 4 ++ rs.map (Row.shift 9))).mats i = _
  simp only [compileCells, linRows, List.map_append, List.map_map]
  fin_cases i <;> rfl

set_option compiler.extract_closed false in
def circuitData (_ : Unit) : CircuitData :=
  let ops := lfOps lane_h8 ⟨0, []⟩ []
  let rs := rows ops
  let cells := Array.ofFn fun i : Fin 4 =>
    (prefixMatrix rs i).toArray.map fun c => (⟨c.row.val, c.col.val, c.val.val⟩ : Cell)
  ⟨ops, cells, 8 + rs.length, 9 + (laneInSlot Shape).width + width ops⟩

structure Assembly where
  cells : Matrices
  spans : Array Nat

def assembleMatrices (c : CircuitData) (bodyCells : Matrices) (bodySpans : Array Nat) (rows : Nat) : IO Assembly := do
  unless bodyCells.size == 4 && c.rows + rows ≤ 2^25 do
    throw (IO.userError "invalid application dimensions")
  let spans := (#[0] ++ Array.replicate (c.firstColumn - 1) 41) ++ bodySpans
  unless spans.foldl (· + ·) 0 ≤ 2^25 do throw (IO.userError "application exceeds the lane cube")
  let mut matrices := #[]
  for head in c.cells, body in bodyCells do
    let mut cells := head
    for cell in body do
      let col := if cell.col == 0 then 0 else if cell.col ≤ 8 then
          9 + laneZiColumn Shape + cell.col - 1
        else c.firstColumn + cell.col - 9
      cells := cells.push ⟨c.rows + cell.row, col, cell.value⟩
    matrices := matrices.push cells
  return ⟨matrices, spans⟩

def assembleBlock (c : CircuitData) (b : Block) : IO Assembly := do
  unless b.spans.size == b.values.size do throw (IO.userError "invalid application dimensions")
  assembleMatrices c b.cells b.spans b.rows

@[noinline] def columns (c : CircuitData) (s : Step) (pp next input output : State) :
    Array (Fin Q) :=
  let slot := laneInSlot Shape
  let v := laneInputVals Shape
    ⟨pp, s.index, 0, s.prior, s.running, (s.commitment, s.publicState), 0, s.proof⟩
    next input output
  let inputs := Array.ofFn fun j : Fin slot.width => slot.coord v j.val
  Export.Circuit.fillArr c.ops inputs

def encode (spans : Array Nat) (z : Array Nat) : IO ByteArray := do
  unless z.size == spans.size && z[0]? == some 1 do throw (IO.userError "wrong assignment shape")
  let mut digits := ByteArray.emptyWithCapacity (2^25)
  for x in z[1...*], n in spans[1...*] do
    let neg := x > Q / 2
    let mut a := if neg then Q - x else x
    for _ in [:n] do
      let t := a % 3
      digits := digits.push (if t == 0 then 0 else if (t == 2) == neg then 1 else 255)
      a := (a + 1) / 3
    unless a == 0 do throw (IO.userError "column does not fit its lane span")
  unless digits.size ≤ 2^25 do throw (IO.userError "too many digits")
  for _ in [digits.size:2^25] do digits := digits.push 0
  return digits

end CreateHistory

namespace CreateHistory

open ProtogaLattice ProtogaLattice.Exec

private def negativeCarryValues : Array Nat :=
  (Array.range (4 * 64 + 1)).map (Native.P - ·)

@[inline] private def carryValue (a b : Nat) : Nat :=
  let value := if a ≥ b then (a - b) % Native.P else Native.P - (b - a)
  if value < negativeCarryValues.size then value
  else negativeCarryValues[Native.P - value]?.getD value

private def carryBlock (twists : Array UInt64) (before : Array Nat) (digits : ByteArray)
    (lo hi : Nat) : Array Nat := Id.run do
  let mut out := Array.emptyWithCapacity ((hi - lo) * 64)
  for block in [lo:hi] do
    let start := 64 * block
    let mut nz := #[]
    for k in [:64] do
      let d := digits[start + k]!
      if d != 0 then nz := nz.push (if d == 1 then 64 - k else 128 - k)
    for t in [:64:4] do
      let mut s := 0
      for k in nz do s := s + twists[k+t]!
      for j in [:4] do
        let positive := ((s >>> (16*j).toUInt64) &&& 65535).toNat
        let a := before[start + t + j]?.getD 0 + positive
        let b := 2 * nz.size
        out := out.push (carryValue a b)
  return out

/-- The witness update in `laneHonestStep`. Four coefficients of the negacyclic
product fit in a word since each biased sum is in 0..256. -/
def carry (before : Array Nat) (digits : ByteArray) (c : RqC Params.v1Modulus 64) :
    IO (Array Nat) := do
  unless digits.size == 2^25 && (before.isEmpty || before.size == digits.size) do
    throw (IO.userError "inconsistent witness size")
  let mut coefficients := #[]
  for j in List.finRange 64 do
    let v := (c.coeff j).val
    unless v ≤ 2 || v ≥ Native.P - 2 do throw (IO.userError "invalid fold coefficient")
    coefficients := coefficients.push ((v + 2) % Native.P)
  let twists := (Array.range 192).map fun i => Id.run do
    let mut word : UInt64 := 0
    for j in [:4] do
      let k := i + j
      let v := coefficients[k % 64]!
      let biased := if k / 64 % 2 == 0 then 4 - v else v
      word := word ||| (biased.toUInt64 <<< (16*j).toUInt64)
    return word
  let chunks := (Array.range 16).map fun i =>
    Task.spawn fun _ => carryBlock twists before digits (i * 32768) ((i + 1) * 32768)
  return chunks.foldl (fun out t => out ++ t.get) (Array.emptyWithCapacity digits.size)

end CreateHistory
