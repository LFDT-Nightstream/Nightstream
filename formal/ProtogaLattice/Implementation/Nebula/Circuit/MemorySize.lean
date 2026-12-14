import ProtogaLattice.Implementation.Nebula.Circuit.MemoryBlock
import ProtogaLattice.Proofs.Circuits.Gadgets.GadgetSize

/-!
# The memory block's size

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3,
`paper/decisions/DR-032-superneo-gate.md`, and `paper/decisions/DR-033-superneo-configuration.md`,
items 2 and 7. The memory block's columns and rows, check by check,
from the geometry and the application's rows. No size depends on the witness, only on the
polynomials' shapes and the blocks' lengths.

* `products e`: the products of two polynomials in `e`, one column and one row each in
  `exprCircuit`; a product by a constant writes none.
* `zeroCols e`: the columns of `e = 0`. A polynomial `x · y + z` with linear `x`, `y` and `z` is
  one row with no column (`directCircuit`), and any other polynomial is one column a product. Its
  rows are one more.
* `digestCheck_sized`, `etaCheck_sized`: one permutation of `150` columns and rows per rate chunk
  of the framed blocks, and two more for the transcript's three reads, then one row per assert.
* `block_sized`: the block's own columns and its rows (`blockColumns`, `blockRows`): the words,
  the two state digests' and each of its `n` steps' five checks (`stepColumns`, `stepRows`).
-/

namespace ProtogaLattice.Exec.Memory

open Circuit FormalCircuit

local notation "Q" => fieldModulus

/-! ### Polynomials -/

/-- The products of two polynomials in `e`, which `exprCircuit` writes as one column each. -/
def products : Expr → ℕ
  | .var _ => 0
  | .const _ => 0
  | .add a b => products a + products b
  | .mul (.const _) b => products b
  | .mul a (.const _) => products a
  | .mul a b => products a + products b + 1

theorem products_mul (a b : Expr) (left : ∀ v, a ≠ .const v) (right : ∀ v, b ≠ .const v) :
    products (.mul a b) = products a + products b + 1 := by
  cases a with
  | const v => exact absurd rfl (left v)
  | _ =>
    cases b with
    | const v => exact absurd rfl (right v)
    | _ => rfl

theorem products_mul_right (a : Expr) (v : F) (left : ∀ u, a ≠ .const u) :
    products (.mul a (.const v)) = products a := by
  cases a with
  | const u => exact absurd rfl (left u)
  | _ => rfl

theorem mulCircuit_sized (x y : Lin Q) : (mulCircuit x y).Sized 1 1 := fun n =>
  ⟨width_batch _ _ _ _ n, by
    rw [show rows ((mulCircuit x y).main.ops n) = [Row.product x y (.var n)] from
      rows_batch _ _ _ _ n]
    rfl⟩

variable (wire : ℕ → Lin Q)

theorem exprCircuit_sized (e : Expr) :
    (exprCircuit wire e).Sized (products e) (products e) := by
  induction e with
  | var _ => exact pureFC_sized _
  | const _ => exact pureFC_sized _
  | add a b iha ihb =>
    rw [exprCircuit]
    exact (iha.andThen fun _ => ihb.mapOut _).congr (by simp [products]) (by simp [products])
  | mul a b iha ihb =>
    by_cases isConst : ∃ v, a = .const v
    · obtain ⟨v, rfl⟩ := isConst
      rw [exprCircuit]
      exact (ihb.mapOut _).congr (by simp [products]) (by simp [products])
    by_cases isConstR : ∃ v, b = .const v
    · obtain ⟨v, rfl⟩ := isConstR
      rw [exprCircuit_mul_right wire a v fun u h => isConst ⟨u, h⟩,
        products_mul_right a v fun u h => isConst ⟨u, h⟩]
      exact iha.mapOut _
    rw [exprCircuit_mul wire a b (fun v h => isConst ⟨v, h⟩) fun v h => isConstR ⟨v, h⟩,
      products_mul a b (fun v h => isConst ⟨v, h⟩) fun v h => isConstR ⟨v, h⟩]
    exact (iha.andThen fun _ => ihb.andThen fun _ => mulCircuit_sized _ _).congr (by ring) (by ring)

theorem isZeroCircuit_sized (x : Lin Q) : (isZeroCircuit x).Sized 0 1 := fun _ => ⟨rfl, rfl⟩

/-- The columns of `e = 0`: none for `x · y + z` with linear `x`, `y` and `z`, else one a
product. -/
def zeroCols (e : Expr) : ℕ :=
  if (bilinearForm e).isSome then 0 else products e

theorem zeroCircuit_sized (e : Expr) : (zeroCircuit wire e).Sized (zeroCols e) (zeroCols e + 1) := by
  cases h : bilinearForm e with
  | some xyz =>
    rw [show zeroCols e = 0 by simp [zeroCols, h]]
    obtain ⟨x, y, z⟩ := xyz
    simp only [zeroCircuit, h]
    exact fun _ => ⟨rfl, rfl⟩
  | none =>
    rw [show zeroCols e = products e by simp [zeroCols, h]]
    simp only [zeroCircuit, h]
    exact ((exprCircuit_sized wire e).andThen fun _ => isZeroCircuit_sized _).congr (by ring) rfl

/-- A list of circuits of the given sizes, in turn. -/
theorem listFC_sized_list {α : Type} : ∀ (cs : List (FormalCircuit Q α)) (ws ks : List ℕ)
    (hw : cs.length = ws.length) (hk : cs.length = ks.length),
    (∀ i (h : i < cs.length), cs[i].Sized (ws[i]'(by omega)) (ks[i]'(by omega))) →
      (listFC cs).Sized ws.sum ks.sum
  | [], [], [], _, _, _ => pureFC_sized _
  | c :: cs, w :: ws, k :: ks, hw, hk, h => by
    rw [listFC, List.sum_cons, List.sum_cons]
    exact (h 0 (by simp)).andThen fun _ => (listFC_sized_list cs ws ks (by simpa using hw)
      (by simpa using hk) fun i hi => h (i + 1) (by simp; omega)).mapOut _

theorem constraintsCircuit_sized (es : List Expr) :
    (constraintsCircuit wire es).Sized (es.map zeroCols).sum (es.map fun e => zeroCols e + 1).sum :=
  listFC_sized_list _ _ _ (by simp) (by simp) fun i hi => by
    simp only [List.getElem_map]
    exact zeroCircuit_sized wire _

theorem exprsCircuit_sized (es : List Expr) :
    (exprsCircuit wire es).Sized (es.map products).sum (es.map products).sum :=
  listFC_sized_list _ _ _ (by simp) (by simp) fun i hi => by
    simp only [List.getElem_map]
    exact exprCircuit_sized wire _

/-- The products of a block list. -/
def blockProducts (bs : List (List Expr)) : ℕ := (bs.map fun b => (b.map products).sum).sum

theorem blocksCircuit_sized (bs : List (List Expr)) :
    (blocksCircuit wire bs).Sized (blockProducts bs) (blockProducts bs) := by
  show (listFC (bs.map (exprsCircuit wire))).Sized (bs.map fun b => (b.map products).sum).sum
    (bs.map fun b => (b.map products).sum).sum
  exact listFC_sized_list _ _ _ (by simp) (by simp) fun i hi => by
    simp only [List.getElem_map]
    exact exprsCircuit_sized wire _

theorem exprsCircuit_length (es : List Expr) (n : ℕ) :
    ((exprsCircuit wire es).main.output n).length = es.length := by
  rw [exprsCircuit, listFC_length, List.length_map]

theorem blocksCircuit_lengths : ∀ (bs : List (List Expr)) (n : ℕ),
    ((blocksCircuit wire bs).main.output n).map List.length = bs.map List.length
  | [], _ => rfl
  | b :: bs, n => by
    show ((listFC (exprsCircuit wire b :: bs.map (exprsCircuit wire))).main.output n).map
      List.length = _
    rw [listFC, FormalCircuit.andThen_output, FormalCircuit.mapOut_output, List.map_cons,
      List.map_cons, exprsCircuit_length]
    exact congrArg (b.length :: ·) (blocksCircuit_lengths bs _)

/-! ### The transcript -/

theorem absorbChunks_sized : ∀ (cs : List (Fin Poseidon2.rate → Lin Q)) (st : LBlock Q),
    (absorbChunks st cs).Sized (150 * cs.length) (150 * cs.length)
  | [], _ => pureFC_sized _
  | c :: cs, st => by
    rw [absorbChunks]
    exact ((permBlockFC_sized _).andThen fun _ => absorbChunks_sized cs _).congr
      (by simp; ring) (by simp; ring)

/-- The rate chunks of framed blocks of the given lengths. -/
def chunkCount (lengths : List ℕ) : ℕ := (lengths.map fun l => (l + Poseidon2.rate) / Poseidon2.rate).sum

theorem formChunks_length (xs : List (Lin Q)) :
    (formChunks xs).length = (xs.length + Poseidon2.rate - 1) / Poseidon2.rate := by
  simp [formChunks]

theorem formBlocks_length (bs : List (List (Lin Q))) :
    (formBlocks bs).length = chunkCount (bs.map List.length) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    rw [formBlocks, List.flatMap_cons, List.length_append, ← formBlocks, ih, formChunks_length]
    simp [chunkCount, formBlock, Poseidon2.rate]

theorem squeezeCircuit_sized : ∀ (k : ℕ) (st : LBlock Q),
    (squeezeCircuit st k).Sized (150 * (k - 1)) (150 * (k - 1))
  | 0, _ => pureFC_sized _
  | 1, _ => pureFC_sized _
  | k + 2, st => by
    rw [squeezeCircuit]
    exact ((permBlockFC_sized _).andThen fun _ => (squeezeCircuit_sized (k + 1) _).mapOut _).congr
      (by simp; ring) (by simp; ring)

theorem lanesCheck_sized (st : LBlock Q) (target : Fin 4 → Lin Q) : (lanesCheck st target).Sized 0 4 :=
  ((listFC_ofFn_sized _ (fun _ => 0) (fun _ => 1) fun _ => isZeroCircuit_sized _).mapOut _).congr
    (by simp) (by simp)

theorem readsCheck_sized (reads : List (Lin Q)) (target : Fin 3 → Lin Q) :
    (readsCheck reads target).Sized 0 3 :=
  ((listFC_ofFn_sized _ (fun _ => 0) (fun _ => 1) fun _ => isZeroCircuit_sized _).mapOut _).congr
    (by simp) (by simp)

theorem absorbedCircuit_sized_of (forms : List (List (Lin Q))) :
    (absorbedCircuit forms).Sized (150 * chunkCount (forms.map List.length))
      (150 * chunkCount (forms.map List.length)) := by
  rw [← formBlocks_length]
  exact absorbChunks_sized _ _

theorem digestCheck_sized (bs : List (List Expr)) (target : Fin 4 → Lin Q) :
    (digestCheck wire bs target).Sized (blockProducts bs + 150 * chunkCount (bs.map List.length))
      (blockProducts bs + 150 * chunkCount (bs.map List.length) + 4) := by
  refine (((blocksCircuit_sized wire bs).andThen (w₂ := 150 * chunkCount (bs.map List.length))
    (k₂ := 150 * chunkCount (bs.map List.length) + 4) fun n => ?_).mapOut _).congr rfl (by ring)
  rw [← blocksCircuit_lengths wire bs n]
  exact ((absorbedCircuit_sized_of _).andThen fun _ => lanesCheck_sized _ _).congr (by ring) rfl

theorem squeezeReads_sized (target : Fin 3 → Lin Q) (st : LBlock Q) :
    ((squeezeCircuit st 3).andThen fun reads => readsCheck reads target).Sized 300 303 :=
  ((squeezeCircuit_sized 3 st).andThen fun _ => readsCheck_sized _ target).congr rfl rfl

theorem absorbedReads_sized (target : Fin 3 → Lin Q) (forms : List (List (Lin Q))) :
    ((absorbedCircuit forms).andThen fun st =>
        (squeezeCircuit st 3).andThen fun reads => readsCheck reads target).Sized
          (150 * chunkCount (forms.map List.length) + 300)
          (150 * chunkCount (forms.map List.length) + 303) :=
  (absorbedCircuit_sized_of forms).andThen fun _ => squeezeReads_sized target _

/-- The transcript's check: `150` columns and rows per rate chunk and two more permutations for
the reads, `150 · 2 = 300`, then three asserts. -/
theorem etaCheck_sized (bs : List (List Expr)) (target : Fin 3 → Lin Q) :
    (etaCheck wire bs target).Sized
      (blockProducts bs + (150 * chunkCount (bs.map List.length) + 300))
      (blockProducts bs + (150 * chunkCount (bs.map List.length) + 303)) :=
  ((blocksCircuit_sized wire bs).andThen fun n => by
    rw [← blocksCircuit_lengths wire bs n]
    exact absorbedReads_sized target _).mapOut _

end ProtogaLattice.Exec.Memory

namespace ProtogaLattice.Exec.Memory.MemoryApp

open ProtogaLattice.Protocols.Memory
open Circuit FormalCircuit

local notation "Q" => fieldModulus

variable (p : Geometry) (app : PortApp p)

/-- The columns of a state digest's check. -/
def stateSize (appWords carry : ℕ → ℕ) : ℕ :=
  blockProducts (stateBlocks p app appWords carry) +
    150 * chunkCount ((stateBlocks p app appWords carry).map List.length)

/-- The columns of a chain's check. -/
def chainSize (lane : Lane) (previous : ℕ) (lanes : List Expr) : ℕ :=
  blockProducts (chainBlocks lane previous lanes) +
    150 * chunkCount ((chainBlocks lane previous lanes).map List.length)

/-- The columns of the challenge transcript's check. -/
def etaSize : ℕ :=
  blockProducts (etaBlocks p) + (150 * chunkCount ((etaBlocks p).map List.length) + 300)

/-- The columns of the compiled polynomial rows. -/
def polySize : ℕ := ((Rows.polyRows p app).map zeroCols).sum

/-- The columns of a step's five checks, in order. -/
def stepColumns : List ℕ :=
  [chainSize .ops 0 (opsLanes p), chainSize .mem 4 (scanLanes p fun j => Words.initial p j 0),
    chainSize .mem 8 (scanLanes p fun j => Words.final p j 0), etaSize p, polySize p app]

/-- The rows of a step's five checks, in order: one more row per assert. -/
def stepRows : List ℕ :=
  [chainSize .ops 0 (opsLanes p) + 4, chainSize .mem 4 (scanLanes p fun j => Words.initial p j 0) + 4,
    chainSize .mem 8 (scanLanes p fun j => Words.final p j 0) + 4,
    blockProducts (etaBlocks p) + (150 * chunkCount ((etaBlocks p).map List.length) + 303),
    polySize p app + (Rows.polyRows p app).length]

variable (n : ℕ)

/-- The columns of the checks of a block of `n` steps, in order: the two state digests', then each
step's five. -/
def checkColumns : List ℕ :=
  stateSize p app (Words.appIn p) Words.carryIn ::
    stateSize p app (Words.appOut p app.toAppShape) Words.carryOut ::
    (List.replicate n (stepColumns p app)).flatten

/-- The rows of the checks of a block of `n` steps, in order. -/
def checkRows : List ℕ :=
  (stateSize p app (Words.appIn p) Words.carryIn + 4) ::
    (stateSize p app (Words.appOut p app.toAppShape) Words.carryOut + 4) ::
    (List.replicate n (stepRows p app)).flatten

theorem listFC_sized_cons {α : Type} {c : FormalCircuit Q α} {cs : List (FormalCircuit Q α)}
    {w k W K : ℕ} (hc : c.Sized w k) (hcs : (listFC cs).Sized W K) :
    (listFC (c :: cs)).Sized (w + W) (k + K) :=
  hc.andThen fun _ => hcs.mapOut _

/-- Compiled rows take a column per product of each row that is not `x · y + z`, and one more row
per row. -/
theorem constraintsChecks_sized (wire : ℕ → Lin Q) (es : List Expr) :
    ((constraintsCircuit wire es).mapOut fun _ => ()).Sized
      (es.map zeroCols).sum ((es.map zeroCols).sum + es.length) := by
  refine ((constraintsCircuit_sized _ _).mapOut _).congr rfl ?_
  simp [List.sum_map_add]

theorem constraintsCheck_sized (wire : ℕ → Lin Q) :
    ((constraintsCircuit wire (Rows.polyRows p app)).mapOut fun _ => ()).Sized
      (polySize p app) (polySize p app + (Rows.polyRows p app).length) :=
  constraintsChecks_sized wire _

/-- The checks of steps `j, …, j + m − 1` take `m` times a step's columns and rows. -/
theorem stepsChecks_sized : ∀ (m j : ℕ),
    (listFC ((List.range' j m).flatMap (stepChecks p app n))).Sized
      (m * (stepColumns p app).sum) (m * (stepRows p app).sum)
  | 0, _ => (pureFC_sized _).congr (by simp) (by simp)
  | m + 1, j => by
    rw [List.range'_succ, List.flatMap_cons]
    simp only [stepChecks, List.cons_append, List.nil_append]
    refine (listFC_sized_cons (digestCheck_sized _ _ _) (listFC_sized_cons (digestCheck_sized _ _ _)
      (listFC_sized_cons (digestCheck_sized _ _ _) (listFC_sized_cons (etaCheck_sized _ _ _)
        (listFC_sized_cons (constraintsCheck_sized p app _)
          (stepsChecks_sized m (j + 1))))))).congr ?_ ?_
    · simp only [stepColumns, List.sum_cons, List.sum_nil, chainSize, etaSize]
      ring
    · simp only [stepRows, List.sum_cons, List.sum_nil, chainSize]
      ring

theorem program_sized :
    (program p app n).Sized (checkColumns p app n).sum (checkRows p app n).sum := by
  rw [program, checks, List.range_eq_range']
  refine (listFC_sized_cons (digestCheck_sized _ _ _) (listFC_sized_cons (digestCheck_sized _ _ _)
    (stepsChecks_sized p app n n 0))).congr ?_ ?_
  · simp only [checkColumns, List.sum_cons, List.sum_flatten, List.map_replicate,
      List.sum_replicate, smul_eq_mul, stateSize]
  · simp only [checkRows, List.sum_cons, List.sum_flatten, List.map_replicate,
      List.sum_replicate, smul_eq_mul, stateSize]

/-- The block's own columns: the witness words, then the checks'. -/
def blockColumns : ℕ := wordCount p app n + (checkColumns p app n).sum

/-- The block's rows. -/
def blockRows : ℕ := (checkRows p app n).sum

theorem block_sized : (block p app n).k = blockColumns p app n ∧
    (block p app n).rows.length = blockRows p app n :=
  ⟨congrArg (wordCount p app n + ·) ((program_sized p app n).width _),
    (program_sized p app n).rows _⟩

end ProtogaLattice.Exec.Memory.MemoryApp
