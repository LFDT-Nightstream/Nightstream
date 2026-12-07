import ProtogaLattice.Implementation.Circuits.Assembly.Assembly
import ProtogaLattice.Proofs.Circuits.Assembly.ChainApp
import ProtogaLattice.Foundations.Ring.Rq.Setup
import ProtogaLattice.Implementation.Export.Vectors.Fill
import ProtogaLattice.Implementation.Export.Vectors.Vectors

/-!
# The package exporter's generic parts: the golden seed and start, words, `pp` folded and the rendering

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phases 6b, 7e and 9b, and
`paper/decisions/DR-027-stacked-claims.md`, unit A5, which moved them here from DR-018's two-slot
package exporter so that `F'`'s package builds on them without the two-slot circuits;
`Implementation.Export.Circuits.LanePackageVectors` builds on them today.

* `seed`, `z0`: the golden vector's seed and the golden step's start.
* `putWord`, `wordBytes`: words as 8-byte little-endian bytes; `writeWords` writes them to a file a
  megabyte at a time.
* `ccsWordCount`, `foldWords`, `ccsBytes`, `ppDigestS`: a CCS's word count, its words folded where
  they are, its bytes and DR-011's `pgl/pp` on it, without the words as a list, each proved equal to
  the list's (`ccsWordCount_eq`, `foldWords_eq`, `ccsBytes_eq`, `ppDigestS_eq`).
* `encLin`, `encExpr`, `encBatches`: the prover's batches as words; `permsAreV1`: every batch's
  Poseidon2 is `v1`.
* `ofList`, `zOf`, `padded`, `readsLocal`, `regionWords`, `matVals`, `failingRows`: an assembly's
  assignment and region, and the rows that fail at an assignment.
* `columnsJson`, `elems`, `referenceJson`, `say`: the metadata's rendering and the emitter's log.

Like the other exporters, this module is untrusted glue.
-/

-- `F'`'s program and `pp` take most of a minute, so they run when `run` does, after its first
-- message, not as closed constants computed before `main`.
set_option compiler.extract_closed false

namespace ProtogaLattice.Export.Package

open ProtogaLattice.Exec ProtogaLattice.Exec.Circuit Lean

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_nonSquare_v1

/-! ## `F'` at `2^ℓ₁` -/

/-- The golden vector's seed, `0, 1, …, 31` (`Export.Golden.seed`). -/
def seed : List UInt8 :=
  (List.range 32).map Nat.toUInt8

/-- The golden step's start: 4 SplitMix64 words, seed 40, reduced modulo `q`. -/
def z0 : Fin 4 → Fin Q :=
  fun j => (((runGen 40 (nexts 4)).map fun v => Fin.ofNat Q v.toNat).getD j.val 0)

variable {ℓ₁ : ℕ} (h8 : 4 + 4 < 2 ^ ℓ₁) (B : Block Q 4)

/-! ## Words -/

/-- `v` as an 8-byte little-endian word. -/
def putWord (b : ByteArray) (v : ℕ) : ByteArray :=
  let x := v.toUInt64
  (List.range 8).foldl (fun b i => b.push (x >>> (8 * i).toUInt64).toUInt8) b

/-- Words as bytes. -/
def wordBytes (ws : List ℕ) : ByteArray :=
  ws.foldl putWord (ByteArray.emptyWithCapacity (8 * ws.length))

/-! ## A CCS's words, folded where they are

At `2^20` a step circuit's CCS has millions of words. As a list they take gigabytes, twice over
when `ppDigest` maps them into the field, so the emitter folds the CCS's cells where they are,
for `pp` and for the files, through functions proved equal to the list's. -/

/-- `(ccsWords C).length`, without building the words. -/
def ccsWordCount {n M s : ℕ} (C : FqCCS Q n M s) : ℕ :=
  4 + (C.terms.map fun T => 2 + T.2.length).sum +
    ((List.finRange s).map fun l => 1 + (C.mats l).length * 3).sum + if C.w = 0 then 0 else 1

theorem ccsWordCount_eq {n M s : ℕ} (C : FqCCS Q n M s) : ccsWordCount C = (ccsWords C).length := by
  unfold ccsWordCount ccsWords
  split_ifs <;> simp [List.length_flatMap] <;> omega

/-- `(ccsWords C).foldl f b`, folding each matrix's cells where they are. -/
def foldWords {β : Type} {n M s : ℕ} (f : β → ℕ → β) (b : β) (C : FqCCS Q n M s) : β :=
  let b := [n, M, s, C.terms.length].foldl f b
  let b := C.terms.foldl (fun b T => (T.1.val :: T.2.length :: T.2.map Fin.val).foldl f b) b
  let b := (List.finRange s).foldl (fun b l =>
    (C.mats l).foldl (fun b c => f (f (f b c.row.val) c.col.val) c.val.val)
      (f b (C.mats l).length)) b
  if C.w = 0 then b else f b C.w

theorem foldWords_eq {β : Type} {n M s : ℕ} (f : β → ℕ → β) (b : β) (C : FqCCS Q n M s) :
    foldWords f b C = (ccsWords C).foldl f b := by
  unfold foldWords ccsWords
  split_ifs <;> simp [List.foldl_append, List.foldl_flatMap]

/-- `wordBytes (ccsWords C)`, the bytes of `ccs.bin`, without the words as a list. -/
def ccsBytes {n M s : ℕ} (C : FqCCS Q n M s) : ByteArray :=
  foldWords putWord (ByteArray.emptyWithCapacity (8 * ccsWordCount C)) C

theorem ccsBytes_eq {n M s : ℕ} (C : FqCCS Q n M s) : ccsBytes C = wordBytes (ccsWords C) := by
  rw [ccsBytes, foldWords_eq, ccsWordCount_eq, wordBytes]

/-- One element absorbed into the sponge `S`'s state, its permutation called when the rate is
full. -/
def absorbStep (S : Duplex.Sponge Q) (st : Duplex.State Q) (w : ℕ) : Duplex.State Q :=
  (RoK.Duplex.absorbOne st (Fin.ofNat Q w)).run S.permute

/-- DR-011's `pgl/pp`, `ppDigest`, absorbing the CCS's words as `foldWords` folds them, then the
layout's words. -/
def ppDigestS {n M s : ℕ} (S : Duplex.Sponge Q) (params : List ℕ) (seed : List UInt8) (κ m : ℕ)
    (C : FqCCS Q n M s) (layout : List ℕ) : List UInt8 :=
  let tag := Duplex.tag (q := Q) ppDomainLabel params
    [Duplex.absorbPattern "pp/setup" 10, Duplex.absorbPattern "pp/ccs" (ccsWordCount C),
      Duplex.absorbPattern "pp/layout" layout.length, Duplex.squeezePattern "pp/digest" kindF 4]
  let st := layout.foldl (absorbStep S) (foldWords (absorbStep S)
    ((seedWords seed ++ [κ, m]).foldl (absorbStep S) (Duplex.init tag)) C)
  Duplex.bytesOfElems ((Prod.fst <$> RoK.Duplex.squeeze { st with squeezePos := Fin.last _ } 4).run
    S.permute)

theorem ppDigestS_eq {n M s : ℕ} (S : Duplex.Sponge Q) (params : List ℕ) (seed : List UInt8)
    (κ m : ℕ) (C : FqCCS Q n M s) (layout : List ℕ) :
    ppDigestS S params seed κ m C layout = ppDigest Q S params seed κ m C layout := by
  simp only [ppDigestS, ppDigest, ppPattern, ← ccsWordCount_eq, Duplex.hash, RoK.Duplex.hash,
    RoK.Duplex.absorb, RoK.OracleComp.bind_eq, RoK.OracleComp.run_bind, RoK.OracleComp.run_map,
    RoK.OracleComp.run_foldlM, List.foldl_map, foldWords_eq, List.foldl_append, Duplex.init]
  rfl

/-- A form: its constant, its term count, then each term's column and coefficient. -/
def encLin (f : Lin Q) : List ℕ :=
  f.const.val :: f.terms.length :: f.terms.flatMap fun t => [t.1, t.2.val]

/-- An expression, by tag: `0` a constant, `1` a form, `2` a sum, `3` a difference, `4` a product,
`5` a power (the exponent, then the base), `6` a finite sum (the count, then each summand), `7`
`ofNat` (the step count, each step as `0` and a divisor or `1` and a modulus, then the argument),
`8` `ofLimbs` (the limb count, the step count, the steps as for `7`, then each limb, least
significant first). -/
def encExpr : Expr Q → List ℕ
  | .const c => [0, c.val]
  | .lin f => 1 :: encLin f
  | .add a b => 2 :: encExpr a ++ encExpr b
  | .sub a b => 3 :: encExpr a ++ encExpr b
  | .mul a b => 4 :: encExpr a ++ encExpr b
  | .pow a k => 5 :: k :: encExpr a
  | .sum n f => 6 :: n :: (List.finRange n).flatMap fun i => encExpr (f i)
  | .ofNat a ops => 7 :: ops.length :: (ops.flatMap fun
      | .div d => [0, d]
      | .mod d => [1, d]) ++ encExpr a
  | .ofLimbs n f ops => 8 :: n :: ops.length :: (ops.flatMap fun
      | .div d => [0, d]
      | .mod d => [1, d]) ++ (List.finRange n).flatMap fun i => encExpr (f i)

/-- The prover's batches: each one's first column, its count and its recipe, `0` with an
expression per column or `1` with Poseidon2 `v1`'s trace on its input forms (their count, then
each form). -/
def encBatches (ops : List (Op Q)) : List ℕ :=
  ops.flatMap fun
    | .witness start count (.exprs e) =>
      start :: count :: 0 :: (List.range count).flatMap fun j => encExpr (e j)
    | .witness start count (.perm _ xs) => start :: count :: 1 :: xs.length :: xs.flatMap encLin
    | .row _ => []

/-- Every batch's Poseidon2 is `v1`, the only one the package's recipe `1` names. -/
def permsAreV1 (ops : List (Op Q)) : Bool :=
  ops.all fun
    | .witness _ _ (.perm P _) => P.width == Poseidon2.v1.width && P.alpha == Poseidon2.v1.alpha &&
        P.fullRounds == Poseidon2.v1.fullRounds && P.partialRounds == Poseidon2.v1.partialRounds &&
        P.roundConstants == Poseidon2.v1.roundConstants && P.diagonal == Poseidon2.v1.diagonal
    | _ => true

/-! ## The golden step -/

/-- A list of field elements read as `Fin n → Fin Q`. A function computed once as a list: a function
`Fin n → Fin Q` that computes its values, such as `ppElems` or `stateHash`, recomputes them at each
argument it is applied to. It is not inlined, so the list stays an argument the caller computes
once, not a definition the compiler moves into the closure. -/
@[noinline] def ofList {n : ℕ} (l : List (Fin Q)) : Fin n → Fin Q :=
  fun j => l.getD j.val 0

/-- The CCS assignment: `1`, the public states from the circuit's first 8 columns, the circuit's
columns (`ccsOf`), then the block's own columns. -/
def zOf (circuit own : Array (Fin Q)) : Array (Fin Q) :=
  #[1] ++ circuit.extract 0 8 ++ circuit ++ own

/-- `n` rounded up to a power of two, at least 2, as `StepBuilder` pads. -/
def padded (n : ℕ) : ℕ :=
  max 2 n.nextPowerOfTwo

/-- Every term of the block's rows reads a local column of the block, so `assemble` drops none. -/
def readsLocal (B : Block Q 4) : Bool :=
  B.rows.all fun r => [r.a, r.b, r.c, r.s].all fun f => f.terms.all (·.1 < B.width)

/-! ## The check -/

/-- The block's region of an assembled CCS, as words: in each matrix, its cell count from row `first`
on, then each such cell's row, column and value. -/
def regionWords {n M : ℕ} (cs : FqCCS Q n M 4) (first : ℕ) : List ℕ :=
  (List.finRange 4).flatMap fun l =>
    let cells := (cs.mats l).filter fun c => first ≤ c.row.val
    cells.length :: cells.flatMap fun c => [c.row.val, c.col.val, c.val.val]

/-- Each row's value of matrix `l` at `z`. -/
def matVals {n M : ℕ} (cs : FqCCS Q n M 4) (l : Fin 4) (z : Array (Fin Q)) : Array (Fin Q) :=
  (cs.mats l).foldl (fun acc c => acc.modify c.row.val (· + c.val * z.getD c.col.val 0))
    (Array.replicate n 0)

/-- The rows that fail at `z`: `A z ∘ B z + (S z)^7 ≠ C z`. -/
def failingRows {n M : ℕ} (cs : FqCCS Q n M 4) (z : Array (Fin Q)) : List ℕ :=
  let a := matVals cs 0 z
  let b := matVals cs 1 z
  let c := matVals cs 2 z
  let s := matVals cs 3 z
  (List.range n).filter fun i => a.getD i 0 * b.getD i 0 + s.getD i 0 ^ 7 ≠ c.getD i 0

/-! ## The files -/

/-- Names with their first columns from `0`, as JSON. -/
def columnsJson (l : List (String × ℕ)) : Json :=
  Json.arr (l.foldl (fun (acc : List Json × ℕ) (n, w) =>
    (acc.1 ++ [Json.mkObj [("name", Json.str n), ("column", toJson acc.2), ("width", toJson w)]],
      acc.2 + w)) ([], 0)).1.toArray

/-- Field elements as decimal strings. -/
def elems {n : ℕ} (v : Fin n → Fin Q) : Json :=
  Json.arr ((List.finRange n).map fun j => Json.str (toString (v j).val)).toArray

/-- The reference block's rule and sizes, at its own power of two `size` and with `words` words. -/
def referenceJson (B : Block Q 4) (size words : ℕ) : Json :=
  Json.mkObj [
    ("rule", Json.str "z_{i+1} is the first 4 elements of Poseidon2 v1 on z_i followed by 12 zeros"),
    ("size", toJson size), ("own_columns", toJson B.k), ("used_rows", toJson B.rows.length),
    ("ccs_words", toJson words)]

/-- `ws` as 8-byte little-endian words into `path`, a megabyte at a time, without the whole file's
bytes in memory. The bytes are `wordBytes ws`. -/
def writeWords (path : System.FilePath) (ws : List ℕ) : IO Unit :=
  IO.FS.withFile path .write fun h => do
    let mut buf := ByteArray.emptyWithCapacity (1 <<< 20)
    for w in ws do
      buf := putWord buf w
      if buf.size ≥ 1 <<< 20 then
        h.write buf
        buf := ByteArray.emptyWithCapacity (1 <<< 20)
    h.write buf

/-- Prints `msg` with the seconds since `t0`, at once. -/
def say (t0 : ℕ) (msg : String) : IO Unit := do
  IO.println s!"[{((← IO.monoMsNow) - t0) / 1000} s] {msg}"
  (← IO.getStdout).flush

end ProtogaLattice.Export.Package
