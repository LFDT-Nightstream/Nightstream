import ProtogaLattice.Implementation.Export.Vectors.Vectors
import ProtogaLattice.Implementation.Transcript.FiatShamir.StepParts
import ProtogaLattice.Spec.Parameters.V1

/-!
# What the exporters share: v1's applications, a step's inputs and the JSON rendering

Decision record: `paper/decisions/DR-027-stacked-claims.md`, unit A5, which moved them here from
DR-015's step's exporters so that the step's exporters build on them without DR-015's step, which unit F4
deleted; `Implementation.Export.Vectors.LaneFsVectors` and `Implementation.Export.Vectors.LaneRunVectors` build on them today.

* `Export.Fs`: v1's ring, field and extension (`R2`, `F`, `E`, the non-residue `nr`), the sizes of
  the vectors (`ncB`, `kap`, `capL`, `foldT`, `kl`, `kh`, `paramWords`), the applications `App`
  (`boolApp`, `cubeApp`, `stateApp`, `quintApp`) and their CCSs, a step's inputs from a seed
  (`inputs`, `assignment`, `witness`), the duplex's outputs by one pass and by its oracle
  (`duplexOutputs`, `oracleOutputs`), and the JSON rendering (`felt`, `ring`, `appJson`,
  `patternJson`, `tagJson`, `tagCase`, `fsHeader`, `reasonStr`, `reduceWords`, `plusQ` and the
  others).
* `Export.Run`: the decider key's `seed` and a run on `stateCCS` (`StateRun`), its start `z0` and
  its states.

Like `Implementation.Export.Vectors.Vectors`, this module is untrusted glue: it chooses inputs and formats outputs.
-/

/-! ## The applications and the rendering of `Export.Fs` -/

namespace ProtogaLattice.Export.Fs

open ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.Protocols Lean

/-- v1's non-residue: `E = F_q[u]/(u^2 − 2)`. -/
def nr : ℕ := 2

instance : Fact q.Prime := ⟨Params.v1_prime⟩

instance : Fact (Odd q) := ⟨Nat.odd_iff.mpr (by decide)⟩

instance : Fact (NonSquare q nr) := ⟨nonSquare_v1⟩

/-- v1's extension field. -/
abbrev E := Fq2 q nr

/-- v1's ring, as the step's types write it. -/
abbrev R2 := RqC q 64

/-- A field element. -/
abbrev F := Fin q

/-- Π_NC's range parameter: `b = 2`, ternary fresh witnesses. -/
def ncB : ℕ := 2

/-- The commitments' height in these vectors. -/
def kap : ℕ := 2

/-- DR-002's cap on the folds per accumulator. -/
def capL : ℕ := 64

/-- The application's matrices: `A = B = C`, row `i` reading value `i`, so row `i` is
`z_i^2 − z_i`; row `0` reads the constant column, `1 · 1 − 1`. -/
def boolCells (ℓz : ℕ) : List (FqCell q (2 ^ ℓz) (2 ^ ℓz)) :=
  List.ofFn fun i : Fin (2 ^ ℓz) => ⟨i, i, 1⟩

/-- `boolCCS ℓz`: every one of the `2^ℓz` values is a bit, as R1CS over `F_q`. -/
def boolCCS (ℓz : ℕ) : FqCCS q (2 ^ ℓz) (2 ^ ℓz) 3 where
  mats _ := boolCells ℓz
  terms := [(1, [0, 1]), (-1, [2])]

/-- `cubeCCS`: four values `(1, a, a^2, a^3)`, as R1CS over `F_q`. Row 1 is `z_1 z_1 − z_2`, row 2
is `z_1 z_2 − z_3`, row 3 is `z_0 z_3 − z_3` (it reads the constant column), and row 0 is empty.
Its values are full-size field elements, so their encodings use up to all 41 digits. -/
def cubeCCS : FqCCS q (2 ^ 2) (2 ^ 2) 3 where
  mats := ![[⟨1, 1, 1⟩, ⟨2, 1, 1⟩, ⟨3, 0, 1⟩], [⟨1, 1, 1⟩, ⟨2, 2, 1⟩, ⟨3, 3, 1⟩],
    [⟨1, 2, 1⟩, ⟨2, 3, 1⟩, ⟨3, 3, 1⟩]]
  terms := [(1, [0, 1]), (-1, [2])]

/-- `stateCCS`: a step of state width `1` (DR-014), as R1CS over `F_q` on `z = (1, x, y, t)`, with
the input state `x`, the output state `y` and one private value `t`. Row 0 is `z_1 z_1 − z_3`, so
`t = x^2`; row 1 is `z_3 (z_1 + z_3) − (z_2 − z_1)`, so `y = x^4 + x^3 + x`; rows 2 and 3 are
empty. Every matrix has a cell in a public column and a cell in the private one, so a verifier
that drops `P_l(u)` for one matrix, or keeps the public cells in one matrix's claim rows, fails.
The cells are in circuit order, by row and then by column, as a step builder emits them. -/
def stateCCS : FqCCS q (2 ^ 2) (2 ^ 2) 3 where
  mats := ![[⟨0, 1, 1⟩, ⟨1, 3, 1⟩], [⟨0, 1, 1⟩, ⟨1, 1, 1⟩, ⟨1, 3, 1⟩],
    [⟨0, 3, 1⟩, ⟨1, 1, -1⟩, ⟨1, 2, 1⟩]]
  terms := [(1, [0, 1]), (-1, [2])]
  w := 1

/-- `stateCCS`'s step: `x ↦ x^4 + x^3 + x`. -/
def stateStep (x : F) : F :=
  x * x * x * x + x * x * x + x

/-- `stateCCS`'s honest values after the constant for the input state `x`: `(x, f x, x^2)`. -/
def stateValues (x : F) : List F :=
  [x, stateStep x, x * x]

/-- The first coefficient of a uniform ring element. -/
def uniformF : Gen F := do
  let x ← uniform
  pure ((List.ofFn x.coeff).headD 0)

/-- A bit for each value after the constant. -/
def bits (n : ℕ) : Gen (List F) :=
  (List.range n).mapM fun _ => do
    let x ← uniformF
    pure (Fin.ofNat q (x.val % 2))

/-- An application of these vectors: a square CCS over `F_q` on `2^ℓz` values with `s = 3`
matrices and degree `2`; how a case draws its values after the constant; and its step, the output
state it gives an input state, which is the empty state at state width `0`. -/
structure App where
  ℓz : ℕ
  cs : FqCCS q (2 ^ ℓz) (2 ^ ℓz) 3
  draw : Gen (List F)
  step : List F → List F := fun _ => []

/-- `boolCCS ℓz`, on uniform bits. -/
def boolApp (ℓz : ℕ) : App :=
  { ℓz, cs := boolCCS ℓz, draw := bits (2 ^ ℓz - 1) }

/-- `cubeCCS`, on the square and cube of a uniform element. -/
def cubeApp : App :=
  { ℓz := 2, cs := cubeCCS,
    draw := do
      let a ← uniformF
      pure [a, a * a, a * a * a] }

/-- `stateCCS`, on the honest values of a uniform input state. -/
def stateApp : App :=
  { ℓz := 2, cs := stateCCS, draw := stateValues <$> uniformF, step := List.map stateStep }

/-- The assignment `z` satisfies the application, and its output state is the step of its input
state. -/
def holds (a : App) (z : Fin (2 ^ a.ℓz) → F) : Bool :=
  a.cs.satC z && List.ofFn (a.cs.outOf z) == a.step (List.ofFn (a.cs.inOf z))

def felt (x : F) : Json := Json.str (toString x.val)

def felts (xs : List F) : Json := Json.arr (xs.map felt).toArray

def fq2 (x : E) : Json :=
  Json.arr #[Json.str (toString x.re.val), Json.str (toString x.im.val)]

def fq2s (xs : List E) : Json :=
  Json.arr (xs.map fq2).toArray

def ring (x : R2) : Json :=
  Json.arr (List.ofFn fun i => Json.str (toString (x.coeff i).val)).toArray

def rings (xs : List R2) : Json :=
  Json.arr (xs.map ring).toArray

def centred2 (x : R2) : Json :=
  Json.arr (List.ofFn fun i => toJson (centre (x.coeff i))).toArray

/-- An operation of an I/O pattern or a transcript, by kind, label and size. -/
def opJson (o : Op) : Json :=
  match o.kind with
  | .absorb => Json.mkObj [("kind", Json.str "absorb"), ("label", Json.str (hex o.label)),
      ("elements", felts (Duplex.elemsOfBytes o.payload))]
  | .squeeze => Json.mkObj [("kind", Json.str "squeeze"), ("label", Json.str (hex o.label)),
      ("sample", toJson (o.payload.headD 0).toNat),
      ("count", toJson (wordValue ((o.payload.drop 1).take 4)))]

def patternJson (o : Op) : Json :=
  match o.kind with
  | .absorb => Json.mkObj [("kind", Json.str "absorb"), ("label", Json.str (hex o.label)),
      ("count", toJson (wordValue o.payload))]
  | .squeeze => opJson o

def tagJson (t : F × F) : Json := felts [t.1, t.2]

/-- The bytes a tag hashes: DR-007's frames of the domain, the parameters and the pattern. -/
def tagInput (domain : String) (params : List ℕ) (pattern : List Op) : List UInt8 :=
  frames ((⟨.absorb, labelBytes "pgl/domain", labelBytes domain⟩ : Op) ::
    ⟨.absorb, labelBytes "pgl/params", params.flatMap (wordBytes 8)⟩ :: pattern)

/-- An application: its sizes, each matrix's cells, the terms, and its state width `w` when it is
not `0`, as `ccsWords` ends with it. -/
def appJson {ℓn ℓz s : ℕ} (cs : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s) : Json :=
  Json.mkObj ([("rows", toJson (2 ^ ℓn)), ("cols", toJson (2 ^ ℓz)),
    ("matrices", Json.arr (List.ofFn fun l => Json.arr ((cs.mats l).map fun c =>
      Json.mkObj [("row", toJson c.row.val), ("col", toJson c.col.val),
        ("val", felt c.val)]).toArray).toArray),
    ("terms", Json.arr (cs.terms.map fun T => Json.mkObj [("coeff", felt T.1),
      ("mats", Json.arr (T.2.map fun l => toJson l.val).toArray)]).toArray)] ++
    if cs.w = 0 then [] else [("w", toJson cs.w)])

/-- Every 8-byte word of `bs` reduced modulo `q`: what a verifier that skipped the canonical check
would read. -/
def reduceWords : List UInt8 → List UInt8
  | [] => []
  | b :: rest =>
    wordBytes 8 (wordValue ((b :: rest).take 8) % q) ++ reduceWords ((b :: rest).drop 8)
termination_by bs => bs.length
decreasing_by simp only [List.length_drop, List.length_cons]; omega

/-- `bs` with one word of `[a, b)` made non-canonical: the first word `w` with `w + q < 2^64` set to
`w + q`, which reads as the same element, or else the word at `a` set to `q`. -/
def plusQ (bs : List UInt8) (a b : ℕ) : List UInt8 :=
  let w := fun i => wordValue ((bs.drop (8 * i)).take 8)
  match ((List.range (b - a)).map (· + a)).find? fun i => w i + q < 2 ^ 64 with
  | some i => setWord bs i (w i + q)
  | none => setWord bs a q

end ProtogaLattice.Export.Fs

namespace ProtogaLattice.Export.Fs

open ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.Protocols Lean
open ProtogaLattice.Export.Fs (nr E R2 F ncB kap capL boolCells boolCCS cubeCCS
  stateCCS App boolApp cubeApp stateApp holds bits felt felts fq2 fq2s ring rings centred2
  patternJson tagJson appJson reduceWords plusQ tagInput)

/-- `t`, the length of `β`: the step has `(s + 1) · 2 = 8` claim rows. -/
def foldT : ℕ := 3

/-- The coefficient rounds' message length, `2b`. -/
def kl : ℕ := 2 * ncB

/-- `quintCCS ℓz`: every value is a root of `z^5 − z`, so a bit, as a CCS of degree 5 over `F_q`
with `A = I`: row `i` is `z_i^5 − z_i`. Its position rounds send `6` elements of `E`. -/
def quintCCS (ℓz : ℕ) : FqCCS q (2 ^ ℓz) (2 ^ ℓz) 3 where
  mats := ![boolCells ℓz, [], []]
  terms := [(1, [0, 0, 0, 0, 0]), (-1, [0])]

/-- `quintCCS 1`, on uniform bits. -/
def quintApp : App :=
  { ℓz := 1, cs := quintCCS 1, draw := bits 1 }

/-- A position round's message length, `max(2b, deg + 1)`. -/
def kh (a : App) : ℕ :=
  mergedKh ncB a.cs.degree

abbrev Witness (a : App) := Fin (2 ^ a.ℓz) → R2

/-- DR-007's parameter words at these sizes (DR-015 section 4): `Params.v1`'s, with `κ = 2`,
`m = 2^{ℓz}` for `2^{ℓz}` values, and `n = 3 ν = 6` for these applications' three matrices. -/
def paramWords (ℓz : ℕ) : List ℕ :=
  { Params.v1 with κ := kap, m := 2 ^ ℓz, n := 3 * 2 }.words

/-- The inputs of one step: the assignment, the fresh commitment, `pp` and a message `F`. -/
structure Inputs where
  z : List F
  fresh : List R2
  pp : List R2
  F : List R2

def inputs (a : App) (seed : UInt64) : Inputs :=
  runGen seed do
    let z ← a.draw
    let fresh ← uniforms kap
    let pp ← uniforms 1
    let F ← uniforms foldT
    pure ⟨1 :: z, fresh, pp, F⟩

def assignment (a : App) (x : Inputs) : Fin (2 ^ a.ℓz) → F :=
  fun i => x.z.getD i.val 0

def witness (a : App) (x : Inputs) : Witness a :=
  encodeC (N := 64) (assignment a x)

/-! ## Rendering -/

/-- A step file's header under the schema `pgl-vectors/fs/…`, which `Export.StackFs.header`
renames to its own family. -/
def fsHeader (name : String) (version : ℕ) (theorems : List String) (count : ℕ) :
    List (String × Json) :=
  [("schema", Json.str s!"pgl-vectors/fs/{name}/v{version}"), ("q", Json.str (toString q)),
    ("N", toJson N), ("nonresidue", toJson nr), ("hash", Json.str "Poseidon2"),
    ("width", toJson Poseidon2.v1.width), ("rate", toJson Duplex.rate),
    ("theorems", Json.arr (theorems.map Json.str).toArray), ("count", toJson count)]

/-! ## `transcript.json` -/

/-- The outputs of each request of a transcript, from one pass of the sponge. -/
def duplexOutputs (tag : F × F) (ops : List Op) : List (List F) :=
  (ops.foldl (fun (acc : (Duplex.State q × List F) × List (List F)) o =>
    let next := Duplex.step Duplex.v1 acc.1 o
    (next, if o.kind = .squeeze then acc.2 ++ [next.2] else acc.2))
    ((Duplex.init tag, []), [])).2

/-- The same outputs, each from `Duplex.oracle` on the transcript up to its request. -/
def oracleOutputs (tag : F × F) (ops : List Op) : List (List F) :=
  (List.range ops.length).filterMap fun i =>
    if (ops.getD i ⟨.absorb, [], []⟩).kind = .squeeze then
      some (Duplex.run Duplex.v1 tag (ops.take (i + 1))).2 else none

/-! ## `tags.json` -/

def tagCase (label domain : String) (params : List ℕ) (pat : List Op) : Json :=
  Json.mkObj [("label", Json.str label), ("domain", Json.str domain),
    ("params", Json.arr (params.map fun n => Json.str (toString n)).toArray),
    ("pattern", Json.arr (pat.map patternJson).toArray),
    ("input", Json.str (hex (tagInput domain params pat))),
    ("tag", tagJson (Duplex.tag (q := q) domain params pat))]

/-! ## `step_reject.json` -/

/-- A rejection reason as the vector files spell it. -/
def reasonStr : RejectReason → String
  | .indexAtCap => "index_at_cap"
  | .length => "length"
  | .nonCanonical => "non_canonical"
  | .finalCheck => "final_check"

end ProtogaLattice.Export.Fs

/-! ## The decider key's seed and the state runs of `Export.Run` -/

namespace ProtogaLattice.Export.Run

open ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.Protocols Lean
open ProtogaLattice.Export.Fs (F stateCCS stateStep)

/-- The decider key's seed: the bytes `0, 1, …, 31`. -/
def seed : List UInt8 :=
  (List.range 32).map Nat.toUInt8

/-- A run on `stateCCS`: its label, the SplitMix64 seed of its start and its number of steps. -/
structure StateRun where
  label : String
  seed : UInt64
  n : ℕ

/-- The start `z0`: one SplitMix64 word, reduced modulo `q`. -/
def StateRun.z0 (c : StateRun) : F :=
  Fin.ofNat q ((runGen c.seed (nexts 1)).headD 0).toNat

/-- The states `s_0 = z0, s_1, …, s_n`, each the step of the one before. -/
def StateRun.states (c : StateRun) : List F :=
  List.iterate stateStep c.z0 (c.n + 1)

end ProtogaLattice.Export.Run
