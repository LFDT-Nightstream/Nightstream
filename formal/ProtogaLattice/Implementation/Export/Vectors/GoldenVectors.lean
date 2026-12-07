import ProtogaLattice.Implementation.Export.Vectors.Common
import ProtogaLattice.Implementation.CCS.Computation.Poseidon2
import ProtogaLattice.Implementation.IVC.Verifier.Key.DeciderKey
import ProtogaLattice.Implementation.Folding.Lane.Computation.Layout

/-!
# The Poseidon2 golden circuit and its setup

DR-009 (`paper/decisions/DR-009-field-circuits-golden-vector.md`, items 4 to 6) and DR-014
(`paper/decisions/DR-014-public-state-linked-runs.md`, decision 9): DR-008's Poseidon2 permutation
from an input state of 16 elements to its output state, written as a CCS over `F_q` (DR-010), with
the commitment key and the public-parameter digest of DR-011. `Export.LaneGolden` folds a run of it
on DR-030's step and writes these files with its own; `vectors/README.md` gives each file's schema.

`Export.Golden` holds the circuit, the decider key and the run's states. The sizes are v1's
(`Params.v1`: `q = 2^64 − 59`, `N = 64`, `κ = 17`, `b = 2`, `T = 128`, `L = 64`, DR-008's
transcript) with the circuit's own: `m = 256` witness entries and as many rows, `s = 2` matrices,
degree `7`, so the rounds send `kh = max(2b, 7 + 1) = 8` elements of `E`. The tags absorb DR-007's
parameter words at this shape: `q, 64, 17, 256, 4, 1, 1, 2, 64, 1, 2, 128` (`paramWords`).

* `golden/poseidon2/circuit.json`: the circuit, its symbolic outputs, its `ccs_words` and an
  example permutation.
* `golden/poseidon2/setup.json`: the seed, sample key elements (`keyElement`), and the
  public-parameter digest (`ppDigest`) with its tag, under these parameter words, with the golden
  run's layout words: every column on its own element, the span layout with no spans after the
  circuit's `2^8` columns (`layWords`).

The expected outputs are the specification's: `Poseidon2.circuit_complete` for each assignment,
`coeff_keyElement` for the key and `ppDigest_binds` for the digest. Like `Implementation.Export.Vectors.Vectors`, this
module is untrusted glue. Every output is a value of `keyElement`, `ppDigest`, `Poseidon2.circuit`
or `Poseidon2.honest`, and `pgl/pp` and the key are the decider key's (`DeciderKey.pp`, `.key`).
The start `z0` is SplitMix64's, seed 40.
-/

/-! ## The circuit, the setup and the run's states -/

namespace ProtogaLattice.Export.Golden

open ProtogaLattice.Exec ProtogaLattice.Relations ProtogaLattice.Protocols Lean
open ProtogaLattice.Export.Fs (nr R2 F felt felts ring tagJson appJson)
open scoped Matrix

/-- `M = 2^8` columns: the constant, the input and output states and 150 S-box outputs. -/
def ellz : ℕ := 8

/-- v1's commitment height. -/
def kap : ℕ := 17

/-- Π_NC's range parameter. -/
def ncB : ℕ := 2

/-- DR-002's cap on the folds per accumulator. -/
def capL : ℕ := 64

/-- The number of steps. -/
def steps : ℕ := 3

/-- The state width: Poseidon2's 16 elements. -/
def width : ℕ := 16

/-- The seed: the bytes `0, 1, …, 31`. -/
def seed : List UInt8 :=
  (List.range 32).map Nat.toUInt8

/-- The run's start `z0`: 16 SplitMix64 words, seed 40, reduced modulo `q`. -/
def z0 : List F :=
  (runGen 40 (nexts width)).map fun v => Fin.ofNat q v.toNat

/-- Each step's input state: `z0, permute z0, permute² z0`. -/
def inputs : List (List F) :=
  List.iterate (Poseidon2.permute Poseidon2.v1) z0 steps

/-- An assignment's columns, stored. -/
def assignment (x : List F) : Array F :=
  ((Poseidon2.honestList Poseidon2.v1 x).take (2 ^ ellz)).toArray

/-- An assignment as the circuit reads it. -/
def zOf (za : Array F) : Fin (2 ^ ellz) → F :=
  fun c => za.getD c.val 0

def circuitTheorems : List String :=
  ["ProtogaLattice.Exec.Poseidon2.satC_circuit_iff", "ProtogaLattice.Exec.Poseidon2.circuit_sound",
    "ProtogaLattice.Exec.Poseidon2.circuit_complete", "ProtogaLattice.Exec.Poseidon2.traceRun_fst",
    "ProtogaLattice.Exec.Poseidon2.sboxCount_v1",
    "ProtogaLattice.Exec.Poseidon2.row_lt_of_mem_circuit",
    "ProtogaLattice.Exec.Poseidon2.length_honestList"]

def setupTheorems : List String :=
  ["ProtogaLattice.Exec.coeff_keyElement", "ProtogaLattice.Exec.count_reject",
    "ProtogaLattice.Exec.ppDigest_binds"]

/-- Every theorem the circuit's and the setup's files name; `tests/Exec/ExecGolden.lean` checks
each exists. -/
def allTheorems : List String :=
  circuitTheorems ++ setupTheorems

/-- Key elements recorded as known answers. -/
def samples : List (ℕ × ℕ) :=
  [(0, 0), (0, 1), (1, 0), (0, 511), (53, 0), (53, 511), (17, 300)]

/-- The circuit, square: `m = 256` columns and as many rows. -/
def ccs : FqCCS q (2 ^ ellz) (2 ^ ellz) 2 :=
  Poseidon2.circuit Poseidon2.v1 width (2 ^ ellz) (2 ^ ellz)

/-- The position rounds' message length, `max(2b, deg + 1)`: `8` for the circuit's degree `7`. -/
def kh : ℕ := mergedKh ncB ccs.degree

/-- DR-007's parameter words at the golden circuit's shape (DR-015 section 4): `Params.v1`'s
words with `m = 256` and `n = sν = 4` claim rows of the CCS, and `d = 1`. -/
def paramWords : List ℕ :=
  { Params.v1 with m := 2 ^ ellz, n := 2 * 2 }.words

/-- DR-014's decider key: the seed and the circuit, whose 32 state columns fit its 256. -/
def dk : DeciderKey q (2 ^ ellz) (2 ^ ellz) 2 :=
  ⟨seed, ccs, by decide⟩

/-- The decider key's commitment key, computed once. -/
def keyRows : Array (Array R2) :=
  Array.ofFn fun i : Fin kap => Array.ofFn fun j : Fin (2 ^ ellz) => dk.key 64 kap i j

/-- The key, read from `keyRows`. -/
def key : Matrix (Fin kap) (Fin (2 ^ ellz)) R2 :=
  fun i j => (keyRows.getD i.val #[]).getD j.val 0

/-- The golden run's layout words in `pp` (`pp/layout`): the span layout with every column before
`2^8` a field value and no spans (`Export.LaneGolden.lay`). -/
def layWords : List ℕ :=
  spanWords (2 ^ ellz) []

/-- The statement's `pgl/pp`: DR-011's digest of the seed, `κ`, `m`, the circuit and the layout's
words, under these parameter words. -/
def pp : List UInt8 :=
  dk.pp Duplex.v1 paramWords kap layWords

/-- The final check's bound after the run: `n T (b − 1)`. -/
def bound : ℕ :=
  steps * Params.v1.T * (ncB - 1)

/-- A file's header: `circuit.json` at version `1` and `setup.json` at `2`. -/
def header (name : String) (version : ℕ) (theorems : List String) (count : ℕ) :
    List (String × Json) :=
  [("schema", Json.str s!"pgl-vectors/golden/poseidon2/{name}/v{version}"),
    ("q", Json.str (toString q)), ("N", toJson N), ("nonresidue", toJson nr),
    ("hash", Json.str "Poseidon2"), ("theorems", Json.arr (theorems.map Json.str).toArray),
    ("count", toJson count)]

def formJson (f : Poseidon2.Form q (2 ^ ellz)) : Json :=
  Json.arr ((List.finRange (2 ^ ellz)).filterMap fun c =>
    if f.coeffs.get c = 0 then none else some (Json.arr #[toJson c.val, felt (f.coeffs.get c)])).toArray

def circuitFile : String :=
  let forms := (Poseidon2.symRun (q := q) Poseidon2.v1 width (2 ^ ellz)).forms
  render (header "circuit" 1 circuitTheorems 1) [Json.mkObj [
    ("width", toJson width), ("alpha", toJson Poseidon2.v1.alpha),
    ("full_rounds", toJson Poseidon2.v1.fullRounds),
    ("partial_rounds", toJson Poseidon2.v1.partialRounds), ("inputs_from", toJson 1), ("outputs_from", toJson (1 + width)),
    ("sboxes_from", toJson (1 + width + width)), ("sboxes", toJson (Poseidon2.symRun (q := q) Poseidon2.v1 width (2 ^ ellz)).inputs.length),
    ("app", appJson ccs), ("outputs", Json.arr (forms.map formJson).toArray),
    ("ccs_words", toJson (ccsWords ccs).length), ("example_inputs", felts z0),
    ("example_outputs", felts (Poseidon2.permute Poseidon2.v1 z0))]]

def setupFile : String :=
  render (header "setup" 2 setupTheorems samples.length) (samples.map fun (i, j) => Json.mkObj [
    ("setup_id", Json.str setupId), ("seed", Json.str (hex seed)), ("kappa", toJson kap),
    ("m", toJson (2 ^ ellz)), ("i", toJson i), ("j", toJson j),
    ("element", ring (keyElement q 64 seed i j)),
    ("pp_params", Json.arr (paramWords.map fun n => Json.str (toString n)).toArray),
    ("pp_layout", Json.arr (layWords.map toJson).toArray),
    ("pp_tag", tagJson (Duplex.tag (q := q) ppDomainLabel paramWords (ppPattern ccs layWords))),
    ("pp", felts (Duplex.elemsOfBytes pp))])

end ProtogaLattice.Export.Golden
