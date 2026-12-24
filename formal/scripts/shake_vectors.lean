import ProtogaLattice.Proofs.Transcript.Hash.Keccak
import ProtogaLattice.Implementation.Export.Vectors.Vectors

/-!
# `pgl-shake-vectors`

`lake exe pgl-shake-vectors [DIR]` writes `shake.json` into `DIR`, by default `../vectors/shake`,
which is the repository's `vectors/shake/` when run from `formal/`. `vectors/README.md` gives the
schema.

Every output is `shake128` or `shake256` of `Implementation.Transcript.Hash.Keccak`, the functions
that `length_shake128`, `length_shake256`, `take_shake128` and `take_shake256` are about.
The emitter checks the length of each output and each prefix pair.
A failed check is an error and writes no file.
The choice of inputs and the rendering are untrusted glue.
-/

namespace ShakeVectors

open Lean ProtogaLattice
open ProtogaLattice.Exec (shake128 shake256 length_shake128 length_shake256 take_shake128
  take_shake256)

/-- An input and an output length. -/
abbrev Query := List UInt8 × Nat

/-- The `n` bytes `i % 251` for `i < n`, as in `tests/Exec/ExecHash.lean`. -/
def testBytes (n : Nat) : List UInt8 :=
  (List.range n).map fun i => (i % 251).toUInt8

def abc : List UInt8 := "abc".toUTF8.toList

structure Xof where
  rate : Nat
  hash : List UInt8 → Nat → List UInt8
  /-- The queries that `tests/Exec/ExecHash.lean` guards. -/
  guarded : List Query

def shake128Xof : Xof where
  rate := Exec.Keccak.shake128Rate
  hash := shake128
  guarded :=
    [(abc, 32), (testBytes 0, 32), (testBytes 0, 200), (testBytes 167, 32), (testBytes 168, 32),
      (testBytes 168, 169), (testBytes 169, 64), (testBytes 336, 200), (testBytes 1000, 64)]

def shake256Xof : Xof where
  rate := Exec.Keccak.shake256Rate
  hash := shake256
  guarded :=
    [(abc, 32), (abc, 64), (testBytes 0, 32), (testBytes 0, 64), (testBytes 0, 300),
      (testBytes 135, 32), (testBytes 135, 136), (testBytes 136, 32), (testBytes 136, 137),
      (testBytes 137, 64), (testBytes 137, 300), (testBytes 272, 32), (testBytes 272, 136),
      (testBytes 1000, 64), (testBytes 1000, 137), (testBytes 1000, 300)]

/-- Inputs and output lengths of zero, one, one block less one, one block, one block and one, two
blocks, and two blocks and one for the outputs. -/
def boundaries (rate : Nat) : List Query :=
  let inputs := [testBytes 0, abc, testBytes (rate - 1), testBytes rate, testBytes (rate + 1),
    testBytes (2 * rate)]
  let lengths := [0, 1, rate - 1, rate, rate + 1, 2 * rate, 2 * rate + 1]
  inputs.flatMap fun input => lengths.map fun n => (input, n)

/-- An input with a shorter and a longer output length. -/
def prefixPairs (rate : Nat) : List (List UInt8 × Nat × Nat) :=
  (abc, 32, 64) ::
    [(0, 1), (1, rate - 1), (rate - 1, rate), (rate, rate + 1), (rate + 1, 2 * rate),
      (2 * rate, 2 * rate + 1), (50, 200), (200, 3 * rate + 1)].map fun (m, n) =>
      (testBytes (rate + 1), m, n)

def queries (x : Xof) : List Query :=
  (x.guarded ++ boundaries x.rate ++
    (prefixPairs x.rate).flatMap fun (input, m, n) => [(input, m), (input, n)]).eraseDups

def caseJson (x : Xof) (query : Query) : Except String Json := do
  let (input, n) := query
  let output := x.hash input n
  unless output.length == n do
    throw s!"rate {x.rate}: {output.length} bytes for a request of {n}"
  pure <| Json.mkObj [("rate", toJson x.rate), ("input_hex", toJson (Export.hex input)),
    ("out_len", toJson n), ("output_hex", toJson (Export.hex output))]

def pairJson (x : Xof) (pair : List UInt8 × Nat × Nat) : Except String Json := do
  let (input, m, n) := pair
  unless decide (m ≤ n) && (x.hash input n).take m == x.hash input m do
    throw s!"rate {x.rate}: the {m}-byte output is not a prefix of the {n}-byte output"
  pure <| Json.mkObj [("rate", toJson x.rate), ("input_hex", toJson (Export.hex input)),
    ("short_len", toJson m), ("long_len", toJson n)]

def theorems : List String :=
  [``length_shake128, ``length_shake256, ``take_shake128, ``take_shake256].map Name.toString

def file : Except String String := do
  let xofs := [shake128Xof, shake256Xof]
  let cases := (← xofs.mapM fun x => (queries x).mapM (caseJson x)).flatten
  let pairs := (← xofs.mapM fun x => (prefixPairs x.rate).mapM (pairJson x)).flatten
  pure <| Export.render
    [("schema", toJson "pgl-vectors/shake/v1"), ("theorems", toJson theorems),
      ("count", toJson cases.length), ("prefix_pairs", toJson pairs)] cases

end ShakeVectors

def main (args : List String) : IO UInt32 := do
  let dir : System.FilePath ← match args with
    | [] => pure "../vectors/shake"
    | [d] => pure d
    | _ => do
      IO.eprintln "usage: pgl-shake-vectors [DIR]"
      return 2
  match ShakeVectors.file with
  | .error e =>
    IO.eprintln s!"pgl-shake-vectors: {e}"
    return 1
  | .ok content =>
    IO.FS.createDirAll dir
    IO.FS.writeFile (dir / "shake.json") content
    IO.println s!"wrote {dir / "shake.json"}"
    return 0
