import ProtogaLattice.Implementation.Transcript.Encoding.Bytes
import Lean.Data.Json

/-!
# Test vectors for `R_q` at v1

`files` renders the JSON test vectors of `vectors/rq/` for v1's ring, the prime `q = 2^64 − 59`
and `X^64 + 1`, so `N = 64` (`Implementation.Export.Vectors.VectorsSpec` proves these constants equal `Params.v1`'s). `vectors/README.md` gives each file's schema and the theorem
behind it. Like `Foundations.Ring.Rq.Basic` and `Implementation.Transcript.Encoding.Bytes`, this module imports only Lean's own
libraries (`Lean.Data.Json` for the output).

This module is untrusted glue. It chooses inputs and formats outputs, and every output value is
the result of a function of `Foundations.Ring.Rq.Basic` or `Implementation.Transcript.Encoding.Bytes`, all of which have agreement theorems in
`Exec`. Inputs come from fixed lists and from SplitMix64 (`next`), a deterministic generator for
test inputs only, not for cryptography: state `s ← s + 0x9E3779B97F4A7C15`, output
`z ← (s ⊕ (s ≫ 30)) · 0xBF58476D1CE4E5B9`, `z ← (z ⊕ (z ≫ 27)) · 0x94D049BB133111EB`,
`z ⊕ (z ≫ 31)`, all modulo `2^64`. A uniform coefficient is an output reduced modulo `q`. Each
file has its own seed.

The emitter checks its own glue: an encoding must decode to the element it encodes, and every
case of `decode_reject.json` must be rejected. A failed check is an error and writes no file.
-/

namespace ProtogaLattice.Export

open ProtogaLattice.Exec Lean

/-- v1's modulus, the prime `2^64 − 59`. -/
def q : Nat := 18446744073709551557

/-- v1's ring degree: `X^64 + 1` has degree `64`. -/
def N : Nat := 64

instance : NeZero q := ⟨by decide⟩

/-- v1's ring, `RqC q 64 = ℤ_q[X]/(X^64 + 1)`. -/
abbrev R := RqC q 64

/-! ## Inputs -/

/-- A SplitMix64 state. -/
abbrev Gen := StateM UInt64

/-- The next SplitMix64 output. -/
def next : Gen UInt64 := modifyGet fun (s : UInt64) =>
  let s := s + 0x9E3779B97F4A7C15
  let z := (s ^^^ (s >>> 30)) * 0xBF58476D1CE4E5B9
  let z := (z ^^^ (z >>> 27)) * 0x94D049BB133111EB
  (z ^^^ (z >>> 31), s)

def nexts (n : Nat) : Gen (List UInt64) :=
  (List.range n).mapM fun _ => next

def ofList (l : List (Fin q)) : R :=
  RqC.ofFn fun i => l.getD i.val 0

def ofInts (l : List Int) : R :=
  RqC.ofFn fun i => ofInt (l.getD i.val 0)

/-- An element with uniform coefficients modulo `q`. -/
def uniform : Gen R := do
  let cs ← nexts N
  pure (ofList (cs.map fun v => Fin.ofNat q v.toNat))

/-- An element with centred coefficients in `[−B, B]`. -/
def small (B : Nat) : Gen R := do
  let cs ← nexts N
  pure (ofInts (cs.map fun v => ((v.toNat % (2 * B + 1) : Nat) : Int) - B))

def uniforms (n : Nat) : Gen (List R) :=
  (List.range n).mapM fun _ => uniform

def smalls (n B : Nat) : Gen (List R) :=
  (List.range n).mapM fun _ => small B

def bytes (n : Nat) : Gen (List UInt8) := do
  let vs ← nexts n
  pure (vs.map fun v => UInt8.ofNat v.toNat)

/-- `c X^j`. -/
def mono (j : Nat) (c : Int) : R :=
  RqC.ofFn fun i => if i.val = j then ofInt c else 0

/-- Every coefficient equal to `c`. -/
def const (c : Int) : R :=
  RqC.ofFn fun _ => ofInt c

/-- Hand-picked elements: units, monomials at both ends, the residues at the centring boundary
`(q − 1)/2` and `(q + 1)/2`, `−1`, and patterns. -/
def fixed : List (String × R) :=
  [("zero", 0), ("one", 1), ("x", mono 1 1), ("x63", mono 63 1), ("minus_x63", mono 63 (-1)),
    ("minus_one", -1), ("all_one", const 1), ("all_minus_one", const (-1)),
    ("all_half", const ((q - 1) / 2)), ("all_half_plus_one", const ((q + 1) / 2)),
    ("ramp", RqC.ofFn fun i => Fin.ofNat q i.val),
    ("alternating", RqC.ofFn fun i => if i.val % 2 = 0 then 1 else -1),
    ("all_two_pow_63", const (2 ^ 63))]

/-! ## Rendering -/

def hexChar (n : Nat) : Char :=
  if n < 10 then Char.ofNat (48 + n) else Char.ofNat (87 + n)

/-- Lowercase hexadecimal, two digits per byte. -/
def hex (bs : List UInt8) : String :=
  String.ofList (bs.flatMap fun b => [hexChar (b.toNat / 16), hexChar (b.toNat % 16)])

/-- A ring element: its `N` canonical coefficients as decimal strings. -/
def elem (x : R) : Json :=
  Json.arr (List.ofFn fun i => Json.str (toString (x.coeff i).val)).toArray

/-- The centred coefficients `centre x_i ∈ (−q/2, q/2]` as JSON integers. -/
def centred (x : R) : Json :=
  Json.arr (List.ofFn fun i => toJson (centre (x.coeff i))).toArray

def elems (xs : List R) : Json :=
  Json.arr (xs.map elem).toArray

/-- A file: header fields in order, then one case per line. -/
def render (header : List (String × Json)) (cases : List Json) : String :=
  let fields := header.map fun (key, v) => s!"{(Json.str key).compress}:{v.compress}"
  "{" ++ ",\n".intercalate fields ++ ",\n\"cases\":[\n" ++
    ",\n".intercalate (cases.map Json.compress) ++ "\n]}\n"

def header (name : String) (theorems : List String) (count : Nat)
    (extra : List (String × Json) := []) : List (String × Json) :=
  [("schema", Json.str s!"pgl-vectors/rq/{name}/v1"), ("q", Json.str (toString q)),
    ("N", toJson N)] ++ extra ++
    [("theorems", Json.arr (theorems.map Json.str).toArray), ("count", toJson count)]

/-! ## The theorems behind each file -/

/-- The theorems behind `ring.json`. -/
def ringTheorems : List String :=
  ["ProtogaLattice.Exec.RqC.toRq_add",
    "ProtogaLattice.Exec.RqC.toRq_sub",
    "ProtogaLattice.Exec.RqC.toRq_neg",
    "ProtogaLattice.Exec.RqC.toRq_mul",
    "ProtogaLattice.Exec.RqC.zcoeff_mul"]

/-- The theorems behind `norms.json`. -/
def normsTheorems : List String :=
  ["ProtogaLattice.Exec.RqC.infNorm_eq_negaInfNorm",
    "ProtogaLattice.Exec.RqC.oneNorm_eq_negaOneNorm",
    "ProtogaLattice.Exec.centre_eq_valMinAbs",
    "ProtogaLattice.Exec.RqC.isChallenge_iff_mem",
    "ProtogaLattice.Exec.mem_v1ChallengeSet"]

/-- The theorems behind `encode.json`. -/
def encodeTheorems : List String :=
  ["ProtogaLattice.Exec.RqC.getElem?_encode",
    "ProtogaLattice.Exec.RqC.length_encode",
    "ProtogaLattice.Exec.RqC.decode_eq_some_iff"]

/-- The theorems behind `encode_vec.json`. -/
def encodeVecTheorems : List String :=
  ["ProtogaLattice.Exec.RqC.encodeVec_eq_flatten",
    "ProtogaLattice.Exec.RqC.length_encodeVec",
    "ProtogaLattice.Exec.RqC.decodeVec_eq_some_iff"]

/-- The theorems behind `decode_reject.json`. -/
def decodeRejectTheorems : List String :=
  ["ProtogaLattice.Exec.RqC.decode_isSome_iff",
    "ProtogaLattice.Exec.RqC.decode_eq_some_iff",
    "ProtogaLattice.Exec.RqC.decodeVec_eq_some_iff"]

/-- The theorems behind `challenge.json`. -/
def challengeTheorems : List String :=
  ["ProtogaLattice.Exec.valMinAbs_challengeOfDraw",
    "ProtogaLattice.Exec.isChallenge_challengeOfDraw",
    "ProtogaLattice.Exec.toRq_challengeOfDraw_mem",
    "ProtogaLattice.Exec.card_fiber_challengeOfDraw",
    "ProtogaLattice.Exec.mem_v1ChallengeSet"]

/-- The theorems behind `ajtai.json`. -/
def ajtaiTheorems : List String :=
  ["ProtogaLattice.Exec.RqC.toRq_commit",
    "ProtogaLattice.Exec.RqC.commit_eq_mulVec",
    "ProtogaLattice.Exec.RqC.ofRowMajor_rowMajor",
    "ProtogaLattice.Exec.getElem?_rowMajor"]

/-- Every theorem a vector file names; `tests/Exec/ExecRq.lean` checks that each one exists. -/
def allTheorems : List String :=
  ringTheorems ++ normsTheorems ++ encodeTheorems ++ encodeVecTheorems ++
    decodeRejectTheorems ++ challengeTheorems ++ ajtaiTheorems

/-! ## Files -/

/-- The value of a generator run from `seed`. -/
def runGen {α : Type} (seed : UInt64) (m : Gen α) : α :=
  Id.run (m.run' seed)

def ringCase (label : String) (x y : R) : Json :=
  Json.mkObj [("label", Json.str label), ("a", elem x), ("b", elem y), ("add", elem (x + y)),
    ("sub", elem (x - y)), ("neg_a", elem (-x)), ("mul", elem (x * y))]

/-- Every ordered pair of the first ten fixed elements, then 100 uniform pairs. -/
def ringFile : String :=
  let fx := fixed.take 10
  let pairs := fx.flatMap fun (n₁, x) => fx.map fun (n₂, y) => ringCase s!"{n₁}*{n₂}" x y
  let rnd : List Json := runGen 1 do
    let xs ← uniforms 100
    let ys ← uniforms 100
    pure ((xs.zip ys).zipIdx.map fun ((x, y), i) => ringCase s!"uniform_{i}" x y)
  let cases := pairs ++ rnd
  render (header "ring" ringTheorems cases.length) cases

def normCase (label : String) (x : R) : Json :=
  Json.mkObj [("label", Json.str label), ("x", elem x), ("centred", centred x),
    ("inf_norm", Json.str (toString (RqC.infNorm x))),
    ("one_norm", Json.str (toString (RqC.oneNorm x))),
    ("is_challenge", Json.bool (RqC.isChallenge x))]

/-- The fixed elements, 40 uniform elements, and 20 elements at each of the centred bounds
`1`, the challenges' `2`, `T = 128`, v1's `γ = 8192` and `2^62`. -/
def normFile : String :=
  let fx := fixed.map fun (n, x) => normCase n x
  let rnd : List Json := runGen 2 do
    let us ← uniforms 40
    let mut out := us.zipIdx.map fun (x, i) => normCase s!"uniform_{i}" x
    for B in [1, 2, 128, 8192, 2 ^ 62] do
      let xs ← smalls 20 B
      out := out ++ xs.zipIdx.map fun (x, i) => normCase s!"small_{B}_{i}" x
    pure out
  let cases := fx ++ rnd
  render (header "norms" normsTheorems cases.length) cases

def encodeCase (label : String) (x : R) : Except String Json := do
  let bs := RqC.encode x
  unless RqC.decode bs == some x do throw s!"encode.json {label}: decode does not invert encode"
  pure (Json.mkObj [("label", Json.str label), ("x", elem x), ("bytes", Json.str (hex bs))])

/-- The fixed elements and 50 uniform elements. -/
def encodeFile : Except String String := do
  let us : List R := runGen 4 (uniforms 50)
  let inputs : List (String × R) := fixed ++ us.zipIdx.map fun (x, i) => (s!"uniform_{i}", x)
  let cases ← inputs.mapM fun (n, x) => encodeCase n x
  pure (render (header "encode" encodeTheorems cases.length) cases)

def encodeVecCase (label : String) (v : List R) : Except String Json := do
  let f : Fin v.length → R := fun c => v[c]
  let bs := RqC.encodeVec f
  unless (RqC.decodeVec (q := q) (N := 64) v.length bs).map List.ofFn == some v do
    throw s!"encode_vec.json {label}: decodeVec does not invert encodeVec"
  pure (Json.mkObj [("label", Json.str label), ("m", toJson v.length), ("v", elems v),
    ("bytes", Json.str (hex bs))])

/-- The empty vector and five uniform vectors of each length `1, …, 4`. -/
def encodeVecFile : Except String String := do
  let vs : List (String × List R) := runGen 5 do
    let mut out := [("empty", [])]
    for m in [1, 2, 3, 4] do
      for i in List.range 5 do
        let v ← uniforms m
        out := out ++ [(s!"m{m}_{i}", v)]
    pure out
  let cases ← vs.mapM fun (n, v) => encodeVecCase n v
  pure (render (header "encode_vec" encodeVecTheorems cases.length) cases)

/-- `bs` with the 8-byte word at index `i` replaced by the little-endian bytes of `v`. -/
def setWord (bs : List UInt8) (i v : Nat) : List UInt8 :=
  bs.take (8 * i) ++ wordBytes 8 v ++ bs.drop (8 * i + 8)

def rejectCase (label : String) (m : Option Nat) (bs : List UInt8) : Except String Json := do
  let accepted := match m with
    | none => (RqC.decode (q := q) (N := 64) bs).isSome
    | some m => (RqC.decodeVec (q := q) (N := 64) m bs).isSome
  if accepted then throw s!"decode_reject.json {label}: the decoder accepts the input"
  pure (Json.mkObj [("label", Json.str label),
    ("target", Json.str (if m.isSome then "vec" else "ring")),
    ("m", match m with | none => Json.null | some m => toJson m), ("bytes", Json.str (hex bs))])

/-- Inputs the decoders must reject: wrong lengths, and words `≥ q` (from `q` to `2^64 − 1`) in
an otherwise valid encoding, for `decode` and for `decodeVec` with `m = 2`. -/
def rejectFile : Except String String := do
  let (base, extra, noise, vbase) : R × List UInt8 × List UInt64 × List R := runGen 6 do
    let base ← uniform
    let extra ← bytes 8
    let noise ← nexts 24
    let v ← uniforms 2
    pure (base, extra, noise, v)
  let enc := RqC.encode base
  let lengths : List (String × List UInt8) :=
    [("empty", []), ("one_byte", enc.take 1), ("one_word", enc.take 8),
      ("missing_last_byte", enc.take 511), ("missing_last_word", enc.take 504),
      ("extra_byte", enc ++ extra.take 1), ("extra_word", enc ++ extra),
      ("two_elements", enc ++ enc), ("half", enc.take 256)]
  let bad : List Nat := [q, q + 1, q + 29, 2 ^ 64 - 1]
  let words := (bad.flatMap fun v => [0, 1, 31, 63].map fun i =>
      (s!"word_{i}_value_{v}", setWord enc i v)) ++
    noise.zipIdx.map fun (r, j) =>
      (s!"word_{j % 64}_noncanonical_{j}", setWord enc (j % 64) (q + r.toNat % (2 ^ 64 - q)))
  let venc := RqC.encodeVec (q := q) (N := 64) fun c : Fin 2 => vbase.getD c.val 0
  let vecs : List (String × List UInt8) :=
    [("vec_empty", []), ("vec_one_element", venc.take 512),
      ("vec_missing_last_byte", venc.take 1023), ("vec_extra_byte", venc ++ extra.take 1),
      ("vec_three_elements", venc ++ enc), ("vec_word_0_value_q", setWord venc 0 q),
      ("vec_word_64_value_q", setWord venc 64 q),
      ("vec_word_127_value_max", setWord venc 127 (2 ^ 64 - 1))]
  let ringCases ← (lengths ++ words).mapM fun (n, bs) => rejectCase n none bs
  let vecCases ← vecs.mapM fun (n, bs) => rejectCase n (some 2) bs
  let cases := ringCases ++ vecCases
  pure (render (header "decode_reject" decodeRejectTheorems cases.length) cases)

def challengeCase (label : String) (xs : List Nat) : Json :=
  let c : R := challengeOfDraw fun k : Fin 5 => Fin.ofNat q (xs.getD k.val 0)
  Json.mkObj [("label", Json.str label),
    ("elements", Json.arr (xs.map fun w => Json.str (toString w)).toArray), ("challenge", elem c),
    ("centred", centred c), ("is_challenge", Json.bool (RqC.isChallenge c))]

/-- Draws of five elements that pin the lanes' order, lane 0 least significant, and the base-5
digits with their offset `2`: `0`, `1`, `4` and `5` in lane 0, `q − 1` in lane 0 and in every lane,
`1` in each other lane alone, and the lanes of `5^64 − 1` and of `5^64`; then 150 uniform draws. -/
def challengeFile : String :=
  let lanes (n : Nat) : List Nat := (List.range 5).map fun k => n / q ^ k % q
  let lane (k v : Nat) : List Nat := (List.range 5).map fun j => if j = k then v else 0
  let fx : List (String × List Nat) :=
    [("all_0", lane 0 0), ("lane_0_is_1", lane 0 1), ("lane_0_is_4", lane 0 4),
      ("lane_0_is_5", lane 0 5), ("lane_0_is_q_minus_1", lane 0 (q - 1)),
      ("all_q_minus_1", List.replicate 5 (q - 1)), ("lane_1_is_1", lane 1 1),
      ("lane_2_is_1", lane 2 1), ("lane_3_is_1", lane 3 1), ("lane_4_is_1", lane 4 1),
      ("five_pow_64_minus_1", lanes (5 ^ 64 - 1)), ("five_pow_64", lanes (5 ^ 64))]
  let rnd : List (String × List Nat) := runGen 7 <| (List.range 150).mapM fun i => do
    let vs ← nexts 5
    pure (s!"uniform_{i}", vs.map fun v => v.toNat % q)
  let cases := (fx ++ rnd).map fun (n, xs) => challengeCase n xs
  render (header "challenge" challengeTheorems cases.length [("elements", toJson 5)]) cases

def ajtaiCase (label : String) (κ m : Nat) (A : List R) (w : List R) : Json :=
  let Am : Fin κ → Fin m → R := RqC.ofRowMajor κ m A
  let cm := List.ofFn (RqC.commit Am fun j => w.getD j.val 0)
  Json.mkObj [("label", Json.str label), ("kappa", toJson κ), ("m", toJson m),
    ("A", elems (rowMajor Am)), ("w", elems w), ("commitment", elems cm)]

/-- Commitments `A w` with uniform `A`, and `w` of centred norm at most 1 or uniform. -/
def ajtaiFile : String :=
  let shapes : List (Nat × Nat) := [(1, 1), (1, 3), (2, 3), (3, 2), (2, 4)]
  let cases : List Json := runGen 8 do
    let mut out := []
    for (κ, m) in shapes do
      for i in List.range 4 do
        let A ← uniforms (κ * m)
        let w ← if i % 2 = 0 then smalls m 1 else uniforms m
        out := out ++ [ajtaiCase s!"k{κ}_m{m}_{i}" κ m A w]
    pure out
  render (header "ajtai" ajtaiTheorems cases.length) cases

/-- Every vector file, by name. -/
def files : Except String (List (String × String)) := do
  pure [("ring.json", ringFile), ("norms.json", normFile), ("encode.json", ← encodeFile),
    ("encode_vec.json", ← encodeVecFile), ("decode_reject.json", ← rejectFile),
    ("challenge.json", challengeFile), ("ajtai.json", ajtaiFile)]

end ProtogaLattice.Export
