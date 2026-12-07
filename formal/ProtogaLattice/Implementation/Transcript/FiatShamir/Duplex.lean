import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2
import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2Fast
import ProtogaLattice.Spec.Transcript.FiatShamir.Transcript
import ProtogaLattice.Spec.Transcript.Duplex.Model

/-!
# DR-008's duplex sponge over `F_q`, executable

DR-008 (`paper/decisions/DR-008-recursion-transcript.md`) reads every challenge from a duplex
sponge over `F_q` with the Poseidon2 permutation (`Implementation.Transcript.Hash.Poseidon2`), of rate 12 and
capacity 4. The sponge is `Spec.Transcript.Duplex.Model`, a computation whose queries are the permutation's calls.
This module answers the calls with a permutation and runs the sponge on transcripts.

* `Sponge q`: a permutation of `Block q`, the states of rate 12 and capacity 4. `v1` is DR-008's,
  Poseidon2 on the state's 16 elements, the rate first (`ofBlock`, `toBlock`). DR-013's
  permutation step answers the same calls with a uniform permutation.
* `State q`: `Spec.Transcript.Duplex.Model`'s state. `init tag` puts the two-element domain tag in the capacity's
  first two elements (`rootOf`), with the absorb position `0` and the squeeze position `12`.
* `step`, `run`: a transcript's operations through the sponge, each one `RoK.Duplex.step` with the
  permutation answering its calls. An absorb's payload is read as 8-byte little-endian words, one
  element each, and a request for `count` samples of kind `sk` squeezes `sampleElems sk · count`
  elements (`opOf`). `run_eq`: `run` is the one computation `RoK.Duplex.run` on the transcript's
  operations. `oracle` returns the last request's elements as 8-byte words, so
  `Transcript.squeeze` with `oracle` is DR-008's transcript.
* `tag`: the first 16 bytes of SHAKE256 of DR-007's frames of the I/O pattern (the domain, the
  parameters, and each operation with an absorb's payload replaced by its element count), as two
  words reduced mod `q`. It is a constant of the parameter set.
  `patternSize` reads a pattern's operation as a sponge operation of that size, so a pattern
  gives the permutation's calls (`Proofs.Transcript.FiatShamir.Spec`, `calls_opOf`).
* `hash`: the sponge as a hash, as for DR-008's accumulator digest.
-/

namespace ProtogaLattice.Exec

namespace Duplex

/-- DR-008's rate. -/
abbrev rate : Nat := 12

/-- DR-008's capacity. -/
abbrev capacity : Nat := 4

/-- A state of the permutation: 12 rate elements, then 4 capacity elements. -/
abbrev Block (q : Nat) := RoK.Block (Fin q) rate capacity

/-- The sponge's state: the permutation state, the absorb position and the squeeze position. -/
abbrev State (q : Nat) := RoK.DState (Fin q) rate capacity

/-- A sponge over `F_q`: a permutation of its states. DR-008's is `v1`; the permutation step of
DR-013 runs the same sponge on a uniform permutation. -/
structure Sponge (q : Nat) where
  permute : Block q → Block q

variable {q : Nat} [NeZero q]

/-- A state's 16 elements, the rate first. -/
def ofBlock (s : Block q) : List (Fin q) :=
  List.ofFn fun i : Fin (rate + capacity) =>
    if h : i.val < rate then s.1 ⟨i, h⟩ else s.2 ⟨i - rate, by omega⟩

/-- A list's first 16 elements as a state, zero past its end. -/
def toBlock (l : List (Fin q)) : Block q :=
  (fun i => l.getD i 0, fun j => l.getD (rate + j) 0)

/-- The capacity of the initial state at `tag`: the tag, then zeros. -/
def rootOf (tag : Fin q × Fin q) : Fin capacity → Fin q :=
  fun j => if j.val = 0 then tag.1 else if j.val = 1 then tag.2 else 0

/-- The initial state at the domain tag. -/
def init (tag : Fin q × Fin q) : State q :=
  RoK.Duplex.init (rootOf tag)

/-- The 8-byte little-endian words of `bs`, as elements of `F_q`. -/
def elemsOfBytes (bs : List UInt8) : List (Fin q) :=
  (List.range ((bs.length + 7) / 8)).map fun i => Fin.ofNat q (wordValue ((bs.drop (8 * i)).take 8))

/-- Field elements as 8-byte little-endian words. -/
def bytesOfElems (xs : List (Fin q)) : List UInt8 :=
  xs.flatMap fun x => wordBytes 8 x.val

/-- The elements a request asks for: its count times `sampleElems` of its sample kind. -/
def requested (payload : List UInt8) : Nat :=
  sampleElems (payload.headD 0) * wordValue ((payload.drop 1).take 4)

/-- A transcript operation as a sponge operation: an absorb's payload as elements, a request's
number of elements. -/
def opOf (o : Op) : RoK.SpongeOp (Fin q) :=
  match o.kind with
  | .absorb => .absorb (elemsOfBytes o.payload)
  | .squeeze => .squeeze (requested o.payload)

/-- One operation through the sponge, with the elements of the last request. -/
def step (S : Sponge q) (acc : State q × List (Fin q)) (o : Op) : State q × List (Fin q) :=
  (RoK.Duplex.step acc (opOf o)).run S.permute

/-- A transcript through the sponge, from the tagged initial state. -/
def run (S : Sponge q) (tag : Fin q × Fin q) (tr : Transcript) : State q × List (Fin q) :=
  tr.foldl (step S) (init tag, [])

/-- `run` is `RoK.Duplex.run` on the transcript's operations, with `S` answering its calls. -/
theorem run_eq (S : Sponge q) (tag : Fin q × Fin q) (tr : Transcript) :
    run S tag tr = (RoK.Duplex.run (rootOf tag) (tr.map opOf)).run S.permute := by
  simp only [run, init, RoK.Duplex.run, RoK.OracleComp.run_foldlM, List.foldl_map]
  rfl

/-- DR-008's oracle: the first `len` bytes of the last request's elements. -/
def oracle (S : Sponge q) (tag : Fin q × Fin q) (tr : Transcript) (len : Nat) : List UInt8 :=
  (bytesOfElems (run S tag tr).2).take len

/-! ## The tag -/

/-- An absorb of `n` elements in an I/O pattern: its payload is `n` as 8 little-endian bytes. -/
def absorbPattern (label : String) (n : Nat) : Op :=
  ⟨.absorb, labelBytes label, wordBytes 8 n⟩

/-- A request in an I/O pattern: its payload is the request's own. -/
def squeezePattern (label : String) (sk : UInt8) (count : Nat) : Op :=
  ⟨.squeeze, labelBytes label, sk :: wordBytes 4 count⟩

/-- An operation's entry in the I/O pattern: an absorb's payload becomes its element count. -/
def patternOp (o : Op) : Op :=
  match o.kind with
  | .absorb => ⟨.absorb, o.label, wordBytes 8 ((o.payload.length + 7) / 8)⟩
  | .squeeze => o

/-- An I/O pattern's operation as a sponge operation of its size, for counting the permutation's
calls: an absorb of its element count, or a request's elements. -/
def patternSize (o : Op) : RoK.SpongeOp Unit :=
  match o.kind with
  | .absorb => .absorb (List.replicate (wordValue o.payload) ())
  | .squeeze => .squeeze (requested o.payload)

/-- DR-008's tag of a domain, parameter words and an I/O pattern. -/
def tag (domain : String) (params : List Nat) (pattern : List Op) : Fin q × Fin q :=
  let ops : List Op := ⟨.absorb, labelBytes "pgl/domain", labelBytes domain⟩ ::
    ⟨.absorb, labelBytes "pgl/params", params.flatMap (wordBytes 8)⟩ :: pattern
  let h := shake256 (frames ops) 16
  (Fin.ofNat q (wordValue (h.take 8)), Fin.ofNat q (wordValue (h.drop 8)))

/-- The sponge as a hash: absorb `xs` and squeeze `n` elements. -/
def hash (S : Sponge q) (tag : Fin q × Fin q) (xs : List (Fin q)) (n : Nat) : List (Fin q) :=
  (RoK.Duplex.hash (rootOf tag) xs n).run S.permute

/-- DR-008's sponge: Poseidon2 `v1` on the state's 16 elements. -/
def v1 : Sponge q :=
  ⟨fun s => toBlock (Poseidon2.permute Poseidon2.v1 (ofBlock s))⟩

end Duplex

end ProtogaLattice.Exec
