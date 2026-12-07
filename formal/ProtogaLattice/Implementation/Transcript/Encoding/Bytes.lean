import ProtogaLattice.Foundations.Ring.Rq.Basic

/-!
# Byte interfaces of the executable ring: codecs and challenges from field elements

Decision records: `paper/decisions/DR-008-recursion-transcript.md` and
`paper/decisions/DR-022-field-ring.md`. Paper: Section 2.3 (`R_q`), Section 6.1 and Table 3
(the challenge set, lines 727–763) of
`docs/ProtogaLattice-Lattice-based-Algebraic-Folding_2026-1317.md`. Core Lean only, like
`Foundations.Ring.Rq.Basic`; `Proofs.Transcript.Encoding.Spec` proves the properties stated here.

**Codec.** A ring element of `RqC q N` is encoded as `N` little-endian 8-byte words, word `i`
holding the canonical coefficient `x_i ∈ [0, q)` (`encode`), so `q ≤ 2^64` is required. A vector of
ring elements is the concatenation of their encodings (`encodeVec`). `decode` accepts exactly the
encodings: it rejects every input whose length is not `8N` and every word whose value is `≥ q`.
So each element has one encoding, and a decoded element re-encodes to the input bytes.

**Challenges** (DR-023). `challengeOfDraw` maps five canonical field elements `x_0, …, x_4` to an
element of `C = [−2, 2]^N`, as SuperNeo's `PiRlcSampler.sample` does (Apache-2.0): it forms
`n = Σ_k x_k q^k` with lane 0 least significant, and takes coefficient `h` as digit `h` of
`n mod 5^N` in base 5, minus 2. Each challenge of `C` has `⌊q^5/5^N⌋` or `⌈q^5/5^N⌉` preimages
among the draws, so for uniform elements at v1 its law is within `2^{−173}` of the uniform law on
`C` (`Proofs.Transcript.Encoding.Law`). The elements come from the Fiat–Shamir sponge, which stays outside Lean:
that its output is uniform is DR-002's Fiat–Shamir assumption (the random-oracle model), which
Lean does not prove.
-/

namespace ProtogaLattice.Exec

/-- The low `n` bytes of `v`, least significant first. -/
def wordBytes : Nat → Nat → List UInt8
  | 0, _ => []
  | n + 1, v => UInt8.ofNat v :: wordBytes n (v / 256)

/-- The little-endian value of a byte string. -/
def wordValue (bs : List UInt8) : Nat :=
  bs.foldr (fun b acc => b.toNat + 256 * acc) 0

/-- The concatenation of the encodings of `f 0, …, f (n − 1)`. -/
def encodeFn {α : Type} (enc : α → List UInt8) (n : Nat) (f : Fin n → α) : List UInt8 :=
  (List.ofFn fun i => enc (f i)).flatten

/-- `Fin.cons` without Mathlib: `a` at `0`, then `f`. -/
def consFn {α : Type} {n : Nat} (a : α) (f : Fin n → α) (i : Fin (n + 1)) : α :=
  if h : i.val = 0 then a else f ⟨i.val - 1, by omega⟩

/-- Decodes `n` consecutive records of `w` bytes each with `dec`, and fails on trailing bytes. -/
def decodeFn {α : Type} (w : Nat) (dec : List UInt8 → Option α) :
    (n : Nat) → List UInt8 → Option (Fin n → α)
  | 0, [] => some Fin.elim0
  | 0, _ :: _ => none
  | n + 1, bs =>
    match dec (bs.take w), decodeFn w dec n (bs.drop w) with
    | some a, some f => some (consFn a f)
    | _, _ => none

/-- A coefficient from 8 bytes: their little-endian value if it is below `q`. -/
def decodeCoeff (q : Nat) (bs : List UInt8) : Option (Fin q) :=
  if h : bs.length = 8 ∧ wordValue bs < q then some ⟨wordValue bs, h.2⟩ else none

namespace RqC

variable {q N : Nat}

/-- `N` little-endian 8-byte words, word `i` holding the canonical coefficient of `X^i`. -/
def encode (x : RqC q N) : List UInt8 :=
  encodeFn (fun a : Fin q => wordBytes 8 a.val) N x.coeff

/-- The inverse of `encode`: `none` unless the input has `8N` bytes and every word is below
`q`. -/
def decode (bs : List UInt8) : Option (RqC q N) :=
  (decodeFn 8 (decodeCoeff q) N bs).map ofFn

/-- A vector of ring elements: the concatenation of their encodings. -/
def encodeVec {n : Nat} (v : Fin n → RqC q N) : List UInt8 :=
  encodeFn encode n v

/-- The inverse of `encodeVec` for vectors of length `n`. -/
def decodeVec (n : Nat) (bs : List UInt8) : Option (Fin n → RqC q N) :=
  decodeFn (8 * N) decode n bs

end RqC

/-- DR-023's challenge from five canonical field elements `x_k`: with `n = Σ_k x_k q^k`, lane 0
least significant, coefficient `h` is digit `h` of `n mod 5^N` in base 5, minus 2. -/
def challengeOfDraw {q N : Nat} [NeZero q] (xs : Fin 5 → Fin q) : RqC q N :=
  let n := ((xs 0).val + q * ((xs 1).val + q * ((xs 2).val + q * ((xs 3).val + q * (xs 4).val))))
    % 5 ^ N
  RqC.ofFn fun h => ofInt (((n / 5 ^ h.val % 5 : Nat) : Int) - 2)

end ProtogaLattice.Exec
