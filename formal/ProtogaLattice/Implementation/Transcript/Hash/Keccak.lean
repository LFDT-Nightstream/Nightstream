/-!
# SHAKE128 and SHAKE256 (FIPS 202), executable

This module defines the Keccak-f[1600] permutation `keccakF` and the SHAKE128 and SHAKE256
extendable-output functions `shake128` and `shake256` from FIPS 202 as ordinary executable
functions. They differ only in the rate, 168 and 136 bytes (`Keccak.shake`).
It uses only Lean core: no Mathlib, Std or Batteries.
The state is an array of 25 little-endian 64-bit lanes, with lane `(x, y)` at index `x + 5y`.
`tests/Exec/ExecHash.lean` checks both against known-answer vectors from Python's `hashlib`.
DR-008 (`paper/decisions/DR-008-recursion-transcript.md`) derives the transcript's tag with
SHAKE256, and DR-011 (`paper/decisions/DR-011-setup-key-derivation.md`) derives the commitment
key with SHAKE128. The permutation and its steps live in `Keccak`; `shake128` and `shake256` are
the interface.
-/

namespace ProtogaLattice.Exec

namespace Keccak

/-- The 24 round constants of the ι step, one per round. -/
def roundConstants : Array UInt64 := #[
  0x0000000000000001, 0x0000000000008082, 0x800000000000808A, 0x8000000080008000,
  0x000000000000808B, 0x0000000080000001, 0x8000000080008081, 0x8000000000008009,
  0x000000000000008A, 0x0000000000000088, 0x0000000080008009, 0x000000008000000A,
  0x000000008000808B, 0x800000000000008B, 0x8000000000008089, 0x8000000000008003,
  0x8000000000008002, 0x8000000000000080, 0x000000000000800A, 0x800000008000000A,
  0x8000000080008081, 0x8000000000008080, 0x0000000080000001, 0x8000000080008008]

/-- The ρ rotation offsets, indexed by lane `x + 5y`. -/
def rotationOffsets : Array UInt64 := #[
   0,  1, 62, 28, 27,
  36, 44,  6, 55, 20,
   3, 10, 43, 25, 39,
  41, 45, 15, 21,  8,
  18,  2, 61, 56, 14]

/-- Rotate a 64-bit word left by `n` bits, for `n < 64`. -/
def rotl (a n : UInt64) : UInt64 :=
  -- `UInt64` shifts are taken mod 64, so `n = 0` gives `a ||| a = a`.
  (a <<< n) ||| (a >>> (64 - n))

/-- Lane `(x, y)` of a 25-lane state, with both coordinates taken mod 5. -/
def lane (s : Array UInt64) (x y : Nat) : UInt64 :=
  s[x % 5 + 5 * (y % 5)]!

/-- The 25-lane state whose lane `(x, y)` is `f x y`. -/
def lanes (f : Nat → Nat → UInt64) : Array UInt64 :=
  (Array.range 25).map fun i => f (i % 5) (i / 5)

/-- θ: XOR each lane with the parities of the two neighbouring columns. -/
def theta (a : Array UInt64) : Array UInt64 :=
  let c := (Array.range 5).map fun x =>
    lane a x 0 ^^^ lane a x 1 ^^^ lane a x 2 ^^^ lane a x 3 ^^^ lane a x 4
  lanes fun x y => lane a x y ^^^ c[(x + 4) % 5]! ^^^ rotl c[(x + 1) % 5]! 1

/-- ρ and π: lane `(x, y)` becomes lane `((x + 3y) mod 5, x)` rotated by its offset. -/
def rhoPi (a : Array UInt64) : Array UInt64 :=
  lanes fun x y =>
    let src := (x + 3 * y) % 5 + 5 * x
    rotl a[src]! rotationOffsets[src]!

/-- χ: XOR each lane with `(¬ next) ∧ next-but-one` along its row. -/
def chi (a : Array UInt64) : Array UInt64 :=
  lanes fun x y => lane a x y ^^^ (~~~(lane a (x + 1) y) &&& lane a (x + 2) y)

/-- ι: XOR the round constant `rc` into lane `(0, 0)`. -/
def iota (a : Array UInt64) (rc : UInt64) : Array UInt64 :=
  a.modify 0 (· ^^^ rc)

/-- One Keccak-f[1600] round with round constant `rc`. -/
def keccakRound (a : Array UInt64) (rc : UInt64) : Array UInt64 :=
  iota (chi (rhoPi (theta a))) rc

/-- Keccak-f[1600]: the 24 rounds applied to a 25-lane state. -/
def keccakF (s : Array UInt64) : Array UInt64 :=
  roundConstants.foldl keccakRound s

/-- The SHAKE256 rate in bytes (1088 bits, 17 lanes). -/
def shake256Rate : Nat := 136

/-- The SHAKE128 rate in bytes (1344 bits, 21 lanes). -/
def shake128Rate : Nat := 168

/-- The little-endian 64-bit word at byte offset `off`. -/
def loadLane (bytes : Array UInt8) (off : Nat) : UInt64 :=
  (List.range 8).foldl (fun w k => w ||| (bytes[off + k]!.toUInt64 <<< (8 * k).toUInt64)) 0

/-- XOR the `rate`-byte block at byte offset `off` into the state, then permute. -/
def absorbBlock (rate : Nat) (s : Array UInt64) (bytes : Array UInt8) (off : Nat) : Array UInt64 :=
  keccakF <| (List.range (rate / 8)).foldl
    (fun s j => s.modify j (· ^^^ loadLane bytes (off + 8 * j))) s

/-- The first `rate` bytes of the state, lanes little-endian. -/
def rateBytes (rate : Nat) (s : Array UInt64) : List UInt8 :=
  (List.range rate).map fun i => (s[i / 8]! >>> (8 * (i % 8)).toUInt64).toUInt8

/-- `n` output blocks of `rate` bytes, permuting the state after each one. -/
def squeeze (rate : Nat) : Nat → Array UInt64 → List UInt8
  | 0, _ => []
  | n + 1, s => rateBytes rate s ++ squeeze rate n (keccakF s)

/-- SHAKE at `rate` bytes of `input`, producing `outLen` bytes. -/
def shake (rate : Nat) (input : List UInt8) (outLen : Nat) : List UInt8 :=
  let q := rate - input.length % rate
  -- SHAKE appends the suffix bits 1111 and then pad10*1. Packed LSB-first, the suffix and
  -- the first pad bit form 0x1F; the final pad bit is 0x80 in the block's last byte.
  -- When `q = 1` both land in one byte, 0x9F.
  let padded := (input.toArray.push 0x1F ++ Array.replicate (q - 1) 0).modify
    (input.length + q - 1) (· ||| 0x80)
  let blocks := padded.size / rate
  let s := (List.range blocks).foldl
    (fun s k => absorbBlock rate s padded (k * rate)) (Array.replicate 25 0)
  (squeeze rate ((outLen + rate - 1) / rate) s).take outLen

end Keccak

/-- SHAKE256 of `input`, producing `outLen` bytes. -/
def shake256 (input : List UInt8) (outLen : Nat) : List UInt8 :=
  Keccak.shake Keccak.shake256Rate input outLen

/-- SHAKE128 of `input`, producing `outLen` bytes. -/
def shake128 (input : List UInt8) (outLen : Nat) : List UInt8 :=
  Keccak.shake Keccak.shake128Rate input outLen

end ProtogaLattice.Exec
