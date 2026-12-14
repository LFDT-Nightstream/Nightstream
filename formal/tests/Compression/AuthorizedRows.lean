import W22AuthorizedRows

/-! # Canonical native and application row decoding -/

namespace ProtogaLattice.Tests.AuthorizedRows

open Akita.Automatic.Authorized Exec

private def littleEndian (width n : ℕ) : ByteArray :=
  ((List.range width).map fun i => UInt8.ofNat (n >>> (8 * i))).toByteArray

private def form (terms : List (ℕ × ℕ)) : ByteArray :=
  terms.foldl (fun b t => b ++ littleEndian 4 t.1 ++ littleEndian 8 t.2)
    (littleEndian 4 terms.length)

private def row (a : List (ℕ × ℕ)) : ByteArray :=
  form a ++ form [(1, 3)] ++ form [(0, 7)] ++ form [(2, 1)]

private def sample := row [(0, 5), (1, 9), (2, Params.v1Modulus - 1)]

private def tiny : Shape := { wasm with own := 1, rows := 1 }

#guard match decodeNative tiny sample with
  | .ok ⟨1, [r]⟩ => r.a.const == 5 && r.a.terms == [(1, 9), (2, -1)] &&
      r.b.terms == [(1, 3)] && r.c.const == 7 && r.s.terms == [(2, 1)]
  | _ => false

#guard match decodeApp 3 2 (sample ++ row []) with
  | .ok [r, t] =>
    let env : Memory.Env := fun i => if i = 0 then 4 else 2
    r.eval env == (5 + 9 * 4 - 2) * (3 * 4) - 7 + 2 ^ 7 && t.eval env == -7 + 2 ^ 7
  | _ => false

private def rejected (bs : ByteArray) : Bool :=
  (decodeApp 3 1 bs).toOption.isNone

#guard (List.range sample.size).all fun n => rejected (sample.extract 0 n)
#guard rejected (sample.push 0)
#guard rejected (littleEndian 4 (2 ^ 32 - 1) ++ sample)
#guard rejected (row [(3, 1)])
#guard rejected (row [(2, Params.v1Modulus)])
#guard rejected (row [(1, 0)])
#guard rejected (row [(1, 3), (1, 2)])
#guard rejected (row [(2, 3), (1, 2)])
#guard (decodeNative tiny (row [(9, 1)])).toOption.isSome
#guard (decodeNative tiny (row [(10, 1)])).toOption.isNone

private def start := interleaver.width + interleaver.inputs

#guard (appWord interleaver (start - 1)).toOption == some (.var (start - 1))
#guard (appWord interleaver (start + 109)).toOption == some (.var (start + 97))
#guard (appWord interleaver (start + 109 + 78)).toOption == some (.var (start + 97 + 78))
#guard (appWord interleaver (start + 109 + 79)).toOption.isNone
#guard (appWord interleaver (start + 496 * 109)).toOption.isNone
#guard (appWord wasm (wasm.width + wasm.inputs + 79)).toOption.isNone

end ProtogaLattice.Tests.AuthorizedRows
