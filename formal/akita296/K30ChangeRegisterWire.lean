import K30ChangeRegister
import ProtogaLattice.Implementation.Compression.Piecewise.Wire

/-! # DR-039. Authenticate the layouts and check twelve canonical one-step openings -/

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.K30.Change.Register

open Exec Exec.IVC.Lane.Change
open VCVio.Algorithms.Sha2 (sha256)

private abbrev Decoder := StateT Bytes Option

private def arg (base : ℕ) : Decoder ℕ := do
  let x :: xs ← get | failure
  guard (base ≤ x.toNat ∧ x.toNat < base + 28)
  let ai := x.toNat - base
  let some (n, rest) := IVC.PieceWire.readArg ai xs | failure
  guard (ai = (if n < 24 then n else if n < 2^8 then 24 else if n < 2^16 then 25
    else if n < 2^32 then 26 else 27))
  set rest
  return n

private def vector {α : Type} (n : ℕ) (read : Decoder α) : Decoder (Fin n → α) := do
  guard ((← arg 128) = n)
  let values ← (List.range n).mapM (fun _ => read)
  if h : values.length = n then return fun i => values[i.val]'(h.symm ▸ i.isLt)
  else failure

private def bounded (n : ℕ) : Decoder (Fin n) := do
  let x ← arg 0
  if h : x < n then return ⟨x, h⟩ else failure

private def layout (slots aux words : ℕ) : Decoder Layout := do
  guard ((← arg 128) = 3)
  guard ((← arg 0) = slots)
  guard ((← arg 0) = aux)
  let rom ← vector words (bounded (2^32))
  return ⟨slots, aux, List.ofFn fun i => (rom i).val⟩

private def readLayouts : Decoder (Fin 4 → Layout) := do
  guard ((← arg 128) = 2)
  let wasm ← layout 1448 599275 2048
  let il ← layout 992 134675 256
  return fun i => if i = 3 then il else wasm

private def claim (ram width : ℕ) (ramFits : ram < Params.v1Modulus)
    (appFits : width < Params.v1Modulus) : Decoder Endpoint := do
  guard ((← arg 128) = 3)
  guard ((← arg 0) = 1)
  let app ← vector width (bounded Params.v1Modulus)
  let cells ← vector ram (bounded (2^32))
  return ⟨List.ofFn fun i => (cells i).val.toUInt32, List.ofFn app,
    by rw [List.length_ofFn]; exact ramFits, by rw [List.length_ofFn]; exact appFits⟩

private def row : Decoder (Fin 4 → Endpoint) := do
  guard ((← arg 128) = 4)
  let wasm := claim 128 47 (by decide) (by decide)
  let coordinator ← wasm
  let loaded ← wasm
  let payment ← wasm
  let interleaving ← claim 4096 32 (by decide) (by decide)
  return ![coordinator, loaded, payment, interleaving]

def openings (raw : ByteArray) : Option Ends := do
  let (txs, []) ← (vector 3 row).run raw.data.toList | none
  return fun i j => txs j i

-- SHA-256 of vectors/starstream/change/layouts.cbor, from ChangeVerifier::layouts.
def layoutDigest : ByteArray :=
  ⟨#[111, 23, 158, 123, 12, 13, 245, 98, 221, 115, 245, 23, 105, 20, 237, 15,
    151, 190, 153, 32, 96, 149, 196, 103, 230, 188, 239, 233, 61, 55, 60, 121]⟩

def read (wasm : ByteArray) (wires : List Bytes) (layoutBytes raw : ByteArray) :
    Option ((Fin 4 → Layout) × Ends) := do
  guard (authentic wasm wires = true)
  guard (sha256 layoutBytes = layoutDigest)
  let (g, []) ← readLayouts.run layoutBytes.data.toList | none
  let last ← openings raw
  guard (accepts starts g last = true)
  return (g, last)

attribute [local irreducible] authentic layoutDigest readLayouts openings accepts sha256

theorem read_sound {wasm layoutBytes raw : ByteArray} {wires : List Bytes}
    {g : Fin 4 → Layout} {last : Ends} (ok : read wasm wires layoutBytes raw = some (g, last)) :
    sha256 wasm = contract ∧ wires = transactions ∧ sha256 layoutBytes = layoutDigest ∧
    openings raw = some last ∧ Ledger.Effects (fixed g) last := by
  unfold read at ok
  obtain ⟨_, contractOK, rest⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_, layoutOK, rest⟩ := Option.bind_eq_some_iff.mp rest
  obtain ⟨⟨registered, tail⟩, _, rest⟩ := Option.bind_eq_some_iff.mp rest
  cases tail with
  | cons => contradiction
  | nil =>
    obtain ⟨claims, found, rest⟩ := Option.bind_eq_some_iff.mp rest
    obtain ⟨_, accepted, eq⟩ := Option.bind_eq_some_iff.mp rest
    cases Option.some.inj eq
    obtain ⟨program, txs⟩ := (authentic_iff wasm wires).mp (by simpa [guard] using contractOK)
    exact ⟨program, txs, by simpa [guard] using layoutOK, found,
      Ledger.effects (sound starts _ (by simpa [guard] using accepted))⟩

end ProtogaLattice.Akita.K30.Change.Register

#audit_axioms ProtogaLattice.Akita.K30.Change.Register.read_sound
