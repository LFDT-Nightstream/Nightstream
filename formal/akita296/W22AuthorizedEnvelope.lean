import W22AuthorizedOutput
import ProtogaLattice.Implementation.Compression.Files.Direct

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 600000

namespace ProtogaLattice.Akita.Automatic.Authorized

open Exec IVC IVC.Lane PieceWire
open PieceInner (Decoder readFixed readByteString)
open Fresh24.Transaction (Method)

namespace Cbor

def bigEndian : ℕ → ℕ → Bytes
  | 0, _ => []
  | n+1, x => (x / 256^n).toUInt8 :: bigEndian n x

def arg (base n : ℕ) : Bytes :=
  if n < 24 then [(base + n).toUInt8]
  else if n < 2^8 then (base + 24).toUInt8 :: bigEndian 1 n
  else if n < 2^16 then (base + 25).toUInt8 :: bigEndian 2 n
  else if n < 2^32 then (base + 26).toUInt8 :: bigEndian 4 n
  else (base + 27).toUInt8 :: bigEndian 8 n

def uint := arg 0
def vector {α : Type} (send : α → Bytes) (xs : List α) : Bytes :=
  arg 128 xs.length ++ xs.flatMap send

def fixed {n : ℕ} (xs : Fin n → ℕ) : Bytes := vector uint (List.ofFn xs)
def blob (xs : Bytes) := arg 64 xs.length ++ xs
def text (s : String) := arg 96 s.toUTF8.size ++ s.toUTF8.data.toList

def method (h : Method) := fixed (fun i => (h i).toNat)

def header (h : Header Memory.fieldModulus) : Bytes :=
  [0x84] ++ uint h.coroutine.toNat ++ fixed (fun i => (h.program i).toNat) ++
    uint h.entry.toNat ++ uint h.profile.toNat

end Cbor

structure Packet where
  output : Outputs
  joint : Bytes

namespace Packet

open Cbor

def envelope : Bytes :=
  [0x85] ++ fixed (fun i => (contract i).toNat) ++ text "create" ++
    fixed (fun i => (tx.arguments i).val) ++ [0x81, 0x82, 0x00] ++ vector method tx.methods ++
    [0x86] ++ vector Cbor.header (List.ofFn headers) ++ vector method schedule.methods ++ [0x83]

def trailer : Bytes :=
  [0x80] ++ match schedule.automatic with
    | none => [0xf6]
    | some (widths, rows, steps) =>
      [0x83] ++ fixed (fun i => (widths i).toNat) ++ uint rows.toNat ++ uint steps.toNat

def claim {c : Fin 3} (o : Output c) : Bytes :=
  [0x83, 1] ++ fixed (fun i => (o.final i).val) ++ fixed (fun i => (o.ram i).val)

def encode (p : Packet) : Bytes :=
  envelope ++ (claim (p.output 0) ++ claim (p.output 1) ++ claim (p.output 2) ++ blob p.joint) ++
    trailer

def readClaim (c : Fin 3) : Decoder (Output c) := fun bs => do
  let 0x83 :: 1 :: bs := bs | none
  let (words, bs) ← readFixed (shape c).width (readFq Memory.fieldModulus) bs
  let (ram, bs) ← readFixed (shape c).geometry.ramSize (readFq (2^32)) bs
  return (⟨words, ram⟩, bs)

def candidate (raw : Bytes) : Option Packet := do
  let (coord, rest) ← readClaim 0 (raw.drop envelope.length)
  let (utxo, rest) ← readClaim 1 rest
  let (interleave, rest) ← readClaim 2 rest
  let (joint, _) ← readByteString rest
  let output : Outputs := Fin.cases coord (Fin.cases utxo (Fin.cases interleave (fun i => Fin.elim0 i)))
  return ⟨output, joint⟩

def read (raw : Bytes) : Option Packet := do
  let p ← candidate raw
  guard (raw == p.encode)
  return p

theorem canonical {raw : Bytes} {p : Packet} :
    read raw = some p ↔ candidate raw = some p ∧ raw = p.encode := by
  unfold read
  cases h : candidate raw with
  | none => simp
  | some q =>
    by_cases heq : raw = q.encode
    · simp only [guard, bind, pure, Option.bind, beq_iff_eq, heq, ↓reduceIte, Option.some.injEq]
      simp_all
    · simp only [guard, bind, pure, Option.bind, beq_iff_eq, heq, ↓reduceIte, failure]
      simp only [reduceCtorEq, false_iff, not_and]
      exact fun eq => (Option.some.inj eq) ▸ heq

abbrev File := DirectFile.File 3 DirectFile.live DirectFile.valid22

def state (p : Packet) (c : Fin 3) : CompressedPrefix.Statement :=
  ⟨1, startRoot c, finishRoot c (p.output c)⟩

def file (p : Packet) : Option File :=
  DirectFile.read DirectFile.live DirectFile.valid22 p.state p.joint

def decodeFile (raw : Bytes) : Option (Packet × File) := do
  let p ← read raw
  guard (Fresh24.Transaction.check tx (endpoints p.output))
  let f ← p.file
  return (p, f)

theorem live_file {p : Packet} {f : File} :
    p.file = some f ↔
      p.joint = DirectFile.header ++ (DirectFile.codec 3 DirectFile.live DirectFile.valid22).encode f ∧
      f.main.1.val = 22 ∧ f.witnessCommitment.val.1.val = 471 := by
  rw [file, DirectFile.canonical]
  simp only [state, implies_true, and_self, true_and, DirectFile.live, Nat.zero_lt_succ]

end Packet
end ProtogaLattice.Akita.Automatic.Authorized

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Packet.canonical
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Packet.live_file
