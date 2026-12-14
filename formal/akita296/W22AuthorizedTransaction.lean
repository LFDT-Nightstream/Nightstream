import W22AuthorizedPacket

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Automatic.Authorized.Transaction

open Exec IVC PieceWire Cbor
open Fresh24.Transaction (Method)

def methodDigest (m : Method) : Bytes :=
  fixed fun i : Fin 4 => (m ⟨2 * i.val, by omega⟩).toNat +
    2^32 * (m ⟨2 * i.val + 1, by omega⟩).toNat

private def record (v : ℕ × ℕ) : Bytes := [0x82] ++ uint v.1 ++ [0x81] ++ uint v.2

private def store (v : ℕ × UInt8) : Bytes := [0x83, 0] ++ uint v.1 ++ blob [v.2]

def registeredOutput : Bytes :=
  [0x85] ++ text "bciqc3mpbh5c56hnrnpqb6u6gxyqnul7bilfsqrjzsyj7as3aonq2nha" ++
    text "stored-amount" ++ vector methodDigest tx.methods.reverse ++
    blob [1, 228, 0, 42, 1, 228, 0, 42, 2] ++ [0x81, 0x83, 0x81, 1] ++
    vector record [(0, 1), (0, 1), (1, 100), (1, 42), (0, 1), (1, 100), (1, 42), (0, 2)] ++
    vector store [(8, 1), (16, 100), (24, 42), (32, 1), (40, 100), (48, 42), (56, 2)]

def fields : Bytes := [0x84, 0x80, 0x81] ++ registeredOutput ++ [0x80]

def encode (submitted : Bytes) : Bytes := fields ++ blob submitted

def submitted (raw : Bytes) : Option Bytes := do
  let (bs, _) ← PieceInner.readByteString (raw.drop fields.length)
  guard (raw == encode bs)
  return bs

def read (raw : Bytes) : Option Decoded := submitted raw >>= Decoded.read

theorem exact_bytes {raw bs : Bytes} (ok : submitted raw = some bs) :
    raw = encode bs := by
  obtain ⟨⟨xs, _⟩, _, rest⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_, eq, same⟩ := Option.bind_eq_some_iff.mp rest
  cases Option.some.inj same
  simpa [guard, beq_iff_eq] using eq

theorem reads {raw : Bytes} {s : Decoded} (ok : read raw = some s) :
    raw = encode s.packet.encode ∧
      Packet.decodeFile s.packet.encode = some (s.packet, s.file) := by
  obtain ⟨bs, found, inner⟩ := Option.bind_eq_some_iff.mp ok
  have parsed := Decoded.sound inner
  have same := (Packet.authenticated parsed).1
  exact ⟨(exact_bytes found).trans (congrArg encode same), same ▸ parsed⟩

theorem accepted {raw : Bytes} {s : Decoded} (ok : read raw = some s) :
    raw = fields ++ blob s.packet.encode ∧
    (∃ roots io, Fresh24.Transaction.Boundary (endpoints s.packet.output) roots io ∧
      io = Fresh24.Transaction.commitment tx roots) ∧
    s.packet.joint = IVC.Lane.DirectFile.header ++ (IVC.Lane.DirectFile.codec 3
      IVC.Lane.DirectFile.live IVC.Lane.DirectFile.valid22).encode s.file ∧
    s.file.main.1.val = 22 ∧ s.file.witnessCommitment.val.1.val = 471 :=
  ⟨(reads ok).1, (Packet.authenticated (reads ok).2).2⟩

end ProtogaLattice.Akita.Automatic.Authorized.Transaction

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Transaction.exact_bytes
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Transaction.reads
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Transaction.accepted
