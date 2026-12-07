import NightstreamFPrime.Spec.Compression.Akita.Replay.Transcript
namespace W24.NativeWire
open NightstreamFPrime.Spec.Compression.Akita.Replay
def fieldRead (proof : ByteArray) (offset remaining : Nat) (healthy : Bool) : Option (Fq × Nat × Nat) :=
  if healthy ∧ ¬ (remaining < 8) ∧ ((Wire.word proof (offset + 0)).toNat < 18446744073709551557) then
    some (⟨Wire.word proof (offset + 0)⟩, offset + 8, (remaining - 8))
  else none

def extRead (proof : ByteArray) (offset remaining : Nat) (healthy allocationFailed : Bool) : Option (Ext × Nat × Nat) :=
  if healthy ∧ ¬ allocationFailed ∧ ¬ (remaining < 8) ∧ ¬ ((Wire.word proof (offset + 0)).toNat > 18446744073709551556) ∧ ¬ ((remaining - 8) < 8) ∧ ¬ ((Wire.word proof (offset + 8)).toNat > 18446744073709551556) then
    some (⟨⟨Wire.word proof (offset + 0)⟩, ⟨Wire.word proof (offset + 8)⟩⟩, offset + 16, (remaining - 16))
  else none

def fieldBytes (x : Fq) := le64 x.word.toNat
def extensionBytes (x : Ext) := le64 x.c0.word.toNat ++ le64 x.c1.word.toNat
end W24.NativeWire
