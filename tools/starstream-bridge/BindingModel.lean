import ProtogaLattice.Proofs.Nebula.Memory.Batch
import ProtogaLattice.Implementation.Nebula.Circuit.JointInputs
import Batteries.Tactic.OpenPrivate

open ProtogaLattice ProtogaLattice.Exec ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.MemoryTrace

namespace JointBridge.Ports

private abbrev Pin := Nat × PortSpec
private abbrev Line := Circuit.Lin Params.v1Modulus
private abbrev Equation := Circuit.Row Params.v1Modulus
private abbrev Values := Memory.Env

private def gate (p : Pin) : Nat :=
  match p.2.activation with
  | .when c => c
  | _ => 0

private def writes (p : Pin) : Bool :=
  match p.2.portKind with
  | .read => false
  | .write _ => true

private def fired (z : Values) (p : Pin) := z (gate p) == 1

private def switches (z : Values) (pin : Nat → Pin) (rs : List Nat) : Prop :=
  ∀ r ∈ rs, z (gate (pin r)) = 0 ∨ z (gate (pin r)) = 1

private def dataFits (a : PortAccess) :=
  a.addr < 2^13 ∧ a.vr < 2^32 ∧ a.vw < 2^32

private def encodes (z : Values) (j : Nat) (op : Option PortAccess) :=
  let a := Memory.Joint.publicSlot op
  z (112*j) = Memory.bitWord a.pad ∧
  z (112*j+1) = Memory.bitWord a.isWrite ∧
  z (112*j+2) = Memory.bitWord a.isRam ∧
  (∀ k : Fin 13, z (112*j+3+k.val) = Memory.natBits 13 a.addr k) ∧
  (∀ k : Fin 32, z (112*j+16+k.val) = Memory.natBits 32 a.vr k) ∧
  (∀ k : Fin 32, z (112*j+48+k.val) = Memory.natBits 32 a.vw k) ∧
  (∀ x ∈ op, dataFits x)

private def flags (cat : List MemorySpec) (p : Pin) (a : PortAccess) :=
  a.isWrite = writes p ∧ a.isRam = isRam cat p.1

private def witness (z : Values) : Witness Params.v1Modulus where
  entries c := ⟨(z c).val, by omega, by exact_mod_cast (z c).isLt⟩

end JointBridge.Ports
