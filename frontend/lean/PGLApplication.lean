import ProtogaLattice.Implementation.Circuits.Rows.Rows
import ProtogaLattice.Spec.Nebula.Memory.MemoryTrace
import ProtogaLattice.Spec.Parameters.Modulus

namespace PGLApplication

open ProtogaLattice ProtogaLattice.Exec.Circuit ProtogaLattice.Protocols.Memory.MemoryTrace

abbrev F := Fin Params.v1Modulus

inductive Width where
  | boolean | byte | u32 | bits (n : Nat) | implied (n : Nat)
  | repairable (n : Nat) | memoryRepairable | field
deriving DecidableEq

structure Family where
  name : String
  start : Nat
  count : Nat
  width : Width

structure ContinuityGroup where
  name : String
  links : List (Nat × Nat)

structure TaggedRow where
  owner : String
  label : String
  row : Row Params.v1Modulus

structure Description where
  publicCount : Nat
  oneColumn : Nat
  families : List Family
  constraints : List TaggedRow
  memories : List (String × MemorySpec)
  continuity : List ContinuityGroup

namespace Description

def columnCount (d : Description) : Nat := (d.families.map Family.count).sum

abbrev Assignment (d : Description) := Fin d.columnCount → F

def env (d : Description) (w : d.Assignment) (i : Nat) : F :=
  if h : i < d.columnCount then w ⟨i, h⟩ else 0

def memoryWitness (d : Description) (w : d.Assignment) : Witness Params.v1Modulus where
  entries i := ⟨(d.env w i).val, by exact_mod_cast (Nat.zero_le _), by exact_mod_cast (d.env w i).isLt⟩

def catalog (d : Description) := d.memories.map Prod.snd

def column? (d : Description) (familyName : String) (offset : Nat := 0) : Option Nat := do
  let family ← d.families.find? (fun f => f.name == familyName)
  if offset < family.count then some (family.start + offset) else none

def Sat (d : Description) (w : d.Assignment) : Prop :=
  d.env w d.oneColumn = 1 ∧ RowsHold (d.env w) (d.constraints.map TaggedRow.row)

def publicInputs (d : Description) (w : d.Assignment) : List F :=
  (List.range d.publicCount).map (d.env w)

def stateIn (d : Description) (w : d.Assignment) : List F :=
  (d.continuity.flatMap ContinuityGroup.links).map fun link => d.env w link.2

def stateOut (d : Description) (w : d.Assignment) : List F :=
  (d.continuity.flatMap ContinuityGroup.links).map fun link => d.env w link.1

def events (d : Description) (w : d.Assignment) : List Event :=
  eventsForRow d.catalog (d.memoryWitness w)

def BoundedEvents (events : List Event) : Prop :=
  ∀ e ∈ events, match e with
  | .read _ _ v => 0 ≤ v ∧ v < 2^32
  | .write _ _ v prior => (0 ≤ v ∧ v < 2^32) ∧ ∀ p ∈ prior, 0 ≤ p ∧ p < 2^32

def ValidRun (d : Description) (input output : List F) (initial final : MemoryState)
    (trace : List d.Assignment) : Prop :=
  trace.head?.map d.stateIn = some input ∧ trace.getLast?.map d.stateOut = some output ∧
  (∀ w ∈ trace, d.Sat w ∧ BoundedEvents (d.events w)) ∧
  trace.IsChain (fun a b => d.stateOut a = d.stateIn b) ∧
  Replay initial (eventsForTrace d.catalog (trace.map d.memoryWitness)) final

def Repairable (d : Description) (w : d.Assignment) (column bits : Nat) : Prop :=
  ∃ v : d.Assignment, d.Sat v ∧ (d.env v column).val < 2^bits ∧
    d.events v = d.events w ∧ d.publicInputs v = d.publicInputs w ∧
    d.stateIn v = d.stateIn w ∧ d.stateOut v = d.stateOut w ∧
    ∀ i : Fin d.columnCount, i.val ≠ column → v i = w i

def RangeObligations (d : Description) : Prop :=
  ∀ family ∈ d.families, ∀ i < family.count, ∀ w : d.Assignment, d.Sat w →
    let c := family.start + i
    match family.width with
    | .implied bits => (d.env w c).val < 2^bits
    | .repairable bits => d.Repairable w c bits
    | .memoryRepairable =>
      (∃ m ∈ d.catalog, ∃ p ∈ m.ports,
        p.valueColumn = c ∨ (match p.portKind with
          | .write prior => prior = some c
          | .read => False)) ∧
      (BoundedEvents (d.events w) → d.Repairable w c 32)
    | _ => True

end Description
end PGLApplication
