import ProtogaLattice.Implementation.Circuits.Rows.Rows
import ProtogaLattice.Proofs.Nebula.Memory.EventBinding
import ProtogaLattice.Proofs.Nebula.Memory.Trace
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

open ProtogaLattice.Protocols.Memory

theorem boundedEvents_of_valid_accesses {p : Geometry} {b : Binding} {catalog : List MemorySpec}
    {events : List Event} {accesses : List PortAccess}
    (bound : List.Forall₂ (b.Binds catalog) events accesses)
    (valid : ∀ a ∈ accesses, a.Valid p) : BoundedEvents events := by
  induction bound with
  | nil => simp [BoundedEvents]
  | @cons e a events accesses binds _ ih =>
    intro event member
    rcases List.mem_cons.mp member with rfl | tail
    · obtain ⟨_, read, write, _⟩ := valid a List.mem_cons_self
      cases event with
      | read =>
        obtain ⟨_, _, rfl⟩ := binds
        omega
      | write =>
        obtain ⟨_, _, rfl, prior⟩ := binds
        refine ⟨by omega, fun v hv => ?_⟩
        rw [← prior v hv]
        omega
    · exact ih (fun x hx => valid x (List.mem_cons_of_mem _ hx)) event tail

theorem boundedEvents_of_executes {d : Description} {trace : List d.Assignment}
    {p : Geometry} {σ : Type} {app : Application p σ} {s s' : σ} {m m' : Machine}
    {steps : List (List (Option PortAccess))} {b : Binding} {order : List Event}
    (exec : Executes p app s m steps s' m')
    (reorders : Reorders (eventsForTrace d.catalog (trace.map d.memoryWitness)) order)
    (bound : List.Forall₂ (b.Binds d.catalog) order (steps.flatMap fun ports => ports.filterMap id)) :
    ∀ w ∈ trace, BoundedEvents (d.events w) := by
  have bounded := boundedEvents_of_valid_accesses bound (accessAll_eq_some (executes_accessAll exec)).2
  obtain ⟨tagged, perm, _, rfl⟩ := reorders
  intro w hw e he
  apply bounded e
  apply (perm.map Prod.fst).symm.subset
  rw [List.zipIdx_map_fst]
  exact List.mem_flatMap.mpr ⟨d.memoryWitness w, List.mem_map_of_mem hw, he⟩

/-- Application rows satisfy the circuit, link consecutive states and replay their memory events.
`BoundedEvents` supplies the 32-bit value and prior-value premise of `memoryRepairable`.
Applications or backends must separately establish any required address bounds and boolean
activation selectors. `MemoryTrace.active` treats a selector outside {0, 1} as inactive. -/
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
