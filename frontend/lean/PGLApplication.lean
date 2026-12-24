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

def TaggedRow.check (r : TaggedRow) (env : Env Params.v1Modulus) : Bool :=
  r.row.a.eval env * r.row.b.eval env + r.row.s.eval env ^ 7 == r.row.c.eval env

theorem TaggedRow.check_eq_true_iff (r : TaggedRow) (env : Env Params.v1Modulus) :
    r.check env = true ↔ r.row.Holds env := by
  rw [Row.Holds]
  exact beq_iff_eq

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

def checkSat (d : Description) (w : d.Assignment) : Bool :=
  d.env w d.oneColumn == 1 && d.constraints.all (·.check (d.env w))

theorem checkSat_eq_true_iff (d : Description) (w : d.Assignment) :
    d.checkSat w = true ↔ d.Sat w := by
  simp only [checkSat, Sat, RowsHold, Bool.and_eq_true, beq_iff_eq, List.all_eq_true,
    TaggedRow.check_eq_true_iff, List.forall_mem_map]

theorem not_sat_of_checkSat_false {d : Description} {w : d.Assignment}
    (rejected : d.checkSat w = false) : ¬ d.Sat w :=
  fun sat => Bool.false_ne_true (rejected.symm.trans ((d.checkSat_eq_true_iff w).mpr sat))

/-- The index of the first constraint that does not hold, as `R1csRelation::check_rows` reports it
in `R1csCheckError::Row`. -/
def firstFailingRow? (d : Description) (w : d.Assignment) : Option Nat :=
  d.constraints.findIdx? fun r => !r.check (d.env w)

theorem firstFailingRow?_eq_none_iff (d : Description) (w : d.Assignment) :
    d.firstFailingRow? w = none ↔ RowsHold (d.env w) (d.constraints.map TaggedRow.row) := by
  simp only [firstFailingRow?, List.findIdx?_eq_none_iff, Bool.not_eq_eq_eq_not, Bool.not_false,
    TaggedRow.check_eq_true_iff, RowsHold, List.forall_mem_map]

theorem firstFailingRow?_eq_some_iff (d : Description) (w : d.Assignment) (i : Nat) :
    d.firstFailingRow? w = some i ↔ ∃ h : i < d.constraints.length,
      ¬ d.constraints[i].row.Holds (d.env w) ∧
      ∀ j (earlier : j < i), d.constraints[j].row.Holds (d.env w) := by
  simp only [firstFailingRow?, List.findIdx?_eq_some_iff_getElem, Bool.not_eq_eq_eq_not,
    Bool.not_true, TaggedRow.check_eq_true_iff, ← Bool.not_eq_true, Classical.not_not]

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

def checkBoundedEvents (events : List Event) : Bool :=
  events.all fun
    | .read _ _ v => decide (0 ≤ v ∧ v < 2^32)
    | .write _ _ v prior => decide ((0 ≤ v ∧ v < 2^32) ∧ ∀ p ∈ prior, 0 ≤ p ∧ p < 2^32)

theorem checkBoundedEvents_eq_true_iff (events : List Event) :
    checkBoundedEvents events = true ↔ BoundedEvents events := by
  simp only [checkBoundedEvents, BoundedEvents, List.all_eq_true]
  refine forall₂_congr fun e _ => ?_
  cases e <;> simp only [decide_eq_true_eq]

def checkContinuity (d : Description) (trace : List d.Assignment) : Bool :=
  decide (trace.IsChain fun a b => d.stateOut a = d.stateIn b)

instance (state : MemoryState) (memory : ℕ) (address : Address) :
    (prior : Option ℤ) → Decidable (priorMatches state memory address prior)
  | none => isTrue trivial
  | some value => inferInstanceAs (Decidable (state memory address = some value))

/-- The state after the events, or `none` when a read or a prior value disagrees with the state.
A cell that holds `none` cannot be read, as under `RamInitialization::Explicit`. -/
def replay? (state : MemoryState) : List Event → Option MemoryState
  | [] => some state
  | .read memory address value :: events =>
    if state memory address = some value then replay? state events else none
  | .write memory address value prior :: events =>
    if priorMatches state memory address prior then
      replay? (update state memory address value) events
    else none

theorem replay?_eq_some_iff {initial final : MemoryState} {events : List Event} :
    replay? initial events = some final ↔ Replay initial events final := by
  induction events generalizing initial with
  | nil =>
    refine ⟨fun same => ?_, fun replays => ?_⟩
    · cases same
      exact .nil _
    · cases replays
      rfl
  | cons event events ih =>
    cases event with
    | read memory address value =>
      by_cases current : initial memory address = some value
      · simp only [replay?, current, ↓reduceIte, ih]
        refine ⟨fun rest => .cons (.read current) rest, fun replays => ?_⟩
        cases replays with
        | cons step rest =>
          cases step
          exact rest
      · simp only [replay?, current, ↓reduceIte, reduceCtorEq, false_iff]
        intro replays
        cases replays with
        | cons step _ =>
          cases step with
          | read holds => exact current holds
    | write memory address value prior =>
      by_cases matches_ : priorMatches initial memory address prior
      · simp only [replay?, matches_, ↓reduceIte, ih]
        refine ⟨fun rest => .cons (.write matches_) rest, fun replays => ?_⟩
        cases replays with
        | cons step rest =>
          cases step
          exact rest
      · simp only [replay?, matches_, ↓reduceIte, reduceCtorEq, false_iff]
        intro replays
        cases replays with
        | cons step _ =>
          cases step with
          | write holds => exact matches_ holds

def finalMemory? (d : Description) (initial : MemoryState) (trace : List d.Assignment) :
    Option MemoryState :=
  replay? initial (eventsForTrace d.catalog (trace.map d.memoryWitness))

/-- Decides every `ValidRun` conjunct except the identity of the final memory state, which
`finalMemory?` computes. -/
def checkValidRun (d : Description) (input output : List F) (initial : MemoryState)
    (trace : List d.Assignment) : Bool :=
  trace.head?.map d.stateIn == some input && trace.getLast?.map d.stateOut == some output &&
  trace.all (fun w => d.checkSat w && checkBoundedEvents (d.events w)) &&
  d.checkContinuity trace && (d.finalMemory? initial trace).isSome

theorem validRun_iff_finalMemory? {d : Description} {input output : List F}
    {initial final : MemoryState} {trace : List d.Assignment} :
    d.ValidRun input output initial final trace ↔
      d.checkValidRun input output initial trace = true ∧
      d.finalMemory? initial trace = some final := by
  simp only [ValidRun, checkValidRun, checkContinuity, finalMemory?, Bool.and_eq_true, beq_iff_eq,
    List.all_eq_true, checkSat_eq_true_iff, checkBoundedEvents_eq_true_iff, decide_eq_true_eq,
    replay?_eq_some_iff]
  refine ⟨fun ⟨first, last, rows, chain, replays⟩ => ⟨⟨⟨⟨⟨first, last⟩, rows⟩, chain⟩, ?_⟩, replays⟩,
    fun ⟨⟨⟨⟨⟨first, last⟩, rows⟩, chain⟩, _⟩, replays⟩ => ⟨first, last, rows, chain, replays⟩⟩
  rw [replay?_eq_some_iff.mpr replays]
  rfl

theorem checkValidRun_eq_true_iff {d : Description} {input output : List F}
    {initial : MemoryState} {trace : List d.Assignment} :
    d.checkValidRun input output initial trace = true ↔
      ∃ final, d.ValidRun input output initial final trace := by
  refine ⟨fun accepted => ?_, fun ⟨_, run⟩ => (validRun_iff_finalMemory?.mp run).1⟩
  have replays : (d.finalMemory? initial trace).isSome = true := by
    simp only [checkValidRun, Bool.and_eq_true] at accepted
    exact accepted.2
  obtain ⟨final, same⟩ := Option.isSome_iff_exists.mp replays
  exact ⟨final, validRun_iff_finalMemory?.mpr ⟨accepted, same⟩⟩

theorem not_validRun_of_checkValidRun_false {d : Description} {input output : List F}
    {initial final : MemoryState} {trace : List d.Assignment}
    (rejected : d.checkValidRun input output initial trace = false) :
    ¬ d.ValidRun input output initial final trace :=
  fun run => Bool.false_ne_true (rejected.symm.trans (validRun_iff_finalMemory?.mp run).1)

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
