import W24ReportProbe
import W24ReportNode

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Driver

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Lazy
open Lazy.Probe (Reads)
attribute [local instance low] Classical.propDecidable

noncomputable section

abbrev Request (A C V Proof Z : Type) :=
  OracleComp (A → C → V) (Proof × List A) Z

abbrev Child (A P C V Proof Cert Break : Type) (b d : ℕ) :=
  (A → C → V) → P → Tape A C V b d → Request A C V Proof (Option (Cert ⊕ Break))

variable {A P C V Proof Cert Break Cand Key Witness : Type}
  [DecidableEq A] [DecidableEq P] [DecidableEq C]
  (c : Structure A P C V Proof Cert Break Cand Key Witness)
  (prover : OracleComp A (C → V) Proof) {b d level : ℕ}

local notation "Table" => (A → C → V)
local notation "Out" => Option (Cert ⊕ Break)
local notation "Actual" => Tape A C V b d
local notation "Sample" => (Table × Actual)
local notation "FlatChild" => node c prover b d (level + 1)
local notation "Tally" => nodeRuns c prover b d (level + 1)

def response (table : Table) := (prover.run table, prover.queries table)

def launch (table : Table) : Request A C V Proof P :=
  .query table fun result => .done (c.protocol.path result.1 table c.protocol.stages)

def Spec (level : ℕ) (child : Child A P C V Proof Cert Break b d) :=
  ∀ table tape, Reads (response prover) (child table (c.protocol.final prover table) tape)
    (node c prover b d level table tape) (nodeRuns c prover b d level table tape - 1)

def guard (level : ℕ) (anchor : P) (child : Child A P C V Proof Cert Break b d)
    (table : Table) (tape : Actual) : Request A C V Proof Out :=
  Probe.bind (launch c table) fun point =>
    if Meter.inputOf c level point = anchor ∧ c.protocol.accept point then child table point tape
    else .done none

omit [DecidableEq A] [DecidableEq P] [DecidableEq C] in
theorem launch_reads (table : Table) :
    Reads (response prover) (launch c table) (c.protocol.final prover table) 1 :=
  ⟨rfl, le_rfl⟩

theorem guard_reads (inside : level ≤ c.protocol.stages)
    {child : Child A P C V Proof Cert Break b d} (ih : Spec c prover (level + 1) child)
    (anchor : P) (table : Table) (tape : Actual) :
    Reads (response prover) (guard c level anchor child table tape)
      (guarded c prover level anchor FlatChild table tape)
      (guardedRuns c prover level anchor Tally table tape) := by
  let r := guardedRuns c prover level anchor Tally table tape
  have pos : 0 < r := by
    unfold r guardedRuns
    split
    · exact Meter.runs_pos _ _ _ _ _
    · exact Nat.zero_lt_one
  refine Reads.mono ((launch_reads c prover table).bind (m := r - 1) ?_) (by change _ ≤ r; omega)
  unfold r guardedRuns guarded
  rw [Meter.inputOf_final _ _ _ inside]
  by_cases same : c.protocol.input prover table level = anchor
  · by_cases ok : c.protocol.accept (c.protocol.final prover table)
    · simpa only [same, ok, and_self, ite_true] using ih table tape
    · simp only [same, ok, and_false, ite_false, ite_true, Meter.rejected _ _ _ _ _ ok]
      exact Probe.done _ _
  · simp only [same, false_and, ite_false]
    exact Probe.done _ _

private theorem search {K R α β : Type} {σ : K → R} {trial : α → OracleComp K R (Option β)}
    {value : α → Option β} {cost : α → ℕ}
    (h : ∀ a, Reads σ (trial a) (value a) (cost a)) (tape : Fin b → α) :
    Reads σ (Probe.search trial b tape)
      ((firstPass (fun x => (value x).isSome) b tape).bind value)
      (loopCost (fun x => (value x).isSome) cost b tape) := by
  simpa only [id_eq, Function.id_comp, one_mul] using
    Probe.search_reads (n := 1) (σ := σ) (trial := trial) (value := value) (cost := cost)
      (decode := id) (fun a => by rw [one_mul]; exact h a) b tape

def checkpoint (level : ℕ) (anchor : P) (child : Child A P C V Proof Cert Break b d)
    (table : Table) (loops : Loops A C V b Actual) (ref : Cert) : Request A C V Proof Out :=
  if c.good level ref then .done (some (.inl ref))
  else Probe.bind (Probe.search (fun s : Sample =>
    guard c level anchor child (c.protocol.regrow level (c.protocol.address anchor) table s.1) s.2)
    b (loops none)) (fun out => .done (Meter.compare c level ref out))

theorem checkpoint_reads (inside : level ≤ c.protocol.stages)
    {child : Child A P C V Proof Cert Break b d} (ih : Spec c prover (level + 1) child)
    (table : Table) (own : Actual) (loops : Loops A C V b Actual) (ref : Cert)
    (found : FlatChild table own = some (.inl ref)) :
    Reads (response prover)
      (checkpoint c level (c.protocol.input prover table level) child table loops ref)
      (checkpointRetry c prover level b FlatChild table ref loops)
      (checkpointLoopRuns c prover level b FlatChild Tally table own
        (c.protocol.input prover table level) (loops none)) := by
  let anchor := c.protocol.input prover table level
  let fresh := fun s : Sample => c.protocol.regrow level (c.protocol.address anchor) table s.1
  let trial := fun s : Sample => guard c level anchor child (fresh s) s.2
  let runs := fun s : Sample => guardedRuns c prover level anchor Tally (fresh s) s.2
  unfold checkpoint checkpointRetry checkpointLoopRuns
  by_cases ok : c.good level ref
  · simp only [ok, ite_true]
    exact Probe.done _ _
  · simp only [ok, ite_false, found]
    have h := search (trial := trial) (value := checkpointTry c prover level FlatChild table anchor)
      (cost := runs) (fun s => guard_reads c prover inside ih anchor (fresh s) s.2) (loops none)
    refine h.bind (m := 0) ?_
    change Reads _ (.done (Meter.compare c level ref
      (checkpointChild c prover level b FlatChild table anchor (loops none)))) _ _
    unfold anchor
    cases checkpointChild c prover level b FlatChild table (c.protocol.input prover table level)
        (loops none) with
    | none => exact Probe.done _ _
    | some y => cases y <;> exact Probe.done _ _

def tagged {K R α β : Type} (trial : α → OracleComp K R (Option β)) (x : α) :=
  Probe.bind (trial x) fun out => .done (out.map fun y => (x, y))

theorem tagged_reads {K R α β : Type} {σ : K → R} {trial : α → OracleComp K R (Option β)}
    {value : α → Option β} {cost : α → ℕ}
    (h : ∀ a, Reads σ (trial a) (value a) (cost a)) (tape : Fin b → α) :
    Reads σ (Probe.search (tagged trial) b tape) (Meter.hit value tape)
      (loopCost (fun x => (value x).isSome) cost b tape) := by
  let taggedValue := fun a => (value a).map fun y => (a, y)
  have step (x : α) : Reads σ (tagged trial x) (taggedValue x) (cost x) :=
    (h x).bind (m := 0) (Probe.done _ _)
  have eq : (fun x => (taggedValue x).isSome = true) = fun x => (value x).isSome = true := by
    funext x
    simp [taggedValue]
  have got := search step tape
  rw [eq] at got
  exact got

end
end ProtogaLattice.Akita.Fresh24.W24.Driver

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Driver.guard_reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Driver.checkpoint_reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Driver.tagged_reads
