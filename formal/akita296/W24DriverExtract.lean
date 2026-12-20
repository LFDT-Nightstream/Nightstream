import W24DriverLoops

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Driver

open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Lazy
open Lazy.Probe (Reads)
attribute [local instance low] Classical.propDecidable

noncomputable section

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

def indexed (level : ℕ) (coords : List C) (anchor : P) (child : Child A P C V Proof Cert Break b d)
    (table : Table) (loops : Loops A C V b Actual) (ref : Cert) : Request A C V Proof Out :=
  let a := c.protocol.address anchor
  let trial := fun i (s : Sample) => guard c level anchor child (setSlot table a i (s.1 a i)) s.2
  Probe.bind (Probe.gather
    (fun i => Probe.search (tagged (trial i)) b (loops (some i))) none coords)
    fun cache => .done (Meter.combine c level coords table anchor ref cache)

theorem indexed_reads (inside : level ≤ c.protocol.stages)
    (locality : Meter.Local c) {coords : List C} (kind : c.kind level = .indexed coords)
    {child : Child A P C V Proof Cert Break b d} (ih : Spec c prover (level + 1) child)
    (table : Table) (loops : Loops A C V b Actual) (ref : Cert) :
    Reads (response prover)
      (indexed c level coords (c.protocol.input prover table level) child table loops ref)
      (indexedCombine c prover level coords b FlatChild table ref loops)
      (coords.map (Meter.loopRuns c prover level table loops)).sum := by
  let anchor := c.protocol.input prover table level
  let a := c.protocol.address anchor
  let fresh := fun i (s : Sample) => setSlot table a i (s.1 a i)
  let runs := fun i (s : Sample) => guardedRuns c prover level anchor Tally (fresh i s) s.2
  let trial := fun i (s : Sample) => guard c level anchor child (fresh i s) s.2
  let value := indexedTry c prover level FlatChild table anchor
  have each (i : C) (s : Sample) : Reads (response prover) (trial i s) (value i s) (runs i s) :=
    guard_reads c prover inside ih anchor (fresh i s) s.2
  have all := Probe.gather_reads (fun i => tagged_reads (each i) (loops (some i))) none coords
  refine all.bind (m := 0) ?_
  exact ⟨Meter.combine_eq c prover locality kind table loops ref, le_rfl⟩

def descend (b : ℕ) : (d : ℕ) → ℕ → Child A P C V Proof Cert Break b d
  | 0, _, _, point, _ =>
    .done (if c.protocol.accept point then some (.inl (c.leaf point)) else none)
  | d + 1, level, table, point, tape =>
    let child := descend b d (level + 1)
    Probe.bind (child table point tape.own) fun out =>
      match out with
      | some (.inl ref) =>
        let anchor := Meter.inputOf c level point
        match c.kind level with
        | .indexed coords => indexed c level coords anchor child table tape.loops ref
        | .checkpoint _ => checkpoint c level anchor child table tape.loops ref
        | .plain => .done out
      | other => .done other

private theorem count {x y : ℕ} (h : 0 < x) : x + y - 1 = x - 1 + y := by omega

theorem descend_reads (locality : Meter.Local c) (inside : level + d ≤ c.protocol.stages) :
    Spec c prover level (descend c b d level) := by
  induction d generalizing level with
  | zero =>
    intro table tape
    rw [descend, node]
    exact Probe.done _ _
  | succ d induction =>
    intro table tape
    have below : level ≤ c.protocol.stages := by omega
    have ih := induction (level := level + 1) (by omega)
    have reference := ih table tape.own
    have pos := Meter.runs_pos c prover (level + 1) table tape.own
    rw [descend, node, nodeRuns]
    cases kind : c.kind level with
    | plain =>
      refine reference.bind (m := 0) ?_
      cases node c prover b d (level + 1) table tape.own with
      | none => exact Probe.done _ _
      | some y => cases y <;> exact Probe.done _ _
    | indexed coords =>
      simp only [indexedRuns, indexedNode]
      rw [count pos]
      refine reference.bind ?_
      cases found : node c prover b d (level + 1) table tape.own with
      | none => exact Probe.done _ _
      | some y =>
        cases y with
        | inr => exact Probe.done _ _
        | inl ref =>
          simp only [Meter.inputOf_final _ _ _ below, indexedLoopRuns, found]
          exact indexed_reads c prover below locality kind ih table tape.loops ref
    | checkpoint span =>
      simp only [checkpointRuns, checkpointNode]
      rw [count pos]
      refine reference.bind ?_
      cases found : node c prover b d (level + 1) table tape.own with
      | none => exact Probe.done _ _
      | some y =>
        cases y with
        | inr => exact Probe.done _ _
        | inl ref =>
          simp only [Meter.inputOf_final _ _ _ below]
          exact checkpoint_reads c prover below ih table tape.own tape.loops ref found

def extraction (table : Table) (tape : Tape A C V b c.protocol.stages) :
    Request A C V Proof (P × Out) :=
  Probe.bind (launch c table) fun point =>
    Probe.bind (descend c b c.protocol.stages 0 table point tape) fun out => .done (point, out)

theorem extraction_reads (locality : Meter.Local c)
    (table : Table) (tape : Tape A C V b c.protocol.stages) :
    Reads (response prover) (extraction c table tape)
      (c.protocol.final prover table, NightstreamFPrime.Spec.Checkpoint.extract c prover b table tape)
      (extractRuns c prover b table tape) := by
  have pos := Meter.runs_pos c prover 0 table tape
  have h := descend_reads c prover locality (level := 0) (d := c.protocol.stages)
    (by simp) table tape
  refine Reads.mono ((launch_reads c prover table).bind (h.bind (m := 0) ?_)) ?_
  · exact Probe.done _ _
  · unfold extractRuns
    omega

end
end ProtogaLattice.Akita.Fresh24.W24.Driver

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Driver.indexed_reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Driver.descend_reads
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Driver.extraction_reads
