import W24ReportReadIndexed

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Lazy
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open NightstreamFPrime.Spec.Checkpoint
open Probe (Reads)
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {A P C V Proof Cert Break Cand Key Witness K : Type}
  [DecidableEq A] [DecidableEq P] [Fintype C] [DecidableEq C] [Nonempty V]
  (c : Structure A P C V Proof Cert Break Cand Key Witness)
  (prover : OracleComp A (C → V) Proof) {b d level q : ℕ}

local notation "Out" => Option (Cert ⊕ Break)
local notation "R" => volume C q c.protocol.stages

def descend (K : Type) (b : ℕ) : (d : ℕ) → ℕ → Child A P C K V Cert Break b d
  | 0, _, _, point, _ =>
    .done (if c.protocol.accept point then some (.inl (c.leaf point)) else none)
  | d + 1, level, names, point, tape =>
    let child := descend K b d (level + 1)
    Probe.bind (child names point tape.own) fun out =>
      match out with
      | some (.inl ref) =>
        let anchor := Meter.inputOf c level point
        match c.kind level with
        | .indexed coords => indexed c prover level coords anchor child names tape.loops ref
        | .checkpoint _ => checkpoint c prover level anchor child names tape.loops ref
        | .plain => .done out
      | other => .done other

private theorem combine_cost {head : ℕ} (positive : 0 < head) (r extra : ℕ) :
    r * (head + extra) - r = (r * head - r) + r * extra := by
  have cover : r ≤ r * head := by simpa using Nat.mul_le_mul_left r positive
  rw [Nat.mul_add]
  omega

theorem descend_reads (σ : K → V) (bounded : prover.QueryBound q) (locality : Meter.Local c)
    (inside : level + d ≤ c.protocol.stages) :
    Spec c prover σ q level (descend c prover K b d level) := by
  induction d generalizing level with
  | zero =>
    intro names tape
    rw [descend, node]
    exact Probe.done _ _
  | succ d induction =>
    intro names tape
    have below : level ≤ c.protocol.stages := by omega
    have ih := induction (level := level + 1) (by omega)
    have reference := ih names tape.own
    have pos := Meter.runs_pos c prover (level + 1) (fill σ names) (fillTape σ tape.own)
    rw [descend, node, nodeRuns]
    have own : (fillTape σ tape).own = fillTape σ tape.own := rfl
    have loops : (fillTape σ tape).loops = (fun i => sample σ ∘ tape.loops i) := rfl
    rw [own, loops]
    cases kind : c.kind level with
    | plain =>
      refine Reads.mono (reference.bind (m := 0) ?_) (Nat.le_refl _)
      cases node c prover b d (level + 1) (fill σ names) (fillTape σ tape.own) with
      | none => exact Probe.done _ _
      | some y => cases y <;> exact Probe.done _ _
    | indexed coords =>
      simp only [indexedRuns, indexedNode]
      rw [combine_cost pos]
      refine reference.bind ?_
      cases found : node c prover b d (level + 1) (fill σ names) (fillTape σ tape.own) with
      | none => exact Probe.done _ _
      | some y =>
        cases y with
        | inr => exact Probe.done _ _
        | inl ref =>
          simp only [Meter.inputOf_final _ _ _ below, indexedLoopRuns, found]
          exact indexed_reads c prover σ bounded below locality kind ih names tape.loops ref
    | checkpoint span =>
      simp only [checkpointRuns, checkpointNode]
      rw [combine_cost pos]
      refine reference.bind ?_
      cases found : node c prover b d (level + 1) (fill σ names) (fillTape σ tape.own) with
      | none => exact Probe.done _ _
      | some y =>
        cases y with
        | inr => exact Probe.done _ _
        | inl ref =>
          simp only [Meter.inputOf_final _ _ _ below]
          exact checkpoint_reads c prover σ bounded below ih names (fillTape σ tape.own)
            tape.loops ref found

/-- A query-only evaluation of the reference transcript and all rewinds. The
retry labels describe where to read a random slot. Constructing a label does
not draw the slot. -/
def simulate (b : ℕ) : OracleComp (Cell A C b c.protocol.stages) V (P × Out) :=
  Probe.bind (Probe.walk original (c.protocol.attack prover)) fun point =>
    Probe.bind (descend c prover _ b c.protocol.stages 0 original point retries)
      fun out => .done (point, out)

theorem simulate_reads (bounded : prover.QueryBound q) (locality : Meter.Local c)
    (σ : Cell A C b c.protocol.stages → V) :
    Reads σ (simulate c prover b)
      (c.protocol.final prover (environment σ).1, NightstreamFPrime.Spec.Checkpoint.extract c prover b
        (environment σ).1 (environment σ).2)
      (R * extractRuns c prover b (environment σ).1 (environment σ).2) := by
  have pos := Meter.runs_pos c prover 0 (environment σ).1 (environment σ).2
  have cover : R ≤ R * extractRuns c prover b (environment σ).1 (environment σ).2 :=
    by simpa [extractRuns] using Nat.mul_le_mul_left (R) pos
  have h := descend_reads c prover σ bounded locality (level := 0)
    (d := c.protocol.stages) (b := b) (by simp) original retries
  unfold simulate
  refine Reads.mono ((launch_reads c prover σ bounded original).bind (h.bind (m := 0) ?_)) ?_
  · exact Probe.done _ _
  · change Fintype.card C * (q + c.protocol.stages) +
      (R * extractRuns c prover b (environment σ).1 (environment σ).2 - R + 0) ≤ _
    unfold volume at *
    omega

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Lazy.simulate_reads

end
end ProtogaLattice.Akita.Fresh24.W24.Lazy
