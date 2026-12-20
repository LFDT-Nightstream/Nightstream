import W24ReportProbe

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
  (prover : OracleComp A (C → V) Proof) {b d level q : ℕ} (σ : K → V)

local notation "Names" => (A → C → K)
local notation "Out" => Option (Cert ⊕ Break)
local notation "Labels" => Tape A C K b d
local notation "Actual" => Tape A C V b d
local notation "FlatChild" => node c prover b d (level + 1)
local notation "Tally" => nodeRuns c prover b d (level + 1)

abbrev Child (A P C K V Cert Break : Type) (b d : ℕ) :=
  (A → C → K) → P → Tape A C K b d → OracleComp K V (Option (Cert ⊕ Break))

def volume (C : Type) [Fintype C] (queries stages : ℕ) :=
  Fintype.card C * (queries + stages) + 2

local notation "R" => volume C q c.protocol.stages

def Spec (q level : ℕ) (child : Child A P C K V Cert Break b d) :=
  ∀ names tape, Reads σ (child names (c.protocol.final prover (fill σ names)) tape)
    (node c prover b d level (fill σ names) (fillTape σ tape))
    (volume C q c.protocol.stages *
      nodeRuns c prover b d level (fill σ names) (fillTape σ tape) - volume C q c.protocol.stages)

omit [DecidableEq A] [DecidableEq P] in
theorem launch_reads (bounded : prover.QueryBound q) (names : Names) :
    Reads σ (Probe.walk names (c.protocol.attack prover))
      (c.protocol.final prover (fill σ names)) (Fintype.card C * (q + c.protocol.stages)) := by
  have h := Probe.walk_reads (σ := σ) names (c.protocol.attack prover)
  rw [Meter.attack_final] at h
  refine h.mono (Nat.mul_le_mul_left _ ?_)
  change (c.protocol.asked prover (fill σ names)).length ≤ _
  rw [Protocol.asked_eq, List.length_append, List.length_map, List.length_range]
  exact Nat.add_le_add_right (bounded.queries_length_le _) _

def guard (level : ℕ) (anchor : P) (child : Child A P C K V Cert Break b d)
    (names : Names) (tape : Labels) : OracleComp K V Out :=
  Probe.bind (Probe.walk names (c.protocol.attack prover)) fun point =>
    if Meter.inputOf c level point = anchor ∧ c.protocol.accept point then child names point tape
    else .done none

theorem guard_reads (bounded : prover.QueryBound q) (inside : level ≤ c.protocol.stages)
    {child : Child A P C K V Cert Break b d} (ih : Spec c prover σ q (level + 1) child)
    (anchor : P) (names : Names) (tape : Labels) :
    Reads σ (guard c prover level anchor child names tape)
      (guarded c prover level anchor FlatChild (fill σ names) (fillTape σ tape))
      (R * guardedRuns c prover level anchor Tally (fill σ names) (fillTape σ tape) - 2) := by
  let r := guardedRuns c prover level anchor Tally (fill σ names) (fillTape σ tape)
  have pos : 0 < r := by
    unfold r guardedRuns
    split
    · exact Meter.runs_pos _ _ _ _ _
    · exact Nat.zero_lt_one
  refine Reads.mono (n := Fintype.card C * (q + c.protocol.stages) + (R * r - R))
    ((launch_reads c prover σ bounded names).bind ?_) ?_
  · dsimp only [r]
    rw [Meter.inputOf_final _ _ _ inside]
    unfold guarded guardedRuns
    by_cases same : c.protocol.input prover (fill σ names) level = anchor
    · by_cases ok : c.protocol.accept (c.protocol.final prover (fill σ names))
      · simpa only [same, ok, and_self, ite_true] using ih names tape
      · simp only [same, ok, and_false, ite_false, ite_true, Meter.rejected _ _ _ _ _ ok]
        exact Probe.done _ _
    · simp only [same, false_and, ite_false]
      exact Probe.done _ _
  · change _ ≤ R * r - 2
    have cover : R ≤ R * r := by simpa using Nat.mul_le_mul_left (R) pos
    unfold volume at *
    omega

def fresh (level : ℕ) (anchor : P) (base other : Names) : Names :=
  fun a => if c.protocol.trim level a = some (c.protocol.address anchor) then other a else base a

omit [DecidableEq P] [Fintype C] [DecidableEq C] [Nonempty V] in
theorem fill_fresh (level : ℕ) (anchor : P) (base other : Names) :
    fill σ (fresh c level anchor base other) = c.protocol.regrow level
      (c.protocol.address anchor) (fill σ base) (fill σ other) := by
  funext a i
  unfold fill fresh Protocol.regrow
  split <;> rfl

omit [DecidableEq P] [Fintype C] [Nonempty V] in
theorem fill_slot (names : Names) (a : A) (i : C) (v : K) :
    fill σ (setSlot names a i v) = setSlot (fill σ names) a i (σ v) := by
  funext x c
  by_cases same : x = a <;> by_cases coord : c = i <;>
    simp [fill, setSlot, Function.update, same, coord]

def sample (s : Names × Labels) : (A → C → V) × Actual :=
  (fill σ s.1, fillTape σ s.2)

def checkpoint (level : ℕ) (anchor : P) (child : Child A P C K V Cert Break b d)
    (names : Names) (loops : Loops A C K b Labels) (ref : Cert) : OracleComp K V Out :=
  if c.good level ref then .done (some (.inl ref))
  else Probe.bind (Probe.search (fun s : Names × Labels =>
    guard c prover level anchor child (fresh c level anchor names s.1) s.2) b (loops none))
    (fun out => .done (Meter.compare c level ref out))

theorem checkpoint_reads (bounded : prover.QueryBound q) (inside : level ≤ c.protocol.stages)
    {child : Child A P C K V Cert Break b d} (ih : Spec c prover σ q (level + 1) child)
    (names : Names) (own : Actual) (loops : Loops A C K b Labels) (ref : Cert)
    (found : FlatChild (fill σ names) own = some (.inl ref)) :
    Reads σ (checkpoint c prover level (c.protocol.input prover (fill σ names) level) child names loops ref)
      (checkpointRetry c prover level b FlatChild (fill σ names) ref (fun i => sample σ ∘ loops i))
      (R * checkpointLoopRuns c prover level b FlatChild Tally (fill σ names) own
        (c.protocol.input prover (fill σ names) level) (sample σ ∘ loops none)) := by
  let anchor := c.protocol.input prover (fill σ names) level
  let attempt := fun s : Names × Labels =>
    guard c prover level anchor child (fresh c level anchor names s.1) s.2
  let value := checkpointTry c prover level FlatChild (fill σ names) anchor
  let runs := fun s : (A → C → V) × Actual => guardedRuns c prover level anchor Tally
    (c.protocol.regrow level (c.protocol.address anchor) (fill σ names) s.1) s.2
  have each (s : Names × Labels) : Reads σ (attempt s) (value (sample σ s)) (R * runs (sample σ s)) := by
    have h := guard_reads c prover σ bounded inside ih anchor (fresh c level anchor names s.1) s.2
    rw [fill_fresh] at h
    exact h.mono (Nat.sub_le _ _)
  unfold checkpoint checkpointRetry checkpointLoopRuns
  by_cases ok : c.good level ref
  · simp only [ok, ite_true]
    exact Probe.done _ _
  · simp only [ok, ite_false, found]
    have h := Probe.search_reads (decode := sample σ) (value := value) (cost := runs)
      each b (loops none)
    refine Reads.mono (h.bind (m := 0) ?_) (Nat.le_refl _)
    change Reads σ (.done (Meter.compare c level ref (checkpointChild c prover level b FlatChild
      (fill σ names) anchor (sample σ ∘ loops none)))) _ _
    dsimp only [anchor]
    cases checkpointChild c prover level b FlatChild (fill σ names)
        (c.protocol.input prover (fill σ names) level) (sample σ ∘ loops none) with
    | none => exact Probe.done _ _
    | some y => cases y <;> exact Probe.done _ _

end
end ProtogaLattice.Akita.Fresh24.W24.Lazy
