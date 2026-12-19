import W24ReportIndexed

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Meter
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {Addr Point Coord Slot Proof Cert Break Cand Key Witness : Type}
  [DecidableEq Addr] [DecidableEq Point] [DecidableEq Coord]
  (p : Prices) (c : Structure Addr Point Coord Slot Proof Cert Break Cand Key Witness)
  (prover : OracleComp Addr (Coord → Slot) Proof) {budget depth level queries : ℕ}

local notation "Table" => (Addr → Coord → Slot)
local notation "Out" => Option (Cert ⊕ Break)
local notation "TapeD" => Tape Addr Coord Slot budget depth
local notation "Sample" => (Table × TapeD)
local notation "Trials" => Loops Addr Coord Slot budget TapeD
local notation "FlatChild" => node c prover budget depth (level + 1)
local notation "Tally" => nodeRuns c prover budget depth (level + 1)
local notation "Rate" => p.rate queries c.protocol.stages depth

def compare (level : ℕ) (ref : Cert) : Out → Out
  | some (.inl other) =>
    if c.candidate level other = c.candidate level ref then none
    else some (.inr (c.collide level ref other))
  | some (.inr z) => some (.inr z)
  | none => none

def checkpoint (level : ℕ) (table : Table) (anchor : Point)
    (child : Child Addr Coord Slot Point Cert Break budget depth)
    (loops : Trials) (ref : Cert) : Steps Out :=
  Steps.reserve (fun _ =>
    if c.good level ref then .done (some (.inl ref))
    else
      let trial := fun (s : Sample) => guard p c prover level anchor child
        (fun _ => c.protocol.regrow level (c.protocol.address anchor) table s.1) s.2
      (Steps.search trial budget (loops none)).bind fun chosen =>
        Steps.paid p.collide (fun _ => compare c level ref (chosen.map Prod.snd))) p.good

theorem checkpoint_within (bounded : prover.QueryBound queries) (inside : level ≤ c.protocol.stages)
    {child : Child Addr Coord Slot Point Cert Break budget depth}
    (ih : ChildSpec p c prover queries (level + 1) child)
    (table : Table) (own : TapeD) (loops : Trials) (ref : Cert)
    (found : FlatChild table own = some (.inl ref)) :
    (checkpoint p c prover level table (c.protocol.input prover table level) child loops ref).Within
      (checkpointRetry c prover level budget FlatChild table ref loops)
      (p.good + 1 + (Rate * checkpointLoopRuns c prover level budget FlatChild Tally table own
        (c.protocol.input prover table level) (loops none) + (p.collide + 1))) := by
  unfold checkpoint checkpointRetry
  refine Steps.reserve_within _ ?_
  by_cases ok : c.good level ref
  · rw [ite_eq_left ok, ite_eq_left ok]
    exact Steps.done_within _ _
  · simp only [ite_eq_right ok, checkpointLoopRuns, found]
    let anchor := c.protocol.input prover table level
    let fresh := fun (s : Sample) (_ : Unit) =>
      c.protocol.regrow level (c.protocol.address anchor) table s.1
    let trial := fun s : Sample => guard p c prover level anchor child (fresh s) s.2
    have h := Steps.search_within (attempt := trial)
      (value := checkpointTry c prover level FlatChild table anchor)
      (runs := fun s => guardedRuns c prover level anchor Tally (fresh s ()) s.2)
      (fun s => guard_within p c prover bounded inside ih anchor (fresh s) s.2)
      budget (loops none)
    refine h.bind ?_
    have chosen := hit_value (checkpointTry c prover level FlatChild table anchor) (loops none)
    unfold hit at chosen
    rw [chosen]
    have eq : compare c level ref (checkpointChild c prover level budget FlatChild table anchor
        (loops none)) = checkpointRetry c prover level budget FlatChild table ref loops := by
      rw [checkpointRetry, ite_eq_right ok]
      dsimp only [anchor]
      cases checkpointChild c prover level budget FlatChild table (c.protocol.input prover table level)
          (loops none) with
      | none => rfl
      | some y => cases y <;> rfl
    rw [checkpointRetry, ite_eq_right ok] at eq
    rw [← eq]
    exact Steps.paid_within _ _

def resume (level : ℕ) (table : Table) (point : Point)
    (child : Child Addr Coord Slot Point Cert Break budget depth)
    (loops : Trials) (out : Out) : Steps Out :=
  match out with
  | some (.inl ref) =>
    match c.kind level with
    | .indexed coords => indexed p c prover level coords table (inputOf c level point) child loops ref
    | .checkpoint _ => checkpoint p c prover level table (inputOf c level point) child loops ref
    | .plain => .done out
  | other => .done other

def descend (budget : ℕ) :
    (depth : ℕ) → ℕ → Child Addr Coord Slot Point Cert Break budget depth
  | 0, _, _, point, _ => Steps.paid p.leaf fun _ =>
      if c.protocol.accept point then some (.inl (c.leaf point)) else none
  | d + 1, level, table, point, tape =>
      Steps.reserve (fun _ =>
        let child := descend budget d (level + 1)
        (child table point tape.own).bind (resume p c prover level table point child tape.loops))
        p.frame

omit [DecidableEq Addr] [DecidableEq Point] [DecidableEq Coord] in
private theorem credit_succ (head extra fee : ℕ) (positive : 0 < head)
    (priced : p.frame + 1 + fee ≤ p.level) :
    p.frame + 1 + (Credit p c queries depth head +
      ((Rate + 1) * extra + fee)) ≤ Credit p c queries (depth + 1) (head + extra) := by
  have covered : p.launch queries c.protocol.stages ≤ Rate * head :=
    (show p.launch queries c.protocol.stages ≤ Rate by unfold Prices.rate; omega).trans
      (by simpa using Nat.mul_le_mul_left (Rate) positive)
  have expand : p.rate queries c.protocol.stages (depth + 1) = Rate + p.level := by
    simp [Prices.rate, Nat.succ_mul, Nat.add_assoc]
  have h₁ : p.level ≤ p.level * head := by simpa using Nat.mul_le_mul_left p.level positive
  have h₂ : extra ≤ p.level * extra := by
    simpa using Nat.mul_le_mul_right extra (show 1 ≤ p.level by unfold Prices.level; omega)
  unfold Credit
  rw [expand, Nat.add_mul, Nat.mul_add, Nat.add_mul, Nat.add_mul, Nat.one_mul]
  omega

theorem descend_spec (bounded : prover.QueryBound queries) (positive : 0 < budget)
    (locality : Local c) (inside : level + depth ≤ c.protocol.stages) :
    ChildSpec p c prover queries level (descend p c prover budget depth level) := by
  induction depth generalizing level with
  | zero =>
    intro table tape
    rw [descend, node, nodeRuns]
    simp only [Credit, Prices.rate, Nat.zero_mul, Nat.add_zero, Nat.mul_one, Nat.add_sub_cancel_left]
    exact Steps.paid_within _ _
  | succ depth induction =>
    intro table tape
    have below : level ≤ c.protocol.stages := by omega
    have ih := induction (level := level + 1) (by omega)
    have reference := ih table tape.own
    have pos := runs_pos c prover (level + 1) table tape.own
    rw [descend, node, nodeRuns]
    have all {extra fee : ℕ} := credit_succ p c (queries := queries) (depth := depth) _ extra fee pos
    cases kind : c.kind level with
    | plain =>
      refine Steps.Within.mono ?_ (all (extra := 0) (fee := 0) (by unfold Prices.level; omega))
      refine Steps.reserve_within _ (reference.bind ?_)
      cases found : node c prover budget depth (level + 1) table tape.own with
      | none => exact Steps.done_within _ _
      | some y =>
        cases y <;> simp only [resume, kind] <;> exact Steps.done_within _ _
    | indexed coords =>
      change Steps.Within _ (indexedNode _ _ _ _ _ _ _ _ _) (Credit _ _ _ _ (indexedRuns _ _ _ _ _ _ _ _ _ _))
      unfold indexedRuns
      refine Steps.Within.mono ?_ (all (fee := p.indexed + 1) (by unfold Prices.level; omega))
      refine Steps.reserve_within _ (reference.bind ?_)
      unfold indexedNode
      cases found : node c prover budget depth (level + 1) table tape.own with
      | none => exact Steps.done_within _ _
      | some y =>
        cases y with
        | inr => exact Steps.done_within _ _
        | inl ref =>
          simp only [resume, kind, inputOf_final _ _ _ below, indexedLoopRuns, found]
          exact indexed_within p c prover bounded below positive locality kind ih table tape.loops ref
    | checkpoint span =>
      change Steps.Within _ (checkpointNode _ _ _ _ _ _ _ _) (Credit _ _ _ _ (checkpointRuns _ _ _ _ _ _ _ _ _))
      unfold checkpointRuns
      refine Steps.Within.mono ?_
        (all (fee := p.good + 1 + (p.collide + 1)) (by unfold Prices.level; omega))
      refine Steps.reserve_within _ (reference.bind ?_)
      unfold checkpointNode
      cases found : node c prover budget depth (level + 1) table tape.own with
      | none => exact Steps.done_within _ _
      | some y =>
        cases y with
        | inr => exact Steps.done_within _ _
        | inl ref =>
          simp only [resume, kind, inputOf_final _ _ _ below]
          refine (checkpoint_within p c prover bounded below ih table tape.own tape.loops ref found).mono ?_
          rw [Nat.add_mul, Nat.one_mul]
          omega

def run (budget : ℕ) (table : Table)
    (tape : Tape Addr Coord Slot budget c.protocol.stages) : Steps Out :=
  launch p c prover (fun _ => table)
    fun t point => descend p c prover budget c.protocol.stages 0 t point tape

/-- Akita Theorem 10.17 and Appendix E.2. The interpreter charges each adaptive
query, visits every retry once and reuses its result. The operation prices are
parameters of this transition model. -/
theorem run_within (bounded : prover.QueryBound queries) (positive : 0 < budget)
    (locality : Local c) (table : Table) (tape : Tape Addr Coord Slot budget c.protocol.stages) :
    (run p c prover budget table tape).Within
      (NightstreamFPrime.Spec.Checkpoint.extract c prover budget table tape)
      (p.rate queries c.protocol.stages c.protocol.stages * extractRuns c prover budget table tape) := by
  have h := descend_spec p c prover bounded positive locality (level := 0)
    (depth := c.protocol.stages) (by simp) table tape
  refine Steps.Within.mono (p := p.launch queries c.protocol.stages +
    Credit p c queries c.protocol.stages (extractRuns c prover budget table tape))
    (launch_within p c prover bounded h) ?_
  have pos : 0 < extractRuns c prover budget table tape := runs_pos c prover 0 table tape
  unfold Credit
  rw [Nat.add_sub_of_le]
  exact (show p.launch queries c.protocol.stages ≤ p.rate queries c.protocol.stages c.protocol.stages
    by unfold Prices.rate; omega).trans (by
      simpa using Nat.mul_le_mul_left (p.rate queries c.protocol.stages c.protocol.stages) pos)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Meter.run_within

end
end ProtogaLattice.Akita.Fresh24.W24.Meter
