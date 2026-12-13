import W24ReportWork

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24.Meter
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
attribute [local instance low] Classical.propDecidable

noncomputable section

/-- Additional transition prices per operation. Each reservation also charges one
dispatch step. The query fee covers a persistent table lookup and the continuation
of the adaptive program or verifier. The program fee covers prover initialization,
statement construction and output. The verifier fee includes nonce and work checks.
The indexed fee covers all slot comparisons, cached lookups and the ring merge. -/
structure Prices where
  setup : ℕ
  program : ℕ
  refresh : ℕ
  lookup : ℕ
  continuation : ℕ
  verify : ℕ
  anchor : ℕ
  frame : ℕ
  leaf : ℕ
  indexed : ℕ
  good : ℕ
  collide : ℕ
  output : ℕ

namespace Prices

variable (p : Prices)

def query := p.lookup + p.continuation
def launch (queries stages : ℕ) :=
  p.program + p.refresh + 1 + ((p.query + 1) * (queries + stages) + (p.verify + p.anchor + 1))
def level := p.frame + 1 + (p.indexed + 1) + (p.good + 1) + (p.collide + 1) + 1
def rate (queries stages depth : ℕ) :=
  p.launch queries stages + (p.leaf + 1) + depth * p.level

end Prices

variable {Addr Point Coord Slot Proof Cert Break Cand Key Witness : Type}
  [DecidableEq Addr] [DecidableEq Point] [DecidableEq Coord]
  (p : Prices) (c : Structure Addr Point Coord Slot Proof Cert Break Cand Key Witness)
  (prover : OracleComp Addr (Coord → Slot) Proof) {budget depth level queries : ℕ}

local notation "Table" => (Addr → Coord → Slot)
local notation "Out" => Option (Cert ⊕ Break)
local notation "TapeD" => Tape Addr Coord Slot budget depth

def inputOf (level : ℕ) (point : Point) : Point := (c.protocol.cut level point).getD point

omit [DecidableEq Addr] [DecidableEq Point] [DecidableEq Coord] in
theorem inputOf_final (table : Table) (inside : level ≤ c.protocol.stages) :
    inputOf c level (c.protocol.final prover table) = c.protocol.input prover table level := by
  rw [inputOf, Protocol.final, c.protocol.cut_input prover table inside le_rfl]
  rfl

omit [DecidableEq Addr] [DecidableEq Point] [DecidableEq Coord] in
theorem attack_final (table : Table) :
    (c.protocol.attack prover).run table = c.protocol.final prover table := by
  induction prover with
  | done proof =>
    have h := c.protocol.run_walk proof table c.protocol.stages 0
    rw [Nat.zero_add] at h
    exact h
  | query address next ih => exact ih (table address)

def launch (fresh : Unit → Table) (next : Table → Point → Steps Out) : Steps Out :=
  Steps.reserve (fun _ =>
    let table := fresh ()
    (Steps.oracle p.query table (c.protocol.attack prover)).bind fun point =>
      Steps.reserve (fun _ => next table point) (p.verify + p.anchor)) (p.program + p.refresh)

omit [DecidableEq Addr] [DecidableEq Point] [DecidableEq Coord] in
theorem launch_within (bounded : prover.QueryBound queries) {fresh : Unit → Table}
    {next : Table → Point → Steps Out} {value : Out} {cost : ℕ}
    (h : (next (fresh ()) (c.protocol.final prover (fresh ()))).Within value cost) :
    (launch p c prover fresh next).Within value (p.launch queries c.protocol.stages + cost) := by
  have q := Steps.oracle_within p.query (fresh ()) (c.protocol.attack prover)
  rw [attack_final] at q
  have len : ((c.protocol.attack prover).queries (fresh ())).length ≤ queries + c.protocol.stages := by
    change (c.protocol.asked prover (fresh ())).length ≤ _
    rw [Protocol.asked_eq, List.length_append, List.length_map, List.length_range]
    exact Nat.add_le_add_right (bounded.queries_length_le _) _
  have pay := q.mono (Nat.mul_le_mul_left (p.query + 1) len)
  unfold launch Prices.launch
  rw [Nat.add_assoc, Nat.add_assoc ((p.query + 1) * (queries + c.protocol.stages))]
  refine Steps.reserve_within _ ?_
  refine pay.bind ?_
  exact Steps.reserve_within _ h

theorem runs_pos (level : ℕ) (table : Table) (tape : TapeD) :
    0 < nodeRuns c prover budget depth level table tape := by
  induction depth generalizing level with
  | zero => exact Nat.zero_lt_one
  | succ d ih =>
    have pos := ih (level + 1) tape.own
    rw [nodeRuns]
    split
    · exact Nat.add_pos_left pos _
    · exact Nat.add_pos_left pos _
    · exact pos

theorem rejected (level : ℕ) (table : Table) (tape : TapeD)
    (bad : ¬c.protocol.accept (c.protocol.final prover table)) :
    node c prover budget depth level table tape = none := by
  induction depth generalizing level with
  | zero => simp [node, bad]
  | succ d ih =>
    have child := ih (level + 1) tape.own
    rw [node]
    split <;> simp only [indexedNode, checkpointNode, child]

abbrev Child (Addr Coord Slot Point Cert Break : Type) (budget depth : ℕ) :=
  (Addr → Coord → Slot) → Point → Tape Addr Coord Slot budget depth → Steps (Option (Cert ⊕ Break))

def Credit (queries depth runs : ℕ) :=
  p.rate queries c.protocol.stages depth * runs - p.launch queries c.protocol.stages

def ChildSpec (queries level : ℕ) (child : Child Addr Coord Slot Point Cert Break budget depth) :=
  ∀ table tape, (child table (c.protocol.final prover table) tape).Within
    (node c prover budget depth level table tape)
    (Credit p c queries depth (nodeRuns c prover budget depth level table tape))

def guard (level : ℕ) (anchor : Point)
    (child : Child Addr Coord Slot Point Cert Break budget depth)
    (fresh : Unit → Table) (tape : TapeD) : Steps Out :=
  launch p c prover fresh fun table point =>
    if inputOf c level point = anchor ∧ c.protocol.accept point then child table point tape
    else .done none

theorem guard_within (bounded : prover.QueryBound queries) (inside : level ≤ c.protocol.stages)
    {child : Child Addr Coord Slot Point Cert Break budget depth}
    (ih : ChildSpec p c prover queries (level + 1) child)
    (anchor : Point) (fresh : Unit → Table) (tape : TapeD) :
    (guard p c prover level anchor child fresh tape).Within
      (guarded c prover level anchor (node c prover budget depth (level + 1)) (fresh ()) tape)
      (p.rate queries c.protocol.stages depth *
        guardedRuns c prover level anchor (nodeRuns c prover budget depth (level + 1)) (fresh ()) tape) := by
  have pos : 0 < guardedRuns c prover level anchor
      (nodeRuns c prover budget depth (level + 1)) (fresh ()) tape := by
    unfold guardedRuns
    split
    · exact runs_pos _ _ _ _ _
    · exact Nat.zero_lt_one
  have enough := Nat.mul_le_mul_left (p.rate queries c.protocol.stages depth) pos
  let r := guardedRuns c prover level anchor (nodeRuns c prover budget depth (level + 1)) (fresh ()) tape
  refine Steps.Within.mono (p := p.launch queries c.protocol.stages + Credit p c queries depth r)
    (launch_within p c prover bounded ?_) ?_
  · dsimp only [r]
    rw [inputOf_final _ _ _ inside]
    unfold guarded guardedRuns
    by_cases same : c.protocol.input prover (fresh ()) level = anchor
    · by_cases ok : c.protocol.accept (c.protocol.final prover (fresh ()))
      · simpa only [same, ok, and_self, ite_true] using ih (fresh ()) tape
      · simp only [same, ok, and_false, ite_false, ite_true, rejected _ _ _ _ _ ok]
        exact Steps.done_within _ _
    · simp only [same, false_and, ite_false]
      exact Steps.done_within _ _
  · unfold Credit
    rw [Nat.add_sub_of_le]
    exact (show p.launch queries c.protocol.stages ≤ p.rate queries c.protocol.stages depth by
      unfold Prices.rate; omega).trans (by simpa using enough)

end
end ProtogaLattice.Akita.Fresh24.W24.Meter
