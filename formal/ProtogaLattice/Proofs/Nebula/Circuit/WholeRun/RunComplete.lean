import ProtogaLattice.Proofs.Nebula.Circuit.WholeRun.HonestBlock
import ProtogaLattice.Proofs.Nebula.Memory.WholeRun.Completeness
import ProtogaLattice.Proofs.History.Extraction.Block.Search

/-!
# A reference execution as a run of whole-run blocks

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. The converse of
`WholeRun.final_or_collision` for the whole-run block: a reference execution of `K · n` steps, as
`WholeRun.completeness` takes it, has `K` block witnesses that the block accepts in turn from the
state digest of the initial state and the start carry (`BlockHistorySearch.Path`). They read as the
execution's honest calls, whose open and steps (`WholeRun.finalCarry`) end at the carry whose state
digest, with the final state, is the last block's next state, and the check accepts the run they
read as, with the honest proposal and scan.

* `RunHonest.carries`: the carries of calls in turn, each the step of a call on the one before it.
* `RunBlock.honest_path`: calls that `WholeRun.invoke` accepts in turn from a carry, each with one
  application step, give `K` block witnesses along `BlockHistorySearch.Path`, `n` calls each.
* `RunBlock.run_complete`: the reference execution's run of blocks.
-/

namespace ProtogaLattice.Exec.Memory.WholeRun

open ProtogaLattice.Protocols.Memory
open ProtogaLattice.Protocols.Memory.WholeRun (Call Invocation OpsRows callsOf runOf proposalOf
  startCarry finalCarry runCalls)
open Fin.CommRing

namespace RunHonest

variable (p : Geometry) {σ : Type}

/-- The carries of the calls `call 0, call 1, …` in turn from `c`: carry `k + 1` is the step of call
`k` on carry `k`. -/
def carries (c : RunCarry) (call : ℕ → Call σ Digest) : ℕ → RunCarry
  | 0 => c
  | k + 1 => stepped p (carries c call k) (call k)

variable {p}

/-- `WholeRun.invoke` accepts a call whose slots pass the operation rows, and returns `stepped`. -/
theorem invoke_of_rows {c : RunCarry} {call : Call σ Digest} (rows : OpsRows p c.ts call.ops) :
    Protocols.Memory.WholeRun.invoke (setup p) c call = some (stepped p c call) := by
  have opened : OpsRows (setup p).geometry
      (Protocols.Memory.WholeRun.openArm (setup p) c call.proposal).ts call.ops := by
    show OpsRows p (opened p c call).ts call.ops
    rw [opened_ts]
    exact rows
  unfold Protocols.Memory.WholeRun.invoke Protocols.Memory.WholeRun.step
  rw [ite_eq_left opened]
  rfl

theorem carries_segment (c : RunCarry) (call : ℕ → Call σ Digest) :
    ∀ k, (carries p c call k).segment = c.segment
  | 0 => rfl
  | k + 1 => by
    show (stepped p (carries p c call k) (call k)).segment = _
    rw [stepped_segment]
    exact carries_segment c call k

/-- The calls from carry `i₀` in turn, each accepted, end at carry `i₀ + m`. -/
theorem runCalls_carries {c : RunCarry} {call : ℕ → Call σ Digest} :
    ∀ m i₀, (∀ i, i₀ ≤ i → i < i₀ + m → OpsRows p (carries p c call i).ts (call i).ops) →
      runCalls (setup p) (carries p c call i₀) ((List.range' i₀ m).map call) =
        some (carries p c call (i₀ + m))
  | 0, _, _ => rfl
  | m + 1, i₀, rows => by
    unfold runCalls
    rw [List.range'_succ, List.map_cons, List.foldlM_cons,
      invoke_of_rows (rows i₀ le_rfl (by omega))]
    have rest := runCalls_carries m (i₀ + 1) fun i lo hi => rows i (by omega) (by omega)
    rw [show i₀ + 1 + m = i₀ + (m + 1) by omega] at rest
    exact rest

end RunHonest

namespace RunBlock

open RunHonest (carries)

variable {p : Geometry} {app : PortApp p} {n : ℕ}

/-- Calls that `WholeRun.invoke` accepts in turn from carries whose index and segment are below `q`,
each with
one application step on its ports to the next state, give `K'` block witnesses along
`BlockHistorySearch.Path`, from the state digest of block `b`'s first state and carry to that of
block `b + K'`'s, that read as the calls in turn. -/
theorem honest_path (valid : p.FieldValid) (hn : 0 < n) {carry : ℕ → RunCarry}
    {state : ℕ → app.State} {call : ℕ → Call app.State Digest} {K : ℕ}
    (idx : ∀ k < K * n, (carry k).idx < fieldModulus)
    (segment : ∀ k < K * n, (carry k).segment < fieldModulus)
    (accepts : ∀ k < K * n,
      Protocols.Memory.WholeRun.invoke (setup p) (carry k) (call k) = some (carry (k + 1)))
    (next : ∀ k < K * n, (call k).next = state (k + 1))
    (step : ∀ k < K * n, app.model.Step (state k) (call k).toInvocation.ports (state (k + 1))) :
    ∀ K' b, b + K' ≤ K → ∃ ωs : List (Fin (4 + (block p app n).k) → F), ωs.length = K' ∧
      Exec.Circuit.BlockHistorySearch.Path (block p app n)
        ((blockBinding p app).digest (state (b * n)) (runVector (carry (b * n)))) ωs
        ((blockBinding p app).digest (state ((b + K') * n)) (runVector (carry ((b + K') * n)))) ∧
      callsOf (blockRead p app n) ωs = (List.range' (b * n) (K' * n)).map call
  | 0, b, _ => ⟨[], rfl, by rw [Nat.add_zero]; rfl, by simp [callsOf]⟩
  | K' + 1, b, within => by
    have below : ∀ k < n, b * n + k < K * n := fun k hk => by
      have : (b + 1) * n ≤ K * n := Nat.mul_le_mul_right _ (by omega)
      rw [Nat.succ_mul] at this
      omega
    obtain ⟨ω, blockValid, blockStep, read⟩ := honest_block (app := app) valid hn
      (carry := fun k => carry (b * n + k)) (state := fun k => state (b * n + k))
      (call := fun k => call (b * n + k)) (fun k hk => idx _ (below k hk))
      (fun k hk => segment _ (below k hk)) (fun k hk => accepts _ (below k hk)) (fun k hk => next _ (below k hk))
      (fun k hk => step _ (below k hk))
    simp only [Nat.add_zero] at blockValid blockStep read
    obtain ⟨ωs, length, path, calls⟩ := honest_path valid hn idx segment accepts next step K' (b + 1)
      (by omega)
    have shift : (b + 1) * n = b * n + n := Nat.succ_mul b n
    refine ⟨ω :: ωs, by rw [List.length_cons, length], ⟨blockValid, ?_⟩, ?_⟩
    · rw [blockStep, ← shift, show b + (K' + 1) = b + 1 + K' by omega]
      exact path
    · rw [Protocols.Memory.WholeRun.callsOf_cons, read, calls]
      show (List.range n).map (fun k => call (b * n + k)) ++ _ = _
      rw [show (K' + 1) * n = n + K' * n by rw [Nat.succ_mul]; omega, ← List.range'_append_1,
        List.map_append, shift, List.range'_eq_map_range (s := b * n) (n := n), List.map_map]
      rfl

/-- Completeness of the run of whole-run blocks: on a valid plan whose geometry fits the field, a
reference execution of `K · n` steps, `1` to `S_max · N` of them, as `WholeRun.completeness` takes
it, has `K` block witnesses along `BlockHistorySearch.Path` from the state digest of the initial
state and the start carry to that of the final state and a carry `c`. They read as a run that the
check accepts for the honest statement with the proposal of their first call and a scan, with the
execution's ports, and the run's open and steps from that proposal end at `c`. -/
theorem run_complete (plan : Plan) (app : PortApp plan.toGeometry)
    (fieldValid : plan.toGeometry.FieldValid) (valid : plan.Valid) {n K : ℕ} (hn : 0 < n)
    {s₀ s : app.State} {final : Machine} {steps : List (List (Option PortAccess))}
    (range : 1 ≤ steps.length ∧ steps.length ≤ plan.sMax * plan.n)
    (blocks : steps.length = K * n)
    (exec : Executes plan.toGeometry app.model s₀ (initialMachine plan) steps s final) :
    ∃ (ωs : List (Fin (4 + (block plan.toGeometry app n).k) → F)) (proposal : Digest × Digest)
      (scan : Protocols.Memory.WholeRun.Scan) (c : RunCarry),
      ωs.length = K ∧
      Exec.Circuit.BlockHistorySearch.Path (block plan.toGeometry app n)
        ((blockBinding plan.toGeometry app).digest s₀ (runVector (startCarry (context plan)))) ωs
        ((blockBinding plan.toGeometry app).digest s (runVector c)) ∧
      proposalOf (blockRead plan.toGeometry app n) ωs = some proposal ∧
      finalCarry (context plan) proposal (runOf (blockRead plan.toGeometry app n) ωs) = some c ∧
      Protocols.Memory.WholeRun.Accepts (context plan) app.model
        (Protocols.Memory.WholeRun.honestStatement (context plan) s₀ s final steps.length) proposal
        (runOf (blockRead plan.toGeometry app n) ωs) scan ∧
      (runOf (blockRead plan.toGeometry app n) ωs).map
        Protocols.Memory.WholeRun.Invocation.ports = steps := by
  obtain ⟨next, last, st, st0, stStep, stLast⟩ := executes_trace exec
  set ms := machineAt plan.toGeometry (initialMachine plan) steps
  have tr : Trace plan steps ms := ⟨rfl, next⟩
  have width : ∀ ports ∈ steps, ports.length = plan.bOps := fun ports mem => by
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp mem
    have := app.portsLength (stStep i hi)
    rwa [List.getD_eq_getElem _ _ hi] at this
  have bound : steps.length * plan.bOps < 2 ^ plan.wTs :=
    lt_of_le_of_lt (Nat.mul_le_mul_right _ range.2) valid.timestampRange
  set proposal := Protocols.Memory.WholeRun.honestProposal (context plan) ms steps
  set call : ℕ → Call app.State Digest := fun i =>
    ⟨proposal, honestSlots plan.toGeometry (ms i) (steps.getD i []), st (i + 1)⟩
  set carry := carries plan.toGeometry (startCarry (context plan)) call
  have fields : ∀ i ≤ steps.length, (carry i).idx = i ∧ (carry i).ts = (ms i).ts := by
    intro i
    induction i with
    | zero =>
      intro _
      refine ⟨rfl, ?_⟩
      rw [tr.start]
      rfl
    | succ i ih =>
      intro hi
      obtain ⟨hidx, hts⟩ := ih (by omega)
      refine ⟨by rw [show carry (i + 1) = RunHonest.stepped plan.toGeometry (carry i) (call i) from rfl,
        RunHonest.stepped_idx, hidx], ?_⟩
      rw [show carry (i + 1) = RunHonest.stepped plan.toGeometry (carry i) (call i) from rfl,
        RunHonest.stepped_ts, hts, trace_ts_succ tr (by omega)]
      show _ + activeLength (honestSlots _ _ _) = _
      rw [activeLength, honestSlots_filterMap]
      rfl
  have rows : ∀ i < steps.length, OpsRows plan.toGeometry (carry i).ts (call i).ops := fun i hi => by
    rw [(fields i hi.le).2]
    exact Protocols.Memory.WholeRun.honest_opsRows width bound tr hi
  have small : steps.length < fieldModulus := by
    have bOps := valid.positive.1
    have : steps.length ≤ steps.length * plan.bOps := Nat.le_mul_of_pos_right _ bOps
    exact lt_of_lt_of_le (lt_of_le_of_lt this bound)
      ((Geometry.wTs_small fieldValid).trans (two_pow_lt_modulus (by norm_num)).le)
  have rowsK : ∀ i < K * n, OpsRows plan.toGeometry (carry i).ts (call i).ops := blocks ▸ rows
  obtain ⟨ωs, length, path, calls⟩ := honest_path (app := app) (K := K) fieldValid hn
    (carry := carry) (state := st) (call := call)
    (fun k hk => by rw [(fields k (by omega)).1]; omega)
    (fun k _ => by
      rw [RunHonest.carries_segment]
      show 0 < fieldModulus
      unfold fieldModulus Params.v1Modulus
      norm_num)
    (fun k hk => RunHonest.invoke_of_rows (rowsK k hk)) (fun _ _ => rfl)
    (fun k hk => by
      show app.model.Step (st k) ((honestSlots _ _ _).map OpSlot.port) (st (k + 1))
      rw [honestSlots_ports]
      exact stStep k (by omega))
    K 0 (by omega)
  rw [Nat.zero_mul, Nat.zero_add, st0, ← blocks, stLast] at path
  rw [Nat.zero_mul, ← List.range_eq_range', ← blocks] at calls
  have runEq : runOf (blockRead plan.toGeometry app n) ωs =
      Protocols.Memory.WholeRun.honestRun plan.toGeometry ms st steps := by
    rw [Protocols.Memory.WholeRun.runOf, calls, List.map_map]
    rfl
  obtain ⟨m, hm⟩ : ∃ m, steps.length = m + 1 := ⟨steps.length - 1, by omega⟩
  have split : (List.range steps.length).map call =
      call 0 :: (List.range m).map fun i => call (i + 1) := by
    rw [hm, List.range_succ_eq_map, List.map_cons, List.map_map]
    rfl
  have ran := RunHonest.runCalls_carries (p := plan.toGeometry) (c := startCarry (context plan))
    (call := call) steps.length 0 fun i _ hi => rows i (by omega)
  rw [← List.range_eq_range', split, Nat.zero_add] at ran
  change runCalls (context plan).setup (startCarry (context plan)) _ = _ at ran
  rw [Protocols.Memory.WholeRun.runCalls_start, ← split] at ran
  obtain ⟨c, carryEq, closed⟩ := Protocols.Memory.WholeRun.finalCarry_close.mpr
    ⟨Protocols.Memory.WholeRun.honest_closes (ctx := context plan) (st := st) valid width bound tr _,
      rfl⟩
  have ts : (((Protocols.Memory.WholeRun.honestRun (context plan).plan.toGeometry ms st steps).map
      Invocation.ops).map activeLength).sum = final.ts := by
    rw [Protocols.Memory.WholeRun.honestRun_ops, List.map_map, List.map_map, ← last]
    exact sum_activeCount tr _ le_rfl
  rw [ts, Protocols.Memory.WholeRun.honestProposal, last] at closed
  have thread := Protocols.Memory.WholeRun.honestRun_app (ms := ms) stStep steps.length 0
    (by omega)
  rw [Nat.zero_add, ← List.range_eq_range', st0, stLast] at thread
  refine ⟨ωs, proposal, Protocols.Memory.WholeRun.honestScan plan.toGeometry ms steps.length,
    carry steps.length, length, path, ?_, ?_, ⟨?_, range, ⟨c, ?_, closed⟩, ?_⟩, ?_⟩
  · rw [Protocols.Memory.WholeRun.proposalOf, calls, split, List.head?_cons, Option.map_some]
  · rw [Protocols.Memory.WholeRun.runOf, calls]
    exact ran
  · rw [runEq]
    simp [Protocols.Memory.WholeRun.honestRun, Protocols.Memory.WholeRun.honestStatement]
  · rw [runEq]
    exact carryEq
  · rw [runEq]
    exact thread
  · rw [runEq]
    exact Protocols.Memory.WholeRun.honestRun_ports

end RunBlock

end ProtogaLattice.Exec.Memory.WholeRun
