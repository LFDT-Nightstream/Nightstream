import ProtogaLattice.Implementation.Nebula.Circuit.WholeRun.Joined
import ProtogaLattice.Proofs.Nebula.Circuit.WholeRun.RunComplete
import tests.Meta.AxiomAudit

/-!
# DR-037's whole-run step, block and run, complete

DR-037 (`paper/decisions/DR-037-whole-run-memory.md`, plan item 1). The converses of
`RunBlockRefines` for the whole-run step and block, and of `WholeRunLink` for a run of whole-run
blocks from a reference execution. `ExecMemory` states the
soundness side. Each target states theorems of the library as they are.

* `RunRelationComplete`: a call that `WholeRun.invoke` accepts, with one application step, has step
  words that satisfy the whole-run step relation and read as the call.
* `RunBlockComplete`: valid step words in turn are a block witness, and `n` accepted calls in turn
  give one, which reads as the calls.
* `RunBlocksComplete`: a reference execution of `K · n` steps has `K` block witnesses that the block
  accepts in turn from the start carry, whose run the check accepts.

Every theorem behind them, and the joined block's open (`RunBlock.proposalOf_joinedRead`), has an
`#audit_axioms` line here.
-/

namespace ProtogaLattice.Tests.ExecMemoryRunComplete

open ProtogaLattice.Protocols ProtogaLattice.Protocols.Memory ProtogaLattice.Exec
open Fin.CommRing

open Exec.Memory Exec.Memory.WholeRun in
/-- Completeness of DR-037's whole-run step relation at v1: for any geometry that fits the field, a
call that `WholeRun.invoke` accepts from a carry whose index and segment are below `q`, with one
application step on its ports, has witness words that satisfy the relation on the state digest of the state and the
carry, the step function gives the state digest of the next state and the output carry, and the
words read as the call. -/
def RunRelationComplete : Prop :=
  ∀ (p : Geometry) (app : PortApp p), p.FieldValid →
    ∀ {c c' : RunCarry}, c.idx < fieldModulus → c.segment < fieldModulus →
    ∀ {s : app.State} {call : Protocols.Memory.WholeRun.Call app.State Digest},
      Protocols.Memory.WholeRun.invoke (setup p) c call = some c' →
      app.model.Step s call.toInvocation.ports call.next →
      ∃ witness : List F, witness.length = RunWords.count p app.toAppShape ∧
        RunApp.valid p app (runStateWords (List.ofFn s) (List.ofFn (runVector c))) witness ∧
        RunApp.step p app (runStateWords (List.ofFn s) (List.ofFn (runVector c))) witness =
          runStateWords (List.ofFn call.next) (List.ofFn (runVector c')) ∧
        RunApp.read p app witness = ⟨s, runVector c, [call], call.next, runVector c'⟩

theorem runRelationComplete : RunRelationComplete :=
  fun _ _ valid _ _ idx segment _ _ accepts step =>
    Exec.Memory.WholeRun.RunApp.complete valid idx segment accepts step

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's whole-run block of `n ≥ 1` steps at v1, complete: block words of the relation's length
whose steps are valid in turn, step `0` on `z_i`, are the words of a block witness whose rows hold,
with `z_{i+1}` the last step's step function's value; and for any geometry that fits the field, `n`
calls that `WholeRun.invoke` accepts in turn from carries whose index and segment are below `q`, each
with one application step on its ports to the next state, have a block witness whose rows hold from the state
digest of the first state and carry, whose next state is the state digest of the last, and which
reads as the `n` calls. -/
def RunBlockComplete : Prop :=
  (∀ (p : Geometry) (app : PortApp p) (n : ℕ), 0 < n → ∀ (z : Fin 4 → F) (ws : List F),
    ws.length = RunWords.chainCount p app.toAppShape n →
    (∀ k < n, RunApp.valid p app (RunBlock.inputOf p app n z ws k) (RunBlock.stepOf p app n ws k)) →
      ∃ ω, (RunBlock.block p app n).valid z ω ∧ RunBlock.words p app n ω = ws ∧
        ∀ j, (RunBlock.block p app n).step z ω j =
          (RunApp.step p app [] (RunBlock.stepOf p app n ws (n - 1))).getD j 0) ∧
  ∀ (p : Geometry) (app : PortApp p) (n : ℕ), p.FieldValid → 0 < n →
    ∀ (carry : ℕ → RunCarry) (state : ℕ → app.State)
      (call : ℕ → Protocols.Memory.WholeRun.Call app.State Digest),
      (∀ k < n, (carry k).idx < fieldModulus) → (∀ k < n, (carry k).segment < fieldModulus) →
      (∀ k < n, Protocols.Memory.WholeRun.invoke (setup p) (carry k) (call k) =
        some (carry (k + 1))) →
      (∀ k < n, (call k).next = state (k + 1)) →
      (∀ k < n, app.model.Step (state k) (call k).toInvocation.ports (state (k + 1))) →
        ∃ ω, (RunBlock.block p app n).valid
            ((RunBlock.blockBinding p app).digest (state 0) (runVector (carry 0))) ω ∧
          (RunBlock.block p app n).step
              ((RunBlock.blockBinding p app).digest (state 0) (runVector (carry 0))) ω =
            (RunBlock.blockBinding p app).digest (state n) (runVector (carry n)) ∧
          RunBlock.blockRead p app n ω =
            ⟨state 0, runVector (carry 0), (List.range n).map call, state n, runVector (carry n)⟩

theorem runBlockComplete : RunBlockComplete :=
  ⟨fun p app n hn z _ length hv =>
    have h := Exec.Memory.WholeRun.RunBlock.block_complete p app n hn z length hv
    ⟨_, h.1, h.2.1, h.2.2⟩,
  fun _ _ _ valid hn _ _ _ idx segment accepts next step =>
    Exec.Memory.WholeRun.RunBlock.honest_block valid hn idx segment accepts next step⟩

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's whole-run block at v1, complete over a run, the converse of `WholeRunLink`: on a valid
plan whose geometry fits the field, a reference execution of `K · n` steps, `1` to `S_max · N` of
them, as `WholeRun.completeness` takes it, has `K` witnesses of the block of `n ≥ 1` steps that it
accepts in turn (`BlockHistorySearch.Path`) from the state digest of the initial state and the
start carry to that of the final state and a carry `c`; the open on their first call's proposal and
their steps (`WholeRun.finalCarry`) end at `c`, the check accepts their run for the honest
statement with a scan, and the run has the execution's ports. -/
def RunBlocksComplete : Prop :=
  ∀ (plan : Plan) (app : PortApp plan.toGeometry) (n K : ℕ) (s₀ s : app.State) (final : Machine)
    (steps : List (List (Option PortAccess))),
    plan.toGeometry.FieldValid → plan.Valid → 0 < n →
    1 ≤ steps.length ∧ steps.length ≤ plan.sMax * plan.n → steps.length = K * n →
    Executes plan.toGeometry app.model s₀ (initialMachine plan) steps s final →
      ∃ (ωs : List (Fin (4 + (RunBlock.block plan.toGeometry app n).k) → F))
        (proposal : Digest × Digest) (scan : Protocols.Memory.WholeRun.Scan) (c : RunCarry),
        ωs.length = K ∧
        Circuit.BlockHistorySearch.Path (RunBlock.block plan.toGeometry app n)
          ((RunBlock.blockBinding plan.toGeometry app).digest s₀
            (runVector (Protocols.Memory.WholeRun.startCarry (context plan)))) ωs
          ((RunBlock.blockBinding plan.toGeometry app).digest s (runVector c)) ∧
        Protocols.Memory.WholeRun.proposalOf (RunBlock.blockRead plan.toGeometry app n) ωs =
          some proposal ∧
        Protocols.Memory.WholeRun.finalCarry (context plan) proposal
          (Protocols.Memory.WholeRun.runOf (RunBlock.blockRead plan.toGeometry app n) ωs) = some c ∧
        Protocols.Memory.WholeRun.Accepts (context plan) app.model
          (Protocols.Memory.WholeRun.honestStatement (context plan) s₀ s final steps.length) proposal
          (Protocols.Memory.WholeRun.runOf (RunBlock.blockRead plan.toGeometry app n) ωs) scan ∧
        (Protocols.Memory.WholeRun.runOf (RunBlock.blockRead plan.toGeometry app n) ωs).map
          Protocols.Memory.WholeRun.Invocation.ports = steps

theorem runBlocksComplete : RunBlocksComplete :=
  fun plan app _ _ _ _ _ _ fieldValid valid hn range blocks exec =>
    Exec.Memory.WholeRun.RunBlock.run_complete plan app fieldValid valid hn range blocks exec

#audit_axioms ProtogaLattice.Tests.ExecMemoryRunComplete.runRelationComplete
#audit_axioms ProtogaLattice.Tests.ExecMemoryRunComplete.runBlockComplete
#audit_axioms ProtogaLattice.Tests.ExecMemoryRunComplete.runBlocksComplete

/-! ## Axiom audit: the theorems behind the targets -/

#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.of_agree
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.opsProductAfter_of_agree
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunApp.complete
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.block_complete
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.chain_calls
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.checks_pre
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.div_mod_add_mul
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.honest_block
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.honest_path
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.ofFn_getD
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.proposalOf_joinedRead
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.pulledValues_startEnv
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.run_complete
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.stepChecks_pre
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.stepOf_assemble
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.unchain_chained
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.wireValues_startEnv
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.activeLength_take_le
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.activeOps_append_all
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.auxHonest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.cIn_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.cOut_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.cntBefore_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_appIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_appOut
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_aux
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_cIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_cOut
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_etaFresh
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_isOpen
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_openInverse
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_ops
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_opsProducts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_proposal
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_runIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_runOut
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_seenPrev
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.decode_tsBits
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.eta_copy
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.eta_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.fresh_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.globalIndex_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.invoke_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.invoke_of_rows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.isOpen_continue
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.isOpen_open
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.isOpen_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.keep_kept
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.length_runWords
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.natWord_ne_zero
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.natWord_val_small
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.noRomWrite_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.ofFn_getD
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.opRows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.opSlot_mem
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.opened_continue
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.opened_idx
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.opened_ts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.opsLaneBits_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.opsProductAfter_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.padFields
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.padSlot_tail
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.padZero_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.polyRows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.productsOut_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.proposals_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.ramRange_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.readKeeps_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.readProduct_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.read_words
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.records_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.romRange_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.rowsHold
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.runCalls_carries
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.runIn_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.runOut_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.startProduct_val
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.startProducts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.start_agree
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepCarry_eta
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepCarry_products
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepCarry_proposed
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepCarry_proposedFinal
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepCarry_seenOps
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepCarry_ts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepped_idx
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepped_ts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepped_segment
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepped_opening
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepCarry_segment
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.stepCarry_opening
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.carries_segment
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.take_succ_ops
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.tsOut_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.tsRange_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.view_runWords
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.witness_cIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.witness_cOut
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.witness_opRows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.witness_records
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunHonest.writeProduct_row
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.kept_carryIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.kept_carryOut
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.kept_cnt
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.kept_gatedWt
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.kept_lt
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.kept_op
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.kept_opsProducts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.kept_start
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.kept_tsBits
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.unpull_pull
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.unpull_pull_carry
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.unpull_pull_open
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.unpull_pull_slots
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.unpull_pull_tail

end ProtogaLattice.Tests.ExecMemoryRunComplete
