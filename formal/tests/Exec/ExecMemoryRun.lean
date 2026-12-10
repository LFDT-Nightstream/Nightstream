import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# DR-037's memory run on v1's IVC: a step run and its one-step close, extracted together

DR-037 (`paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2): a whole-run memory
proof is a step run of `K` IVC steps of `n` Nebula steps each and a one-step close run on its own
lane. The verifier's claim check (`WholeRun.RunChecks`) binds the two statements to the memory
claim. Lemma 17's reverse extraction runs on the step lane and then on the close lane from the step
chain's last stage (`paired_card_le`), so both extractions sit on one tape. Each target states
theorems of the library as they are, or composes them at v1.

* `V1LaneRunMemoryOn`: what the claim check gives a step lane and the close lane under (A1) and
  `Closed` on each.
* `V1LaneRunMemory`: it holds for every step block that fits its spans and refines the whole-run
  step, with the close block's cells on spans they fit.
* `V1LaneRunMemoryBlock`: with the whole-run block's own cells of `n` steps and the close block's
  cells, Rust's assembly of `F'` alone with each block's cells is the CCS of v1's IVC with that
  block, and `V1LaneRunMemoryOn` holds for the two lanes.
* `V1LaneRunMemoryJoined`: with the whole-run block of `n` steps joined to an application's cells
  and the close block, Rust's assembly of `F'` alone with each block's cells is the CCS of v1's IVC
  with that block, and `V1LaneRunMemoryOn` holds for the two lanes.
* `V1LaneRunComplete`: with cells complete for the application's rows, a reference execution has a
  step run on the joined cells' lane and a close on the close lane, both accepted, whose
  statements pass the claim check.
-/

namespace ProtogaLattice.Tests.ExecMemoryRun

open Finset ProtogaLattice.Protocols ProtogaLattice.Protocols.Memory ProtogaLattice.Protocols.IVC
open ProtogaLattice.Exec ProtogaLattice.Exec.Memory ProtogaLattice.Exec.Memory.WholeRun

attribute [local instance] Circuit.fact_nonSquare_v1

open Fin.CommRing

open Classical in
/-- What DR-037's claim check gives the step lane, v1's IVC with the block `B` on `spans`, and the
close lane on `spans'`, for the model `model` through the run state digest and `read` with `n`
Nebula steps an IVC step: (A1) and `Closed` on each lane give every adversary of a step claim of at
most `k` steps and a close claim of at most `k'` steps on one tape, whose step stage is admitted,
`k` stages of efficient extractors on the step lane; and when the close adversary on their last tape
is admitted, `k'` stages of efficient extractors on the close lane after which, for any memory
claim on each tape, at most a `k ε + k' ε'` share of the tapes carry two accepted claims that pass
the claim check while the extractions give no execution of the claimed program, no collision of the
state digest, the claim digest, the run's chains or either lane's state hash, no Module-SIS
solution on either lane and no bad challenge. -/
def V1LaneRunMemoryOn {ℓz ℓz' : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B : Circuit.Block Params.v1Modulus 4) (spans : List Span) (plan : Plan)
    (app : PortApp plan.toGeometry) (h8' : 4 + 4 < 2 ^ ℓz') (seed' : List UInt8)
    (spans' : List Span) (model : Application plan.toGeometry (Fin app.width → F)) (n : ℕ)
    (read : (Fin (4 + B.k) → F) → WholeRun.RunStep (Fin app.width → F) (Fin 28 → F) Digest) :
    Prop :=
  ∀ (Admitted : NifsAdversary (IVC.v1LaneIVC h8 seed B spans).types → Prop)
    (StageAdmitted : Stage (IVC.v1LaneIVC h8 seed B spans).types
      (IVC.v1LaneIVC h8 seed B spans).types.RunningWitness → Prop)
    (Efficient : (A : NifsAdversary (IVC.v1LaneIVC h8 seed B spans).types) → NifsExtractor A → Prop)
    (ε : ℝ) (Admitted' : NifsAdversary (closeLane plan app h8' seed' spans').types → Prop)
    (StageAdmitted' : Stage (closeLane plan app h8' seed' spans').types
      (closeLane plan app h8' seed' spans').types.RunningWitness → Prop)
    (Efficient' : (A : NifsAdversary (closeLane plan app h8' seed' spans').types) →
      NifsExtractor A → Prop) (ε' : ℝ),
    Assumption1 (IVC.v1LaneIVC h8 seed B spans).scheme (IVC.v1LaneRelations h8 seed B spans)
      Admitted Efficient ε →
    Closed (IVC.v1LaneIVC h8 seed B spans).scheme (IVC.v1LaneRelations h8 seed B spans) Admitted
      StageAdmitted Efficient →
    Assumption1 (closeLane plan app h8' seed' spans').scheme (closeRelations plan app h8' seed' spans')
      Admitted' Efficient' ε' →
    Closed (closeLane plan app h8' seed' spans').scheme (closeRelations plan app h8' seed' spans')
      Admitted' StageAdmitted' Efficient' →
    ∀ (A : PairAdversary (IVC.v1LaneIVC h8 seed B spans).types
        (closeLane plan app h8' seed' spans').types
        (IVC.v1LaneIVC h8 seed B spans).types.RunningWitness
        (closeLane plan app h8' seed' spans').types.RunningWitness) (k k' : ℕ),
      StageAdmitted (A.firstAdversary.stage (IVC.v1LaneIVC h8 seed B spans).scheme fun _ _ W => W) →
      (∀ t, (A.first t).steps ≤ k) → (∀ t, (A.second t).steps ≤ k') →
      ∃ ch : Chain (IVC.v1LaneIVC h8 seed B spans).scheme (IVC.v1LaneRelations h8 seed B spans)
          (A.firstAdversary.stage (IVC.v1LaneIVC h8 seed B spans).scheme fun _ _ W => W) k,
        ch.Efficient Efficient ∧
        (StageAdmitted' ((A.after ch).stage (closeLane plan app h8' seed' spans').scheme
            fun _ _ W => W) →
          ∃ ch' : Chain (closeLane plan app h8' seed' spans').scheme
              (closeRelations plan app h8' seed' spans')
              ((A.after ch).stage (closeLane plan app h8' seed' spans').scheme fun _ _ W => W) k',
            ch'.Efficient Efficient' ∧
            ∀ mem : ch'.last.Tape → RunClaim app.width,
              (((univ.filter fun d =>
                  (IVC.v1LaneIVC h8 seed B spans).scheme.Accepts
                    (IVC.v1LaneIVC h8 seed B spans).finalCheck (ch.last.claim (A.firstTape ch ch' d)) ∧
                  (closeLane plan app h8' seed' spans').scheme.Accepts
                    (closeLane plan app h8' seed' spans').finalCheck (ch'.last.claim d) ∧
                  RunChecks plan n (RunStatement.ofClaim (ch.last.claim (A.firstTape ch ch' d)))
                    (RunStatement.ofClaim (ch'.last.claim d)) (mem d) ∧
                  ¬ ∃ e e', ch.last.pending (A.firstTape ch ch' d) = .done e ∧ ch'.last.pending d = .done e' ∧
                    PairGood (IVC.v1LaneIVC h8 seed B spans).scheme
                      (IVC.v1LaneRelations h8 seed B spans) (closeLane plan app h8' seed' spans').scheme
                      (closeRelations plan app h8' seed' spans')
                      (RunHistories model n read h8' seed' spans' (mem d)) e e').card : ℕ) : ℝ) ≤
                (k * ε + k' * ε') * Fintype.card ch'.last.Tape)

/-- DR-037's memory run on v1's IVC on the lane cube: at `2^19`, for every `ℓz`, seed and step
block that fits on its spans, every valid plan whose geometry fits the field, application, close
lane on spans that the close block's cells fit, and step relation that refines the whole-run step
of the plan with `n ≥ 1` calls a witness from carries in an invariant that the start carry meets,
with room for `S_max · N` calls, `V1LaneRunMemoryOn` holds. -/
def V1LaneRunMemory : Prop :=
  ∀ {ℓz ℓz' : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Circuit.Block Params.v1Modulus 4)
    (spans : List Span), Circuit.V1LaneFits h8 B spans →
    ∀ (plan : Plan) (app : PortApp plan.toGeometry) (h8' : 4 + 4 < 2 ^ ℓz') (seed' : List UInt8)
      (spans' : List Span),
      Circuit.V1LaneFits h8'
        (Circuit.Block.ofCells (MemoryApp.blockCells (CloseBlock.block plan.toGeometry app))) spans' →
    ∀ (model : Application plan.toGeometry (Fin app.width → F)) (n bound : ℕ)
      (read : (Fin (4 + B.k) → F) → WholeRun.RunStep (Fin app.width → F) (Fin 28 → F) Digest)
      (Reach : RunCarry → Prop), plan.Valid → plan.toGeometry.FieldValid →
      WholeRun.StepRefines (context plan) model (RunBlock.blockBinding plan.toGeometry app) n bound
        B.valid B.step read Reach →
      0 < n → plan.sMax * plan.n ≤ bound →
        V1LaneRunMemoryOn h8 seed B spans plan app h8' seed' spans' model n read

theorem v1LaneRunMemory : V1LaneRunMemory := by
  intro ℓz ℓz' h8 seed B spans hB plan app h8' seed' spans' hB' model n bound read Reach planValid
    valid ref hn room Admitted StageAdmitted Efficient ε Admitted' StageAdmitted' Efficient' ε'
    hA hcl hA' hcl' A k k' hs hk hk'
  obtain ⟨ch, eff, first⟩ := IVC.v1Lane_knowledgeSound h8 seed B spans hB hA hcl A.firstAdversary k
    hs hk
  refine ⟨ch, eff, fun hs' => ?_⟩
  obtain ⟨ch', eff', second⟩ := IVC.v1Lane_knowledgeSound h8' seed' _ spans' hB' hA' hcl'
    (A.after ch) k' hs' fun d => hk' _
  refine ⟨ch', eff', fun mem => ?_⟩
  exact_mod_cast paired_card_le A ch ch' _ _
    (fun d c c' => RunChecks plan n (RunStatement.ofClaim c) (RunStatement.ofClaim c') (mem d))
    (fun d => RunHistories model n read h8' seed' spans' (mem d))
    (fun _ _ _ checked history closeHistory =>
      RunChecks.sound planValid valid ref hn room h8' seed' spans' checked history closeHistory)
    first second

/-- DR-037's memory run with the whole-run block's own cells of `n ≥ 1` steps: at `2^19`, for every
`ℓz`, seed, valid plan whose geometry fits the field, application, spans on which the whole-run
block fits and spans on which the close block fits, Rust's assembly of `F'` alone, the package
widened, with the block's cells and with the close block's cells is the CCS of v1's IVC with the
block they define, and `V1LaneRunMemoryOn` holds for the two lanes with the application's model and
`n` Nebula steps an IVC step. -/
def V1LaneRunMemoryBlock : Prop :=
  ∀ {ℓz ℓz' : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (plan : Plan)
    (app : PortApp plan.toGeometry) (n : ℕ) (spans : List Span) (h8' : 4 + 4 < 2 ^ ℓz')
    (seed' : List UInt8) (spans' : List Span),
    plan.Valid → plan.toGeometry.FieldValid → 0 < n →
    Circuit.V1LaneFits h8 (RunBlock.block plan.toGeometry app n) spans →
    Circuit.V1LaneFits h8' (CloseBlock.block plan.toGeometry app) spans' →
      Circuit.assembleCells 4 26 Circuit.v1LaneFirstRow Circuit.v1LaneFirstColumn
          (Circuit.v1LaneAlone h8) (RunBlock.memoryCells plan.toGeometry app n) =
        (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (RunBlock.memoryCells plan.toGeometry app n))
          spans).dk.cs ∧
      Circuit.assembleCells 4 26 Circuit.v1LaneFirstRow Circuit.v1LaneFirstColumn
          (Circuit.v1LaneAlone h8') (MemoryApp.blockCells (CloseBlock.block plan.toGeometry app)) =
        (closeLane plan app h8' seed' spans').dk.cs ∧
      V1LaneRunMemoryOn h8 seed (Circuit.Block.ofCells (RunBlock.memoryCells plan.toGeometry app n))
        spans plan app h8' seed' spans' app.model n (RunBlock.blockRead plan.toGeometry app n)

theorem v1LaneRunMemoryBlock : V1LaneRunMemoryBlock := by
  intro ℓz ℓz' h8 seed plan app n spans h8' seed' spans' planValid valid hn fits closeFits
  obtain ⟨hR, hK, hS, hE⟩ := (Circuit.v1LaneFits_iff_first h8 _ spans).mp fits
  rw [← (RunBlock.memoryCells_block plan.toGeometry app n).2.1] at hR
  obtain ⟨fits', hcs⟩ := Circuit.v1_laneAssembleCells h8 seed
    (RunBlock.memoryCells plan.toGeometry app n) spans
    (RunBlock.memoryCells_wellFormed plan.toGeometry app n) hR hK hS hE
  rw [← Circuit.v1LaneAlone_eq_padCols h8 (Circuit.v1_lane17_le hK)] at hcs
  obtain ⟨cR, cK, cS, cE⟩ := (Circuit.v1LaneFits_iff_first h8' _ spans').mp closeFits
  rw [← (MemoryApp.blockCells_block (CloseBlock.block plan.toGeometry app)).2.1] at cR
  obtain ⟨closeFits', closeCs⟩ := Circuit.v1_laneAssembleCells h8' seed'
    (MemoryApp.blockCells (CloseBlock.block plan.toGeometry app)) spans'
    (MemoryApp.blockCells_wellFormed _) cR cK cS cE
  rw [← Circuit.v1LaneAlone_eq_padCols h8' (Circuit.v1_lane17_le cK)] at closeCs
  exact ⟨hcs, closeCs, v1LaneRunMemory h8 seed _ spans fits' plan app h8' seed' spans' closeFits'
    _ n (fieldModulus - 1) _ _ planValid valid
    (RunBlock.memoryCells_refines n plan app valid hn) hn
    (Nat.le_sub_one_of_lt (runIndices_lt valid.toValid))⟩

/-- DR-037's memory run with the cells Rust attaches: at `2^19`, for every `ℓz`, seed, valid plan
whose geometry fits the field, application, `n ≥ 1`, cells that read the view, whose joined cells
(`RunBlock.joinCells`) meet Rust's assembler's invariants, spans on which the joined block fits, and
spans on which the close block fits, Rust's assembly of `F'` alone, the package widened, with the
joined cells and with the close block's cells is the CCS of v1's IVC with the block they define,
and `V1LaneRunMemoryOn` holds for the two lanes with the joined model and `n` Nebula steps an IVC
step. -/
def V1LaneRunMemoryJoined : Prop :=
  ∀ {ℓz ℓz' : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (plan : Plan)
    (app : PortApp plan.toGeometry) (n : ℕ) (C : Circuit.CellBlock Params.v1Modulus)
    (spans : List Span) (h8' : 4 + 4 < 2 ^ ℓz') (seed' : List UInt8) (spans' : List Span),
    plan.Valid → plan.toGeometry.FieldValid → 0 < n → C.ReadsView plan.toGeometry app →
    (RunBlock.joinCells plan.toGeometry app n C).WellFormed 4 →
    Circuit.V1LaneFits h8 (RunBlock.joined plan.toGeometry app n C) spans →
    Circuit.V1LaneFits h8' (CloseBlock.block plan.toGeometry app) spans' →
      Circuit.assembleCells 4 26 Circuit.v1LaneFirstRow Circuit.v1LaneFirstColumn
          (Circuit.v1LaneAlone h8) (RunBlock.joinCells plan.toGeometry app n C) =
        (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C))
          spans).dk.cs ∧
      Circuit.assembleCells 4 26 Circuit.v1LaneFirstRow Circuit.v1LaneFirstColumn
          (Circuit.v1LaneAlone h8') (MemoryApp.blockCells (CloseBlock.block plan.toGeometry app)) =
        (closeLane plan app h8' seed' spans').dk.cs ∧
      V1LaneRunMemoryOn h8 seed (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C))
        spans plan app h8' seed' spans' (MemoryApp.joinedModel plan.toGeometry app C) n
        (RunBlock.joinedRead plan.toGeometry app n C)

theorem v1LaneRunMemoryJoined : V1LaneRunMemoryJoined := by
  intro ℓz ℓz' h8 seed plan app n C spans h8' seed' spans' planValid valid hn reads wf fits
    closeFits
  obtain ⟨hR, hK, hS, hE⟩ := (Circuit.v1LaneFits_iff_first h8 _ spans).mp fits
  rw [← (RunBlock.joinCells_joined plan.toGeometry app n C).2.1] at hR
  obtain ⟨fits', hcs⟩ := Circuit.v1_laneAssembleCells h8 seed
    (RunBlock.joinCells plan.toGeometry app n C) spans wf hR hK hS hE
  rw [← Circuit.v1LaneAlone_eq_padCols h8 (Circuit.v1_lane17_le hK)] at hcs
  obtain ⟨cR, cK, cS, cE⟩ := (Circuit.v1LaneFits_iff_first h8' _ spans').mp closeFits
  rw [← (MemoryApp.blockCells_block (CloseBlock.block plan.toGeometry app)).2.1] at cR
  obtain ⟨closeFits', closeCs⟩ := Circuit.v1_laneAssembleCells h8' seed'
    (MemoryApp.blockCells (CloseBlock.block plan.toGeometry app)) spans'
    (MemoryApp.blockCells_wellFormed _) cR cK cS cE
  rw [← Circuit.v1LaneAlone_eq_padCols h8' (Circuit.v1_lane17_le cK)] at closeCs
  exact ⟨hcs, closeCs, v1LaneRunMemory h8 seed _ spans fits' plan app h8' seed' spans' closeFits'
    _ n (fieldModulus - 1) _ _ planValid valid
    (RunBlock.joinCells_refines n plan app C valid reads hn) hn
    (Nat.le_sub_one_of_lt (runIndices_lt valid.toValid))⟩

/-- Completeness of DR-037's memory run with the cells Rust attaches: at `2^19`, for every `ℓz`,
seed and spans of the step lane and the close lane, valid plan whose geometry fits the field,
application, and cells that read the view and hold with some own columns wherever the application's
rows hold on a view with well-formed slots, a reference execution of `K · n` steps, `1` to
`S_max · N` of them, has `K` witnesses that the step lane of the joined cells accepts in turn from
the run state digest of the initial state and the start carry, and a witness that the close lane
accepts on the last state. The two statements pass the claim check for the execution's initial and
final states, final timestamp and memory root. -/
def V1LaneRunComplete : Prop :=
  ∀ {ℓz ℓz' : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (spans : List Span)
    (h8' : 4 + 4 < 2 ^ ℓz') (seed' : List UInt8) (spans' : List Span) (plan : Plan)
    (app : PortApp plan.toGeometry) (C : Circuit.CellBlock Params.v1Modulus) (n K : ℕ)
    (s₀ s : app.State) (final : Machine) (steps : List (List (Option PortAccess))),
    plan.toGeometry.FieldValid → plan.Valid → C.ReadsView plan.toGeometry app →
    (∀ v : AppView plan.toGeometry app.toAppShape, (∀ j, (v.ops j).WellFormed) →
      ConstraintsHold v.env app.rows →
        ∃ own : ℕ → F, C.Holds (MemoryApp.viewEnv plan.toGeometry app v own)) →
    0 < n → 1 ≤ steps.length ∧ steps.length ≤ plan.sMax * plan.n → steps.length = K * n →
    Executes plan.toGeometry app.model s₀ (initialMachine plan) steps s final →
    ∃ (ws : List (IVC.v1LaneIVC h8 seed
        (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).types.Witness)
      (ω : (closeLane plan app h8' seed' spans').types.Witness),
      ws.length = K ∧
      (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C))
        spans).scheme.ValidRun
        ((RunBlock.blockBinding plan.toGeometry app).digest s₀
          (runVector (WholeRun.startCarry (context plan)))) ws ∧
      (closeLane plan app h8' seed' spans').scheme.valid
        (ws.foldl (IVC.v1LaneIVC h8 seed
          (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).scheme.step
          ((RunBlock.blockBinding plan.toGeometry app).digest s₀
            (runVector (WholeRun.startCarry (context plan))))) ω ∧
      RunChecks plan n
        ⟨K, (RunBlock.blockBinding plan.toGeometry app).digest s₀
            (runVector (WholeRun.startCarry (context plan))),
          ws.foldl (IVC.v1LaneIVC h8 seed
            (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).scheme.step
            ((RunBlock.blockBinding plan.toGeometry app).digest s₀
              (runVector (WholeRun.startCarry (context plan))))⟩
        ⟨1, ws.foldl (IVC.v1LaneIVC h8 seed
            (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).scheme.step
            ((RunBlock.blockBinding plan.toGeometry app).digest s₀
              (runVector (WholeRun.startCarry (context plan)))),
          (closeLane plan app h8' seed' spans').scheme.step
            (ws.foldl (IVC.v1LaneIVC h8 seed
              (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C)) spans).scheme.step
              ((RunBlock.blockBinding plan.toGeometry app).digest s₀
                (runVector (WholeRun.startCarry (context plan))))) ω⟩
        ⟨s₀, s, natWord final.ts,
          memoryRoot (context plan).hash plan.toGeometry (context plan).planDigest final.memory⟩

theorem v1LaneRunComplete : V1LaneRunComplete := by
  intro ℓz ℓz' h8 seed spans h8' seed' spans' plan app C n K s₀ s final steps fieldValid valid reads
    cells hn range blocks exec
  obtain ⟨ws, zn, ω, length, path, hv, checks⟩ :=
    RunBlock.checked_complete plan app C fieldValid valid reads cells hn range blocks exec
  obtain ⟨run, fold⟩ := (IVC.AdaptiveFoldGame.BlockHistoryGame.lane_path
    (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C))
      spans) _ _ ws).mp (RunBlock.joinCells_path C path)
  subst fold
  exact ⟨ws, ω, length, run,
    ((MemoryApp.blockCells_block (CloseBlock.block plan.toGeometry app)).2.2 _ ω).1.mpr hv, checks⟩

end ProtogaLattice.Tests.ExecMemoryRun

#audit_axioms ProtogaLattice.Protocols.IVC.Chain.claim_root
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.card_root
#audit_axioms ProtogaLattice.Protocols.IVC.Chain.card_root_mem
#audit_axioms ProtogaLattice.Protocols.IVC.PairGood.of_valid
#audit_axioms ProtogaLattice.Protocols.IVC.paired_card_le
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.ofFn_eq_digest
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunChecks.sound

#audit_axioms ProtogaLattice.Tests.ExecMemoryRun.v1LaneRunMemory
#audit_axioms ProtogaLattice.Tests.ExecMemoryRun.v1LaneRunMemoryBlock
#audit_axioms ProtogaLattice.Tests.ExecMemoryRun.v1LaneRunMemoryJoined
#audit_axioms ProtogaLattice.Tests.ExecMemoryRun.v1LaneRunComplete

#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.copy_env_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.viewEnv_copy
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.memoryPart_extendBy
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.env_extendBy
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joined_extends
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joined_path
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joinCells_path
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.foldl_advance_idx
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.foldl_advance_segment
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.checked_complete
