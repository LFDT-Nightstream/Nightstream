import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# Memory checking for Starstream's runs on the IVC: the circuit, its block and Rust's cells

DR-029 (`paper/decisions/DR-029-starstream-prover.md`, unit S3), DR-033
(`paper/decisions/DR-033-superneo-configuration.md`, items 2 and 7) and DR-037
(`paper/decisions/DR-037-whole-run-memory.md`). `Implementation/Nebula/Circuit/` ports SuperNeo's
memory circuit at `4630ccf` to v1 as one block of rows for `n` chained whole-run steps, with
DR-033's three independent copies over `F`, and Rust attaches it, joined to `n` copies of an
application's cells, to v1's IVC on the lane cube. `ExecMemoryModel` states the model the circuit
refines and its bound for the copies. Each target states theorems of the library as they are, or
composes them at v1.

* `MemoryWasmBits`: the WASM sizes and the interleaving step at v1.
* `WholeRunLink`, `RunBlockRefines`, `RunBlockSmall`, `V1LaneRunJoined`: DR-037's whole-run step
  (plan item 1): a valid run of a relation that refines the whole-run step from the public start
  carry is `WholeRun.finalCarry` on its first call's proposal, or a state digest collides; the
  whole-run block of `n` steps refines it at v1, its size on Starstream's Small geometry, and its
  cells joined to `n` copies of an application's cells, Rust's assembly of `F'` alone with them the
  CCS of v1's IVC.
* `RunCarryWords`, `RunRowMeaning`, `RunStepInvoke`: the whole-run carry's 28 words and its state
  digest, what the step's polynomial rows mean, and one step's rows as one call of
  `WholeRun.invoke`.
* `RunBlockNext`, `RunFirstPlan`: the forms of `z_{i+1}` on the step and close blocks, and
  SuperNeo's first test machine and geometry, to whose whole-run block of two steps both
  `V1LaneRunJoined`'s cells with no cells and with one row on slot 0's pad apply.
-/

namespace ProtogaLattice.Tests.ExecMemory

open Finset ProtogaLattice.Protocols ProtogaLattice.Protocols.Memory ProtogaLattice.Protocols.IVC
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Exec

/-- The WASM sizes at v1's `q = 2^64 − 59`: each geometry, built from its counts as Rust's
`Geometry::new` builds it, fits the field as `WholeRun.RunBlock.block_refines` asks, its lanes and
cells below `q`, with `m_mem` of 8,704, 13,312, 20,864 and 41,728, passes SuperNeo's 109-bit
gate, falls short of 120 bits with two copies over `F`, and keeps rule 6 at the 120-bit target with
three, where the gate certifies 147, 146, 145 and 143 bits; its tuple words are below `q`, and a
proof of a size has at most 64 steps. Starstream's interleaving step keeps rules 1 to 5 and rule 6,
its words are below `q`, and the gate certifies 149 bits. -/
def MemoryWasmBits : Prop :=
  (Params.WasmSize.micro.geometry = ⟨11, 8, 18, 6400, 2304, 1, 30⟩ ∧
    Params.WasmSize.small.geometry = ⟨13, 10, 17, 4096, 9216, 1, 19⟩ ∧
    Params.WasmSize.medium.geometry = ⟨13, 11, 17, 5312, 5120, 2, 12⟩ ∧
    Params.WasmSize.large.geometry = ⟨14, 12, 17, 5312, 5120, 4, 6⟩) ∧
  (Params.WasmSize.micro.geometry.segmentBits Params.v1Modulus = 147 ∧
    Params.WasmSize.small.geometry.segmentBits Params.v1Modulus = 146 ∧
    Params.WasmSize.medium.geometry.segmentBits Params.v1Modulus = 145 ∧
    Params.WasmSize.large.geometry.segmentBits Params.v1Modulus = 143) ∧
  (Params.WasmSize.micro.geometry.maxTuples = 8704 ∧
    Params.WasmSize.small.geometry.maxTuples = 13312 ∧
    Params.WasmSize.medium.geometry.maxTuples = 20864 ∧
    Params.WasmSize.large.geometry.maxTuples = 41728) ∧
  (∀ size : Params.WasmSize, size.geometry.FieldValid ∧
    size.geometry.sMax * (2 * size.geometry.maxTuples) * 2 ^ 109 ≤ Params.v1Modulus ^ 2 ∧
    Params.v1Modulus ^ 2 < size.geometry.sMax * size.geometry.maxTuples ^ 2 * 2 ^ 120 ∧
    size.geometry.sMax * size.geometry.maxTuples ^ 3 * 2 ^ 143 ≤ Params.v1Modulus ^ 3 ∧
    size.geometry.FitsWord Params.v1Modulus ∧ size.geometry.Secure Params.v1Modulus ∧
    size.geometry.sMax * size.geometry.n ≤ 64) ∧
  Params.interleaving = ⟨8, 12, 15, 496, 544, 8, 8⟩ ∧ Params.interleaving.Valid ∧
    Params.interleaving.maxTuples = 8320 ∧ Params.interleaving.FitsWord Params.v1Modulus ∧
    Params.interleaving.Secure Params.v1Modulus ∧
    Params.interleaving.segmentBits Params.v1Modulus = 149

theorem memoryWasmBits : MemoryWasmBits :=
  ⟨Params.WasmSize.geometry_eq, Params.WasmSize.segmentBits_eq, Params.WasmSize.maxTuples_eq,
    fun size => ⟨size.fieldValid, size.gate, size.two_copies_short, size.three_copies, size.fits,
      size.secure, size.steps_le_cap⟩,
    Params.interleaving_eq, Params.interleaving_valid.1, Params.interleaving_valid.2.1,
    Params.interleaving_valid.2.2, Params.interleaving_segmentBits.1,
    Params.interleaving_segmentBits.2⟩

example : (Export.MemoryPackage.automaticGeometry 8 5 16 1 1).map Subtype.val =
    some (Geometry.ofCounts 8 5 128 1 1) := by decide +kernel

example : (Export.MemoryPackage.automaticGeometry 8 5 0 1 1).isNone ∧
    (Export.MemoryPackage.automaticGeometry 3 1 16 3 1).isNone ∧
    (Export.MemoryPackage.automaticGeometry 14 12 800 1 64).isNone ∧
    (Export.MemoryPackage.automaticGeometry 8 5 16 1 65).isNone := by decide +kernel

attribute [local instance] Circuit.fact_nonSquare_v1

open Fin.CommRing

/-- DR-037's run link over any IVC scheme: a nonempty valid run from the start words, of a scheme
whose step relation refines the whole-run step with `n ≥ 1` calls a witness, from carries in an
invariant that the start carry meets, with every call's index below `bound`, is the run's open on
its first call's proposal and its steps (`WholeRun.finalCarry`) to the carry of the words after it,
along the application thread, with its last state their digest and `n` calls a witness; or a
witness opens its input state to other words with one state digest. -/
def WholeRunLink : Prop :=
  ∀ (E Digest σ W : Type) [CommRing E] (T : Types) (S : Scheme T) (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (b : WholeRun.Binding E Digest σ W T.State)
    (n bound : ℕ) (read : T.Witness → WholeRun.RunStep σ W Digest)
    (Reach : WholeRun.Carry E Digest → Prop) (startWords : W) (initial : σ) (ws : List T.Witness)
    (z0 : T.State),
    WholeRun.StepRefines ctx app b n bound S.valid S.step read Reach →
    b.decode startWords = WholeRun.startCarry ctx → 0 < n → ws ≠ [] → S.ValidRun z0 ws →
    z0 = b.digest initial startWords → ws.length * n ≤ bound →
      (∃ proposal, WholeRun.proposalOf read ws = some proposal ∧
        WholeRun.finalCarry ctx proposal (WholeRun.runOf read ws) =
          some (b.decode (WholeRun.wordsAfter read (initial, startWords) ws).2) ∧
        WholeRun.AppThread app initial (WholeRun.runOf read ws)
          (WholeRun.wordsAfter read (initial, startWords) ws).1 ∧
        ws.foldl S.step z0 = b.digest (WholeRun.wordsAfter read (initial, startWords) ws).1
          (WholeRun.wordsAfter read (initial, startWords) ws).2 ∧
        (WholeRun.runOf read ws).length = ws.length * n) ∨
      WholeRun.LinkCollision read b (initial, startWords) ws

theorem wholeRunLink : WholeRunLink :=
  fun _ _ _ _ _ _ S _ _ _ _ _ _ _ _ _ _ _ ref startDecode hn nonempty run start budget =>
    WholeRun.final_or_collision S ref startDecode hn nonempty run start budget

open Exec.Memory Exec.Memory.WholeRun in
/-- DR-037's whole-run block of `n ≥ 1` steps refines the whole-run step at v1 in the form that
`WholeRunLink` takes, with `n` calls a witness and every call's index below `q − 1`: on a plan
whose geometry fits the field, a valid block witness opens its input state, and on an input carry
whose timestamp fits `w_ts` bits each call is the open arm and the step on its slots, mapping it to
the output carry, the application steps on each call's ports and `z_{i+1}` is the output state's
digest. The start carry's words decode to it, and a run's proposal is its first witness's step `0`
proposal words. -/
def RunBlockRefines : Prop :=
  ∀ (plan : Plan) (app : PortApp plan.toGeometry) (n : ℕ), plan.toGeometry.FieldValid → 0 < n →
    Protocols.Memory.WholeRun.StepRefines (context plan) app.model
        (RunBlock.blockBinding plan.toGeometry app) n (fieldModulus - 1)
        (RunBlock.block plan.toGeometry app n).valid (RunBlock.block plan.toGeometry app n).step
        (RunBlock.blockRead plan.toGeometry app n) (RunReach plan.toGeometry) ∧
      (RunBlock.blockBinding plan.toGeometry app).decode
          (runVector (Protocols.Memory.WholeRun.startCarry (context plan))) =
        Protocols.Memory.WholeRun.startCarry (context plan) ∧
      ∀ ω ws, Protocols.Memory.WholeRun.proposalOf (RunBlock.blockRead plan.toGeometry app n)
          (ω :: ws) =
        some (RunApp.decode plan.toGeometry app (RunBlock.stepWords plan.toGeometry app n ω 0)).proposals

theorem runBlockRefines : RunBlockRefines := fun plan app n valid hn =>
  ⟨Exec.Memory.WholeRun.RunBlock.block_refines n plan app valid hn,
    Exec.Memory.WholeRun.RunBlock.start_decode plan app,
    Exec.Memory.WholeRun.RunBlock.proposalOf_blockRead plan.toGeometry app n⟩

open Exec.Memory Exec.Memory.WholeRun in
/-- The whole-run block of one step on Starstream's Small geometry, with the free application of
47 state words, has 583,752 own columns and 612,303 rows. -/
def RunBlockSmall : Prop :=
  (RunBlock.block Params.WasmSize.small.geometry RunBlock.smallApp 1).k = 583752 ∧
    (RunBlock.block Params.WasmSize.small.geometry RunBlock.smallApp 1).rows.length = 612303

theorem runBlockSmall : RunBlockSmall := Exec.Memory.WholeRun.RunBlock.small_sized

open Exec.Memory Exec.Memory.WholeRun in
/-- The whole-run block of `n ≥ 1` steps joined to `n` copies of an application's cells on v1's
IVC on the lane cube: at `2^19`, for every `ℓz`, seed, plan whose geometry fits the field,
application, cells that lie on their used rows and read only a step's view and their own columns,
whose joined cells (`RunBlock.joinCells`) meet Rust's assembler's invariants, and spans on which
the joined block fits, Rust's assembly of `F'` alone, the package widened
(`v1LaneAlone_eq_padCols`), with the joined cells is the CCS of v1's IVC with the block they
define, and that block refines the whole-run step with the joined model as `WholeRunLink` takes it,
`n` calls a witness. -/
def V1LaneRunJoined : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (plan : Plan) (app : PortApp plan.toGeometry)
    (n : ℕ) (C : Circuit.CellBlock Params.v1Modulus) (spans : List Span),
    plan.toGeometry.FieldValid → 0 < n → C.ReadsView plan.toGeometry app →
    (RunBlock.joinCells plan.toGeometry app n C).WellFormed 4 →
    Circuit.V1LaneFits h8 (RunBlock.joined plan.toGeometry app n C) spans →
      Circuit.assembleCells 4 26 Circuit.v1LaneFirstRow Circuit.v1LaneFirstColumn
          (Circuit.v1LaneAlone h8) (RunBlock.joinCells plan.toGeometry app n C) =
        (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C))
          spans).dk.cs ∧
      Protocols.Memory.WholeRun.StepRefines (context plan)
        (MemoryApp.joinedModel plan.toGeometry app C) (RunBlock.blockBinding plan.toGeometry app) n
        (fieldModulus - 1)
        (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C) :
          Circuit.Block Params.v1Modulus 4).valid
        (Circuit.Block.ofCells (RunBlock.joinCells plan.toGeometry app n C) :
          Circuit.Block Params.v1Modulus 4).step
        (RunBlock.joinedRead plan.toGeometry app n C) (RunReach plan.toGeometry)

theorem v1LaneRunJoined : V1LaneRunJoined := by
  intro ℓz h8 seed plan app n C spans valid hn reads wf fits
  obtain ⟨hR, hK, hS, hE⟩ := (Circuit.v1LaneFits_iff_first h8 _ spans).mp fits
  rw [← (Exec.Memory.WholeRun.RunBlock.joinCells_joined plan.toGeometry app n C).2.1] at hR
  obtain ⟨-, hcs⟩ := Circuit.v1_laneAssembleCells h8 seed
    (Exec.Memory.WholeRun.RunBlock.joinCells plan.toGeometry app n C) spans wf hR hK hS hE
  rw [← Circuit.v1LaneAlone_eq_padCols h8 (Circuit.v1_lane17_le hK)] at hcs
  exact ⟨hcs, Exec.Memory.WholeRun.RunBlock.joinCells_refines n plan app C valid reads hn⟩

open Exec.Memory Exec.Memory.WholeRun in
/-- The whole-run blocks' next state at v1: on every witness whose rows hold, the four forms of
`RunBlock.nextForms` and of `CloseBlock.nextForms` on the block's local columns give `z_{i+1}`.
Rust's prover reads the next state from them (`vectors/memory_run/step_next.bin` and
`close_next.bin`). -/
def RunBlockNext : Prop :=
  (∀ (p : Geometry) (app : PortApp p) (n : ℕ) (z : Fin 4 → F)
    (ω : Fin (4 + (RunBlock.block p app n).k) → F), (RunBlock.block p app n).valid z ω → ∀ k,
      (RunBlock.nextForms p app n k).eval ((RunBlock.block p app n).env z ω) =
        (RunBlock.block p app n).step z ω k) ∧
  ∀ (p : Geometry) (app : PortApp p) (z : Fin 4 → F)
    (ω : Fin (4 + (CloseBlock.block p app).k) → F), (CloseBlock.block p app).valid z ω → ∀ k,
      (CloseBlock.nextForms p app k).eval ((CloseBlock.block p app).env z ω) =
        (CloseBlock.block p app).step z ω k

theorem runBlockNext : RunBlockNext :=
  ⟨fun p app n z ω hv k => Exec.Memory.WholeRun.RunBlock.nextForms_eval p app n z ω hv k,
    fun p app z ω hv k => Exec.Memory.WholeRun.CloseBlock.nextForms_eval p app z ω hv k⟩

/-- The whole-run carry's 28 words at v1: decoding inverts the encoding on carries whose index,
timestamp and segment are below `q`, and equal run state digests of application and carry words below `q` in
number come from equal words or a Poseidon2 transcript collision of the two digests' inputs. -/
def RunCarryWords : Prop :=
  (∀ c : Exec.Memory.WholeRun.RunCarry, c.idx < Exec.Memory.fieldModulus →
    c.ts < Exec.Memory.fieldModulus → c.segment < Exec.Memory.fieldModulus →
      Exec.Memory.WholeRun.decodeRunCarry (Exec.Memory.WholeRun.runVector c) = c) ∧
  ∀ app carry app' carry' : List Exec.Memory.F, app.length < Exec.Memory.fieldModulus →
    app'.length < Exec.Memory.fieldModulus → carry.length < Exec.Memory.fieldModulus →
    carry'.length < Exec.Memory.fieldModulus →
    Exec.Memory.WholeRun.runStateWords app carry = Exec.Memory.WholeRun.runStateWords app' carry' →
      (app = app' ∧ carry = carry') ∨ Exec.Memory.WholeRun.RunStateCollision app carry app' carry'

theorem runCarryWords : RunCarryWords :=
  ⟨fun _ idx ts segment => Exec.Memory.WholeRun.decodeRunCarry_runVector idx ts segment,
    fun _ _ _ _ small small' carrySmall carrySmall' same =>
      Exec.Memory.WholeRun.runStateWords_eq_or_collision small small' carrySmall carrySmall' same⟩

/-- What the whole-run step's polynomial rows mean at v1: for any geometry, application and word
vector, the rows of `RunRows.polyRows` hold exactly when the decoded witness satisfies the
whole-run step's rows, with a copy of each challenge and product for each of the three copies over
`F`, its auxiliary words are its honest words, and the application's rows hold on its words. -/
def RunRowMeaning : Prop :=
  ∀ (p : Geometry) (app : Exec.Memory.PortApp p) (v : ℕ → Exec.Memory.F),
    Exec.Memory.ConstraintsHold v (Exec.Memory.WholeRun.RunRows.polyRows p app) ↔
      (Exec.Memory.StepWitness.ofWords p app.toAppShape v).RunPolyRows ∧
        Exec.Memory.WholeRun.RunAuxHonest p app.toAppShape v ∧
        Exec.Memory.ConstraintsHold (v ∘ Exec.Memory.Words.appVar p app.toAppShape) app.rows

theorem runRowMeaning : RunRowMeaning := fun p app v =>
  Exec.Memory.WholeRun.RunRows.polyRows_iff p v app

open Exec.Memory.WholeRun.RunView in
/-- One whole-run step refines one call of `WholeRun.invoke` at v1: for any geometry that fits the
field, when a step witness's rows hold on an input carry whose timestamp is below `2 ^ W_ts` and
whose index is below `q − 1`, the call on the decoded proposals and operation slots maps the decoded
input carry to the decoded output carry, whose timestamp is below `2 ^ W_ts` again. -/
def RunStepInvoke : Prop :=
  ∀ (p : Geometry) (a : Exec.Memory.AppShape) (w : Exec.Memory.StepWitness p a)
    (zIn : List Exec.Memory.F) (σ : Type) (next : σ),
    p.FieldValid → w.RunRowsHold zIn → Exec.Memory.WholeRun.RunReach p (runInCarry w) →
    (runInCarry w).idx + 1 < Exec.Memory.fieldModulus →
      WholeRun.invoke (Exec.Memory.setup p) (runInCarry w) ⟨w.proposals, w.records.ops, next⟩ =
          some (runOutCarry w) ∧ Exec.Memory.WholeRun.RunReach p (runOutCarry w)

theorem runStepInvoke : RunStepInvoke := fun _ _ _ _ _ next valid rows reach idx =>
  rows.invoke valid reach idx next

open Exec.Memory Exec.Memory.WholeRun Exec.Memory.FirstPlan in
/-- SuperNeo's first test geometry, with its two-word machine as the application, fits the field,
its words are below `q` and its whole run has at most 87,040 tuples a side, as
`V1WholeRunMemoryGame` asks, its plan is valid, and its whole-run block of two steps, 6,838 own
columns and 6,836 rows, fits v1's step on the lane cube from `2^17` columns. `V1LaneRunJoined`
applies to it with no cells and with one row on slot 0's pad, a copy a step: both read the view,
their joined cells meet Rust's assembler's invariants and their joined blocks fit from `2^17`
columns, and the pad's rows hold on every valid whole-run block witness. -/
def RunFirstPlan : Prop :=
  geometry.FieldValid ∧ geometry.FitsWord fieldModulus ∧ geometry.runMaxTuples ≤ 87040 ∧
    plan.Valid ∧ geometry.n = 2 ∧ (RunBlock.block geometry app 2).k = 6838 ∧
    (RunBlock.block geometry app 2).rows.length = 6836 ∧
    MemoryApp.noCells.ReadsView geometry app ∧
    (MemoryApp.padCells geometry).ReadsView geometry app ∧
    (RunBlock.joinCells geometry app 2 MemoryApp.noCells).WellFormed 4 ∧
    (RunBlock.joinCells geometry app 2 (MemoryApp.padCells geometry)).WellFormed 4 ∧
    (∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz), 17 ≤ ℓz →
      Circuit.V1LaneFits h8 (RunBlock.block geometry app 2) (RunBlock.spans geometry app 2) ∧
      Circuit.V1LaneFits h8 (RunBlock.joined geometry app 2 MemoryApp.noCells)
        (RunBlock.spans geometry app 2 ++ []) ∧
      Circuit.V1LaneFits h8 (RunBlock.joined geometry app 2 (MemoryApp.padCells geometry))
        (RunBlock.spans geometry app 2 ++ [])) ∧
    ∀ z ω, (RunBlock.block geometry app 2).valid z ω →
      (RunBlock.joined geometry app 2 (MemoryApp.padCells geometry)).valid z
        (RunBlock.extend geometry app 2 (MemoryApp.padCells geometry) ω)

theorem runFirstPlan : RunFirstPlan :=
  ⟨Exec.Memory.FirstPlan.valid, by decide, by decide, Exec.Memory.FirstPlan.plan_valid, rfl,
    Exec.Memory.FirstPlan.runBlock_sized.1, Exec.Memory.FirstPlan.runBlock_sized.2,
    fun _ _ ht => by simp [Exec.Memory.MemoryApp.noCells] at ht,
    Exec.Memory.MemoryApp.padCells_reads _ _ (by decide),
    Exec.Memory.WholeRun.RunBlock.joinCells_noCells _ _ 2,
    Exec.Memory.WholeRun.RunBlock.joinCells_padCells _ _ 2 (by decide),
    fun h8 h17 => ⟨Exec.Memory.FirstPlan.runBlock_fits h8 h17,
      Exec.Memory.FirstPlan.runJoined_fits h8 h17 _ rfl (by decide),
      Exec.Memory.FirstPlan.runJoined_fits h8 h17 _ rfl (by decide)⟩,
    Exec.Memory.WholeRun.RunBlock.padCells_holds _ _ 2 (by decide)⟩

/-! ## Axiom audit: the targets and every theorem of `Implementation/Nebula/Circuit/` and the memory emitter -/

#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryWasmBits
#audit_axioms ProtogaLattice.Tests.ExecMemory.wholeRunLink
#audit_axioms ProtogaLattice.Tests.ExecMemory.runBlockRefines
#audit_axioms ProtogaLattice.Tests.ExecMemory.runBlockSmall
#audit_axioms ProtogaLattice.Tests.ExecMemory.v1LaneRunJoined
#audit_axioms ProtogaLattice.Tests.ExecMemory.runBlockNext
#audit_axioms ProtogaLattice.Tests.ExecMemory.runCarryWords
#audit_axioms ProtogaLattice.Tests.ExecMemory.runRowMeaning
#audit_axioms ProtogaLattice.Tests.ExecMemory.runStepInvoke
#audit_axioms ProtogaLattice.Tests.ExecMemory.runFirstPlan
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.plan_valid
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.runBlock_sized
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.runBlock_fits
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.runJoined_fits
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.padCells_reads
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.copies_padCells
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joinCells_padCells
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.padCells_holds
#audit_axioms ProtogaLattice.Exec.Memory.ofWords_digestWords
#audit_axioms ProtogaLattice.Exec.Memory.ofWords_initRootWords
#audit_axioms ProtogaLattice.Exec.Memory.ofWords_memoryRoot
#audit_axioms ProtogaLattice.Exec.Memory.products_mul
#audit_axioms ProtogaLattice.Exec.Memory.products_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.mulCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.zeroCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.listFC_sized_list
#audit_axioms ProtogaLattice.Exec.Memory.constraintsCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_length
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_lengths
#audit_axioms ProtogaLattice.Exec.Memory.absorbChunks_sized
#audit_axioms ProtogaLattice.Exec.Memory.formChunks_length
#audit_axioms ProtogaLattice.Exec.Memory.formBlocks_length
#audit_axioms ProtogaLattice.Exec.Memory.squeezeCircuit_sized
#audit_axioms ProtogaLattice.Exec.Memory.lanesCheck_sized
#audit_axioms ProtogaLattice.Exec.Memory.readsCheck_sized
#audit_axioms ProtogaLattice.Exec.Memory.absorbedCircuit_sized_of
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_sized
#audit_axioms ProtogaLattice.Exec.Memory.squeezeReads_sized
#audit_axioms ProtogaLattice.Exec.Memory.absorbedReads_sized
#audit_axioms ProtogaLattice.Exec.Memory.etaCheck_sized
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.listFC_sized_cons
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.constraintsChecks_sized
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.compile_mats
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.compileCells_mats
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_rowValue
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_holds
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.zAt_env
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_block
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.linRows_sorted
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockCells_row
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinOf_rowValue
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinOf_holds
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RunPolyRows.arm
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RunRowsHold.advanced
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RunRowsHold.invoke
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RunRowsHold.opened
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RunRowsHold.opened_continue
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RunRowsHold.opened_start
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RunRowsHold.stepped
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.mul_eq_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.previousDigest_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.val_ne_zero
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunApp.appIn_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunApp.appOut_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunApp.ports_ops
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunApp.refines
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunApp.runIn_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunApp.runOut_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunApp.step_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.blockColumns_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.blockRead_holds
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.blockRows_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.block_refines
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.block_sized
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.chainBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.chain_calls_head
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.checks_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.copy_viewEnv
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.etaBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.inputOf_succ
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joinCells_joined
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joinCells_noCells
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joinCells_refines
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joined_refines
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.joined_valid_iff
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.mem_checks_of_step
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.memoryCells_block
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.memoryCells_refines
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.memoryCells_wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.nextForms_eval
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.program_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.program_sized
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.proposalOf_blockRead
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.pull_viewVar
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.pulledBelow
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.pulledValues_env
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.small_sized
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.start_decode
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.stateBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.stepChecks_sound
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.stepOf_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.stepOf_link
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.stepsChecks_sized
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.view_past
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.wireValues_env
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.wiresBelow
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.wordOf_stepOf
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunBlock.words_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunRows.armRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunRows.bitRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunRows.boundaryRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunRows.polyRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.keep_cIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runInCarry_eta
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runInCarry_idx
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runInCarry_proposed
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runInCarry_read
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runInCarry_seenOps
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runInCarry_ts
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runInCarry_write
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runInCarry_segment
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runInCarry_opening
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunView.runOutCarry_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.chainCount_one
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.chained_appIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.chained_carryIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.chained_le
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.chained_lt
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.chained_lt_chained
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.chained_one
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.count_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.keep_cases
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.keep_lt
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.memoryCount_ge
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.run_offsets
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.full_offsets
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_appIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_appOut
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_aux
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_carryIn
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_carryOut
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_etaFresh
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_isOpen
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_op
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_openInverse
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_past
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_proposal
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.RunWords.pull_seenPrev
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_add_left
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_add_right
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_armChecks
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_bitChecks
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_bitRow
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_boundaryChecks
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_joinChecks
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_memoryRows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_mul
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_neg
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_of_linear
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_productRow
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_selectRow
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_slotRows
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_sub_left
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.bilinear_sub_right
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.blockProducts_zero
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.chainSize_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_add
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_bits
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_bitsOf
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_carryWord
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_chunk
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_chunkFrom
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_cntBefore
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_constMul
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_globalIndex
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_mulConst
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_neg
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_opLane
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_opsProductAfter
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_sub
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_sum
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.linear_wt
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.memoryRows_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.opLane_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.opsLanes_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.pack_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.paddingRows_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.polySize_eq
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.products_chunk
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.products_chunkFrom
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.products_opLane
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.products_pack
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.slotRows_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.sum_zeroCols
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.Shape.zeroCols_eq_zero
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.decodeRunCarry_runVector
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.runStateWords_eq_or_collision
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.runStateWords_length
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.run_ext
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.vec3_ext
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.vec4_ext
#audit_axioms ProtogaLattice.Export.MemoryPackage.foldTerms_getD
#audit_axioms ProtogaLattice.Export.MemoryPackage.sparseCells_eq
#audit_axioms ProtogaLattice.Export.MemoryPackage.sparseBlockCells_eq
#audit_axioms ProtogaLattice.Export.MemoryPackage.automaticGeometry_valid
#audit_axioms ProtogaLattice.Export.MemoryPackage.cellsCCS_cells
#audit_axioms ProtogaLattice.Exec.Memory.mulRows_depends
#audit_axioms ProtogaLattice.Exec.Memory.mulCircuit_output
#audit_axioms ProtogaLattice.Exec.Memory.mulCircuit_next
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_mul
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.exprCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Memory.zeroCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.zeroCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.zeroCircuit_pre
#audit_axioms ProtogaLattice.Exec.Memory.linOf_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.linear_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.linear_mul
#audit_axioms ProtogaLattice.Exec.Memory.linOf_eval
#audit_axioms ProtogaLattice.Exec.Memory.linOf_dependsBelow
#audit_axioms ProtogaLattice.Exec.Memory.bilinearForm_mul_right
#audit_axioms ProtogaLattice.Exec.Memory.bilinearForm_mul
#audit_axioms ProtogaLattice.Exec.Memory.bilinearForm_eq
#audit_axioms ProtogaLattice.Exec.Memory.constraintsCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.constraintsCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.constraintsCircuit_pre
#audit_axioms ProtogaLattice.Exec.Memory.BlockBelow.mono
#audit_axioms ProtogaLattice.Exec.Memory.blockBelow_iff
#audit_axioms ProtogaLattice.Exec.Memory.permBlockFC_below
#audit_axioms ProtogaLattice.Exec.Memory.ofBlock_toBlock
#audit_axioms ProtogaLattice.Exec.Memory.permBlockFC_values
#audit_axioms ProtogaLattice.Exec.Memory.stateValues_getD
#audit_axioms ProtogaLattice.Exec.Memory.addChunk_values
#audit_axioms ProtogaLattice.Exec.Memory.absorbChunks_sound
#audit_axioms ProtogaLattice.Exec.Memory.absorbChunks_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.absorbChunks_noPre
#audit_axioms ProtogaLattice.Exec.Memory.formChunks_values
#audit_axioms ProtogaLattice.Exec.Memory.formBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.stateValues_zero
#audit_axioms ProtogaLattice.Exec.Memory.absorbedCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.absorbedCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.stateValues_lane
#audit_axioms ProtogaLattice.Exec.Memory.squeezeCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.squeezeCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.squeezeCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Memory.WiresBelow.mono
#audit_axioms ProtogaLattice.Exec.Memory.wireValues_agree
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.exprsCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Memory.blockValues_agree
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_sound
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.blocksCircuit_noPre
#audit_axioms ProtogaLattice.Exec.Memory.stateValues_rate
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_spec
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_pre
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_fill
#audit_axioms ProtogaLattice.Exec.Memory.isZeroCircuit_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_sound
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_lanes
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.digestCheck_pre
#audit_axioms ProtogaLattice.Exec.Memory.readsCheck_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.laneReads_length
#audit_axioms ProtogaLattice.Exec.Memory.getD_wordValues
#audit_axioms ProtogaLattice.Exec.Memory.etaCheck_sound
#audit_axioms ProtogaLattice.Exec.Memory.etaCheck_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.etaCheck_pre
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.textE_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wordsE_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.opsLanes_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.carryOut_digest
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.carryIn_digest
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.proposalDigest_eq
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.laneReads_succ_succ
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.etaChallenges_eq
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.etaOf_reads
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.mapOut_spec
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wordOf_past
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.listFC_second
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.listFC_pre_agree
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.startEnv_word
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.startEnv_state
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.startEnv_next
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.mapOut_pre
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.viewVar_spec
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinOf_rows
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.copiesBy_sizes
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.placedBy_rowValue
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.copiesBy_holds
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.holds_congr
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.getElem?_flatten_replicate
#audit_axioms ProtogaLattice.Exec.Memory.bitWord_isBit
#audit_axioms ProtogaLattice.Exec.Memory.toBool_bitWord
#audit_axioms ProtogaLattice.Exec.Memory.ofFn_natBits
#audit_axioms ProtogaLattice.Exec.Memory.bitWord_bits
#audit_axioms ProtogaLattice.Exec.Memory.map_toBool_bitWord
#audit_axioms ProtogaLattice.Exec.Memory.bitsNat_natBits
#audit_axioms ProtogaLattice.Exec.Memory.bitsWord_natBits
#audit_axioms ProtogaLattice.Exec.Memory.mul_fieldInverse
#audit_axioms ProtogaLattice.Exec.Memory.lane_encodeOp
#audit_axioms ProtogaLattice.Exec.Memory.lane_encodeScan
#audit_axioms ProtogaLattice.Exec.Memory.decode_encodeOp
#audit_axioms ProtogaLattice.Exec.Memory.decode_encodeScan
#audit_axioms ProtogaLattice.Exec.Memory.val_add_one
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.two_pow_mu_lt
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.mu_le
#audit_axioms ProtogaLattice.Exec.Memory.bitsNat_split
#audit_axioms ProtogaLattice.Exec.Memory.bitsWord_zeros
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.port_pad
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.port_active
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.WellFormed.fieldBits
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.WellFormed.zeros
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.WellFormed.pad_one
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.WellFormed.active
#audit_axioms ProtogaLattice.Exec.Memory.Machine.State.words_ofWords
#audit_axioms ProtogaLattice.Exec.Memory.Machine.opWords_eq
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_slotE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_padE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_isWriteE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_isRamE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_addrE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_vrBitE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_vrE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.eval_vwE
#audit_axioms ProtogaLattice.Exec.Memory.Machine.rows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Machine.ports_two
#audit_axioms ProtogaLattice.Exec.Memory.Machine.argument_val
#audit_axioms ProtogaLattice.Exec.Memory.Machine.sound
#audit_axioms ProtogaLattice.Exec.Memory.Machine.bit_of_toBool
#audit_axioms ProtogaLattice.Exec.Memory.Machine.complete
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.two
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.valid
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.secure
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.ofWords_word
#audit_axioms ProtogaLattice.Exec.Memory.Words.scanWidth_pos
#audit_axioms ProtogaLattice.Exec.Memory.Words.aux_bounds
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_carryIn
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_carryOut
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_proposal
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_isOpen
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_openInverse
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_etaFresh
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_seenPrev
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_op
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_tail
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.tail_order
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_appIn
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_appOut
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_aux
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_tsBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_opsProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_auxAt
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_cnt
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_start
#audit_axioms ProtogaLattice.Exec.Memory.two_pow_lt_modulus
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.n_lt
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.wTs_small
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.bOps_small
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.cIn_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.cOut_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.modulus_ne_one
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_true
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_false
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_one
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.chunkValue_replicate
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsNat_lt_of_high_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsNat_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsWord_inj
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.slotBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.padTail
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.slotRows
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.mem_activeOps_exists
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.take_succ_ofFn
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.records_ops
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.cntBefore_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.activeLength_le
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.activeFresh
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.activeCount_records
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.boundary
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.stepRows
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.startProduct_open
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.startProduct_continue
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsWord_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.rt_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.vr_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.vw_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.globalIndex_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.wt_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.readProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.writeProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanValue_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanStamp_val
#audit_axioms ProtogaLattice.Exec.Memory.chainLink_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.opsLaneBits_bits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanLaneBits_bits
#audit_axioms ProtogaLattice.Exec.Memory.Rows.appRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.cntBefore_eval
#audit_axioms ProtogaLattice.Exec.Memory.Rows.cnt_chain_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_joinChecks
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_two
#audit_axioms ProtogaLattice.Exec.Memory.Rows.joinChecks_eq
#audit_axioms ProtogaLattice.Exec.Memory.Rows.opsProduct_eval_of_starts
#audit_axioms ProtogaLattice.Exec.Memory.Rows.slotRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.AppView.env_appIn
#audit_axioms ProtogaLattice.Exec.Memory.AppView.env_appOut
#audit_axioms ProtogaLattice.Exec.Memory.AppView.env_aux
#audit_axioms ProtogaLattice.Exec.Memory.AppView.env_op
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.add
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.mono
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.mul
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.neg
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsBelow.sub
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.add
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.mono
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.mul
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.neg
#audit_axioms ProtogaLattice.Exec.Memory.Expr.VarsSatisfy.sub
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_bits
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_chunk
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_chunkFrom
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_eq_of_agree_below
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_eq_of_agree_satisfy
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_one
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_pack
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_subst
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_sum
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_two
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_zero
#audit_axioms ProtogaLattice.Exec.Memory.Expr.varsSatisfy_lt_iff_varsBelow
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.decode_bits
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.decode_fits
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.word_ofWords
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.gated_sum_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.natSum_le_length
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.natSum_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.paddingRows_hold_iff
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.paddingRows_of_valid
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.rows_hold_iff
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.sum_eq_natWord
#audit_axioms ProtogaLattice.Exec.Memory.PaddingZero.sum_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.PortApp.fixColumn_model
#audit_axioms ProtogaLattice.Exec.Memory.ScanSlotBits.decode_bits
#audit_axioms ProtogaLattice.Exec.Memory.ScanSlotBits.decode_fits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.cntBefore_succ
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.opsLane_records
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.records_shaped
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanLane_ofFn
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_addr
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_cIn
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_cOut
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_carryWord
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_cntBefore
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_diff
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_globalIndex
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_opLane
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_opsProductAfter_succ
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_opsProductAfter_zero
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_rt
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_tsWord
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_vr
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_vw
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_wt
#audit_axioms ProtogaLattice.Exec.Memory.Words.opWords_pos
#audit_axioms ProtogaLattice.Exec.Memory.bitRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.bitsLE_bitsNat
#audit_axioms ProtogaLattice.Exec.Memory.bitsLE_chunkValue
#audit_axioms ProtogaLattice.Exec.Memory.bitsNat_lt
#audit_axioms ProtogaLattice.Exec.Memory.bitsWord_eq
#audit_axioms ProtogaLattice.Exec.Memory.chunkValue_testBit
#audit_axioms ProtogaLattice.Exec.Memory.chunkWord_eq
#audit_axioms ProtogaLattice.Exec.Memory.env_appVar
#audit_axioms ProtogaLattice.Exec.Memory.eval_fingerprintE
#audit_axioms ProtogaLattice.Exec.Memory.eval_fix
#audit_axioms ProtogaLattice.Exec.Memory.eval_sub_eq_zero
#audit_axioms ProtogaLattice.Exec.Memory.hold_append
#audit_axioms ProtogaLattice.Exec.Memory.hold_bits
#audit_axioms ProtogaLattice.Exec.Memory.hold_finRange
#audit_axioms ProtogaLattice.Exec.Memory.hold_finRange_map
#audit_axioms ProtogaLattice.Exec.Memory.hold_flatMap
#audit_axioms ProtogaLattice.Exec.Memory.hold_map
#audit_axioms ProtogaLattice.Exec.Memory.hold_single
#audit_axioms ProtogaLattice.Exec.Memory.holds_fix_iff
#audit_axioms ProtogaLattice.Exec.Memory.joinChecks_length
#audit_axioms ProtogaLattice.Exec.Memory.mul_sub_one_eq_zero_iff
#audit_axioms ProtogaLattice.Exec.Memory.natWord_add
#audit_axioms ProtogaLattice.Exec.Memory.natWord_mul
#audit_axioms ProtogaLattice.Exec.Memory.natWord_toBool
#audit_axioms ProtogaLattice.Exec.Memory.packWords_eq
#audit_axioms ProtogaLattice.Exec.Memory.pinRow_eval
#audit_axioms ProtogaLattice.Exec.Memory.slotAt_above
#audit_axioms ProtogaLattice.Exec.Memory.slotAt_offset
#audit_axioms ProtogaLattice.Exec.Memory.slotAt_slot
#audit_axioms ProtogaLattice.Exec.Memory.slot_lt
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_add
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_const
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_hadd
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_hmul
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_mul
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_neg
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_sub
#audit_axioms ProtogaLattice.Exec.Memory.Expr.eval_var
#audit_axioms ProtogaLattice.Exec.Memory.absorbBlock_pad
#audit_axioms ProtogaLattice.Exec.Memory.absorbBlocks_eq
#audit_axioms ProtogaLattice.Exec.Memory.absorb_eq
#audit_axioms ProtogaLattice.Exec.Memory.blockChunks_cons
#audit_axioms ProtogaLattice.Exec.Memory.blockChunks_injective
#audit_axioms ProtogaLattice.Exec.Memory.block_length
#audit_axioms ProtogaLattice.Exec.Memory.blocks_injective_below
#audit_axioms ProtogaLattice.Exec.Memory.blocks_small_below
#audit_axioms ProtogaLattice.Exec.Memory.chainTag_injective
#audit_axioms ProtogaLattice.Exec.Memory.chunk_word
#audit_axioms ProtogaLattice.Exec.Memory.chunks_block_head
#audit_axioms ProtogaLattice.Exec.Memory.chunks_block_ne_nil
#audit_axioms ProtogaLattice.Exec.Memory.chunks_injective
#audit_axioms ProtogaLattice.Exec.Memory.chunks_length
#audit_axioms ProtogaLattice.Exec.Memory.collision_transcript_below
#audit_axioms ProtogaLattice.Exec.Memory.headerTag_injective
#audit_axioms ProtogaLattice.Exec.Memory.natWord_injective
#audit_axioms ProtogaLattice.Exec.Memory.natWord_of_val
#audit_axioms ProtogaLattice.Exec.Memory.natWord_one
#audit_axioms ProtogaLattice.Exec.Memory.natWord_val
#audit_axioms ProtogaLattice.Exec.Memory.natWord_zero
#audit_axioms ProtogaLattice.Exec.Memory.packed_injective
#audit_axioms ProtogaLattice.Exec.Memory.runIndices_lt

#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.fits
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.reads_vec
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_copies
#audit_axioms ProtogaLattice.Exec.Memory.Rows.productRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.selectRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.startRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.OpRows.padFields
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_gatedWt
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_eta
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.poseidon2_soundness
#audit_axioms ProtogaLattice.Exec.Memory.WholeRun.runCollision_transcript
#audit_axioms ProtogaLattice.Exec.Memory.field_card
#audit_axioms ProtogaLattice.Exec.Memory.field_copiesBadChallenges_frequency
#audit_axioms ProtogaLattice.Exec.Memory.field_wholeRun_bad_frequency
#audit_axioms ProtogaLattice.Exec.Memory.fingerprintF_eq
#audit_axioms ProtogaLattice.Exec.Memory.fingerprintF_pad
#audit_axioms ProtogaLattice.Exec.Memory.natWord_eq_cast

#audit_axioms ProtogaLattice.Exec.FqCCS.rowSlice_mulVec
#audit_axioms ProtogaLattice.Exec.FqCCS.rowSlice_value
#audit_axioms ProtogaLattice.Exec.FqCCS.rowValC_past_last
#audit_axioms ProtogaLattice.Exec.FqCCS.satC_rowSlices

end ProtogaLattice.Tests.ExecMemory
