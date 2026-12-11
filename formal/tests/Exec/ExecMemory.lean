import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# Memory checking for Starstream's runs on the IVC: the circuit, its block and Rust's cells

DR-029 (`paper/decisions/DR-029-starstream-prover.md`, unit S3), DR-030
(`paper/decisions/DR-030-hybrid-encoding.md`, unit H7b2) and DR-033
(`paper/decisions/DR-033-superneo-configuration.md`, items 2 and 7). `Implementation/Nebula/Circuit/` ports
SuperNeo's memory circuit at `4630ccf` to v1 as one block of rows for `n` chained Nebula steps,
with DR-033's three independent copies over `F`, and Rust attaches it, alone or joined to `n` copies
of an application's cells, to v1's IVC on the lane cube, so one IVC step proves `n` Nebula steps.
`ExecMemoryModel` states the model the circuit refines and its bound for the copies. Each target states theorems of the library as they
are, or composes them at v1.

* `MemoryWasmBits`: the WASM sizes and the interleaving step at v1.
* `MemoryFraming`, `MemoryCarryWords`, `MemoryRowMeaning`, `MemoryStepInvoke`: SuperNeo's
  memory circuit at v1 (`Implementation/Nebula/Circuit/`): the Poseidon2 framing's soundness, the carry's 42 words
  with the state digest's binding, what one step's polynomial rows mean, and that rows holding on
  a reachable carry give one invocation of the model.
* `MemoryRelationComplete`: the memory step relation at v1, complete for every accepted invocation.
* `MemoryBlockSound`, `MemoryBlockComplete`, `MemoryBlockRefines`: `n` chained memory steps as one
  block of rows `a · b − c + s⁷ = 0`, their polynomials compiled and their hashes on DR-008's
  Poseidon2 circuit, sound and complete for the step relation, each step on the one before it, and
  refining the model with `n` invocations a witness in the form that `V1LaneMemory` takes.
* `MemoryBlockNext`: four forms on the block's columns give `z_{i+1}` wherever its rows hold.
* `MemoryRunLink`, `V1LaneMemory`: a valid run of a relation that refines the memory step with `n`
  invocations a witness, extracted by Lemma 17, is an execution of the claimed program, a
  collision, a break or a bad challenge; at v1 composed with `v1Lane_knowledgeSound`, the IVC on
  the lane cube.
* `V1LaneMemoryBlock`, `V1LaneMemoryJoined`, `MemoryFirstPlan`: the cells Rust attaches, the memory
  block's, which `ccs.bin` holds, and those joined to `n` copies of an application's cells that
  read a step's view: Rust's assembly of `F'` alone with them is the CCS of v1's IVC, and
  `V1LaneMemory` holds for that IVC; and SuperNeo's first test machine and geometry, to whose
  block of its segment's two steps both apply.
-/

namespace ProtogaLattice.Tests.ExecMemory

open Finset ProtogaLattice.Protocols ProtogaLattice.Protocols.Memory ProtogaLattice.Protocols.IVC
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Exec

/-- The WASM sizes at v1's `q = 2^64 − 59`: each geometry, built from its counts as Rust's
`Geometry::new` builds it, fits the field as `MemoryApp.block_refines` asks, its lanes and cells
below `q`, with `m_mem` of 8,704, 13,312, 20,864 and 41,728, passes SuperNeo's 109-bit gate,
falls short of 120 bits with two copies over `F`, and keeps rule 6 at the 120-bit target with
three, where the gate certifies 147, 146, 145 and 143 bits; its tuple words are below `q`, and a
proof of a size has at most 64 steps. Starstream's interleaving step keeps rules 1 to 5 and rule
6, its words are below `q`, and the gate certifies 147 bits. -/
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
  Params.interleaving = ⟨9, 13, 16, 896, 1088, 8, 8⟩ ∧ Params.interleaving.Valid ∧
    Params.interleaving.maxTuples = 15872 ∧ Params.interleaving.FitsWord Params.v1Modulus ∧
    Params.interleaving.Secure Params.v1Modulus ∧
    Params.interleaving.segmentBits Params.v1Modulus = 147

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



/-- The memory phase's Poseidon2 framing at v1: when a context uses the Poseidon2 record chains,
on a valid plan that fits the field, a run that the model accepts is an execution of the program,
or a Poseidon2 transcript collision between two of the run's own chain inputs, or a segment whose
challenges pass the product test while its multisets are not balanced. -/
def MemoryFraming : Prop :=
  ∀ (σ : Type) (ctx : Context (Fin 3 → Exec.Memory.F) Exec.Memory.Digest)
    (app : Application ctx.plan.toGeometry σ) (stmt : Statement σ Exec.Memory.Digest)
    (run : List (Invocation σ Exec.Memory.Digest)),
    ctx.hash = Exec.Memory.hash → ctx.plan.Valid → ctx.plan.FitsField Exec.Memory.fieldModulus →
    Accepts ctx app stmt run →
      Attests ctx app stmt run ∨
        (∃ a ∈ runInputs ctx run stmt.segments, ∃ b ∈ runInputs ctx run stmt.segments,
          Exec.Memory.TranscriptCollision (Exec.Memory.blocks a) (Exec.Memory.blocks b)) ∨
        ∃ k < stmt.segments, BadChallenge ctx (segmentView ctx run k)

theorem memoryFraming : MemoryFraming := fun _ _ _ _ _ concrete valid fits accepted =>
  Exec.Memory.poseidon2_soundness concrete valid fits accepted

/-- The memory carry's 42 words at v1: decoding inverts the encoding on carries whose counters are
below `q`, and equal state digests of application and carry words below `q` in number come from
equal words or a Poseidon2 transcript collision of the two digests' inputs. -/
def MemoryCarryWords : Prop :=
  (∀ c : Exec.Memory.MemoryCarry, c.Canonical →
    Exec.Memory.decodeCarry (Exec.Memory.carryVector c) = c) ∧
  ∀ app carry app' carry' : List Exec.Memory.F, app.length < Exec.Memory.fieldModulus →
    app'.length < Exec.Memory.fieldModulus → carry.length < Exec.Memory.fieldModulus →
    carry'.length < Exec.Memory.fieldModulus →
    Exec.Memory.stateWords app carry = Exec.Memory.stateWords app' carry' →
      (app = app' ∧ carry = carry') ∨ Exec.Memory.StateCollision app carry app' carry'

theorem memoryCarryWords : MemoryCarryWords :=
  ⟨fun _ canonical => Exec.Memory.decodeCarry_carryVector canonical,
    fun _ _ _ _ small small' carrySmall carrySmall' same =>
      Exec.Memory.stateWords_eq_or_collision small small' carrySmall carrySmall' same⟩

/-- What the memory step's polynomial rows mean at v1: for any geometry, application and word
vector, the rows of `Rows.polyRows` hold exactly when the decoded witness satisfies the memory
rows, with a copy of each challenge and product for each of the three copies over `F`, its
auxiliary words are its honest words, and the application's rows hold on its words. -/
def MemoryRowMeaning : Prop :=
  ∀ (p : Geometry) (app : Exec.Memory.PortApp p) (v : ℕ → Exec.Memory.F),
    Exec.Memory.ConstraintsHold v (Exec.Memory.Rows.polyRows p app) ↔
      (Exec.Memory.StepWitness.ofWords p app.toAppShape v).PolyRows ∧
        Exec.Memory.AuxHonest p app.toAppShape v ∧
        Exec.Memory.ConstraintsHold (v ∘ Exec.Memory.Words.appVar p app.toAppShape) app.rows

theorem memoryRowMeaning : MemoryRowMeaning := fun p app v => Exec.Memory.Rows.polyRows_iff p v app

/-- One memory step refines one invocation of the model at v1: for any geometry that fits the
field, when a step witness's rows hold on a reachable input carry, the model's `invoke` on the
decoded proposals and records maps the decoded input carry to the decoded output carry, and the
output carry is reachable again. -/
def MemoryStepInvoke : Prop :=
  ∀ (p : Geometry) (a : Exec.Memory.AppShape) (w : Exec.Memory.StepWitness p a)
    (zIn : List Exec.Memory.F) (σ : Type) (next : σ),
    p.FieldValid → w.RowsHold zIn → Exec.Memory.Reach p w.inCarry →
      invoke (Exec.Memory.setup p) w.inCarry ⟨w.proposals, w.records, next⟩ = some w.outCarry ∧
        Exec.Memory.Reach p w.outCarry

theorem memoryStepInvoke : MemoryStepInvoke := fun _ _ _ _ _ next valid rows reach =>
  rows.invoke valid reach next

/-- Completeness of the memory step relation at v1: for any geometry that fits the field, an
invocation that the model accepts from a reachable carry, with one application step on its ports,
has witness words that satisfy the relation, and the step function gives the state digest of the
next state and the output carry. -/
def MemoryRelationComplete : Prop :=
  ∀ (p : Geometry) (app : Exec.Memory.PortApp p), p.FieldValid →
    ∀ {c c' : Exec.Memory.MemoryCarry}, Exec.Memory.Reach p c →
    ∀ {s : app.State} {inv : Invocation app.State Exec.Memory.Digest},
      invoke (Exec.Memory.setup p) c inv = some c' → app.model.Step s inv.ports inv.next →
      ∃ witness : List Exec.Memory.F, witness.length = Exec.Memory.Words.count p app.toAppShape ∧
        Exec.Memory.MemoryApp.valid p app
          (Exec.Memory.stateWords (List.ofFn s) (Exec.Memory.carryWords c)) witness ∧
        Exec.Memory.MemoryApp.step p app
            (Exec.Memory.stateWords (List.ofFn s) (Exec.Memory.carryWords c)) witness =
          Exec.Memory.stateWords (List.ofFn inv.next) (Exec.Memory.carryWords c')

theorem memoryRelationComplete : MemoryRelationComplete :=
  fun _ _ valid _ _ reach _ _ accepts step => Exec.Memory.MemoryApp.complete valid reach accepts step

/-- `n` chained memory steps as a block of rows `a · b − c + s⁷ = 0` at v1, sound: for any
geometry, application and `n`, rows that hold make each step's words valid for the step relation,
step `0` on `z_i` and each later step on the step before it's output state, with `z_{i+1}` the last
step's step function's value. -/
def MemoryBlockSound : Prop :=
  ∀ (p : Geometry) (app : Exec.Memory.PortApp p) (n : ℕ) (z : Fin 4 → Exec.Memory.F)
    (ω : Fin (4 + (Exec.Memory.MemoryApp.block p app n).k) → Exec.Memory.F),
    (Exec.Memory.MemoryApp.block p app n).valid z ω →
      (∀ k < n, Exec.Memory.MemoryApp.valid p app
        (Exec.Memory.MemoryApp.inputOf p app n z (Exec.Memory.MemoryApp.words p app n ω) k)
        (Exec.Memory.MemoryApp.stepWords p app n ω k)) ∧
      ∀ j, (Exec.Memory.MemoryApp.block p app n).step z ω j =
        (Exec.Memory.MemoryApp.step p app [] (Exec.Memory.MemoryApp.stepWords p app n ω (n - 1))).getD j 0

theorem memoryBlockSound : MemoryBlockSound := fun p app n z ω hv =>
  Exec.Memory.MemoryApp.block_sound p app n z ω hv

/-- `n ≥ 1` chained memory steps as a block of rows at v1, complete: block words of the
relation's length whose steps are valid in turn, step `0` on `z_i`, are the words of a block
witness whose rows hold, with `z_{i+1}` the last step's step function's value. -/
def MemoryBlockComplete : Prop :=
  ∀ (p : Geometry) (app : Exec.Memory.PortApp p) (n : ℕ), 0 < n → ∀ (z : Fin 4 → Exec.Memory.F)
    (ws : List Exec.Memory.F), ws.length = Exec.Memory.Words.chainCount p app.toAppShape n →
    (∀ k < n, Exec.Memory.MemoryApp.valid p app (Exec.Memory.MemoryApp.inputOf p app n z ws k)
      (Exec.Memory.MemoryApp.stepOf p app n ws k)) →
      ∃ ω, (Exec.Memory.MemoryApp.block p app n).valid z ω ∧
        Exec.Memory.MemoryApp.words p app n ω = ws ∧
        ∀ j, (Exec.Memory.MemoryApp.block p app n).step z ω j =
          (Exec.Memory.MemoryApp.step p app [] (Exec.Memory.MemoryApp.stepOf p app n ws (n - 1))).getD j 0

theorem memoryBlockComplete : MemoryBlockComplete := fun p app n hn z _ length hv =>
  Exec.Memory.MemoryApp.block_complete p app n hn z length hv

/-- The memory block of `n ≥ 1` steps refines the model at v1 in the form that `V1LaneMemory`
takes: on a plan whose geometry fits the field, a valid block witness opens its input state, and
on a reachable input carry the model's `invoke` maps it through the block's `n` invocations to its
output carry, the application steps on each invocation's ports and `z_{i+1}` is the output state's
digest. -/
def MemoryBlockRefines : Prop :=
  ∀ (plan : Plan) (app : Exec.Memory.PortApp plan.toGeometry) (n : ℕ), plan.toGeometry.FieldValid →
    0 < n →
    Refines (Exec.Memory.context plan) app.model
      (Exec.Memory.MemoryApp.blockBinding plan.toGeometry app) n
      (Exec.Memory.MemoryApp.block plan.toGeometry app n).valid
      (Exec.Memory.MemoryApp.block plan.toGeometry app n).step
      (Exec.Memory.MemoryApp.blockRead plan.toGeometry app n) (Exec.Memory.Reach plan.toGeometry)

theorem memoryBlockRefines : MemoryBlockRefines := fun plan app n valid hn =>
  Exec.Memory.MemoryApp.block_refines n plan app valid hn

/-- The memory block's next state at v1: on every witness whose rows hold, the four forms of
`MemoryApp.nextForms` on the block's local columns give `z_{i+1}`. Rust's prover reads the next
state from them (`vectors/memory_package/next.bin`). -/
def MemoryBlockNext : Prop :=
  ∀ (p : Geometry) (app : Exec.Memory.PortApp p) (n : ℕ) (z : Fin 4 → Exec.Memory.F)
    (ω : Fin (4 + (Exec.Memory.MemoryApp.block p app n).k) → Exec.Memory.F),
    (Exec.Memory.MemoryApp.block p app n).valid z ω → ∀ k,
      (Exec.Memory.MemoryApp.nextForms p app n k).eval
          ((Exec.Memory.MemoryApp.block p app n).env z ω) =
        (Exec.Memory.MemoryApp.block p app n).step z ω k

theorem memoryBlockNext : MemoryBlockNext := fun p app n z ω hv k =>
  Exec.Memory.MemoryApp.nextForms_eval p app n z ω hv k

open Exec.Memory Exec.Memory.FirstPlan in
/-- SuperNeo's first test geometry, with its two-word machine as the application, fits the field
and passes the setup check at the 120-bit target with three copies over `F`, its plan is valid, and
its memory block of its segment's two steps, 10,878 own columns and 10,898 rows, fits v1's step on
the lane cube from `2^17` columns, so `V1LaneMemoryBlock` applies to it; so does
`V1LaneMemoryJoined` with no cells and with one row on slot 0's pad, a copy a step, which read the
view, whose joined cells meet Rust's assembler's invariants, and the pad's rows hold on every valid
memory witness. -/
def MemoryFirstPlan : Prop :=
  geometry.FieldValid ∧ geometry.Secure fieldModulus ∧ plan.Valid ∧ geometry.n = 2 ∧
    (MemoryApp.block geometry app 2).k = 10878 ∧ (MemoryApp.block geometry app 2).rows.length = 10898 ∧
    (MemoryApp.joinCells geometry app 2 MemoryApp.noCells).WellFormed 4 ∧
    (MemoryApp.joinCells geometry app 2 (MemoryApp.padCells geometry)).WellFormed 4 ∧
    ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz), 17 ≤ ℓz →
      Circuit.V1LaneFits h8 (MemoryApp.block geometry app 2) (MemoryApp.block geometry app 2).fields ∧
      MemoryApp.noCells.ReadsView geometry app ∧ (MemoryApp.padCells geometry).ReadsView geometry app ∧
      Circuit.V1LaneFits h8 (MemoryApp.joined geometry app 2 MemoryApp.noCells)
        (MemoryApp.spans geometry app 2 ++ []) ∧
      Circuit.V1LaneFits h8 (MemoryApp.joined geometry app 2 (MemoryApp.padCells geometry))
        (MemoryApp.spans geometry app 2 ++ []) ∧
      ∀ z ω, (MemoryApp.block geometry app 2).valid z ω → (MemoryApp.joined geometry app 2
        (MemoryApp.padCells geometry)).valid z (MemoryApp.extend geometry app 2 (MemoryApp.padCells geometry) ω)

theorem memoryFirstPlan : MemoryFirstPlan :=
  have pad := Exec.Memory.MemoryApp.joinCells_padCells Exec.Memory.FirstPlan.geometry
    Exec.Memory.FirstPlan.app 2 (by decide)
  ⟨Exec.Memory.FirstPlan.valid, Exec.Memory.FirstPlan.secure, Exec.Memory.FirstPlan.plan_valid, rfl,
    Exec.Memory.FirstPlan.block_sized.1, Exec.Memory.FirstPlan.block_sized.2, pad.1, pad.2,
    fun h8 h17 => ⟨Exec.Memory.FirstPlan.block_fits h8 h17, Exec.Memory.FirstPlan.joined_nonvacuous h8 h17⟩⟩

/-- The run-level link over any IVC scheme: a valid run of a scheme whose step relation refines
the memory step with `n` invocations a witness, from carries in an invariant that the start carry
meets, whose claim passes the terminal checks of SuperNeo's Algorithm 8, is an execution of the
claimed program, or two inputs of the state digest collide, or two chain inputs collide, or a
segment's challenges pass its product test while its multisets are not balanced. -/
def MemoryRunLink : Prop :=
  ∀ (E Digest σ W : Type) [CommRing E] (T : Types) (S : Scheme T) (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (b : StateBinding E Digest σ W T.State) (n : ℕ)
    (read : T.Witness → MemoryStep σ W Digest) (Reach : Carry E Digest → Prop) (startWords : W)
    (ws : List T.Witness) (z0 zn : T.State) (m : MemoryClaim σ W Digest),
    ctx.plan.Valid → Refines ctx app b n S.valid S.step read Reach →
    b.decode startWords = startCarry ctx → S.ValidRun z0 ws → ws.foldl S.step z0 = zn →
    ClaimChecks ctx b startWords n ws.length z0 zn m →
      Attests ctx app (m.statement (ws.length * n)) (runOf read ws) ∨
        RunStateCollision read b (m.initial, startWords) ws (m.final, m.finalWords) ∨
        RunCollision ctx (runOf read ws) m.segments ∨
        ∃ k < m.segments, BadChallenge ctx (segmentView ctx (runOf read ws) k)

theorem memoryRunLink : MemoryRunLink :=
  fun _ _ _ _ _ _ S _ _ _ _ _ _ _ _ _ _ _ valid ref startDecode run reach checks =>
    attests_or_collision S valid ref startDecode run reach checks

open Classical in
/-- What memory checking gives one block's IVC `X` at the extraction bounds `R`, for the memory
application `app` of `ctx` through `b` and `read` with `n` Nebula steps an IVC step from the start
words: (A1) and `Closed` give every admitted adversary whose claims take at most `k` steps `k`
stages of efficient extractors after which, for any memory claim on each tape, at most a `k ε` share
of the tapes carry an accepted claim that passes the memory checks while the extraction gives no
execution of the claimed program, no collision of the state digest, the record chains or the state
hash, no Module-SIS solution and no segment whose challenges pass its product test with unbalanced
multisets. -/
def V1LaneMemoryOn {ℓz : ℕ} (X : IVC.LaneIVC Params.v1Modulus 2 64 64 17 6 19 ℓz 4 3 1)
    (R : Relations X.types) {E Digest σ W : Type} [CommRing E] (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (b : StateBinding E Digest σ W X.types.State) (n : ℕ)
    (read : X.types.Witness → MemoryStep σ W Digest) (startWords : W) : Prop :=
  ∀ (Admitted : NifsAdversary X.types → Prop) (StageAdmitted : Stage X.types X.types.RunningWitness → Prop)
    (Efficient : (A : NifsAdversary X.types) → NifsExtractor A → Prop) (ε : ℝ),
    Assumption1 X.scheme R Admitted Efficient ε → Closed X.scheme R Admitted StageAdmitted Efficient →
    ∀ (A : Adversary X.types X.types.RunningWitness) (k : ℕ),
      StageAdmitted (A.stage X.scheme fun _ _ W => W) → (∀ t, (A.claim t).steps ≤ k) →
      ∃ ch : Chain X.scheme R (A.stage X.scheme fun _ _ W => W) k, ch.Efficient Efficient ∧
        ∀ mem : ch.last.Tape → MemoryClaim σ W Digest,
          (((univ.filter fun t => X.scheme.Accepts X.finalCheck (ch.last.claim t) ∧
              ClaimChecks ctx b startWords n (ch.last.claim t).steps (ch.last.claim t).z0
                (ch.last.claim t).zn (mem t) ∧
              ¬ ∃ e, ch.last.pending t = Pending.done e ∧
                MemoryGood X.scheme R ctx app b n read startWords (mem t) e).card : ℕ) : ℝ) ≤
            k * ε * Fintype.card ch.last.Tape

/-- Memory checking on v1's IVC on the lane cube: at `2^19`, for every `ℓz`, every seed and every
block that fits on its spans whose rows refine the memory step of a valid plan with `n`
invocations a witness, from carries in an invariant that the start carry meets, `V1LaneMemoryOn`
holds for the block's IVC. -/
def V1LaneMemory : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B : Circuit.Block Params.v1Modulus 4) (spans : List Span), Circuit.V1LaneFits h8 B spans →
    ∀ (E Digest σ W : Type) [CommRing E] (ctx : Context E Digest)
      (app : Application ctx.plan.toGeometry σ)
      (b : StateBinding E Digest σ W (Fin 4 → Fin Params.v1Modulus)) (n : ℕ)
      (read : (Fin (4 + B.k) → Fin Params.v1Modulus) → MemoryStep σ W Digest)
      (Reach : Carry E Digest → Prop) (startWords : W),
      ctx.plan.Valid → Refines ctx app b n B.valid B.step read Reach →
      b.decode startWords = startCarry ctx →
        V1LaneMemoryOn (IVC.v1LaneIVC h8 seed B spans) (IVC.v1LaneRelations h8 seed B spans) ctx app
          b n read startWords

theorem v1LaneMemory : V1LaneMemory := by
  intro ℓz h8 seed B spans hB E Digest σ W _ ctx app b n read Reach startWords valid ref startDecode
    Admitted StageAdmitted Efficient ε hA hcl A k hs hk
  obtain ⟨ch, eff, bound⟩ := IVC.v1Lane_knowledgeSound h8 seed B spans hB hA hcl A k hs hk
  refine ⟨ch, eff, fun mem => le_trans ?_ bound⟩
  exact_mod_cast memory_failures_card (S := (IVC.v1LaneIVC h8 seed B spans).scheme)
    (R := IVC.v1LaneRelations h8 seed B spans) valid ref startDecode _ ch.last mem

open Exec.Memory in
/-- Memory checking on v1's IVC on the lane cube with the memory block's cells of `n ≥ 1` steps,
the ones `ccs.bin` holds and Rust attaches: at `2^19`, for every `ℓz`, every seed, every valid plan
whose geometry fits the field, every application and spans on which its memory block fits the
step, Rust's assembly of `F'` alone, the package widened (`v1LaneAlone_eq_padCols`), with the cells
is the CCS of v1's IVC with the block they define, and `V1LaneMemory` holds for that IVC with `n`
Nebula steps an IVC step, the state digest of the application and carry words and the start carry's
words. -/
def V1LaneMemoryBlock : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (plan : Plan) (app : PortApp plan.toGeometry)
    (n : ℕ) (spans : List Span), plan.Valid → plan.toGeometry.FieldValid → 0 < n →
    Circuit.V1LaneFits h8 (MemoryApp.block plan.toGeometry app n) spans →
      Circuit.assembleCells 4 26 Circuit.v1LaneFirstRow Circuit.v1LaneFirstColumn
          (Circuit.v1LaneAlone h8) (MemoryApp.memoryCells plan.toGeometry app n) =
        (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (MemoryApp.memoryCells plan.toGeometry app n))
          spans).dk.cs ∧
      V1LaneMemoryOn
        (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (MemoryApp.memoryCells plan.toGeometry app n)) spans)
        (IVC.v1LaneRelations h8 seed (Circuit.Block.ofCells (MemoryApp.memoryCells plan.toGeometry app n))
          spans) (context plan)
        app.model (MemoryApp.blockBinding plan.toGeometry app) n (MemoryApp.blockRead plan.toGeometry app n)
        (carryVector (startCarry (context plan)))

theorem v1LaneMemoryBlock : V1LaneMemoryBlock := by
  intro ℓz h8 seed plan app n spans planValid valid hn fits
  obtain ⟨hR, hK, hS, hE⟩ := (Circuit.v1LaneFits_iff_first h8 _ spans).mp fits
  rw [← (Exec.Memory.MemoryApp.memoryCells_block plan.toGeometry app n).2.1] at hR
  obtain ⟨fits', hcs⟩ := Circuit.v1_laneAssembleCells h8 seed
    (Exec.Memory.MemoryApp.memoryCells plan.toGeometry app n) spans
    (Exec.Memory.MemoryApp.memoryCells_wellFormed plan.toGeometry app n) hR hK hS hE
  rw [← Circuit.v1LaneAlone_eq_padCols h8 (Circuit.v1_lane17_le hK)] at hcs
  exact ⟨hcs, v1LaneMemory h8 seed _ spans fits' _ _ _ _ (Exec.Memory.context plan) app.model _ _ _ _ _
    planValid (Exec.Memory.MemoryApp.memoryCells_refines n plan app valid hn)
    (Exec.Memory.MemoryApp.start_decode plan app valid)⟩

open Exec.Memory in
/-- Memory checking on v1's IVC on the lane cube with the cells Rust attaches for the memory block
of `n ≥ 1` steps joined to `n` copies of an application's cells: at `2^19`, for every `ℓz`, seed,
valid plan whose geometry fits the field, application, cells that lie on their used rows and read
only a step's view and their own columns, whose joined cells (`MemoryApp.joinCells`) meet Rust's
assembler's invariants, and spans on which the joined block fits, Rust's assembly of `F'` alone,
the package widened (`v1LaneAlone_eq_padCols`), with the joined cells is the CCS of v1's IVC with
the block they define, and `V1LaneMemory` holds for that IVC with the joined model, `n` Nebula
steps an IVC step, the state digest and the start words. -/
def V1LaneMemoryJoined : Prop :=
  ∀ {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (plan : Plan) (app : PortApp plan.toGeometry)
    (n : ℕ) (C : Circuit.CellBlock Params.v1Modulus) (spans : List Span), plan.Valid →
    plan.toGeometry.FieldValid → 0 < n → C.ReadsView plan.toGeometry app →
    (MemoryApp.joinCells plan.toGeometry app n C).WellFormed 4 →
    Circuit.V1LaneFits h8 (MemoryApp.joined plan.toGeometry app n C) spans →
      Circuit.assembleCells 4 26 Circuit.v1LaneFirstRow Circuit.v1LaneFirstColumn
          (Circuit.v1LaneAlone h8) (MemoryApp.joinCells plan.toGeometry app n C) =
        (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (MemoryApp.joinCells plan.toGeometry app n C))
          spans).dk.cs ∧
      V1LaneMemoryOn
        (IVC.v1LaneIVC h8 seed (Circuit.Block.ofCells (MemoryApp.joinCells plan.toGeometry app n C)) spans)
        (IVC.v1LaneRelations h8 seed (Circuit.Block.ofCells (MemoryApp.joinCells plan.toGeometry app n C))
          spans) (context plan)
        (MemoryApp.joinedModel plan.toGeometry app C) (MemoryApp.blockBinding plan.toGeometry app) n
        (MemoryApp.joinedRead plan.toGeometry app n C) (carryVector (startCarry (context plan)))

theorem v1LaneMemoryJoined : V1LaneMemoryJoined := by
  intro ℓz h8 seed plan app n C spans planValid valid hn reads wf fits
  obtain ⟨hR, hK, hS, hE⟩ := (Circuit.v1LaneFits_iff_first h8 _ spans).mp fits
  rw [← (Exec.Memory.MemoryApp.joinCells_joined plan.toGeometry app n C).2.1] at hR
  obtain ⟨fits', hcs⟩ := Circuit.v1_laneAssembleCells h8 seed
    (Exec.Memory.MemoryApp.joinCells plan.toGeometry app n C) spans wf hR hK hS hE
  rw [← Circuit.v1LaneAlone_eq_padCols h8 (Circuit.v1_lane17_le hK)] at hcs
  exact ⟨hcs, v1LaneMemory h8 seed _ spans fits' _ _ _ _ (Exec.Memory.context plan) _ _ _ _ _ _
    planValid (Exec.Memory.MemoryApp.joinCells_refines n plan app C valid reads hn)
    (Exec.Memory.MemoryApp.start_decode plan app valid)⟩

/-! ## Axiom audit: the targets and every theorem of `Implementation/Nebula/Circuit/` and the memory emitter -/

#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryWasmBits
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryRunLink
#audit_axioms ProtogaLattice.Tests.ExecMemory.v1LaneMemory
#audit_axioms ProtogaLattice.Tests.ExecMemory.v1LaneMemoryBlock
#audit_axioms ProtogaLattice.Tests.ExecMemory.v1LaneMemoryJoined
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryFraming
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryCarryWords
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryRowMeaning
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryStepInvoke
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryRelationComplete
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryBlockSound
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryBlockComplete
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryBlockRefines
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryBlockNext
#audit_axioms ProtogaLattice.Tests.ExecMemory.memoryFirstPlan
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
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.constraintsCheck_sized
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.program_sized
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.block_sized
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.start_decode
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.plan_valid
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.block_sized
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.block_fits
#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.joined_nonvacuous
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joined_valid_iff
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joined_next
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joined_refines
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.spans_counts
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.spans_fit
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joined_fitsSpans
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.v1LaneFits_spans
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.padCells_valid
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
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.memoryCells_block
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.memoryCells_wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinCells_joined
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.viewVar_lt
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinCells_wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinCells_padCells
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.memoryCells_refines
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinCells_refines
#audit_axioms ProtogaLattice.Export.MemoryPackage.foldTerms_getD
#audit_axioms ProtogaLattice.Export.MemoryPackage.sparseCells_eq
#audit_axioms ProtogaLattice.Export.MemoryPackage.sparseBlockCells_eq
#audit_axioms ProtogaLattice.Export.MemoryPackage.automaticGeometry_valid
#audit_axioms ProtogaLattice.Export.MemoryPackage.cellsCCS_cells
#audit_axioms ProtogaLattice.Export.MemoryPackage.ccs_memoryCells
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
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wiresBelow
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.checks_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.program_assumptions
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wireValues_env
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.textE_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wordsE_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.stateBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.chainBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.opsLanes_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.initialLanes_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.finalLanes_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.carryOut_digest
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.carryIn_digest
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.previousDigest_eq
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.proposalDigest_eq
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.etaBlocks_values
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.laneReads_succ_succ
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.etaChallenges_eq
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.etaOf_reads
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.mapOut_spec
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.words_length
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wordOf_past
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.block_sound
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.listFC_second
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.nextForms_eval
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.block_refines
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.listFC_pre_agree
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.startEnv_word
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wireValues_startEnv
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.startEnv_state
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.startEnv_next
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.mapOut_pre
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.checks_pre
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.block_complete
#audit_axioms ProtogaLattice.Exec.Memory.Words.memoryCount_ge
#audit_axioms ProtogaLattice.Exec.Memory.Words.chained_one
#audit_axioms ProtogaLattice.Exec.Memory.Words.chainCount_one
#audit_axioms ProtogaLattice.Exec.Memory.Words.chained_carryIn
#audit_axioms ProtogaLattice.Exec.Memory.Words.chained_appIn
#audit_axioms ProtogaLattice.Exec.Memory.Words.chained_le
#audit_axioms ProtogaLattice.Exec.Memory.Words.chained_lt
#audit_axioms ProtogaLattice.Exec.Memory.Words.chained_lt_chained
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.stepOf_length
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.wordOf_stepOf
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.stepOf_link
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.inputOf_succ
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.mem_checks_of_step
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.stepChecks_sound
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.blockRead_holds
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.stepChecks_pre
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.stepsChecks_sized
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.viewVar_spec
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.joinOf_rows
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.copiesUpTo_sizes
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.copies_sizes
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.placed_rowValue
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.copiesUpTo_holds
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.holds_congr
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.copy_viewEnv
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.bitWords_le
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.chainCount_ge
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.getElem?_flatten_replicate
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.spansOf_lane
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.bitWord_isBit
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.cellPlace_lt
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.cellPlace_col
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.copiesUpTo_wellFormed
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
#audit_axioms ProtogaLattice.Exec.Memory.Honest.start_ts
#audit_axioms ProtogaLattice.Exec.Memory.Honest.accepted
#audit_axioms ProtogaLattice.Exec.Memory.Honest.start_segIdx
#audit_axioms ProtogaLattice.Exec.Memory.Honest.start_memRoot
#audit_axioms ProtogaLattice.Exec.Memory.Honest.start_idx_lt
#audit_axioms ProtogaLattice.Exec.Memory.Honest.stepped_ts
#audit_axioms ProtogaLattice.Exec.Memory.Honest.stepped_segIdx
#audit_axioms ProtogaLattice.Exec.Memory.Honest.stepped_memRoot
#audit_axioms ProtogaLattice.Exec.Memory.Honest.finished_idx
#audit_axioms ProtogaLattice.Exec.Memory.Honest.finished_ts
#audit_axioms ProtogaLattice.Exec.Memory.Honest.finished_eta
#audit_axioms ProtogaLattice.Exec.Memory.Honest.finished_products
#audit_axioms ProtogaLattice.Exec.Memory.Honest.finished_proposed
#audit_axioms ProtogaLattice.Exec.Memory.Honest.finished_seen
#audit_axioms ProtogaLattice.Exec.Memory.Honest.finished_segIdx
#audit_axioms ProtogaLattice.Exec.Memory.Honest.finished_memRoot
#audit_axioms ProtogaLattice.Exec.Memory.Honest.canonical
#audit_axioms ProtogaLattice.Exec.Memory.Honest.cIn_val
#audit_axioms ProtogaLattice.Exec.Memory.Honest.cOut_val
#audit_axioms ProtogaLattice.Exec.Memory.Honest.openZero
#audit_axioms ProtogaLattice.Exec.Memory.Honest.natWord_sub_ne
#audit_axioms ProtogaLattice.Exec.Memory.Honest.openTest
#audit_axioms ProtogaLattice.Exec.Memory.Honest.segRange
#audit_axioms ProtogaLattice.Exec.Memory.Honest.idxEff_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_eta
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_proposed
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_proposedOps
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_proposedFinal
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_seenOps
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_seenInitial
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_seenFinal
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_memRoot
#audit_axioms ProtogaLattice.Exec.Memory.Honest.seenPrev_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.proposed_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.eta_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_ts
#audit_axioms ProtogaLattice.Exec.Memory.Honest.opSlot_mem
#audit_axioms ProtogaLattice.Exec.Memory.Honest.take_succ_ops
#audit_axioms ProtogaLattice.Exec.Memory.Honest.activeOps_append_all
#audit_axioms ProtogaLattice.Exec.Memory.Honest.activeLength_take_le
#audit_axioms ProtogaLattice.Exec.Memory.Honest.cntBefore_val
#audit_axioms ProtogaLattice.Exec.Memory.Honest.readKeeps_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.noRomWrite_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.ramRange_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.romRange_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.padSlot_tail
#audit_axioms ProtogaLattice.Exec.Memory.Honest.padZero_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.fresh_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.take_succ_getD
#audit_axioms ProtogaLattice.Exec.Memory.Honest.isOpen_open
#audit_axioms ProtogaLattice.Exec.Memory.Honest.isOpen_continue
#audit_axioms ProtogaLattice.Exec.Memory.Honest.startProducts
#audit_axioms ProtogaLattice.Exec.Memory.Honest.opsProductAfter_val
#audit_axioms ProtogaLattice.Exec.Memory.Honest.scanProductAfter_val
#audit_axioms ProtogaLattice.Exec.Memory.Honest.natWord_val_small
#audit_axioms ProtogaLattice.Exec.Memory.Honest.globalIndex_val
#audit_axioms ProtogaLattice.Exec.Memory.Honest.readProduct_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.writeProduct_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.take_scan_length
#audit_axioms ProtogaLattice.Exec.Memory.Honest.scanIndex_val
#audit_axioms ProtogaLattice.Exec.Memory.Honest.initialProduct_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.finalProduct_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.tsOut_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.tsRange_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.idxOut_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.outProducts
#audit_axioms ProtogaLattice.Exec.Memory.Honest.productsOut_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.closeZero_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.closeTest_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.closeOps_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.closeInitial_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.closeFinal_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.closeProducts_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.segOut_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.memOut_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.polyRows
#audit_axioms ProtogaLattice.Exec.Memory.Honest.ofFn_getD
#audit_axioms ProtogaLattice.Exec.Memory.Honest.opsLaneBits_eq
#audit_axioms ProtogaLattice.Exec.Memory.Honest.scanLaneBits_eq
#audit_axioms ProtogaLattice.Exec.Memory.Honest.idxEff_val
#audit_axioms ProtogaLattice.Exec.Memory.Honest.previous_ops
#audit_axioms ProtogaLattice.Exec.Memory.Honest.previous_initial
#audit_axioms ProtogaLattice.Exec.Memory.Honest.previous_final
#audit_axioms ProtogaLattice.Exec.Memory.Honest.digest_seenOps
#audit_axioms ProtogaLattice.Exec.Memory.Honest.digest_seenInitial
#audit_axioms ProtogaLattice.Exec.Memory.Honest.digest_seenFinal
#audit_axioms ProtogaLattice.Exec.Memory.Honest.chainOps_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.chainInitial_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.chainFinal_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.freshEta_row
#audit_axioms ProtogaLattice.Exec.Memory.Honest.rowsHold
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.honest_slots
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.complete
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
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.ports_records
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.step_eq
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.refines
#audit_axioms ProtogaLattice.Exec.Memory.OpSlotBits.ofWords_word
#audit_axioms ProtogaLattice.Exec.Memory.ScanSlotBits.ofWords_word
#audit_axioms ProtogaLattice.Exec.Memory.Words.scanWidth_pos
#audit_axioms ProtogaLattice.Exec.Memory.Words.memoryCount_eq
#audit_axioms ProtogaLattice.Exec.Memory.Words.aux_bounds
#audit_axioms ProtogaLattice.Exec.Memory.Words.count_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_carryIn
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_carryOut
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_proposal
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_isOpen
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_openInverse
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_isClose
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_closeInverse
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_etaFresh
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_seenPrev
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_idxEff
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_op
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_initial
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_final
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_tail
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.tail_order
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_appIn
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_appOut
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_aux
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_tsBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_segBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_opsProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_scanProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_auxAt
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_cnt
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_start
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.length_words
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordOf_words
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.ofWords_words
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.auxHonest_words
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.decode_words
#audit_axioms ProtogaLattice.Exec.Memory.reach_startCarry
#audit_axioms ProtogaLattice.Exec.Memory.two_pow_lt_modulus
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.n_lt
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.wTs_small
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.sMax_small
#audit_axioms ProtogaLattice.Exec.Memory.Geometry.bOps_small
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.cIn_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.cOut_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.arm
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.modulus_ne_one
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_true
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_false
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.toBool_one
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.chunkValue_replicate
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsNat_lt_of_high_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsNat_zero
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsWord_inj
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.slotBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.padTail
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.PolyRows.wellFormed
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.slotRows
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.mem_activeOps_exists
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.take_succ_ofFn
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.records_ops
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.cntBefore_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.activeLength_le
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.activeFresh
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.activeCount_records
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.boundary
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.stepRows
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.readDigest_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.startProduct_open
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.startProduct_continue
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.carry_ext
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.segBelow
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.opened
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.bitsWord_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.rt_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.vr_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.vw_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.globalIndex_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.wt_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.idxEff_lt
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.readProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.writeProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanBits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanValue_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanStamp_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.scanIndex_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.take_scans
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.take_scans_length
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.initialProducts
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.finalProducts
#audit_axioms ProtogaLattice.Exec.Memory.chainLink_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.outCarry_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.inTs
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.inSeg
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.inMemRoot
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.opsLaneBits_bits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.scanLaneBits_bits
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.inTs_lt
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.idxOut_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.tsOut_val
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.stepped
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.advanced
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.finished
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.reachOut
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.invoke
#audit_axioms ProtogaLattice.Exec.Memory.Rows.appRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.armRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.auxHonest_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.bitRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.closeRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.cntBefore_eval
#audit_axioms ProtogaLattice.Exec.Memory.Rows.cnt_chain_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_joinChecks
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_two
#audit_axioms ProtogaLattice.Exec.Memory.Rows.joinChecks_eq
#audit_axioms ProtogaLattice.Exec.Memory.Rows.opsProduct_eval
#audit_axioms ProtogaLattice.Exec.Memory.Rows.polyRows_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.scanProduct_eval
#audit_axioms ProtogaLattice.Exec.Memory.Rows.scanRows_iff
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
#audit_axioms ProtogaLattice.Exec.Memory.Expr.varsSatisfy_subst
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
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_finalLane
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_finalStamp
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_finalValue
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_globalIndex
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_initialLane
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_initialStamp
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_initialValue
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_opLane
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_opsProductAfter_succ
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_opsProductAfter_zero
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_rt
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_scanIndex
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_scanProductAfter_succ
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_scanProductAfter_zero
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_segWord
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
#audit_axioms ProtogaLattice.Exec.Memory.blocks_injective
#audit_axioms ProtogaLattice.Exec.Memory.blocks_small
#audit_axioms ProtogaLattice.Exec.Memory.carryVector_decodeCarry
#audit_axioms ProtogaLattice.Exec.Memory.carryVector_injective
#audit_axioms ProtogaLattice.Exec.Memory.carryWords_length
#audit_axioms ProtogaLattice.Exec.Memory.chainTag_injective
#audit_axioms ProtogaLattice.Exec.Memory.chunk_word
#audit_axioms ProtogaLattice.Exec.Memory.chunks_block_head
#audit_axioms ProtogaLattice.Exec.Memory.chunks_block_ne_nil
#audit_axioms ProtogaLattice.Exec.Memory.chunks_injective
#audit_axioms ProtogaLattice.Exec.Memory.chunks_length
#audit_axioms ProtogaLattice.Exec.Memory.collision_transcript
#audit_axioms ProtogaLattice.Exec.Memory.decodeCarry_canonical
#audit_axioms ProtogaLattice.Exec.Memory.decodeCarry_carryVector
#audit_axioms ProtogaLattice.Exec.Memory.digest_ext
#audit_axioms ProtogaLattice.Exec.Memory.etaInputBlocks_injective
#audit_axioms ProtogaLattice.Exec.Memory.headerTag_injective
#audit_axioms ProtogaLattice.Exec.Memory.natWord_injective
#audit_axioms ProtogaLattice.Exec.Memory.natWord_of_val
#audit_axioms ProtogaLattice.Exec.Memory.natWord_one
#audit_axioms ProtogaLattice.Exec.Memory.natWord_val
#audit_axioms ProtogaLattice.Exec.Memory.natWord_zero
#audit_axioms ProtogaLattice.Exec.Memory.ofWords_digestWords
#audit_axioms ProtogaLattice.Exec.Memory.ofWords_initRootWords
#audit_axioms ProtogaLattice.Exec.Memory.ofWords_memoryRoot
#audit_axioms ProtogaLattice.Exec.Memory.packed_injective
#audit_axioms ProtogaLattice.Exec.Memory.poseidon2_soundness
#audit_axioms ProtogaLattice.Exec.Memory.runCollision_transcript
#audit_axioms ProtogaLattice.Exec.Memory.stateWords_eq_or_collision
#audit_axioms ProtogaLattice.Exec.Memory.stateWords_length
#audit_axioms ProtogaLattice.Exec.Memory.field_segment_fingerprint_bound

#audit_axioms ProtogaLattice.Exec.Memory.FirstPlan.fits
#audit_axioms ProtogaLattice.Exec.Memory.Honest.carryVector_products
#audit_axioms ProtogaLattice.Exec.Memory.Honest.eta_copy
#audit_axioms ProtogaLattice.Exec.Memory.Honest.padFields
#audit_axioms ProtogaLattice.Exec.Memory.MemoryApp.reads_vec
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_copies
#audit_axioms ProtogaLattice.Exec.Memory.Rows.hold_four
#audit_axioms ProtogaLattice.Exec.Memory.Rows.productRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.selectRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.Rows.startRow_iff
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.RowsHold.padFields
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.readCopies_eq
#audit_axioms ProtogaLattice.Exec.Memory.StepWitness.wordAt_gatedWt
#audit_axioms ProtogaLattice.Exec.Memory.Sym.eval_eta
#audit_axioms ProtogaLattice.Exec.Memory.copies_ext
#audit_axioms ProtogaLattice.Exec.Memory.field_card
#audit_axioms ProtogaLattice.Exec.Memory.field_copiesBadChallenges_frequency
#audit_axioms ProtogaLattice.Exec.Memory.field_memoryRound_sound
#audit_axioms ProtogaLattice.Exec.Memory.fingerprintF_eq
#audit_axioms ProtogaLattice.Exec.Memory.fingerprintF_pad
#audit_axioms ProtogaLattice.Exec.Memory.natWord_eq_cast

#audit_axioms ProtogaLattice.Exec.FqCCS.rowSlice_mulVec
#audit_axioms ProtogaLattice.Exec.FqCCS.rowSlice_value
#audit_axioms ProtogaLattice.Exec.FqCCS.rowValC_past_last
#audit_axioms ProtogaLattice.Exec.FqCCS.satC_rowSlices

end ProtogaLattice.Tests.ExecMemory
