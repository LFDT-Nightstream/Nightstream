import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# Memory checking's model for Starstream's runs: Nebula's soundness, its bound and its game

DR-029 (`paper/decisions/DR-029-starstream-prover.md`, unit S3) and DR-033
(`paper/decisions/DR-033-superneo-configuration.md`, item 2). `Spec/Nebula/Memory/` ports
SuperNeo's Nebula memory checking at `4630ccf` and restates its bound for DR-033's three
independent copies over `F` and the 120-bit target; `Spec.Parameters.Memory` holds the WASM sizes'
numbers. Each target states theorems
of the library as they are, or composes them at v1. `ExecMemory` states the circuit that refines
the model and memory checking on the IVC.

* `WholeRunMemorySound`, `WholeRunMemoryComplete`: Nebula's deterministic memory soundness and
  completeness for DR-037's whole-run check, with one proposal, one challenge and one close per
  run, for any challenge ring, digests and hash.
* `WholeRunMemoryFraming`: whole-run soundness with the Poseidon2 chains at v1, whose framing
  separates chain indices up to `S_max · N`.
* `MemoryFingerprint`: the bound for one copy, `m` challenges of `K`, and for independent copies
  over `Fin copies → K`, each copy's close equation and a `(m / |K|)^copies` share.
* `WholeRunMemoryRound`, `V1WholeRunMemoryRound`: DR-037's whole-run round under state
  restoration, and at v1 on a maximal Small run its 142 bits a query.
* `SegmentedMemorySound`, `SegmentedMemoryComplete`, `SegmentedMemoryRound`, `V1SegmentedMemoryRound`:
  DR-038's Route A, runs in segments chained by a handoff root with timestamps from `0` in each segment,
  its soundness, completeness and round, where every segment's challenge is one query, and at v1 on
  Small segments 142 bits a query.
* `SegmentedMemoryFraming`: DR-038's chain with the Poseidon2 chains at v1, whose alternative is a
  Poseidon2 transcript collision within one segment, and whose segments absorb pairwise different
  challenge transcripts when there are at most `q` of them.
* `V1SegmentedMemoryRoundCap`: the round on Small's geometry at DR-038's cap of 63 steps a segment,
  267,264 tuples and `2^−137` a query, the most steps whose words stay below `q`.
* `SegmentedMemoryGame`, `V1SegmentedMemoryGame`: DR-038's challenge game for one segment, DR-037's
  game with the segment's index and opened values committed before its challenge, and at v1 on a
  run of at most 87,040 tuples a side, `2^−142` plus the retry term.
* `MemoryGate`, `MemorySetupCheck`: the 138 bits of every geometry that passes SuperNeo's gate
  with three copies over `F`, and rule 6 at the 120-bit target.
* `WholeRunMemoryGame`, `V1WholeRunMemoryGame`: DR-037's whole-run challenge game, where the records
  come after the run's one challenge, with its bound for independent copies and its retry argument,
  and at v1 on a run of at most 87,040 tuples a side, `2^−142` plus the retry term, each retry
  disagreement a Poseidon2 transcript collision.
* `MemoryEventBinding`, `MemoryBatchSlots`: catalog memory events bound to Nebula's accesses, and
  through batched catalogs and slot plans, replay as the WASM relation's Rocq proof assumes.
-/

namespace ProtogaLattice.Tests.ExecMemoryModel

open Finset ProtogaLattice.Protocols ProtogaLattice.Protocols.Memory ProtogaLattice.Protocols.IVC
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Exec

/-- Deterministic soundness of DR-037's whole-run memory check: on a valid plan, a run that the
check accepts is one execution of the program from its images to the statement's final state,
timestamp and memory root, or two of the run's own chain inputs collide, or the run's one challenge
passes its product test while its multisets are not balanced. -/
def WholeRunMemorySound : Prop :=
  ∀ (E Digest σ : Type) [CommRing E] (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (stmt : WholeRun.Statement σ Digest)
    (proposal : Digest × Digest) (run : List (WholeRun.Invocation σ)) (scan : WholeRun.Scan),
    ctx.plan.Valid → WholeRun.Accepts ctx app stmt proposal run scan →
      WholeRun.Attests ctx app stmt run ∨
        WholeRun.RunCollision ctx (WholeRun.view proposal run scan) ∨
        WholeRun.BadChallenge ctx (WholeRun.view proposal run scan)

theorem wholeRunMemorySound : WholeRunMemorySound := fun _ _ _ _ _ _ _ _ _ _ valid accepted =>
  WholeRun.soundness valid accepted

/-- Completeness of DR-037's whole-run memory check: on a valid plan, every execution of
`1 … S_max · N` steps with `B_ops` ports a step has a proposal, a run over its ports and a scan
that the check accepts, for every hash and every challenge function. -/
def WholeRunMemoryComplete : Prop :=
  ∀ (E Digest σ : Type) [CommRing E] (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (s₀ s : σ) (final : Machine)
    (steps : List (List (Option PortAccess))),
    ctx.plan.Valid → (∀ ports ∈ steps, ports.length = ctx.plan.bOps) →
    1 ≤ steps.length ∧ steps.length ≤ ctx.plan.sMax * ctx.plan.n →
    Executes ctx.plan.toGeometry app s₀ (initialMachine ctx.plan) steps s final →
      ∃ (proposal : Digest × Digest) (run : List (WholeRun.Invocation σ)) (scan : WholeRun.Scan),
        WholeRun.Accepts ctx app (WholeRun.honestStatement ctx s₀ s final steps.length) proposal
            run scan ∧
          run.map WholeRun.Invocation.ports = steps

theorem wholeRunMemoryComplete : WholeRunMemoryComplete :=
  fun _ _ _ _ _ _ _ _ _ _ valid width range exec => WholeRun.completeness valid width range exec

open Fin.CommRing in
/-- DR-037's whole-run check with the Poseidon2 chains at v1: when a context uses the Poseidon2
record chains, on a valid plan that fits the field, a run that the check accepts is an execution of
the program, or a Poseidon2 transcript collision between two of the run's own chain inputs, whose
indices reach `S_max · N − 1`, or the run's one challenge passes the product test while its
multisets are not balanced. -/
def WholeRunMemoryFraming : Prop :=
  ∀ (σ : Type) (ctx : Context (Fin 3 → Exec.Memory.F) Exec.Memory.Digest)
    (app : Application ctx.plan.toGeometry σ) (stmt : WholeRun.Statement σ Exec.Memory.Digest)
    (proposal : Exec.Memory.Digest × Exec.Memory.Digest) (run : List (WholeRun.Invocation σ))
    (scan : WholeRun.Scan),
    ctx.hash = Exec.Memory.hash → ctx.plan.Valid → ctx.plan.FitsField Exec.Memory.fieldModulus →
    WholeRun.Accepts ctx app stmt proposal run scan →
      WholeRun.Attests ctx app stmt run ∨
        (∃ a ∈ WholeRun.runInputs ctx (WholeRun.view proposal run scan),
          ∃ b ∈ WholeRun.runInputs ctx (WholeRun.view proposal run scan),
            Exec.Memory.TranscriptCollision (Exec.Memory.blocks a) (Exec.Memory.blocks b)) ∨
        WholeRun.BadChallenge ctx (WholeRun.view proposal run scan)

open Fin.CommRing in
theorem wholeRunMemoryFraming : WholeRunMemoryFraming :=
  fun _ _ _ _ _ _ _ concrete valid fits accepted =>
    Exec.Memory.WholeRun.poseidon2_soundness concrete valid fits accepted

/-- The fingerprint bound: over a finite domain `K` of characteristic `q` above every word of a
geometry, two different multisets of at most `m` of its tuples agree at most `m` challenges; over
`copies` independent copies, `Fin copies → K`, the close equation is each copy's, and at most an
`(m / |K|)^copies` share of the challenges agrees. -/
def MemoryFingerprint : Prop :=
  ∀ (K : Type) [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] (q : ℕ) [CharP K q]
    (p : Geometry), p.FitsWord q → ∀ (A B : Multiset Tuple) (m : ℕ), A ≠ B →
      (∀ τ ∈ A + B, τ.Small p) → Multiset.card A ≤ m → Multiset.card B ≤ m →
        (BadChallenges (E := K) p A B).card ≤ m ∧
          (∀ (copies : ℕ) (η : Fin copies → K) (ms : Multisets),
            ms.ProductEq p η ↔ ∀ c, ms.ProductEq p (η c)) ∧
          ∀ copies : ℕ, ((BadChallenges (E := Fin copies → K) p A B).card : ℝ) /
              Fintype.card (Fin copies → K) ≤ ((m : ℝ) / Fintype.card K) ^ copies

theorem memoryFingerprint : MemoryFingerprint := fun _ _ _ _ _ _ _ p fits _ _ _ different small
    sizeA sizeB =>
  ⟨badChallenges_card fits different small sizeA sizeB, fun _ η ms => productEq_apply p η ms,
    fun _ => copiesBadChallenges_frequency fits different small sizeA sizeB⟩

/-- DR-037's whole-run memory round with independent copies under state restoration: on a valid
plan whose words are below `q`, over `copies` copies of a finite domain `K` of characteristic `q`, a
prover that asks for at most `Q` challenges names a run view and a challenge at which it closes with
at most `S_max · N` steps while its multisets are not balanced with probability at most
`Q (m_run / |K|)^copies`. -/
def WholeRunMemoryRound : Prop :=
  ∀ (K Digest : Type) [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] [Nonempty Digest]
    (q : ℕ) [CharP K q] (copies : ℕ) (ctx : Context (Fin copies → K) Digest), ctx.plan.Valid →
    ctx.plan.FitsWord q → ∀ (s : Strategy (Option (WholeRun.View Digest × (Fin copies → K))))
      (Q : ℕ), prob s (restore (WholeRun.memoryRound ctx) Q [])
          (fun r => ¬ ∀ a, r = some a → ¬ WholeRun.RoundBad ctx a.1 a.2) ≤
        Q * (((ctx.plan.runMaxTuples : ℝ) / Fintype.card K) ^ copies)

theorem wholeRunMemoryRound : WholeRunMemoryRound := by
  intro K Digest _ _ _ _ _ q _ copies ctx valid fits s Q
  exact WholeRun.memoryRound_sound ctx valid fits s Q

/-- The 138 bits of every geometry that passes SuperNeo's gate: from
`S_max · 2 m_mem · 2^109 ≤ q²` with `S_max ≥ 1` and `q ≤ 2^64`, three copies over `F` with
`|F| = q` give `S_max (m_mem / |F|)^3 ≤ 2^−138` and, for each query, `(m_mem / |F|)^3 ≤ 2^−138`. -/
def MemoryGate : Prop :=
  ∀ S m q k : ℕ, k = q → 1 ≤ S → 0 < q → q ≤ 2 ^ 64 → S * (2 * m) * 2 ^ 109 ≤ q ^ 2 →
    (S : ℝ) * ((m : ℝ) / k) ^ 3 ≤ 1 / 2 ^ 138 ∧ ((m : ℝ) / k) ^ 3 ≤ 1 / 2 ^ 138

theorem memoryGate : MemoryGate := fun _ _ _ _ card pos positive small gate =>
  gate_round_error card pos positive small gate

/-- Rule 6 at the 120-bit target and the gate: a geometry keeps rule 6 exactly when its `S_max`
segments' error with three copies over `F` is at most `2^−120`, and the error is at most
`2^−segmentBits`. -/
def MemorySetupCheck : Prop :=
  ∀ (q : ℕ) (p : Geometry), 0 < q →
    (p.Secure q ↔ (p.sMax : ℝ) * ((p.maxTuples : ℝ) / (q : ℝ)) ^ 3 ≤ 1 / 2 ^ 120) ∧
    (0 < p.segmentError → p.segmentError ≤ q ^ 3 → p.segmentError * 2 ^ p.segmentBits q ≤ q ^ 3)

theorem memorySetupCheck : MemorySetupCheck := fun _ p positive =>
  ⟨p.secure_iff positive, p.segmentError_le⟩

/-- DR-037's whole-run challenge game with independent copies: on a valid plan whose words are
below `q`, over `copies` copies of a finite domain `K` of characteristic `q`, an accepted run whose
transcript input is the one committed before its one challenge passes the product test with
unbalanced multisets at most `(m_run / |K|)^copies` plus the average retry-disagreement term of the
time, each retry disagreement exhibits a collision among the chain inputs of two accepted runs for
the same committed input, and those inputs are canonical below `S_max · N`. -/
def WholeRunMemoryGame : Prop :=
  ∀ (K Digest σ Coins : Type) [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] [Fintype Coins]
    (q : ℕ) [CharP K q] (copies : ℕ) (ctx : Context (Fin copies → K) Digest)
    (app : Application ctx.plan.toGeometry σ)
    (g : WholeRun.ChallengeGame (Fin copies → K) Digest σ Coins), ctx.plan.Valid →
    ctx.plan.FitsWord q →
      Memory.freq (g.Bad ctx app) ≤
          ((ctx.plan.runMaxTuples : ℚ≥0) / Fintype.card K) ^ copies + g.retryTerm ctx app ∧
        (∀ c : Coins, ∀ r ∈ disagreements (g.play ctx app c) (WholeRun.Unbalanced ctx),
          ∃ v v', g.play ctx app c r.1 = some v ∧ g.play ctx app c r.2 = some v' ∧
            CollisionIn ctx.hash (v.chainInputs ctx) (v'.chainInputs ctx)) ∧
        ∀ (c : Coins) (η : Fin copies → K) (v : WholeRun.View Digest), g.play ctx app c η = some v →
          ∀ x ∈ v.chainInputs ctx, x.Canonical ctx.plan.laneLength (ctx.plan.sMax * ctx.plan.n)

theorem wholeRunMemoryGame : WholeRunMemoryGame := by
  intro K Digest σ Coins _ _ _ _ _ q _ copies ctx app g valid fits
  exact ⟨g.bad_frequency ctx app valid fits, g.disagreement_collision ctx app valid fits,
    g.play_canonical ctx app valid⟩

open Fin.CommRing in
/-- DR-037's whole-run challenge game at v1: over three copies of `F = F_q` with
`q = 2^64 − 59` and the Poseidon2 chains, on a valid plan whose words and lanes fit the field and
whose whole run has at most 87,040 tuples a side, an accepted run whose transcript input is the one
committed before its one challenge passes the product test with unbalanced multisets at most
`2^−142` plus the average retry-disagreement term of the time, and each retry disagreement is a
Poseidon2 transcript collision between the chain inputs of two accepted runs for the same committed
input. -/
def V1WholeRunMemoryGame : Prop :=
  ∀ (σ Coins : Type) [Fintype Coins] (ctx : Context (Fin 3 → Exec.Memory.F) Exec.Memory.Digest)
    (app : Application ctx.plan.toGeometry σ)
    (g : WholeRun.ChallengeGame (Fin 3 → Exec.Memory.F) Exec.Memory.Digest σ Coins),
    ctx.hash = Exec.Memory.hash → ctx.plan.Valid → ctx.plan.FitsWord Exec.Memory.fieldModulus →
    ctx.plan.FitsField Exec.Memory.fieldModulus → ctx.plan.runMaxTuples ≤ 87040 →
      Memory.freq (g.Bad ctx app) ≤ 1 / 2 ^ 142 + g.retryTerm ctx app ∧
        ∀ c : Coins, ∀ r ∈ disagreements (g.play ctx app c) (WholeRun.Unbalanced ctx),
          ∃ v v', g.play ctx app c r.1 = some v ∧ g.play ctx app c r.2 = some v' ∧
            ∃ a ∈ v.chainInputs ctx, ∃ b ∈ v'.chainInputs ctx,
              Exec.Memory.TranscriptCollision (Exec.Memory.blocks a) (Exec.Memory.blocks b)

theorem v1WholeRunMemoryGame : V1WholeRunMemoryGame :=
  fun _ _ _ ctx app g concrete valid fitsWord fitsField small =>
    Claims.Nebula.wholeRun_bad_frequency_v1 ctx app g concrete valid fitsWord fitsField small

/-- Memory events bound to Nebula: when a catalog's binding gives each memory a region of its
namespace and the regions do not overlap, every event's address lies in its region, the initial
state is the plan's images there, and the bound accesses of an execution list the trace's events in
an order that keeps each dependent pair, the trace's events replay from the initial state to a
catalog state that agrees with the final machine's memory on every live mapped cell, so the trace is
`MemoryConsistent`, the Rocq proof's assumption. -/
def MemoryEventBinding : Prop :=
  ∀ (q : ℕ) (catalog : List MemoryTrace.MemorySpec) (b : MemoryTrace.Binding) (p : Plan) (σ : Type)
    (app : Application p.toGeometry σ) (s s' : σ) (final : Machine)
    (steps : List (List (Option PortAccess))) (initial : MemoryTrace.MemoryState)
    (rows : List (MemoryTrace.Witness q)) (order : List MemoryTrace.Event),
    Executes p.toGeometry app s (initialMachine p) steps s' final → b.Disjoint catalog →
    (∀ e ∈ MemoryTrace.eventsForTrace catalog rows, b.InRange e.memory e.address) →
    b.Initial catalog p initial → MemoryTrace.Reorders (MemoryTrace.eventsForTrace catalog rows) order →
    List.Forall₂ (b.Binds catalog) order (steps.flatMap fun ports => ports.filterMap id) →
      (∃ state, MemoryTrace.Replay initial (MemoryTrace.eventsForTrace catalog rows) state ∧
        MemoryTrace.Agrees p.toGeometry catalog b state final.memory) ∧
      MemoryTrace.MemoryConsistent catalog initial rows

theorem memoryEventBinding : MemoryEventBinding :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ exec disjoint inRange start reorders bound =>
    ⟨MemoryTrace.agrees_of_executes exec disjoint inRange start reorders bound,
      MemoryTrace.memoryConsistent_of_executes exec disjoint inRange start reorders bound⟩

/-- Batched catalogs and slot plans: for a catalog with distinct memory ids, application rows
batched into steps, and steps whose slot plans obey rules 5, 1 and 2 with their active ports bound
to an execution's accesses, the rows' events replay from the initial state. -/
def MemoryBatchSlots : Prop :=
  ∀ (q : ℕ) (catalog : List MemoryTrace.MemorySpec) (k : ℕ) (shift : ℕ → MemoryTrace.Column →
      MemoryTrace.Column) (b : MemoryTrace.Binding) (p : Plan) (σ : Type)
    (app : Application p.toGeometry σ) (s s' : σ) (final : Machine)
    (steps : List (List (Option PortAccess))) (initial : MemoryTrace.MemoryState)
    (witnesses : List (MemoryTrace.Witness q)) (rows : List (List (MemoryTrace.Witness q)))
    (plan : List (List ℕ)),
    Executes p.toGeometry app s (initialMachine p) steps s' final →
    (catalog.map MemoryTrace.MemorySpec.memoryId).Nodup →
    List.Forall₂ (MemoryTrace.HoldsRows catalog k shift) witnesses rows → b.Disjoint catalog →
    (∀ e ∈ MemoryTrace.eventsForTrace catalog rows.flatten, b.InRange e.memory e.address) →
    b.Initial catalog p initial →
    List.Forall₂ (fun step ports =>
        MemoryTrace.SlotOrder (MemoryTrace.batchCatalog catalog k shift) step plan ∧
        List.Forall₂ (b.Binds catalog)
          (MemoryTrace.slotEvents (MemoryTrace.batchCatalog catalog k shift) step plan)
          (ports.filterMap id)) witnesses steps →
      MemoryTrace.MemoryConsistent catalog initial rows.flatten

theorem memoryBatchSlots : MemoryBatchSlots :=
  fun _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ exec distinct holds disjoint inRange start bound =>
    MemoryTrace.memoryConsistent_of_slotOrder_executes exec distinct holds disjoint inRange start
      bound

open Fin.CommRing in
/-- DR-037's whole-run memory round at v1: over three copies of `F = F_q` with `q = 2^64 − 59`, on a
valid plan with the geometry of the Small WASM size, a prover that asks for at most `Q` challenges
breaks the round with probability at most `Q (87,040 / q)^3`, and each query at most `2^−142`. -/
def V1WholeRunMemoryRound : Prop :=
  ∀ (Digest : Type) [Nonempty Digest] (ctx : Context (Fin 3 → Exec.Memory.F) Digest),
    ctx.plan.toGeometry = Params.WasmSize.small.geometry → ctx.plan.Valid →
    ∀ (s : Strategy (Option (WholeRun.View Digest × (Fin 3 → Exec.Memory.F)))) (Q : ℕ),
      prob s (restore (WholeRun.memoryRound ctx) Q [])
          (fun r => ¬ ∀ a, r = some a → ¬ WholeRun.RoundBad ctx a.1 a.2) ≤
        Q * (((87040 : ℝ) / Params.v1Modulus) ^ 3) ∧
      ((87040 : ℝ) / Params.v1Modulus) ^ 3 ≤ 1 / 2 ^ 142

open Fin.CommRing in
theorem v1WholeRunMemoryRound : V1WholeRunMemoryRound := by
  intro Digest _ ctx small valid s Q
  have fits : ctx.plan.FitsWord Params.v1Modulus := by
    show ctx.plan.toGeometry.FitsWord _
    rw [small]
    exact Params.WasmSize.fits .small
  have count : ctx.plan.runMaxTuples = 87040 := by
    show ctx.plan.toGeometry.runMaxTuples = _
    rw [small]
    exact Params.WasmSize.small_runMaxTuples.1
  have bound := WholeRun.memoryRound_sound (K := Exec.Memory.F) ctx valid fits s Q
  rw [Exec.Memory.field_card, count, Nat.cast_ofNat] at bound
  have query := Params.wholeRun_query_error (le_refl 87040)
  rw [Nat.cast_ofNat] at query
  exact ⟨bound, query⟩

/-- Deterministic soundness of DR-038's segmented memory check: on a valid plan, an accepted chain of
segments is one execution of the program over every segment's steps from its images to the statement's
final state, whose final values have the statement's handoff root and whose steps split into the
statement's count of segments of `1 … S_max · N` steps, or one segment's own chain inputs collide, or
one segment's challenge passes its product test while its multisets are not balanced. -/
def SegmentedMemorySound : Prop :=
  ∀ (E Digest σ : Type) [CommRing E] (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (stmt : Segmented.Statement σ Digest)
    (segments : List (Segmented.Segment σ Digest)),
    ctx.plan.Valid → Segmented.Accepts ctx app stmt segments →
      Segmented.Attests ctx app stmt segments ∨
        ∃ v ∈ Segmented.chainViews ctx segments, Segmented.Collision ctx v ∨ Segmented.BadChallenge ctx v

theorem segmentedMemorySound : SegmentedMemorySound := fun _ _ _ _ _ _ _ _ valid accepted =>
  Segmented.soundness valid accepted

/-- Completeness of DR-038's segmented memory check: on a valid plan, an execution split into segments
of `1 … S_max · N` steps of port width `B_ops` has segments with the same ports that the check
accepts, for every hash and challenge function, handing off the root of the final values. -/
def SegmentedMemoryComplete : Prop :=
  ∀ (E Digest σ : Type) [CommRing E] (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (s₀ s : σ) (final : Machine)
    (parts : List (List (List (Option PortAccess)))),
    ctx.plan.Valid → (∀ part ∈ parts, Segmented.PartShaped ctx.plan part) → parts ≠ [] →
    Executes ctx.plan.toGeometry app s₀ (initialMachine ctx.plan) parts.flatten s final →
      ∃ segments : List (Segmented.Segment σ Digest),
        Segmented.Accepts ctx app
            ⟨parts.length, s₀, s,
              memoryRoot ctx.hash ctx.plan.toGeometry ctx.planDigest (Segmented.handoff final.memory)⟩
            segments ∧
          segments.map Segmented.Segment.ports = parts

theorem segmentedMemoryComplete : SegmentedMemoryComplete :=
  fun _ _ _ _ _ _ _ _ _ _ valid shaped nonempty exec =>
    Segmented.completeness valid shaped nonempty exec

/-- DR-038's segmented memory round with independent copies under state restoration: each bad
challenge of a segment of an accepted chain is a wrong outcome of the round at that segment's index,
opening root and run view, and on a valid plan whose words are below `q`, a prover that names at
most `Q` round views across all segments gets a wrong outcome with probability at most
`Q (m_run / |K|)^copies`. -/
def SegmentedMemoryRound : Prop :=
  ∀ (K Digest σ : Type) [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] [Nonempty Digest]
    (q : ℕ) [CharP K q] (copies : ℕ) (ctx : Context (Fin copies → K) Digest), ctx.plan.Valid →
    ctx.plan.FitsWord q →
      (∀ (app : Application ctx.plan.toGeometry σ) (stmt : Segmented.Statement σ Digest)
          (segments : List (Segmented.Segment σ Digest)), Segmented.Accepts ctx app stmt segments →
          ∀ v ∈ Segmented.chainViews ctx segments, Segmented.BadChallenge ctx v →
            Segmented.SegmentRoundBad ctx (v.round ctx) (v.eta ctx)) ∧
      ∀ (s : Strategy (Option (Segmented.RoundView Digest × (Fin copies → K)))) (Q : ℕ),
        prob s (restore (Segmented.segmentRound ctx) Q [])
            (fun r => ¬ ∀ a, r = some a → ¬ Segmented.SegmentRoundBad ctx a.1 a.2) ≤
          Q * (((ctx.plan.runMaxTuples : ℝ) / Fintype.card K) ^ copies)

theorem segmentedMemoryRound : SegmentedMemoryRound := by
  intro K Digest σ _ _ _ _ _ q _ copies ctx valid fits
  obtain ⟨bad, bound⟩ := Segmented.chain_round (σ := σ) ctx valid fits
  exact ⟨fun _ _ _ accepted => bad accepted, bound⟩

open Fin.CommRing in
/-- DR-038's segmented memory round at v1: over three copies of `F = F_q` with `q = 2^64 − 59`, on a
valid plan with the geometry of the Small WASM size, a prover that asks for at most `Q` challenges
across all segments gets a wrong outcome with probability at most `Q (87,040 / q)^3`, and each query
at most `2^−142`. -/
def V1SegmentedMemoryRound : Prop :=
  ∀ (Digest : Type) [Nonempty Digest] (ctx : Context (Fin 3 → Exec.Memory.F) Digest),
    ctx.plan.toGeometry = Params.WasmSize.small.geometry → ctx.plan.Valid →
    ∀ (s : Strategy (Option (Segmented.RoundView Digest × (Fin 3 → Exec.Memory.F)))) (Q : ℕ),
      prob s (restore (Segmented.segmentRound ctx) Q [])
          (fun r => ¬ ∀ a, r = some a → ¬ Segmented.SegmentRoundBad ctx a.1 a.2) ≤
        Q * (((87040 : ℝ) / Params.v1Modulus) ^ 3) ∧
      ((87040 : ℝ) / Params.v1Modulus) ^ 3 ≤ 1 / 2 ^ 142

open Fin.CommRing in
theorem v1SegmentedMemoryRound : V1SegmentedMemoryRound := by
  intro Digest _ ctx small valid s Q
  have fits : ctx.plan.FitsWord Params.v1Modulus := by
    show ctx.plan.toGeometry.FitsWord _
    rw [small]
    exact Params.WasmSize.fits .small
  have count : ctx.plan.runMaxTuples = 87040 := by
    show ctx.plan.toGeometry.runMaxTuples = _
    rw [small]
    exact Params.WasmSize.small_runMaxTuples.1
  have bound := Segmented.segmentRound_sound (K := Exec.Memory.F) ctx valid fits s Q
  rw [Exec.Memory.field_card, count, Nat.cast_ofNat] at bound
  have query := Params.wholeRun_query_error (le_refl 87040)
  rw [Nat.cast_ofNat] at query
  exact ⟨bound, query⟩

open Fin.CommRing in
/-- DR-038's chain of segments with the Poseidon2 chains at v1: when a context uses the Poseidon2
record chains, on a valid plan that fits the field, a chain that the check accepts is an execution of
the program from the plan images, or a Poseidon2 transcript collision between two of one segment's
own chain inputs, or one segment's challenge passes the product test while its multisets are not
balanced. The chain's segments carry the indices `0, 1, …` in order, and with at most `q` segments
they absorb pairwise different challenge transcripts. -/
def SegmentedMemoryFraming : Prop :=
  ∀ (σ : Type) (ctx : Context (Fin 3 → Exec.Memory.F) Exec.Memory.Digest)
    (app : Application ctx.plan.toGeometry σ) (stmt : Segmented.Statement σ Exec.Memory.Digest)
    (segments : List (Segmented.Segment σ Exec.Memory.Digest)),
    ctx.hash = Exec.Memory.hash → ctx.plan.Valid → ctx.plan.FitsField Exec.Memory.fieldModulus →
    Segmented.Accepts ctx app stmt segments →
      (Segmented.Attests ctx app stmt segments ∨
        ∃ v ∈ Segmented.chainViews ctx segments,
          (∃ a ∈ v.inputs ctx, ∃ b ∈ v.inputs ctx,
            Exec.Memory.TranscriptCollision (Exec.Memory.blocks a) (Exec.Memory.blocks b)) ∨
          Segmented.BadChallenge ctx v) ∧
        (Segmented.chainViews ctx segments).map Segmented.SegmentView.index =
          List.range stmt.segments ∧
        (stmt.segments ≤ Exec.Memory.fieldModulus →
          ((Segmented.chainViews ctx segments).map fun v =>
            Exec.Memory.etaInputBlocks
              (Segmented.etaInput ctx v.index (v.root ctx) v.view.proposal)).Nodup)

open Fin.CommRing in
theorem segmentedMemoryFraming : SegmentedMemoryFraming :=
  fun _ _ _ _ _ concrete valid fits accepted =>
    Claims.Nebula.segmented_poseidon2_sound concrete valid fits accepted

open Fin.CommRing in
/-- DR-038's segmented memory round at v1 at its cap on Small: a segment has at most the plan's
`S_max · N` steps, and Small's geometry with `S_max = 63` is the longest whose tuple words stay below
`q`, where `64` is not. Over three copies of `F = F_q` with `q = 2^64 − 59`, on a valid plan with
that geometry, a prover that asks for at most `Q` challenges across all segments gets a wrong
outcome with probability at most `Q (267,264 / q)^3`, and each query at most `2^−137`. -/
def V1SegmentedMemoryRoundCap : Prop :=
  (Params.WasmSize.small.geometryWith 63).sMax * (Params.WasmSize.small.geometryWith 63).n = 63 ∧
    (Params.WasmSize.small.geometryWith 63).FitsWord Params.v1Modulus ∧
    ¬ (Params.WasmSize.small.geometryWith 64).FitsWord Params.v1Modulus ∧
    ∀ (Digest : Type) [Nonempty Digest] (ctx : Context (Fin 3 → Exec.Memory.F) Digest),
      ctx.plan.toGeometry = Params.WasmSize.small.geometryWith 63 → ctx.plan.Valid →
      ∀ (s : Strategy (Option (Segmented.RoundView Digest × (Fin 3 → Exec.Memory.F)))) (Q : ℕ),
        prob s (restore (Segmented.segmentRound ctx) Q [])
            (fun r => ¬ ∀ a, r = some a → ¬ Segmented.SegmentRoundBad ctx a.1 a.2) ≤
          Q * (((267264 : ℝ) / Params.v1Modulus) ^ 3) ∧
        ((267264 : ℝ) / Params.v1Modulus) ^ 3 ≤ 1 / 2 ^ 137

open Fin.CommRing in
theorem v1SegmentedMemoryRoundCap : V1SegmentedMemoryRoundCap := by
  obtain ⟨-, fits63, fits64, steps, count63, query⟩ := Params.WasmSize.small_segmentCap
  refine ⟨steps, fits63, fits64, ?_⟩
  intro Digest _ ctx cap valid s Q
  have fits : ctx.plan.FitsWord Params.v1Modulus := by
    show ctx.plan.toGeometry.FitsWord _
    rw [cap]
    exact fits63
  have count : ctx.plan.runMaxTuples = 267264 := by
    show ctx.plan.toGeometry.runMaxTuples = _
    rw [cap]
    exact count63
  have bound := Segmented.segmentRound_sound (K := Exec.Memory.F) ctx valid fits s Q
  rw [Exec.Memory.field_card, count, Nat.cast_ofNat] at bound
  rw [count63, Nat.cast_ofNat] at query
  exact ⟨bound, query⟩

/-- DR-038's challenge game for one segment with independent copies: DR-037's whole-run game, where
the prover also commits the segment's index and the values it opens from before the challenge. On a
valid plan whose words are below `q`, for opened values that are words, over `copies` copies of a
finite domain `K` of characteristic `q`, an accepted segment whose transcript input is the one
committed before its challenge passes the product test with unbalanced multisets at most
`(m_run / |K|)^copies` plus the average retry-disagreement term of the time, each retry
disagreement exhibits a collision among the chain inputs of two accepted segments for the same
committed input, and those inputs are canonical below `S_max · N`. -/
def SegmentedMemoryGame : Prop :=
  ∀ (K Digest σ Coins : Type) [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] [Fintype Coins]
    (q : ℕ) [CharP K q] (copies : ℕ) (ctx : Context (Fin copies → K) Digest)
    (app : Application ctx.plan.toGeometry σ)
    (g : Segmented.ChallengeGame (Fin copies → K) Digest σ Coins), ctx.plan.Valid →
    ctx.plan.FitsWord q → (∀ c, ∀ a < ctx.plan.cells, (g.opening c a).value < 2 ^ 32) →
      Memory.freq (g.Bad ctx app) ≤
          ((ctx.plan.runMaxTuples : ℚ≥0) / Fintype.card K) ^ copies + g.retryTerm ctx app ∧
        (∀ c : Coins,
          ∀ r ∈ disagreements (g.play ctx app c) (WholeRun.Unbalanced (g.context ctx c)),
            ∃ v v', g.play ctx app c r.1 = some v ∧ g.play ctx app c r.2 = some v' ∧
              CollisionIn ctx.hash (v.chainInputs (g.context ctx c))
                (v'.chainInputs (g.context ctx c))) ∧
        ∀ (c : Coins) (η : Fin copies → K) (v : WholeRun.View Digest), g.play ctx app c η = some v →
          ∀ x ∈ v.chainInputs (g.context ctx c),
            x.Canonical ctx.plan.laneLength (ctx.plan.sMax * ctx.plan.n)

theorem segmentedMemoryGame : SegmentedMemoryGame := by
  intro K Digest σ Coins _ _ _ _ _ q _ copies ctx app g valid fits words
  exact ⟨g.bad_frequency ctx app valid fits words, g.disagreement_collision ctx app valid fits words,
    g.play_canonical ctx app valid words⟩

open Fin.CommRing in
/-- DR-038's segment challenge game at v1: over three copies of `F = F_q` with `q = 2^64 − 59` and
the Poseidon2 chains, on a valid plan whose words and lanes fit the field and whose whole run has at
most 87,040 tuples a side, for opened values that are words, an accepted segment whose transcript
input is the one committed before its challenge passes the product test with unbalanced multisets
at most `2^−142` plus the average retry-disagreement term of the time, and each retry disagreement
is a Poseidon2 transcript collision between the chain inputs of two accepted segments for the same
committed input. -/
def V1SegmentedMemoryGame : Prop :=
  ∀ (σ Coins : Type) [Fintype Coins] (ctx : Context (Fin 3 → Exec.Memory.F) Exec.Memory.Digest)
    (app : Application ctx.plan.toGeometry σ)
    (g : Segmented.ChallengeGame (Fin 3 → Exec.Memory.F) Exec.Memory.Digest σ Coins),
    ctx.hash = Exec.Memory.hash → ctx.plan.Valid → ctx.plan.FitsWord Exec.Memory.fieldModulus →
    ctx.plan.FitsField Exec.Memory.fieldModulus → ctx.plan.runMaxTuples ≤ 87040 →
    (∀ c, ∀ a < ctx.plan.cells, (g.opening c a).value < 2 ^ 32) →
      Memory.freq (g.Bad ctx app) ≤ 1 / 2 ^ 142 + g.retryTerm ctx app ∧
        ∀ c : Coins,
          ∀ r ∈ disagreements (g.play ctx app c) (WholeRun.Unbalanced (g.context ctx c)),
            ∃ v v', g.play ctx app c r.1 = some v ∧ g.play ctx app c r.2 = some v' ∧
              ∃ a ∈ v.chainInputs (g.context ctx c), ∃ b ∈ v'.chainInputs (g.context ctx c),
                Exec.Memory.TranscriptCollision (Exec.Memory.blocks a) (Exec.Memory.blocks b)

theorem v1SegmentedMemoryGame : V1SegmentedMemoryGame :=
  fun _ _ _ ctx app g concrete valid fitsWord fitsField small words =>
    Claims.Nebula.segmented_bad_frequency_v1 ctx app g concrete valid fitsWord fitsField small words

/-! ## Axiom audit: the targets and every theorem of the Nebula memory and fingerprint modules and `Spec/Parameters/Memory.lean` -/

#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.wholeRunMemorySound
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.wholeRunMemoryComplete
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.wholeRunMemoryFraming
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryFingerprint
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryGate
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.wholeRunMemoryRound
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.v1WholeRunMemoryRound
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.segmentedMemorySound
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.segmentedMemoryComplete
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.segmentedMemoryRound
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.v1SegmentedMemoryRound
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.segmentedMemoryGame
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.segmentedMemoryFraming
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.v1SegmentedMemoryRoundCap
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.v1SegmentedMemoryGame
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memorySetupCheck
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.wholeRunMemoryGame
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.v1WholeRunMemoryGame
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryEventBinding
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryBatchSlots
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.agrees_of_accessAll
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.agrees_of_executes
#audit_axioms ProtogaLattice.Params.WasmSize.geometry_eq
#audit_axioms ProtogaLattice.Params.WasmSize.secure
#audit_axioms ProtogaLattice.Params.WasmSize.segmentBits_eq
#audit_axioms ProtogaLattice.Params.WasmSize.steps_le_cap
#audit_axioms ProtogaLattice.Protocols.Memory.ChallengeGame.card_filter_prod
#audit_axioms ProtogaLattice.Protocols.Memory.Geometry.addrWidth_le
#audit_axioms ProtogaLattice.Protocols.Memory.Geometry.laneLength_lt
#audit_axioms ProtogaLattice.Protocols.Memory.Geometry.secure_iff
#audit_axioms ProtogaLattice.Protocols.Memory.Geometry.segmentBits_eq_iff
#audit_axioms ProtogaLattice.Protocols.Memory.Geometry.segmentError_le
#audit_axioms ProtogaLattice.Protocols.Memory.Geometry.two_pow_addrWidth_le_cells
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.Reorders.append
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.Reorders.insert
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.Reorders.mem
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.Reorders.nil
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.agrees_initial
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.at_cell
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.cell_injective
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.eventStep_swap
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.eventsForRow_eq
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.executes_accessAll
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.filterMap_range
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.filter_eventsForRow_batchCatalog
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.filter_eventsForTrace_batchCatalog
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.filter_portEvents
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.flatMap_if
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.flatMap_ite
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.isRam_batchCatalog
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.length_filter_le
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.memoryConsistent_batchCatalog_iff
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.memoryConsistent_of_accessAll
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.memoryConsistent_of_batched_executes
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.memoryConsistent_of_executes
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.memoryConsistent_of_slotOrder_executes
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.packParts_injective
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.packParts_lt
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.pairwise_of_length_filter
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.portEvent_memory
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.portEvent_shift
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.priorMatches_update
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.reorders_batchCatalog
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.reorders_filterMap
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.reorders_of_filter_eq
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.reorders_of_slotOrder
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.replay_move
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.replay_of_agrees
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.replay_of_reorders
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.replay_of_tagged
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.step_agrees
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.zipIdx_sorted
#audit_axioms ProtogaLattice.Protocols.Memory.chainInputs_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.errors_subset_successes
#audit_axioms ProtogaLattice.Protocols.Memory.initialInputs_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.map_cast_injective
#audit_axioms ProtogaLattice.Protocols.Memory.mem_filter_any
#audit_axioms ProtogaLattice.Protocols.Memory.opsLanes_shape
#audit_axioms ProtogaLattice.Protocols.Memory.ops_eq_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.pack_cast_injective
#audit_axioms ProtogaLattice.Protocols.Memory.retry_count
#audit_axioms ProtogaLattice.Protocols.Memory.retry_expected_calls
#audit_axioms ProtogaLattice.Protocols.Memory.retry_frequency
#audit_axioms ProtogaLattice.Protocols.Memory.scanLanes_shape
#audit_axioms ProtogaLattice.Params.WasmSize.fits
#audit_axioms ProtogaLattice.Params.WasmSize.gate
#audit_axioms ProtogaLattice.Params.WasmSize.maxTuples_eq
#audit_axioms ProtogaLattice.Params.WasmSize.valid
#audit_axioms ProtogaLattice.Params.WasmSize.fieldValid
#audit_axioms ProtogaLattice.Protocols.Memory.CollisionIn.mono
#audit_axioms ProtogaLattice.Protocols.Memory.HashInput.Canonical.mono
#audit_axioms ProtogaLattice.Protocols.Memory.OpSlot.bits_length
#audit_axioms ProtogaLattice.Protocols.Memory.PortAccess.Valid.globalIndex_lt
#audit_axioms ProtogaLattice.Protocols.Memory.ScanSlot.bits_length
#audit_axioms ProtogaLattice.Protocols.Memory.accessAll_append
#audit_axioms ProtogaLattice.Protocols.Memory.accessAll_congr
#audit_axioms ProtogaLattice.Protocols.Memory.accessAll_eq_some
#audit_axioms ProtogaLattice.Protocols.Memory.accessAll_nil
#audit_axioms ProtogaLattice.Protocols.Memory.activeCount_honestRecords
#audit_axioms ProtogaLattice.Protocols.Memory.activeLength_append
#audit_axioms ProtogaLattice.Protocols.Memory.activeOps_access
#audit_axioms ProtogaLattice.Protocols.Memory.activeOps_append
#audit_axioms ProtogaLattice.Protocols.Memory.activeOps_honestSlots
#audit_axioms ProtogaLattice.Protocols.Memory.activeOps_length
#audit_axioms ProtogaLattice.Protocols.Memory.activeOps_length_eq
#audit_axioms ProtogaLattice.Protocols.Memory.activeOps_wt
#audit_axioms ProtogaLattice.Protocols.Memory.activeSlot_fits_rows
#audit_axioms ProtogaLattice.Protocols.Memory.all_add
#audit_axioms ProtogaLattice.Protocols.Memory.apply_below
#audit_axioms ProtogaLattice.Protocols.Memory.apply_congr
#audit_axioms ProtogaLattice.Protocols.Memory.badChallenges_card
#audit_axioms ProtogaLattice.Protocols.Memory.bitsLE_injective
#audit_axioms ProtogaLattice.Protocols.Memory.cell_ext
#audit_axioms ProtogaLattice.Protocols.Memory.cell_lt
#audit_axioms ProtogaLattice.Protocols.Memory.chainInputs_append
#audit_axioms ProtogaLattice.Protocols.Memory.chainRoot_append
#audit_axioms ProtogaLattice.Protocols.Memory.chainRoot_eq_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.chainRoot_nil
#audit_axioms ProtogaLattice.Protocols.Memory.chainState_append
#audit_axioms ProtogaLattice.Protocols.Memory.chainState_index
#audit_axioms ProtogaLattice.Protocols.Memory.chunkTuples_card
#audit_axioms ProtogaLattice.Protocols.Memory.chunkTuples_range'
#audit_axioms ProtogaLattice.Protocols.Memory.chunkTuples_scansOf
#audit_axioms ProtogaLattice.Protocols.Memory.chunkValue_injective
#audit_axioms ProtogaLattice.Protocols.Memory.chunkValue_lt
#audit_axioms ProtogaLattice.Protocols.Memory.coe_map_append
#audit_axioms ProtogaLattice.Protocols.Memory.div_mod_cell
#audit_axioms ProtogaLattice.Protocols.Memory.eqOn_of_snapshot_eq
#audit_axioms ProtogaLattice.Protocols.Memory.eq_of_map_eq
#audit_axioms ProtogaLattice.Protocols.Memory.eq_or_collision_of_length
#audit_axioms ProtogaLattice.Protocols.Memory.executes_padIdle
#audit_axioms ProtogaLattice.Protocols.Memory.executes_trace
#audit_axioms ProtogaLattice.Protocols.Memory.flatMap_injective
#audit_axioms ProtogaLattice.Protocols.Memory.gate_per_query
#audit_axioms ProtogaLattice.Protocols.Memory.gate_round_error
#audit_axioms ProtogaLattice.Protocols.Memory.getD_mem
#audit_axioms ProtogaLattice.Protocols.Memory.header_mem
#audit_axioms ProtogaLattice.Protocols.Memory.honestOps_append
#audit_axioms ProtogaLattice.Protocols.Memory.honestSlots_filterMap
#audit_axioms ProtogaLattice.Protocols.Memory.honestSlots_fit
#audit_axioms ProtogaLattice.Protocols.Memory.honestSlots_length
#audit_axioms ProtogaLattice.Protocols.Memory.honestSlots_ports
#audit_axioms ProtogaLattice.Protocols.Memory.honest_balanced
#audit_axioms ProtogaLattice.Protocols.Memory.initialMemory_fits
#audit_axioms ProtogaLattice.Protocols.Memory.initialScans_eq_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.inputs_subset
#audit_axioms ProtogaLattice.Protocols.Memory.last_mem
#audit_axioms ProtogaLattice.Protocols.Memory.machineAt_cons
#audit_axioms ProtogaLattice.Protocols.Memory.mem_activeOps
#audit_axioms ProtogaLattice.Protocols.Memory.mem_scanTuplesFrom
#audit_axioms ProtogaLattice.Protocols.Memory.memoryLanes_eq
#audit_axioms ProtogaLattice.Protocols.Memory.memoryRoot_congr
#audit_axioms ProtogaLattice.Protocols.Memory.memoryRoot_scanMemory
#audit_axioms ProtogaLattice.Protocols.Memory.opSlot_bits_injective
#audit_axioms ProtogaLattice.Protocols.Memory.opsFactors_append
#audit_axioms ProtogaLattice.Protocols.Memory.opsFactors_eq
#audit_axioms ProtogaLattice.Protocols.Memory.opsLane_injective
#audit_axioms ProtogaLattice.Protocols.Memory.opsLane_length
#audit_axioms ProtogaLattice.Protocols.Memory.pack_injective
#audit_axioms ProtogaLattice.Protocols.Memory.pack_length
#audit_axioms ProtogaLattice.Protocols.Memory.pack_lt
#audit_axioms ProtogaLattice.Protocols.Memory.pack_nil
#audit_axioms ProtogaLattice.Protocols.Memory.pack_of_ne_nil
#audit_axioms ProtogaLattice.Protocols.Memory.padSlot_fits_rows
#audit_axioms ProtogaLattice.Protocols.Memory.port_valid
#audit_axioms ProtogaLattice.Protocols.Memory.productEq_iff
#audit_axioms ProtogaLattice.Protocols.Memory.productEq_of_balanced
#audit_axioms ProtogaLattice.Protocols.Memory.product_add
#audit_axioms ProtogaLattice.Protocols.Memory.product_coe
#audit_axioms ProtogaLattice.Protocols.Memory.replay_below
#audit_axioms ProtogaLattice.Protocols.Memory.replay_ts
#audit_axioms ProtogaLattice.Protocols.Memory.replay_values
#audit_axioms ProtogaLattice.Protocols.Memory.scanFactor_append
#audit_axioms ProtogaLattice.Protocols.Memory.scanFactor_eq
#audit_axioms ProtogaLattice.Protocols.Memory.scanLane_injective
#audit_axioms ProtogaLattice.Protocols.Memory.scanLane_length
#audit_axioms ProtogaLattice.Protocols.Memory.scanMemory_scansOf
#audit_axioms ProtogaLattice.Protocols.Memory.scanOf_congr
#audit_axioms ProtogaLattice.Protocols.Memory.scanOf_eq
#audit_axioms ProtogaLattice.Protocols.Memory.scanSlot_bits_injective
#audit_axioms ProtogaLattice.Protocols.Memory.scanTuplesFrom_length
#audit_axioms ProtogaLattice.Protocols.Memory.scanTuplesFrom_range'
#audit_axioms ProtogaLattice.Protocols.Memory.scansOf_scanMemory
#audit_axioms ProtogaLattice.Protocols.Memory.scansOf_shaped
#audit_axioms ProtogaLattice.Protocols.Memory.scans_eq_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.scans_replay
#audit_axioms ProtogaLattice.Protocols.Memory.segmentOps_access
#audit_axioms ProtogaLattice.Protocols.Memory.segmentOps_length
#audit_axioms ProtogaLattice.Protocols.Memory.segmentOps_wt
#audit_axioms ProtogaLattice.Protocols.Memory.segment_accessAll
#audit_axioms ProtogaLattice.Protocols.Memory.segment_balanced
#audit_axioms ProtogaLattice.Protocols.Memory.segment_ops
#audit_axioms ProtogaLattice.Protocols.Memory.run_sequential
#audit_axioms ProtogaLattice.Protocols.Memory.snapshot_eq
#audit_axioms ProtogaLattice.Protocols.Memory.snapshot_scanMemory
#audit_axioms ProtogaLattice.Protocols.Memory.snapshot_update
#audit_axioms ProtogaLattice.Protocols.Memory.stepAccesses_cons_succ
#audit_axioms ProtogaLattice.Protocols.Memory.stepMultisets_small
#audit_axioms ProtogaLattice.Protocols.Memory.sum_activeCount
#audit_axioms ProtogaLattice.Protocols.Memory.trace_below
#audit_axioms ProtogaLattice.Protocols.Memory.trace_fits
#audit_axioms ProtogaLattice.Protocols.Memory.trace_replay
#audit_axioms ProtogaLattice.Protocols.Memory.trace_ts_le
#audit_axioms ProtogaLattice.Protocols.Memory.trace_ts_lt
#audit_axioms ProtogaLattice.Protocols.Memory.trace_ts_succ
#audit_axioms ProtogaLattice.Protocols.Memory.trace_valid
#audit_axioms ProtogaLattice.Protocols.Memory.trace_values
#audit_axioms ProtogaLattice.Protocols.Memory.zipWith_range_congr
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.advanceAll_fixed
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.advanceAll_opened
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.advanceAll_products
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.advanceAll_seenOps
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.appThread_append
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.callsOf_cons
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.calls_ops
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.chunkTuples_small
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.close_eq_some
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.completeness
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.executes_of_replay
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.finalCarry_close
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.final_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.fingerprint_bound
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.foldlM_step
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.honestRun_app
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.honestRun_ops
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.honestRun_ports
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.honest_closes
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.honest_opsRows
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.honest_runRows
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.memoryRound_avoids
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.memoryRound_density
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.memoryRound_sound
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.openArm_idx
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.openArm_of_ne
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.openArm_start
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.roundBad_of_accepts
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runCalls_append
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runCalls_continue
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runCalls_idx
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runCalls_start
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runInputs_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runOps_eq_segmentOps
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runOps_rows
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runOps_slots
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runOps_small
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.runRows_shaped
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.run_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.segmentOps_eq_runOps
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.soundness
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.stepRows_iff
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.step_idx
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.Binding.eq_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.ChallengeGame.bad_error
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.ChallengeGame.bad_frequency
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.ChallengeGame.disagreement_collision
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.ChallengeGame.play_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.ChallengeGame.play_closes
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.RunStep.Holds.append
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.RunStep.Holds.idx
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.RunStep.chain_holds
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.RunStep.chain_input
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.RunStep.chain_output
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.View.ClosesAt.of_withChallenge
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.View.eq_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.View.multisets_card
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.View.multisets_small
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.ValuesAgree.symm
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.ValuesAgree.trans
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.accessAll_values
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.access_values
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.chainView_roundBad
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.chain_complete
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.chain_round
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.chain_sound
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.chain_steps
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.segmentContext_initRoot
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.segmentRound_avoids
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.segmentRound_density
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.segmentRound_sound
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.segment_closes
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.segment_sound
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.close_segment
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.closesAt_iff
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.completeness
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.eta_segment
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.executes_append
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.executes_split
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.finalCarry_segment
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.fits_of_scansOf
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.handoffPlan_valid
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.handoffScans_shaped
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.handoff_handoff
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.handoff_initialMemory
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.initialMachine_handoffPlan
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.initialMemory_handoffPlan
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.memoryRoot_handoff
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.memoryRoot_handoff_congr
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.openCarry_segment
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.step_relabel
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.foldlM_relabel
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.advanceAll_relabel
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.close_relabel
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.openCarry_root
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.roundBad_iff
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.runInputs_segment
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.scansOf_handoff
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.soundness
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.soundness_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.views_index
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.chainViews_index
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.step_segment
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.valuesAgree_handoff
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.values_executes
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.views_closes
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.ChallengeGame.bad_frequency
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.ChallengeGame.disagreement_collision
#audit_axioms ProtogaLattice.Protocols.Memory.Segmented.ChallengeGame.play_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.freq_le_of_perCoins
#audit_axioms ProtogaLattice.Exec.Memory.field_segmented_bad_frequency
#audit_axioms ProtogaLattice.Exec.Memory.Segmented.poseidon2_soundness
#audit_axioms ProtogaLattice.Exec.Memory.Segmented.index_eq_of_etaInputBlocks
#audit_axioms ProtogaLattice.Exec.Memory.Segmented.eta_transcripts_nodup
#audit_axioms ProtogaLattice.Exec.Memory.Segmented.poseidon2_framing
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.View.multisets_card_of
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.View.multisets_small_of
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.completeness_scan
#audit_axioms ProtogaLattice.Protocols.Memory.WholeRun.soundness_scan

#audit_axioms ProtogaLattice.Params.WasmSize.small_runMaxTuples
#audit_axioms ProtogaLattice.Params.WasmSize.three_copies
#audit_axioms ProtogaLattice.Params.WasmSize.two_copies_short
#audit_axioms ProtogaLattice.Params.interleaving_eq
#audit_axioms ProtogaLattice.Params.interleaving_segmentBits
#audit_axioms ProtogaLattice.Params.interleaving_valid
#audit_axioms ProtogaLattice.Params.wholeRun_query_error
#audit_axioms ProtogaLattice.Params.segment_query_error
#audit_axioms ProtogaLattice.Params.WasmSize.small_segmentCap
#audit_axioms ProtogaLattice.Protocols.Memory.Multisets.withPads_add
#audit_axioms ProtogaLattice.Protocols.Memory.Multisets.withPads_balanced
#audit_axioms ProtogaLattice.Protocols.Memory.Tuple.low_lt
#audit_axioms ProtogaLattice.Protocols.Memory.Tuple.word_injective
#audit_axioms ProtogaLattice.Protocols.Memory.Tuple.word_lt
#audit_axioms ProtogaLattice.Protocols.Memory.activeCount_add_padCount
#audit_axioms ProtogaLattice.Protocols.Memory.copiesBadChallenges_card
#audit_axioms ProtogaLattice.Protocols.Memory.copiesBadChallenges_frequency
#audit_axioms ProtogaLattice.Protocols.Memory.fingerprint_apply
#audit_axioms ProtogaLattice.Protocols.Memory.gate_three_copies
#audit_axioms ProtogaLattice.Protocols.Memory.opsFactors_apply
#audit_axioms ProtogaLattice.Protocols.Memory.padTuple_small
#audit_axioms ProtogaLattice.Protocols.Memory.productEq_apply
#audit_axioms ProtogaLattice.Protocols.Memory.product_apply
#audit_axioms ProtogaLattice.Protocols.Memory.product_replicate
#audit_axioms ProtogaLattice.Protocols.Memory.scanFactor_apply
#audit_axioms ProtogaLattice.Protocols.Memory.words_ne

end ProtogaLattice.Tests.ExecMemoryModel
