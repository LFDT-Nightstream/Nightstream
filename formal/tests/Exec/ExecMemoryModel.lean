import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# Memory checking's model for Starstream's runs: Nebula's soundness, its bound and its game

DR-029 (`paper/decisions/DR-029-starstream-prover.md`, unit S3) and DR-033
(`paper/decisions/DR-033-superneo-configuration.md`, item 2). `Spec/Nebula/Memory/` ports
SuperNeo's Nebula memory checking at `4630ccf` and restates its bound for DR-033's three
independent copies over `F` and the 120-bit target; `Spec.Parameters.Memory` holds the WASM sizes' numbers. Each target states theorems
of the library as they are, or composes them at v1. `ExecMemory` states the circuit that refines
the model and memory checking on the IVC.

* `MemorySound`, `MemoryComplete`: Nebula's deterministic memory soundness and completeness, for
  any challenge ring, digests and hash.
* `MemoryFingerprint`: the bound for one copy, `m` challenges of `K`, and for independent copies
  over `Fin copies → K`, each copy's close equation and a `(m / |K|)^copies` share.
* `MemoryRoundSound`, `MemoryGate`: the memory round under state restoration, and the 138 bits of
  every geometry that passes SuperNeo's gate with three copies over `F`.
* `V1MemoryRound`: the round at v1's `F = F_q` with three copies.
* `MemorySetupCheck`, `MemoryGame`, `V1MemoryRetry`: rule 6 at the 120-bit target and the gate's
  bits; SuperNeo's interactive memory game, where the records come after the challenges, with
  its per-slot bound for independent copies; and its retry argument at v1, where a disagreeing
  retry exhibits a chain collision.
* `MemoryEventBinding`, `MemoryBatchSlots`: catalog memory events bound to Nebula's accesses, and
  through batched catalogs and slot plans, replay as the WASM relation's Rocq proof assumes.
-/

namespace ProtogaLattice.Tests.ExecMemoryModel

open Finset ProtogaLattice.Protocols ProtogaLattice.Protocols.Memory ProtogaLattice.Protocols.IVC
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Exec

/-- Deterministic memory soundness: on a valid plan, a run that the model accepts is one
execution of the program from its images to the statement's final state, timestamp and memory
root, or two of the run's own chain inputs collide, or a segment's challenges pass its product
test while its multisets are not balanced. -/
def MemorySound : Prop :=
  ∀ (E Digest σ : Type) [CommRing E] (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (stmt : Statement σ Digest)
    (run : List (Invocation σ Digest)),
    ctx.plan.Valid → Accepts ctx app stmt run →
      Attests ctx app stmt run ∨ RunCollision ctx run stmt.segments ∨
        ∃ k < stmt.segments, BadChallenge ctx (segmentView ctx run k)

theorem memorySound : MemorySound := fun _ _ _ _ _ _ _ _ valid accepted =>
  soundness valid accepted

/-- Completeness of the memory checks: on a valid plan, every execution of `S · N` steps with
`1 ≤ S ≤ S_max` and `B_ops` ports a step has a run over its ports that the model accepts, for
every hash and every challenge function. -/
def MemoryComplete : Prop :=
  ∀ (E Digest σ : Type) [CommRing E] (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (s₀ s : σ) (final : Machine)
    (steps : List (List (Option PortAccess))) (segments : ℕ),
    ctx.plan.Valid → (∀ ports ∈ steps, ports.length = ctx.plan.bOps) →
    steps.length = segments * ctx.plan.n → 1 ≤ segments ∧ segments ≤ ctx.plan.sMax →
    Executes ctx.plan.toGeometry app s₀ (initialMachine ctx.plan) steps s final →
      ∃ run : List (Invocation σ Digest),
        Accepts ctx app (honestStatement ctx s₀ s final segments) run ∧
          run.map Invocation.ports = steps

theorem memoryComplete : MemoryComplete :=
  fun _ _ _ _ _ _ _ _ _ _ _ valid width count range exec =>
    completeness valid width count range exec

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

/-- The memory round with independent copies under state restoration: on a valid plan whose words
are below `q`, over `copies` copies of a finite domain `K` of characteristic `q`, a prover that
asks for at most `Q` challenges names a segment view and a challenge at which it closes while its
multisets are not balanced with probability at most `Q (m_mem / |K|)^copies`. -/
def MemoryRoundSound : Prop :=
  ∀ (K Digest : Type) [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] [Nonempty Digest]
    (q : ℕ) [CharP K q] (copies : ℕ) (ctx : Context (Fin copies → K) Digest), ctx.plan.Valid →
    ctx.plan.FitsWord q → ∀ (s : Strategy (Option (SegmentView Digest × (Fin copies → K))))
      (Q : ℕ), prob s (restore (memoryRound ctx) Q [])
          (fun r => ¬ ∀ a, r = some a → ¬ RoundBad ctx a.1 a.2) ≤
        Q * (((ctx.plan.maxTuples : ℝ) / Fintype.card K) ^ copies)

theorem memoryRoundSound : MemoryRoundSound := by
  intro K Digest _ _ _ _ _ q _ copies ctx valid fits s Q
  have : Nonempty K := ⟨0⟩
  exact memoryRound_sound ctx valid fits s Q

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

/-- The interactive memory game with independent copies: on a valid plan whose words are below
`q`, over `copies` copies of a finite domain `K` of characteristic `q`, segment slot `k` of an
accepted run, with the transcript input committed before its challenge, passes the product test
with unbalanced multisets at most `(m_mem / |K|)^copies` plus the average retry-disagreement term
of the time, and each retry disagreement exhibits a collision among the chain inputs of two closing
record sets for the same committed input. -/
def MemoryGame : Prop :=
  ∀ (K Digest σ Coins : Type) [CommRing K] [IsDomain K] [Fintype K] [DecidableEq K] [Fintype Coins]
    (q : ℕ) [CharP K q] (copies : ℕ) (ctx : Context (Fin copies → K) Digest)
    (app : Application ctx.plan.toGeometry σ)
    (g : ChallengeGame (Fin copies → K) Digest σ Coins ctx.plan.sMax), ctx.plan.Valid →
    ctx.plan.FitsWord q → ∀ k : Fin ctx.plan.sMax,
      Memory.freq (g.BadAt ctx app k) ≤
          ((ctx.plan.maxTuples : ℚ≥0) / Fintype.card K) ^ copies + g.retryTerm ctx app k ∧
        ∀ (c : Coins) (e : Fin ctx.plan.sMax → Fin copies → K),
          ∀ r ∈ disagreements (g.play ctx app k c e) (g.Unbalanced ctx k c e),
            ∃ z z', g.play ctx app k c e r.1 = some z ∧ g.play ctx app k c e r.2 = some z' ∧
              CollisionIn ctx.hash (((g.commit c e k).view k z).chainInputs ctx)
                (((g.commit c e k).view k z').chainInputs ctx)

theorem memoryGame : MemoryGame := by
  intro K Digest σ Coins _ _ _ _ _ q _ copies ctx app g valid fits k
  exact ⟨g.badAt_frequency ctx app valid fits k,
    fun c e => g.disagreement_collision ctx app valid fits k c e⟩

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
/-- The memory round at v1: over three copies of `F = F_q` with `q = 2^64 − 59`, on a valid plan
whose words are below `q` and that passes SuperNeo's gate, a prover that asks for at most `Q`
challenges breaks the round with probability at most `Q (m_mem / q)^3`, and each query at most
`2^−138`. -/
def V1MemoryRound : Prop :=
  ∀ (Digest : Type) [Nonempty Digest] (ctx : Context (Fin 3 → Exec.Memory.F) Digest),
    ctx.plan.Valid → ctx.plan.FitsWord Params.v1Modulus →
    ctx.plan.sMax * (2 * ctx.plan.maxTuples) * 2 ^ 109 ≤ Params.v1Modulus ^ 2 →
    ∀ (s : Strategy (Option (SegmentView Digest × (Fin 3 → Exec.Memory.F)))) (Q : ℕ),
      prob s (restore (memoryRound ctx) Q [])
          (fun r => ¬ ∀ a, r = some a → ¬ RoundBad ctx a.1 a.2) ≤
        Q * (((ctx.plan.maxTuples : ℝ) / Params.v1Modulus) ^ 3) ∧
      ((ctx.plan.maxTuples : ℝ) / Params.v1Modulus) ^ 3 ≤ 1 / 2 ^ 138

theorem v1MemoryRound : V1MemoryRound := by
  intro Digest _ ctx valid fits gate s Q
  exact ⟨Exec.Memory.field_memoryRound_sound ctx valid fits s Q,
    (gate_round_error rfl valid.positive.2.2.2 (by decide) (by decide) gate).2⟩

open Fin.CommRing in
/-- The retry argument at v1: over three copies of `F = F_q`, for one segment of the challenge game
whose calls return closing records for a fixed transcript input, an erroneous call has frequency at
most `(m_mem / q)^3` plus the frequency of an erroneous call whose retry disagrees, and every
disagreeing pair exhibits a collision among the two calls' chain inputs. -/
def V1MemoryRetry : Prop :=
  ∀ (Digest Coins : Type) [Fintype Coins] (ctx : Context (Fin 3 → Exec.Memory.F) Digest),
    ctx.plan.Valid → ctx.plan.FitsWord Params.v1Modulus → ∀ (inp : EtaInput Digest) (k : ℕ)
    (play : (Fin 3 → Exec.Memory.F) × Coins → Option (List StepRecords)),
    (∀ c z, play c = some z → (inp.view k z).ClosesAt ctx c.1) →
      ((errors play fun z => ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced).card : ℚ≥0) /
          Fintype.card ((Fin 3 → Exec.Memory.F) × Coins) ≤
        ((ctx.plan.maxTuples : ℚ≥0) / Params.v1Modulus) ^ 3 +
          ((disagreements play fun z =>
              ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced).card : ℚ≥0) /
            ((Fintype.card ((Fin 3 → Exec.Memory.F) × Coins) : ℚ≥0) * (successes play).card) ∧
        ∀ r ∈ disagreements play
            (fun z => ¬ ((inp.view k z).multisets ctx.plan.toGeometry).Balanced),
          ∃ z z', play r.1 = some z ∧ play r.2 = some z' ∧
            CollisionIn ctx.hash ((inp.view k z).chainInputs ctx) ((inp.view k z').chainInputs ctx)

theorem v1MemoryRetry : V1MemoryRetry := fun _ _ _ _ valid fits inp k play closes =>
  Exec.Memory.field_segment_fingerprint_bound valid fits inp k play closes

/-! ## Axiom audit: the targets and every theorem of the Nebula memory and fingerprint modules and `Spec/Parameters/Memory.lean` -/

#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memorySound
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryComplete
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryFingerprint
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryRoundSound
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryGate
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.v1MemoryRound
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memorySetupCheck
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryGame
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.v1MemoryRetry
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryEventBinding
#audit_axioms ProtogaLattice.Tests.ExecMemoryModel.memoryBatchSlots
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.agrees_of_accessAll
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryTrace.agrees_of_executes
#audit_axioms ProtogaLattice.Params.WasmSize.geometry_eq
#audit_axioms ProtogaLattice.Params.WasmSize.secure
#audit_axioms ProtogaLattice.Params.WasmSize.segmentBits_eq
#audit_axioms ProtogaLattice.Params.WasmSize.steps_le_cap
#audit_axioms ProtogaLattice.Protocols.Memory.ChallengeGame.badAt_error
#audit_axioms ProtogaLattice.Protocols.Memory.ChallengeGame.badAt_frequency
#audit_axioms ProtogaLattice.Protocols.Memory.ChallengeGame.card_filter_prod
#audit_axioms ProtogaLattice.Protocols.Memory.ChallengeGame.disagreement_collision
#audit_axioms ProtogaLattice.Protocols.Memory.ChallengeGame.play_closes
#audit_axioms ProtogaLattice.Protocols.Memory.ChallengeGame.view_eq
#audit_axioms ProtogaLattice.Protocols.Memory.ChallengeGame.view_etaInput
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
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.ClosesAt.chainInputs_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.ClosesAt.of_withChallenges
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.ClosesAt.openTs_lt
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.ClosesAt.openTs_lt_pow
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.badChallenge_withEta
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.closesAt_withEta
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.etaInput_withEta
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.eta_withEta
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.opsInputs_subset
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.opsLanes_eq
#audit_axioms ProtogaLattice.Protocols.Memory.chainInputs_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.errors_subset_successes
#audit_axioms ProtogaLattice.Protocols.Memory.initialInputs_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.map_cast_injective
#audit_axioms ProtogaLattice.Protocols.Memory.mem_filter_any
#audit_axioms ProtogaLattice.Protocols.Memory.opsLanes_shape
#audit_axioms ProtogaLattice.Protocols.Memory.ops_eq_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.pack_cast_injective
#audit_axioms ProtogaLattice.Protocols.Memory.records_eq_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.records_ext
#audit_axioms ProtogaLattice.Protocols.Memory.retry_count
#audit_axioms ProtogaLattice.Protocols.Memory.retry_expected_calls
#audit_axioms ProtogaLattice.Protocols.Memory.retry_frequency
#audit_axioms ProtogaLattice.Protocols.Memory.runInputs_canonical
#audit_axioms ProtogaLattice.Protocols.Memory.runInputs_withChallenges
#audit_axioms ProtogaLattice.Protocols.Memory.scanLanes_shape
#audit_axioms ProtogaLattice.Protocols.Memory.segmentView_withChallenges
#audit_axioms ProtogaLattice.Protocols.Memory.segmentView_withEta
#audit_axioms ProtogaLattice.Protocols.Memory.segment_fingerprint_bound
#audit_axioms ProtogaLattice.Protocols.Memory.splice_card
#audit_axioms ProtogaLattice.Protocols.Memory.withChallenges_plan
#audit_axioms ProtogaLattice.Params.WasmSize.fits
#audit_axioms ProtogaLattice.Params.WasmSize.gate
#audit_axioms ProtogaLattice.Params.WasmSize.maxTuples_eq
#audit_axioms ProtogaLattice.Params.WasmSize.valid
#audit_axioms ProtogaLattice.Params.WasmSize.fieldValid
#audit_axioms ProtogaLattice.Protocols.Memory.CollisionIn.mono
#audit_axioms ProtogaLattice.Protocols.Memory.OpSlot.bits_length
#audit_axioms ProtogaLattice.Protocols.Memory.PortAccess.Valid.globalIndex_lt
#audit_axioms ProtogaLattice.Protocols.Memory.ScanSlot.bits_length
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.ClosesAt.finalShaped
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.ClosesAt.initialShaped
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.ClosesAt.opsShaped
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.finalInputs_subset
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.finalLanes_eq
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.initialInputs_subset
#audit_axioms ProtogaLattice.Protocols.Memory.SegmentView.initialLanes_eq
#audit_axioms ProtogaLattice.Protocols.Memory.StateBinding.eq_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.accepts_or_collision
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
#audit_axioms ProtogaLattice.Protocols.Memory.attests_or_collision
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
#audit_axioms ProtogaLattice.Protocols.Memory.closeSegment_eq_some
#audit_axioms ProtogaLattice.Protocols.Memory.coe_map_append
#audit_axioms ProtogaLattice.Protocols.Memory.completeness
#audit_axioms ProtogaLattice.Protocols.Memory.continueRun_cons
#audit_axioms ProtogaLattice.Protocols.Memory.continueRun_cons_open
#audit_axioms ProtogaLattice.Protocols.Memory.continueRun_reopen
#audit_axioms ProtogaLattice.Protocols.Memory.continueRun_segment
#audit_axioms ProtogaLattice.Protocols.Memory.div_mod_cell
#audit_axioms ProtogaLattice.Protocols.Memory.eqOn_of_snapshot_eq
#audit_axioms ProtogaLattice.Protocols.Memory.eq_of_map_eq
#audit_axioms ProtogaLattice.Protocols.Memory.eq_or_collision_of_length
#audit_axioms ProtogaLattice.Protocols.Memory.executes_of_replay
#audit_axioms ProtogaLattice.Protocols.Memory.executes_padIdle
#audit_axioms ProtogaLattice.Protocols.Memory.executes_trace
#audit_axioms ProtogaLattice.Protocols.Memory.finalCarry_eq_prefix
#audit_axioms ProtogaLattice.Protocols.Memory.finalCarry_fields
#audit_axioms ProtogaLattice.Protocols.Memory.finalCarry_isSome_iff
#audit_axioms ProtogaLattice.Protocols.Memory.final_add
#audit_axioms ProtogaLattice.Protocols.Memory.flatMap_injective
#audit_axioms ProtogaLattice.Protocols.Memory.gate_per_query
#audit_axioms ProtogaLattice.Protocols.Memory.gate_round_error
#audit_axioms ProtogaLattice.Protocols.Memory.getD_mem
#audit_axioms ProtogaLattice.Protocols.Memory.good_of_valid
#audit_axioms ProtogaLattice.Protocols.Memory.header_mem
#audit_axioms ProtogaLattice.Protocols.Memory.honestOps_append
#audit_axioms ProtogaLattice.Protocols.Memory.honestRecords_segment
#audit_axioms ProtogaLattice.Protocols.Memory.honestRun_app
#audit_axioms ProtogaLattice.Protocols.Memory.honestRun_length
#audit_axioms ProtogaLattice.Protocols.Memory.honestRun_ports
#audit_axioms ProtogaLattice.Protocols.Memory.honestRun_proposal
#audit_axioms ProtogaLattice.Protocols.Memory.honestRun_segment
#audit_axioms ProtogaLattice.Protocols.Memory.honestRun_tsBefore
#audit_axioms ProtogaLattice.Protocols.Memory.honestSlots_filterMap
#audit_axioms ProtogaLattice.Protocols.Memory.honestSlots_fit
#audit_axioms ProtogaLattice.Protocols.Memory.honestSlots_length
#audit_axioms ProtogaLattice.Protocols.Memory.honestSlots_ports
#audit_axioms ProtogaLattice.Protocols.Memory.honest_balanced
#audit_axioms ProtogaLattice.Protocols.Memory.honest_closes
#audit_axioms ProtogaLattice.Protocols.Memory.honest_segmentView
#audit_axioms ProtogaLattice.Protocols.Memory.honest_stepRows
#audit_axioms ProtogaLattice.Protocols.Memory.initialMemory_fits
#audit_axioms ProtogaLattice.Protocols.Memory.initial_add
#audit_axioms ProtogaLattice.Protocols.Memory.initial_scans_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.inputs_subset
#audit_axioms ProtogaLattice.Protocols.Memory.join_scans_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.last_mem
#audit_axioms ProtogaLattice.Protocols.Memory.machineAt_cons
#audit_axioms ProtogaLattice.Protocols.Memory.mem_activeOps
#audit_axioms ProtogaLattice.Protocols.Memory.mem_scanTuplesFrom
#audit_axioms ProtogaLattice.Protocols.Memory.memoryLanes_eq
#audit_axioms ProtogaLattice.Protocols.Memory.memoryRoot_congr
#audit_axioms ProtogaLattice.Protocols.Memory.memoryRoot_finalScans
#audit_axioms ProtogaLattice.Protocols.Memory.memoryRound_avoids
#audit_axioms ProtogaLattice.Protocols.Memory.memoryRound_density
#audit_axioms ProtogaLattice.Protocols.Memory.memoryRound_sound
#audit_axioms ProtogaLattice.Protocols.Memory.memory_failures_card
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
#audit_axioms ProtogaLattice.Protocols.Memory.prefix_run
#audit_axioms ProtogaLattice.Protocols.Memory.productEq_iff
#audit_axioms ProtogaLattice.Protocols.Memory.productEq_of_balanced
#audit_axioms ProtogaLattice.Protocols.Memory.product_add
#audit_axioms ProtogaLattice.Protocols.Memory.product_coe
#audit_axioms ProtogaLattice.Protocols.Memory.read_add
#audit_axioms ProtogaLattice.Protocols.Memory.replay_below
#audit_axioms ProtogaLattice.Protocols.Memory.replay_prefix
#audit_axioms ProtogaLattice.Protocols.Memory.replay_segment
#audit_axioms ProtogaLattice.Protocols.Memory.replay_ts
#audit_axioms ProtogaLattice.Protocols.Memory.replay_values
#audit_axioms ProtogaLattice.Protocols.Memory.advanceSteps_cons
#audit_axioms ProtogaLattice.Protocols.Memory.advanceSteps_fixed
#audit_axioms ProtogaLattice.Protocols.Memory.advanceSteps_opened
#audit_axioms ProtogaLattice.Protocols.Memory.advanceSteps_products
#audit_axioms ProtogaLattice.Protocols.Memory.advanceSteps_seen
#audit_axioms ProtogaLattice.Protocols.Memory.run_or_collision
#audit_axioms ProtogaLattice.Protocols.Memory.continueRun_append
#audit_axioms ProtogaLattice.Protocols.Memory.appThread_append
#audit_axioms ProtogaLattice.Protocols.Memory.runOf_cons
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryStep.Holds.append
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryStep.chain_input
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryStep.chain_output
#audit_axioms ProtogaLattice.Protocols.Memory.MemoryStep.chain_holds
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
#audit_axioms ProtogaLattice.Protocols.Memory.segmentMultisets_final
#audit_axioms ProtogaLattice.Protocols.Memory.segmentMultisets_initial
#audit_axioms ProtogaLattice.Protocols.Memory.segmentMultisets_read
#audit_axioms ProtogaLattice.Protocols.Memory.segmentMultisets_small
#audit_axioms ProtogaLattice.Protocols.Memory.segmentMultisets_write
#audit_axioms ProtogaLattice.Protocols.Memory.segmentOps_access
#audit_axioms ProtogaLattice.Protocols.Memory.segmentOps_length
#audit_axioms ProtogaLattice.Protocols.Memory.segmentOps_rows
#audit_axioms ProtogaLattice.Protocols.Memory.segmentOps_wt
#audit_axioms ProtogaLattice.Protocols.Memory.segmentRows_cons
#audit_axioms ProtogaLattice.Protocols.Memory.segmentRows_shaped
#audit_axioms ProtogaLattice.Protocols.Memory.segmentView_accesses
#audit_axioms ProtogaLattice.Protocols.Memory.segment_accessAll
#audit_axioms ProtogaLattice.Protocols.Memory.segment_inputs_subset
#audit_axioms ProtogaLattice.Protocols.Memory.segment_lanes
#audit_axioms ProtogaLattice.Protocols.Memory.segment_multisets_card
#audit_axioms ProtogaLattice.Protocols.Memory.segment_multisets_small
#audit_axioms ProtogaLattice.Protocols.Memory.segment_ops
#audit_axioms ProtogaLattice.Protocols.Memory.segment_replays
#audit_axioms ProtogaLattice.Protocols.Memory.segment_rows
#audit_axioms ProtogaLattice.Protocols.Memory.segment_scans
#audit_axioms ProtogaLattice.Protocols.Memory.segment_sequential
#audit_axioms ProtogaLattice.Protocols.Memory.snapshot_eq
#audit_axioms ProtogaLattice.Protocols.Memory.snapshot_scanMemory
#audit_axioms ProtogaLattice.Protocols.Memory.snapshot_update
#audit_axioms ProtogaLattice.Protocols.Memory.soundness
#audit_axioms ProtogaLattice.Protocols.Memory.stepAccesses_cons_succ
#audit_axioms ProtogaLattice.Protocols.Memory.stepMultisets_small
#audit_axioms ProtogaLattice.Protocols.Memory.stepProducts_eq
#audit_axioms ProtogaLattice.Protocols.Memory.stepSegment_of_not_rows
#audit_axioms ProtogaLattice.Protocols.Memory.stepSegment_of_rows
#audit_axioms ProtogaLattice.Protocols.Memory.steps_eq_some
#audit_axioms ProtogaLattice.Protocols.Memory.sum_activeCount
#audit_axioms ProtogaLattice.Protocols.Memory.take_succ_mul
#audit_axioms ProtogaLattice.Protocols.Memory.trace_below
#audit_axioms ProtogaLattice.Protocols.Memory.trace_fits
#audit_axioms ProtogaLattice.Protocols.Memory.trace_replay
#audit_axioms ProtogaLattice.Protocols.Memory.trace_ts_le
#audit_axioms ProtogaLattice.Protocols.Memory.trace_ts_lt
#audit_axioms ProtogaLattice.Protocols.Memory.trace_ts_succ
#audit_axioms ProtogaLattice.Protocols.Memory.trace_valid
#audit_axioms ProtogaLattice.Protocols.Memory.trace_values
#audit_axioms ProtogaLattice.Protocols.Memory.tsBefore_succ
#audit_axioms ProtogaLattice.Protocols.Memory.write_add
#audit_axioms ProtogaLattice.Protocols.Memory.zipWith_range_congr

#audit_axioms ProtogaLattice.Params.WasmSize.three_copies
#audit_axioms ProtogaLattice.Params.WasmSize.two_copies_short
#audit_axioms ProtogaLattice.Params.interleaving_eq
#audit_axioms ProtogaLattice.Params.interleaving_segmentBits
#audit_axioms ProtogaLattice.Params.interleaving_valid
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
#audit_axioms ProtogaLattice.Protocols.Memory.segment_slots
#audit_axioms ProtogaLattice.Protocols.Memory.words_ne

end ProtogaLattice.Tests.ExecMemoryModel
