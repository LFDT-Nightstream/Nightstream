import ProtogaLattice.Spec.IVC.Scheme.Construction2
import ProtogaLattice.Proofs.Nebula.Memory.Soundness

/-!
# The memory application on the IVC: its state digest and the extracted run

Decision records: `paper/decisions/DR-029-starstream-prover.md`, unit S3, and
`paper/decisions/DR-033-superneo-configuration.md`, item 7. Adapted from SuperNeo at
`4630ccf`, `formal/nightstream-fprime/NightstreamFPrime/Lifecycle/Nebula/RunLink.lean` and
`Lifecycle/Nebula/Carry.lean` (Apache-2.0; see `NOTICE`), over any IVC scheme
(`Spec.IVC.Scheme.Construction2`) in place of SuperNeo's Stage 1 chain, and over any step relation
that refines the memory step in place of SuperNeo's rows.

The IVC state of a memory application is the digest of its application state and its carry's
words (`StateBinding`), as SuperNeo's four state words are. A step relation refines the memory
application with `n` invocations a witness (`Refines`) when each valid witness reads as one step
(`MemoryStep`): its input state is the digest of its input words, its output state the digest of
its output words, its carry advances by its `n` invocations of the model (`invoke`) and the
application steps on each invocation's ports. A block of `n` chained Nebula steps reads as `n`
invocations, and steps that hold in turn hold as one (`MemoryStep.chain_holds`). The relation is
any CCS's, so these statements hold for every encoding of its witness into the ring.

* `run_or_collision`: a valid run from the digest of some words, along a refining relation, runs
  the model from their carry along the application thread to the words after it, whose digest is
  the run's last state, `n` invocations a witness, or a witness opens its input state to other
  words with one digest (`LinkCollision`).
* `accepts_or_collision`: a valid run whose claim passes the terminal checks of SuperNeo's
  SPEC.md Algorithm 8 (`ClaimChecks`) is accepted by the model, or two digest inputs of the run
  collide (`RunStateCollision`).
* `attests_or_collision`: with deterministic memory soundness (`soundness`), the run is an
  execution of the program from its images to the claimed state, timestamp and memory root, or two
  digest inputs collide, or two chain inputs collide, or a segment's challenges pass its product
  test while its multisets are not balanced.
* `good_of_valid`, `memory_failures_card`: a valid extraction of Lemma 17 gives one of these, an
  IVC hash collision or a break (`MemoryGood`). So on any stage, the tapes whose claim is accepted
  and passes the memory checks with an extraction that gives none of them are among the stage's
  failures, for any memory claim on each tape.
-/

namespace ProtogaLattice.Protocols.Memory

open Finset ProtogaLattice.Protocols.IVC

variable {E Digest σ W St : Type} [CommRing E]

/-- How a memory application's IVC state binds its application state and its carry: the state is
the digest of the application state and the carry's words, which decode to a carry. -/
structure StateBinding (E Digest σ W St : Type) where
  digest : σ → W → St
  decode : W → Carry E Digest

namespace StateBinding

variable (b : StateBinding E Digest σ W St)

/-- Two different inputs of the state digest with one output. -/
def Collision (x y : σ × W) : Prop :=
  x ≠ y ∧ b.digest x.1 x.2 = b.digest y.1 y.2

omit [CommRing E] in
/-- Equal digests come from equal inputs, or the two inputs collide. -/
theorem eq_or_collision {x y : σ × W} (same : b.digest x.1 x.2 = b.digest y.1 y.2) :
    x = y ∨ b.Collision x y := by
  by_cases h : x = y
  · exact Or.inl h
  · exact Or.inr ⟨h, same⟩

end StateBinding

/-- What one witness of a memory application's step reads as: its input application state and
carry words, its invocations of the model, one a Nebula step, and its output application state
and carry words. A block of `n` chained Nebula steps reads as `n` invocations. -/
structure MemoryStep (σ W Digest : Type) where
  appIn : σ
  carryIn : W
  invocations : List (Invocation σ Digest)
  appOut : σ
  carryOut : W

namespace MemoryStep

/-- The step's input words. -/
def input (st : MemoryStep σ W Digest) : σ × W := (st.appIn, st.carryIn)

/-- The step's output words. -/
def output (st : MemoryStep σ W Digest) : σ × W := (st.appOut, st.carryOut)

/-- Two steps in turn: the first's input words, both steps' invocations, the second's output
words. -/
def append (st st' : MemoryStep σ W Digest) : MemoryStep σ W Digest :=
  ⟨st.appIn, st.carryIn, st.invocations ++ st'.invocations, st'.appOut, st'.carryOut⟩

/-- The step holds with `n` invocations and the output state `zOut`: `zOut` is the digest of its
output words, the carry advances by its invocations of the model (SuperNeo's SPEC.md
Algorithm 7), and the application steps on each invocation's ports, from its input state to its
output state. -/
structure Holds (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
    (b : StateBinding E Digest σ W St) (n : ℕ) (st : MemoryStep σ W Digest) (zOut : St) : Prop where
  stateOut : zOut = b.digest st.appOut st.carryOut
  count : st.invocations.length = n
  invoke : continueRun ctx.setup (b.decode st.carryIn) st.invocations = some (b.decode st.carryOut)
  application : AppThread app st.appIn st.invocations st.appOut

end MemoryStep

theorem continueRun_append {s : VerifierSetup E Digest} (c : Carry E Digest)
    (run run' : List (Invocation σ Digest)) :
    continueRun s c (run ++ run') = (continueRun s c run).bind fun c' => continueRun s c' run' := by
  simp only [continueRun, List.foldlM_append, Option.bind_eq_bind]

/-- Two application threads in turn are one. -/
theorem appThread_append {p : Geometry} (app : Application p σ) :
    ∀ {s s' s'' : σ} (run run' : List (Invocation σ Digest)),
      AppThread app s run s' → AppThread app s' run' s'' → AppThread app s (run ++ run') s''
  | _, _, _, [], _, same, thread => by
    have same : _ = _ := same
    subst same
    exact thread
  | _, _, _, _ :: run, run', thread, thread' => ⟨thread.1, appThread_append app run run' thread.2 thread'⟩

namespace MemoryStep

variable {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
  {b : StateBinding E Digest σ W St}

/-- Two steps that hold, the second from the words the first ends at, hold in turn, with the
second's output state. -/
theorem Holds.append {n n' : ℕ} {st st' : MemoryStep σ W Digest} {z z' : St}
    (h : st.Holds ctx app b n z) (h' : st'.Holds ctx app b n' z') (link : st'.input = st.output) :
    (st.append st').Holds ctx app b (n + n') z' := by
  have carry : st'.carryIn = st.carryOut := congrArg Prod.snd link
  have appIn : st'.appIn = st.appOut := congrArg Prod.fst link
  refine ⟨h'.stateOut, ?_, ?_, ?_⟩
  · show (st.invocations ++ st'.invocations).length = _
    rw [List.length_append, h.count, h'.count]
  · show continueRun _ (b.decode st.carryIn) (st.invocations ++ st'.invocations) =
      some (b.decode st'.carryOut)
    rw [continueRun_append, h.invoke, Option.bind_some, ← carry]
    exact h'.invoke
  · exact appThread_append app _ _ h.application (appIn ▸ h'.application)

/-- Steps `f 0`, …, `f k` in turn. -/
def chain (f : ℕ → MemoryStep σ W Digest) : ℕ → MemoryStep σ W Digest
  | 0 => f 0
  | k + 1 => (chain f k).append (f (k + 1))

theorem chain_input (f : ℕ → MemoryStep σ W Digest) : ∀ k, (chain f k).input = (f 0).input
  | 0 => rfl
  | k + 1 => chain_input f k

theorem chain_output (f : ℕ → MemoryStep σ W Digest) : ∀ k, (chain f k).output = (f k).output
  | 0 => rfl
  | _ + 1 => rfl

/-- Steps `f 0`, …, `f K` that each hold with one invocation from a carry in `Reach`, each from
the words the one before it ends at, hold in turn from a carry in `Reach`: each prefix with its
invocations, the output state of its last step and its output carry in `Reach`. -/
theorem chain_holds {Reach : Carry E Digest → Prop} (K : ℕ) {f : ℕ → MemoryStep σ W Digest}
    {z : ℕ → St}
    (holds : ∀ j ≤ K, Reach (b.decode (f j).carryIn) →
      (f j).Holds ctx app b 1 (z j) ∧ Reach (b.decode (f j).carryOut))
    (link : ∀ j < K, (f (j + 1)).input = (f j).output) (reach : Reach (b.decode (f 0).carryIn)) :
    ∀ k ≤ K, (chain f k).Holds ctx app b (k + 1) (z k) ∧ Reach (b.decode (f k).carryOut)
  | 0, _ => holds 0 (Nat.zero_le _) reach
  | k + 1, hk => by
    have before := chain_holds K holds link reach k (by omega)
    have l := link k (by omega)
    have carry : (f (k + 1)).carryIn = (f k).carryOut := congrArg Prod.snd l
    have after := holds (k + 1) hk (carry ▸ before.2)
    exact ⟨before.1.append after.1 (l.trans (chain_output f k).symm), after.2⟩

end MemoryStep

/-- A step relation `valid` with the next state `step` refines the memory application through
`read`, `n` invocations a witness, from the carries in `Reach`: the start carry is in `Reach`; a
witness valid at `z` opens `z` to its input words; and a witness valid at `z` whose input carry is
in `Reach` holds with `n` invocations and `step z ω`, its output carry in `Reach`. `Reach` is an
invariant that a circuit's rows may need; `fun _ => True` asks for none. -/
structure Refines {Wit : Type} (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
    (b : StateBinding E Digest σ W St) (n : ℕ) (valid : St → Wit → Prop) (step : St → Wit → St)
    (read : Wit → MemoryStep σ W Digest) (Reach : Carry E Digest → Prop) : Prop where
  start : Reach (startCarry ctx)
  opens : ∀ z ω, valid z ω → z = b.digest (read ω).appIn (read ω).carryIn
  holds : ∀ z ω, valid z ω → Reach (b.decode (read ω).carryIn) →
    (read ω).Holds ctx app b n (step z ω) ∧ Reach (b.decode (read ω).carryOut)

section Run

variable {Wit : Type} (read : Wit → MemoryStep σ W Digest)

/-- The words after the witnesses `ws` from the words `x`: the last witness's output words. -/
def wordsAfter (x : σ × W) (ws : List Wit) : σ × W :=
  ws.foldl (fun _ ω => (read ω).output) x

/-- The run of the model that the witnesses give: each witness's invocations in turn. -/
def runOf (ws : List Wit) : List (Invocation σ Digest) :=
  ws.flatMap fun ω => (read ω).invocations

theorem runOf_cons (ω : Wit) (ws : List Wit) :
    runOf read (ω :: ws) = (read ω).invocations ++ runOf read ws :=
  List.flatMap_cons

variable (b : StateBinding E Digest σ W St)

/-- A state collision along the witnesses from the words `x`: a witness whose input words differ
from the words before it, with one digest. -/
def LinkCollision : σ × W → List Wit → Prop
  | _, [] => False
  | x, ω :: ws => b.Collision (read ω).input x ∨ LinkCollision (read ω).output ws

/-- A state collision of the run from `x`: along it, or between the words after it and the claim's
final words `final`. -/
def RunStateCollision (x : σ × W) (ws : List Wit) (final : σ × W) : Prop :=
  LinkCollision read b x ws ∨ b.Collision (wordsAfter read x ws) final

end Run

theorem continueRun_cons {s : VerifierSetup E Digest} (c : Carry E Digest)
    (inv : Invocation σ Digest) (rest : List (Invocation σ Digest)) :
    continueRun s c (inv :: rest) = (invoke s c inv).bind fun c' => continueRun s c' rest := by
  simp only [continueRun, List.foldlM_cons, Option.bind_eq_bind]

variable {T : Types} (S : Scheme T)

/-- A valid run from the digest of the words `x`, along a relation that refines the memory
application with `n` invocations a witness and from a carry in `Reach`, runs the model from `x`'s
carry along the application thread to the words after it, its last state is their digest, and it
has `n` invocations a witness; or a witness opens its input state to other words with one
digest. -/
theorem run_or_collision {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {b : StateBinding E Digest σ W T.State} {n : ℕ} {read : T.Witness → MemoryStep σ W Digest}
    {Reach : Carry E Digest → Prop} (ref : Refines ctx app b n S.valid S.step read Reach) :
    ∀ (ws : List T.Witness) (z : T.State) (x : σ × W), S.ValidRun z ws →
      z = b.digest x.1 x.2 → Reach (b.decode x.2) →
      (continueRun ctx.setup (b.decode x.2) (runOf read ws) =
          some (b.decode (wordsAfter read x ws).2) ∧
        AppThread app x.1 (runOf read ws) (wordsAfter read x ws).1 ∧
        ws.foldl S.step z = b.digest (wordsAfter read x ws).1 (wordsAfter read x ws).2 ∧
        (runOf read ws).length = ws.length * n) ∨
      LinkCollision read b x ws
  | [], z, x, _, hz, _ => Or.inl ⟨rfl, rfl, hz, by simp [runOf]⟩
  | ω :: ws, z, x, run, hz, reach => by
    obtain ⟨hω, run⟩ := run
    rcases b.eq_or_collision (x := (read ω).input) (y := x) ((ref.opens z ω hω).symm.trans hz) with
      same | collision
    · have carry : (read ω).carryIn = x.2 := congrArg Prod.snd same
      have appIn : (read ω).appIn = x.1 := congrArg Prod.fst same
      obtain ⟨holds, reachOut⟩ := ref.holds z ω hω (carry ▸ reach)
      rcases run_or_collision ref ws (S.step z ω) (read ω).output run holds.stateOut reachOut with
        ⟨ran, thread, fold, length⟩ | collision
      · refine Or.inl ⟨?_, ?_, fold, ?_⟩
        · rw [runOf_cons, continueRun_append, ← carry, holds.invoke, Option.bind_some]
          exact ran
        · rw [runOf_cons]
          exact appThread_append app _ _ (appIn ▸ holds.application) thread
        · rw [runOf_cons, List.length_append, holds.count, length, List.length_cons]
          ring
      · exact Or.inr (Or.inr collision)
    · exact Or.inr (Or.inl collision)

/-- What a memory application claims beside its IVC claim: the initial and final application
states, the final carry's words, the segments, the final timestamp and the final memory root. -/
structure MemoryClaim (σ W Digest : Type) where
  initial : σ
  final : σ
  finalWords : W
  segments : ℕ
  finalTs : ℕ
  finalRoot : Digest

/-- The model's statement of a claim of `steps` Nebula steps. -/
def MemoryClaim.statement (m : MemoryClaim σ W Digest) (steps : ℕ) : Statement σ Digest :=
  ⟨steps, m.initial, m.final, m.segments, m.finalTs, m.finalRoot⟩

/-- The terminal checks of SuperNeo's SPEC.md Algorithm 8 on an IVC claim of `steps` steps of
`n` Nebula steps each from `z0` to `zn`: `z0` is the digest of the initial state and the start
words, `zn` the digest of the final state and the final words, the final carry is closed after
`segments` segments, between `1` and `S_max`, of `N` Nebula steps each, at the claimed timestamp
and memory root. -/
structure ClaimChecks (ctx : Context E Digest) (b : StateBinding E Digest σ W St) (startWords : W)
    (n steps : ℕ) (z0 zn : St) (m : MemoryClaim σ W Digest) : Prop where
  start : z0 = b.digest m.initial startWords
  final : zn = b.digest m.final m.finalWords
  closed : (b.decode m.finalWords).idx = ctx.plan.n
  segmentsRange : 1 ≤ m.segments ∧ m.segments ≤ ctx.plan.sMax
  stepCount : steps * n = m.segments * ctx.plan.n
  segIdx : (b.decode m.finalWords).segIdx = m.segments
  ts : (b.decode m.finalWords).ts = m.finalTs
  root : (b.decode m.finalWords).memRoot = m.finalRoot

variable {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
  {b : StateBinding E Digest σ W T.State} {n : ℕ} {read : T.Witness → MemoryStep σ W Digest}
  {Reach : Carry E Digest → Prop} {startWords : W}

/-- The run-level link: a valid run of a relation that refines the memory application with `n`
invocations a witness, whose claim passes the terminal checks, is accepted by the model on the
run its witnesses give, or two digest inputs of the run collide. -/
theorem accepts_or_collision (ref : Refines ctx app b n S.valid S.step read Reach)
    (startDecode : b.decode startWords = startCarry ctx) {ws : List T.Witness}
    {z0 zn : T.State} {m : MemoryClaim σ W Digest} (run : S.ValidRun z0 ws)
    (reach : ws.foldl S.step z0 = zn) (checks : ClaimChecks ctx b startWords n ws.length z0 zn m) :
    Accepts ctx app (m.statement (ws.length * n)) (runOf read ws) ∨
      RunStateCollision read b (m.initial, startWords) ws (m.final, m.finalWords) := by
  rcases run_or_collision S ref ws z0 (m.initial, startWords) run checks.start
      (by rw [startDecode]; exact ref.start) with ⟨ran, thread, fold, length⟩ | collision
  · rcases b.eq_or_collision (x := wordsAfter read (m.initial, startWords) ws)
        (y := (m.final, m.finalWords)) (fold.symm.trans (reach.trans checks.final)) with
      same | collision
    · rw [same] at ran thread
      rw [startDecode] at ran
      exact Or.inl
        { steps := length
          segmentsRange := checks.segmentsRange
          stepCount := checks.stepCount
          terminal := ⟨_, ran, checks.closed, checks.segIdx, checks.ts, checks.root⟩
          application := thread }
    · exact Or.inr (Or.inr collision)
  · exact Or.inr (Or.inl collision)

/-- A valid run of a relation that refines the memory application with `n` invocations a witness,
whose claim passes the terminal checks, is an execution of the program from its images to the
claimed state, timestamp and memory root, or two digest inputs of the run collide, or two chain
inputs of the run collide, or a segment's challenges pass its product test while its multisets
are not balanced. -/
theorem attests_or_collision (valid : ctx.plan.Valid)
    (ref : Refines ctx app b n S.valid S.step read Reach)
    (startDecode : b.decode startWords = startCarry ctx) {ws : List T.Witness}
    {z0 zn : T.State} {m : MemoryClaim σ W Digest} (run : S.ValidRun z0 ws)
    (reach : ws.foldl S.step z0 = zn) (checks : ClaimChecks ctx b startWords n ws.length z0 zn m) :
    Attests ctx app (m.statement (ws.length * n)) (runOf read ws) ∨
      RunStateCollision read b (m.initial, startWords) ws (m.final, m.finalWords) ∨
      RunCollision ctx (runOf read ws) m.segments ∨
      ∃ k < m.segments, BadChallenge ctx (segmentView ctx (runOf read ws) k) := by
  rcases accepts_or_collision S ref startDecode run reach checks with accepted | collision
  · rcases soundness valid accepted with attests | rest
    · exact Or.inl attests
    · exact Or.inr (Or.inr rest)
  · exact Or.inr (Or.inl collision)

/-- What an extraction of Lemma 17 gives a memory claim of `n` Nebula steps an IVC step: from the
witnesses of a run, an execution of the program, a digest collision, a chain collision or a bad
challenge; or an IVC hash collision; or a break. -/
def MemoryGood (S : Scheme T) (R : Relations T) (ctx : Context E Digest)
    (app : Application ctx.plan.toGeometry σ) (b : StateBinding E Digest σ W T.State) (n : ℕ)
    (read : T.Witness → MemoryStep σ W Digest) (startWords : W) (m : MemoryClaim σ W Digest) :
    Extraction T → Prop
  | .history ws => Attests ctx app (m.statement (ws.length * n)) (runOf read ws) ∨
      RunStateCollision read b (m.initial, startWords) ws (m.final, m.finalWords) ∨
      RunCollision ctx (runOf read ws) m.segments ∨
      ∃ k < m.segments, BadChallenge ctx (segmentView ctx (runOf read ws) k)
  | .collision x y => x ≠ y ∧ S.hash x = S.hash y
  | .broken br => R.breaks br

variable {S} {R : Relations T}

/-- An extraction valid for a claim that passes the memory checks gives the memory claim one of
its good outcomes. -/
theorem good_of_valid {P : Type} (valid : ctx.plan.Valid)
    (ref : Refines ctx app b n S.valid S.step read Reach)
    (startDecode : b.decode startWords = startCarry ctx) {c : Claim T P}
    {m : MemoryClaim σ W Digest} (checks : ClaimChecks ctx b startWords n c.steps c.z0 c.zn m)
    {e : Extraction T} (h : e.Valid S R c) : MemoryGood S R ctx app b n read startWords m e := by
  cases e with
  | history ws =>
    obtain ⟨length, run, reach⟩ := h
    rw [← length] at checks
    exact attests_or_collision S valid ref startDecode run reach checks
  | collision x y => exact h
  | broken br => exact h

open Classical in
/-- On any stage of the reverse extraction, for any memory claim on each tape, the tapes whose
claim is accepted and passes the memory checks while the extraction gives none of the good
outcomes are among the stage's failures. -/
theorem memory_failures_card {P : Type} (valid : ctx.plan.Valid)
    (ref : Refines ctx app b n S.valid S.step read Reach)
    (startDecode : b.decode startWords = startCarry ctx) (decide : ℕ → T.Running → P → Prop)
    (st : Stage T P) (mem : st.Tape → MemoryClaim σ W Digest) :
    (univ.filter fun t => S.Accepts decide (st.claim t) ∧
        ClaimChecks ctx b startWords n (st.claim t).steps (st.claim t).z0 (st.claim t).zn (mem t) ∧
        ¬ ∃ e, st.pending t = .done e ∧ MemoryGood S R ctx app b n read startWords (mem t) e).card ≤
      (st.failures S R decide).card := by
  refine card_le_card fun t ht => ?_
  obtain ⟨-, accepted, checks, bad⟩ := mem_filter.mp ht
  refine mem_filter.mpr ⟨mem_univ _, accepted, fun good => bad ?_⟩
  cases hp : st.pending t with
  | fold => rw [hp] at good; exact good.elim
  | done e =>
    rw [hp] at good
    exact ⟨e, rfl, good_of_valid valid ref startDecode checks good⟩

end ProtogaLattice.Protocols.Memory
