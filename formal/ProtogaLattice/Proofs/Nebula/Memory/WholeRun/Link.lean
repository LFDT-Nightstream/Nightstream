import ProtogaLattice.Spec.IVC.Scheme.Construction2
import ProtogaLattice.Spec.Nebula.Memory.WholeRun

/-!
# The whole-run step on the IVC: its state digest and the extracted run

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 1. A step carries the run's
carry (`WholeRun.Carry`) and opens the run itself when the carry's index is `0` (`openArm`). The
start carry is public, at index `0`, with timestamp `0` and the FS proposal `D_init`, so the first
step's open is `openCarry` (`openArm_start`) and every later step's index is positive. A relation
refines the whole-run step with `n` calls a witness (`StepRefines`) when each valid witness reads as
`n` calls of the step (`RunStep`) and the carry's index stays below `bound`.

* `runCalls_start`: the calls from the start carry are the run's open on the first call's proposal
  and its steps (`finalCarry`).
* `run_or_collision`: a valid run from the digest of some words, along a refining relation, runs
  the calls from their carry along the application thread to the words after it, or a witness
  opens its input state to other words with one digest (`LinkCollision`).
* `final_or_collision`: from the start carry, the run is `finalCarry` on the first call's proposal,
  or a witness's input state collides.
-/

namespace ProtogaLattice.Protocols.Memory.WholeRun

open ProtogaLattice.Protocols.IVC

variable {E Digest σ W St : Type} [CommRing E]

/-! ### The open arm -/

/-- The carry before a run's open: index `0`, timestamp `0`, the proposal `(D_init, D_init)`, the ops
chain at its header, and the challenge input's index `0` and root `D_init`. -/
def startCarry (ctx : Context E Digest) : Carry E Digest :=
  ⟨0, 0, 0, 1, 1, (ctx.initRoot, ctx.initRoot), ctx.setup.header .ops, 0, ctx.initRoot⟩

/-- The open arm of a step: at index `0`, the open of `openCarry`, whose challenge input takes the
carry's segment and opening root; at any other index, the carry. -/
def openArm (s : VerifierSetup E Digest) (c : Carry E Digest) (proposal : Digest × Digest) :
    Carry E Digest :=
  if c.idx = 0 then
    { c with
      eta := s.eta 0 ⟨s.planDigest, c.segment, proposal.1, c.opening, proposal.2⟩
      read := 1
      write := 1
      proposed := proposal
      seenOps := s.header .ops }
  else c

/-- From the start carry, the open arm is the run's open. -/
theorem openArm_start (ctx : Context E Digest) (proposal : Digest × Digest) :
    openArm ctx.setup (startCarry ctx) proposal = openCarry ctx proposal := rfl

theorem openArm_of_ne {s : VerifierSetup E Digest} {c : Carry E Digest} (positive : c.idx ≠ 0)
    (proposal : Digest × Digest) : openArm s c proposal = c :=
  ite_eq_right_iff.mpr fun zero => absurd zero positive

/-- One call of the step: the proposal that an open reads, the step's operation slots, and the
application state after it. -/
structure Call (σ Digest : Type) where
  proposal : Digest × Digest
  ops : List OpSlot
  next : σ

/-- The run's invocation of a call. -/
def Call.toInvocation (call : Call σ Digest) : Invocation σ := ⟨call.ops, call.next⟩

/-- One call: the open arm, then the step. -/
noncomputable def invoke (s : VerifierSetup E Digest) (c : Carry E Digest) (call : Call σ Digest) :
    Option (Carry E Digest) :=
  step s (openArm s c call.proposal) call.ops

/-- Calls in turn. -/
noncomputable def runCalls (s : VerifierSetup E Digest) (c : Carry E Digest)
    (calls : List (Call σ Digest)) : Option (Carry E Digest) :=
  calls.foldlM (invoke s) c

theorem step_idx {s : VerifierSetup E Digest} {c c' : Carry E Digest} {ops : List OpSlot}
    (stepped : step s c ops = some c') : c'.idx = c.idx + 1 := by
  unfold step at stepped
  split_ifs at stepped
  rw [← Option.some.inj stepped]
  rfl

theorem openArm_idx (s : VerifierSetup E Digest) (c : Carry E Digest) (proposal : Digest × Digest) :
    (openArm s c proposal).idx = c.idx := by
  unfold openArm
  split_ifs <;> rfl

theorem runCalls_append (s : VerifierSetup E Digest) (c : Carry E Digest)
    (calls calls' : List (Call σ Digest)) :
    runCalls s c (calls ++ calls') = (runCalls s c calls).bind fun c' => runCalls s c' calls' := by
  simp only [runCalls, List.foldlM_append, Option.bind_eq_bind]

/-- Each call advances the index by one. -/
theorem runCalls_idx (s : VerifierSetup E Digest) :
    ∀ (calls : List (Call σ Digest)) (c c' : Carry E Digest), runCalls s c calls = some c' →
      c'.idx = c.idx + calls.length
  | [], c, c', ran => by
    rw [← Option.some.inj ran]
    rfl
  | call :: rest, c, c', ran => by
    unfold runCalls at ran
    rw [List.foldlM_cons] at ran
    cases stepped : invoke s c call with
    | none => rw [stepped] at ran; cases ran
    | some c'' =>
      rw [stepped] at ran
      have after := runCalls_idx s rest c'' c' ran
      have one : c''.idx = c.idx + 1 := by
        rw [step_idx stepped, openArm_idx]
      rw [after, one, List.length_cons]
      omega

theorem calls_ops (calls : List (Call σ Digest)) :
    (calls.map Call.toInvocation).map Invocation.ops = calls.map Call.ops := by
  simp [Function.comp_def, Call.toInvocation]

/-- Past the open, a call is the step on its slots. -/
theorem runCalls_continue (s : VerifierSetup E Digest) :
    ∀ (calls : List (Call σ Digest)) (c : Carry E Digest), c.idx ≠ 0 →
      runCalls s c calls = (calls.map Call.ops).foldlM (step s) c
  | [], _, _ => rfl
  | call :: rest, c, positive => by
    unfold runCalls
    rw [List.foldlM_cons, List.map_cons, List.foldlM_cons, invoke, openArm_of_ne positive]
    cases stepped : step s c call.ops with
    | none => rfl
    | some c' =>
      exact runCalls_continue s rest c' (by rw [step_idx stepped]; omega)

/-- The calls from the start carry are the run's open on the first call's proposal, then its
steps. -/
theorem runCalls_start (ctx : Context E Digest) (call : Call σ Digest)
    (rest : List (Call σ Digest)) :
    runCalls ctx.setup (startCarry ctx) (call :: rest) =
      finalCarry ctx call.proposal ((call :: rest).map Call.toInvocation) := by
  unfold runCalls finalCarry
  rw [calls_ops, List.foldlM_cons, List.map_cons, List.foldlM_cons, invoke, openArm_start]
  cases stepped : step ctx.setup (openCarry ctx call.proposal) call.ops with
  | none => rfl
  | some c' =>
    exact runCalls_continue ctx.setup rest c' (by rw [step_idx stepped]; simp [openCarry])

/-- Two application threads in turn are one. -/
theorem appThread_append {p : Geometry} (app : Application p σ) :
    ∀ {s s' s'' : σ} (run run' : List (Invocation σ)),
      AppThread app s run s' → AppThread app s' run' s'' → AppThread app s (run ++ run') s''
  | _, _, _, [], _, same, thread => by
    have same : _ = _ := same
    subst same
    exact thread
  | _, _, _, _ :: run, run', thread, thread' =>
    ⟨thread.1, appThread_append app run run' thread.2 thread'⟩

/-! ### The state digest and the steps of a witness -/

/-- How the IVC state binds the application state and the run's carry: the state is the digest
of the application state and the carry's words, which decode to a carry. -/
structure Binding (E Digest σ W St : Type) where
  digest : σ → W → St
  decode : W → Carry E Digest

namespace Binding

variable (b : Binding E Digest σ W St)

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

end Binding

/-- What one witness reads as: its input application state and carry words, its calls, one a
step, and its output application state and carry words. -/
structure RunStep (σ W Digest : Type) where
  appIn : σ
  carryIn : W
  calls : List (Call σ Digest)
  appOut : σ
  carryOut : W

namespace RunStep

/-- The step's input words. -/
def input (st : RunStep σ W Digest) : σ × W := (st.appIn, st.carryIn)

/-- The step's output words. -/
def output (st : RunStep σ W Digest) : σ × W := (st.appOut, st.carryOut)

/-- Two steps in turn: the first's input words, both steps' calls, the second's output words. -/
def append (st st' : RunStep σ W Digest) : RunStep σ W Digest :=
  ⟨st.appIn, st.carryIn, st.calls ++ st'.calls, st'.appOut, st'.carryOut⟩

/-- The step holds with `n` calls and the output state `zOut`: `zOut` is the digest of its output
words, the carry advances by its calls, and the application steps on each call's ports. -/
structure Holds (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
    (b : Binding E Digest σ W St) (n : ℕ) (st : RunStep σ W Digest) (zOut : St) : Prop where
  stateOut : zOut = b.digest st.appOut st.carryOut
  count : st.calls.length = n
  invoke : runCalls ctx.setup (b.decode st.carryIn) st.calls = some (b.decode st.carryOut)
  application : AppThread app st.appIn (st.calls.map Call.toInvocation) st.appOut

variable {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
  {b : Binding E Digest σ W St}

theorem Holds.idx {n : ℕ} {st : RunStep σ W Digest} {z : St} (h : st.Holds ctx app b n z) :
    (b.decode st.carryOut).idx = (b.decode st.carryIn).idx + n := by
  rw [runCalls_idx _ _ _ _ h.invoke, h.count]

/-- Two steps that hold, the second from the words the first ends at, hold in turn. -/
theorem Holds.append {n n' : ℕ} {st st' : RunStep σ W Digest} {z z' : St}
    (h : st.Holds ctx app b n z) (h' : st'.Holds ctx app b n' z') (link : st'.input = st.output) :
    (st.append st').Holds ctx app b (n + n') z' := by
  have carry : st'.carryIn = st.carryOut := congrArg Prod.snd link
  have appIn : st'.appIn = st.appOut := congrArg Prod.fst link
  refine ⟨h'.stateOut, ?_, ?_, ?_⟩
  · show (st.calls ++ st'.calls).length = _
    rw [List.length_append, h.count, h'.count]
  · show runCalls _ (b.decode st.carryIn) (st.calls ++ st'.calls) = some (b.decode st'.carryOut)
    rw [runCalls_append, h.invoke, Option.bind_some, ← carry]
    exact h'.invoke
  · show AppThread app st.appIn ((st.calls ++ st'.calls).map Call.toInvocation) st'.appOut
    rw [List.map_append]
    exact appThread_append app _ _ h.application (appIn ▸ h'.application)

/-- Steps `f 0`, …, `f k` in turn. -/
def chain (f : ℕ → RunStep σ W Digest) : ℕ → RunStep σ W Digest
  | 0 => f 0
  | k + 1 => (chain f k).append (f (k + 1))

theorem chain_input (f : ℕ → RunStep σ W Digest) : ∀ k, (chain f k).input = (f 0).input
  | 0 => rfl
  | k + 1 => chain_input f k

theorem chain_output (f : ℕ → RunStep σ W Digest) : ∀ k, (chain f k).output = (f k).output
  | 0 => rfl
  | _ + 1 => rfl

/-- Steps `f 0`, …, `f K` that each hold with one call from a carry in `Reach` whose index is below
`bound`, each from the words the one before it ends at, hold in turn from a carry in `Reach` whose
index is at most `bound − (K + 1)`. -/
theorem chain_holds {Reach : Carry E Digest → Prop} (K bound : ℕ) {f : ℕ → RunStep σ W Digest}
    {z : ℕ → St}
    (holds : ∀ j ≤ K, Reach (b.decode (f j).carryIn) → (b.decode (f j).carryIn).idx + 1 ≤ bound →
      (f j).Holds ctx app b 1 (z j) ∧ Reach (b.decode (f j).carryOut))
    (link : ∀ j < K, (f (j + 1)).input = (f j).output) (reach : Reach (b.decode (f 0).carryIn))
    (budget : (b.decode (f 0).carryIn).idx + (K + 1) ≤ bound) :
    ∀ k ≤ K, (chain f k).Holds ctx app b (k + 1) (z k) ∧ Reach (b.decode (f k).carryOut)
  | 0, _ => holds 0 (Nat.zero_le _) reach (by omega)
  | k + 1, hk => by
    have before := chain_holds K bound holds link reach budget k (by omega)
    have l := link k (by omega)
    have carry : (f (k + 1)).carryIn = (f k).carryOut := congrArg Prod.snd l
    have carryOut : (chain f k).carryOut = (f k).carryOut := congrArg Prod.snd (chain_output f k)
    have carryIn : (chain f k).carryIn = (f 0).carryIn := congrArg Prod.snd (chain_input f k)
    have idx := before.1.idx
    rw [carryOut, carryIn] at idx
    have after := holds (k + 1) hk (carry ▸ before.2) (by rw [carry, idx]; omega)
    exact ⟨before.1.append after.1 (l.trans (chain_output f k).symm), after.2⟩

end RunStep

/-- A step relation `valid` with the next state `step` refines the whole-run step through `read`,
`n` calls a witness, from the carries in `Reach` with index at most `bound − n`: the start carry is
in `Reach`; a witness valid at `z` opens `z` to its input words; and a witness valid at `z` whose
input carry is in `Reach` with index at most `bound − n` holds with `n` calls and `step z ω`, its
output carry in `Reach`. -/
structure StepRefines {Wit : Type} (ctx : Context E Digest) (app : Application ctx.plan.toGeometry σ)
    (b : Binding E Digest σ W St) (n bound : ℕ) (valid : St → Wit → Prop) (step : St → Wit → St)
    (read : Wit → RunStep σ W Digest) (Reach : Carry E Digest → Prop) : Prop where
  start : Reach (startCarry ctx)
  opens : ∀ z ω, valid z ω → z = b.digest (read ω).appIn (read ω).carryIn
  holds : ∀ z ω, valid z ω → Reach (b.decode (read ω).carryIn) →
    (b.decode (read ω).carryIn).idx + n ≤ bound →
    (read ω).Holds ctx app b n (step z ω) ∧ Reach (b.decode (read ω).carryOut)

/-! ### The run of a list of witnesses -/

section Run

variable {Wit : Type} (read : Wit → RunStep σ W Digest)

/-- The words after the witnesses `ws` from the words `x`: the last witness's output words. -/
def wordsAfter (x : σ × W) (ws : List Wit) : σ × W :=
  ws.foldl (fun _ ω => (read ω).output) x

/-- The calls that the witnesses give: each witness's calls in turn. -/
def callsOf (ws : List Wit) : List (Call σ Digest) :=
  ws.flatMap fun ω => (read ω).calls

/-- The run that the witnesses give. -/
def runOf (ws : List Wit) : List (Invocation σ) :=
  (callsOf read ws).map Call.toInvocation

/-- The proposal of the witnesses' first call, the one the run's open reads. -/
def proposalOf (ws : List Wit) : Option (Digest × Digest) :=
  (callsOf read ws).head?.map Call.proposal

theorem callsOf_cons (ω : Wit) (ws : List Wit) :
    callsOf read (ω :: ws) = (read ω).calls ++ callsOf read ws :=
  List.flatMap_cons

variable (b : Binding E Digest σ W St)

/-- A state collision along the witnesses from the words `x`: a witness whose input words differ
from the words before it, with one digest. -/
def LinkCollision : σ × W → List Wit → Prop
  | _, [] => False
  | x, ω :: ws => b.Collision (read ω).input x ∨ LinkCollision (read ω).output ws

end Run

variable {T : Types} (S : Scheme T)

/-- A valid run from the digest of the words `x`, along a relation that refines the whole-run step
with `n` calls a witness, from a carry in `Reach` whose index leaves room for every call below
`bound`, runs the calls from `x`'s carry along the application thread to the words after it, its
last state is their digest, and it has `n` calls a witness; or a witness opens its input state to
other words with one digest. -/
theorem run_or_collision {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {b : Binding E Digest σ W T.State} {n bound : ℕ} {read : T.Witness → RunStep σ W Digest}
    {Reach : Carry E Digest → Prop} (ref : StepRefines ctx app b n bound S.valid S.step read Reach) :
    ∀ (ws : List T.Witness) (z : T.State) (x : σ × W), S.ValidRun z ws →
      z = b.digest x.1 x.2 → Reach (b.decode x.2) → (b.decode x.2).idx + ws.length * n ≤ bound →
      (runCalls ctx.setup (b.decode x.2) (callsOf read ws) =
          some (b.decode (wordsAfter read x ws).2) ∧
        AppThread app x.1 (runOf read ws) (wordsAfter read x ws).1 ∧
        ws.foldl S.step z = b.digest (wordsAfter read x ws).1 (wordsAfter read x ws).2 ∧
        (callsOf read ws).length = ws.length * n) ∨
      LinkCollision read b x ws
  | [], z, x, _, hz, _, _ => Or.inl ⟨rfl, rfl, hz, by simp [callsOf]⟩
  | ω :: ws, z, x, run, hz, reach, budget => by
    obtain ⟨hω, run⟩ := run
    rcases b.eq_or_collision (x := (read ω).input) (y := x) ((ref.opens z ω hω).symm.trans hz) with
      same | collision
    · have carry : (read ω).carryIn = x.2 := congrArg Prod.snd same
      have appIn : (read ω).appIn = x.1 := congrArg Prod.fst same
      rw [List.length_cons, Nat.succ_mul] at budget
      obtain ⟨holds, reachOut⟩ := ref.holds z ω hω (carry ▸ reach) (by rw [carry]; omega)
      have idx := holds.idx
      rw [carry] at idx
      rcases run_or_collision ref ws (S.step z ω) (read ω).output run holds.stateOut reachOut
          (by show (b.decode (read ω).carryOut).idx + _ ≤ _; rw [idx]; omega) with
        ⟨ran, thread, fold, length⟩ | collision
      · refine Or.inl ⟨?_, ?_, fold, ?_⟩
        · rw [callsOf_cons, runCalls_append, ← carry, holds.invoke, Option.bind_some]
          exact ran
        · unfold runOf
          rw [callsOf_cons, List.map_append]
          exact appThread_append app _ _ (appIn ▸ holds.application) thread
        · rw [callsOf_cons, List.length_append, holds.count, length, List.length_cons]
          ring
      · exact Or.inr (Or.inr collision)
    · exact Or.inr (Or.inl collision)

/-- From the start words, a nonempty valid run of a relation that refines the whole-run step with
`n ≥ 1` calls a witness, within the index budget, is the run's open on its first call's proposal
and its steps (`finalCarry`), to the carry of the words after it, along the application thread,
with its last state their digest; or a witness opens its input state to other words with one
digest. -/
theorem final_or_collision {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {b : Binding E Digest σ W T.State} {n bound : ℕ} {read : T.Witness → RunStep σ W Digest}
    {Reach : Carry E Digest → Prop} (ref : StepRefines ctx app b n bound S.valid S.step read Reach)
    {startWords : W} (startDecode : b.decode startWords = startCarry ctx) (hn : 0 < n)
    {ws : List T.Witness} (nonempty : ws ≠ []) {z0 : T.State} {initial : σ}
    (run : S.ValidRun z0 ws) (start : z0 = b.digest initial startWords)
    (budget : ws.length * n ≤ bound) :
    (∃ proposal, proposalOf read ws = some proposal ∧
      finalCarry ctx proposal (runOf read ws) =
        some (b.decode (wordsAfter read (initial, startWords) ws).2) ∧
      AppThread app initial (runOf read ws) (wordsAfter read (initial, startWords) ws).1 ∧
      ws.foldl S.step z0 = b.digest (wordsAfter read (initial, startWords) ws).1
        (wordsAfter read (initial, startWords) ws).2 ∧
      (runOf read ws).length = ws.length * n) ∨
    LinkCollision read b (initial, startWords) ws := by
  rcases run_or_collision S ref ws z0 (initial, startWords) run start
      (by rw [startDecode]; exact ref.start)
      (by rw [startDecode]; show 0 + _ ≤ _; omega) with ⟨ran, thread, fold, length⟩ | collision
  · cases calls : callsOf read ws with
    | nil =>
      have : ws.length * n = 0 := by rw [← length, calls, List.length_nil]
      have : ws.length = 0 := by
        rcases Nat.mul_eq_zero.mp this with h | h
        · exact h
        · omega
      exact absurd (List.length_eq_zero_iff.mp this) nonempty
    | cons call rest =>
      rw [calls, startDecode, runCalls_start] at ran
      refine Or.inl ⟨call.proposal, by rw [proposalOf, calls]; rfl, ?_, thread, fold, ?_⟩
      · unfold runOf
        rw [calls]
        exact ran
      · rw [runOf, List.length_map, length]
  · exact Or.inr collision

end ProtogaLattice.Protocols.Memory.WholeRun
