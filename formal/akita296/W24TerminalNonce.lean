import W24TerminalReplay
import NightstreamFPrime.Spec.Compression.Akita.Replay.Causal

/-! W24 terminal bridge adapted from Replay.ShapeScript and Replay.Causal,
SuperNeo #296 (`68b0b0d`, Apache-2.0). -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1600000
namespace ProtogaLattice.Akita.Fresh24.W24Terminal

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Link

noncomputable section

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {pub : Public} {proof : ByteArray} {messages : Array Message} {full : Array Fq} {z : Array ℤ}

private theorem parts {A B : Type} {m : Build A} {f : A → Build B}
    {s t : ℕ × Array Op} {b : B} (ok : (m >>= f : Build B) s = .ok (b, t)) :
    ∃ a u, m s = .ok (a, u) ∧ f a u = .ok (b, t) := by
  change StateT.bind m f s = _ at ok
  unfold StateT.bind at ok
  cases h : m s with
  | error => rw [h] at ok; cases ok
  | ok z =>
    obtain ⟨a, u⟩ := z
    rw [h] at ok
    exact ⟨a, u, rfl, ok⟩

private theorem take_ops {plan : Array Run} {site : Site} {loss : ℕ} {r : Run}
    {s t : ℕ × Array Op} (ok : Build.take plan site loss s = .ok (r, t)) : t.2 = s.2 := by
  obtain ⟨n, ops⟩ := s
  unfold Build.take at ok
  simp only [bind, StateT.bind, get, getThe, MonadStateOf.get, StateT.get, pure, Except.pure,
    Except.bind] at ok
  rcases hp : plan[n]? with _ | run <;> simp only [hp] at ok
  · cases ok
  · by_cases hs : (run.site == site.text) = true
    · by_cases hl : run.loss = loss
      · simp only [hs, hl, ↓reduceIte] at ok
        cases ok
        rfl
      · simp only [hs, hl, ↓reduceIte] at ok
        cases ok
    · simp only [hs, Bool.false_eq_true, ↓reduceIte] at ok
      cases ok

private theorem work_ops {plan : Array Run} {level : ℕ} {site : Site} {loss bits : ℕ}
    {s t : ℕ × Array Op} (ok : Build.work plan level site loss bits s = .ok ((), t)) :
    t.2 = s.2.push (.work site level bits) := by
  unfold Build.work at ok
  obtain ⟨r, t', read, more⟩ := parts ok
  dsimp only at more
  split_ifs at more <;> cases more <;> simp_all only [take_ops read]

private theorem draws_ops {plan : Array Run} {level : ℕ} {g : FoldGroup}
    {s t : ℕ × Array Op} (ok : Build.foldChallenges plan level [g] s = .ok ((), t)) :
    t.2 = ((s.2.push (.foldNonce level responseNonceBits)).push
      (.work (.foldChallengeWork level) level
        (Extract.foldWorkBits ([g].map (·.coordinates)).sum (leastSetBits [g])))).push
      (.squeeze level 0 g) := by
  unfold Build.foldChallenges at ok
  obtain ⟨r, t', read, more⟩ := parts ok
  dsimp only at more
  split at more
  swap
  · cases more
  rename_i width
  obtain ⟨⟨⟩, _, emit, more⟩ := parts more
  cases emit
  obtain ⟨⟨⟩, v, work, more⟩ := parts more
  have done := work_ops work
  obtain ⟨⟨⟩, _, draws, last⟩ := parts more
  cases last
  simp only [List.zipIdx_cons, List.zipIdx_nil, List.forIn_cons, List.forIn_nil] at draws
  obtain ⟨step, _, body, tail⟩ := parts draws
  obtain ⟨⟨⟩, _, emit, more⟩ := parts body
  cases emit
  obtain ⟨run, _, got, finish⟩ := parts more
  split at finish
  · cases finish
    cases tail
    simp only [take_ops got, done, take_ops read, width]
  · cases finish

def bits := Extract.foldWorkBits 6 (Extract.setBits true 64)

private theorem tail_ops {plan : Array Run} {level : ℕ} {T : Replay.Terminal}
    {s t : ℕ × Array Op} (ok : Build.terminal plan level T s = .ok ((), t)) :
    ∃ ops : Array Op, t.2 = ((((ops.push (.foldNonce level responseNonceBits)).push
      (.work (.foldChallengeWork level) level
        (Extract.foldWorkBits ([T.group].map (·.coordinates)).sum (leastSetBits [T.group])))).push
      (.squeeze level 0 T.group)).push
      (.bounded ⟨level, "terminal.z", none⟩ T.zMax)).push (.terminal level) := by
  unfold Build.terminal at ok
  dsimp only at ok
  obtain ⟨⟨⟩, _, _, a⟩ := parts ok
  obtain ⟨⟨⟩, _, _, a⟩ := parts a
  obtain ⟨⟨⟩, _, _, a⟩ := parts a
  obtain ⟨⟨⟩, _, _, a⟩ := parts a
  obtain ⟨⟨⟩, _, draws, a⟩ := parts a
  obtain ⟨⟨⟩, _, bound, last⟩ := parts a
  cases bound
  cases last
  exact ⟨_, congrArg (fun ops : Array Op => (ops.push
    (.bounded ⟨level, "terminal.z", none⟩ T.zMax)).push (.terminal level)) (draws_ops draws)⟩

theorem terminal_ops {plan : Array Run} {ops : Array Op} {zMax rice : ℕ}
    (scripted : script (layout24 zMax rice) plan = .ok ops) :
    ops[ops.size - 5]? = some (.foldNonce 6 12) ∧
      ops[ops.size - 4]? = some (.work (.foldChallengeWork 6) 6 bits) := by
  unfold script at scripted
  dsimp only at scripted
  obtain ⟨⟨⟨⟩, n, out⟩, ran, found⟩ := except_bind_ok scripted
  cases found
  obtain ⟨⟨⟩, _, _, a⟩ := parts ran
  obtain ⟨⟨⟩, _, last, a⟩ := parts a
  obtain ⟨⟨j, tail⟩, _, get, finish⟩ := parts a
  cases get
  split at finish
  swap
  · cases finish
  cases finish
  obtain ⟨pre, eq⟩ := tail_ops last
  dsimp only at eq
  subst eq
  simp only [Array.size_push, Array.getElem?_push]
  simp
  split_ifs <;> first | omega | exact ⟨rfl, rfl, rfl⟩

def prior (pub : Public) (proof : ByteArray) (messages : Array Message) (distance : ℕ) :=
  stateBefore pub proof messages pub.ops (pub.ops.size - distance)

structure Grinding (pub : Public) (proof : ByteArray) (messages : Array Message) (n : ℕ) : Prop where
  response : ∃ msg, messages[(prior pub proof messages 5).next]? = some msg ∧ msg.data = .nonce n true
  valid : n < Extract.responseTries
  work : let s := prior pub proof messages 4
         ∃ msg k, messages[s.next]? = some msg ∧ msg.data = .nonce k true ∧ k < 2 ^ (bits + 7) ∧
           worked ((s.sponge.absorb (le64 k)).squeeze 8).1 bits = true

private theorem response {s : Replayer} {i : ℕ}
    (ran : (((step pub proof messages i (.foldNonce 6 12)).run).run s).1 = .ok ()) :
    ∃ n, (∃ msg, messages[s.next]? = some msg ∧ msg.data = .nonce n true) ∧
      n < Extract.responseTries := by
  cases found : messages[s.next]? with
  | none =>
      simp only [step, run_bind, run_message, found] at ran
      cases ran
  | some m =>
      cases data : m.data with
      | nonce n canon =>
        simp only [step, run_bind, run_message, found, data] at ran
        split at ran
        · rename_i ok
          exact ⟨n, ⟨m, rfl, by rw [data, ok.1]⟩, ok.2.resolve_left (by decide)⟩
        · cases ran
      | _ =>
        simp only [step, run_bind, run_message, found, data] at ran
        cases ran

private theorem work {s : Replayer} {i : ℕ}
    (ran : (((step pub proof messages i (.work (.foldChallengeWork 6) 6 bits)).run).run s).1 = .ok ()) :
    ∃ msg k, messages[s.next]? = some msg ∧ msg.data = .nonce k true ∧ k < 2 ^ (bits + 7) ∧
      worked ((s.sponge.absorb (le64 k)).squeeze 8).1 bits = true := by
  have positive : bits ≠ 0 := by decide
  cases found : messages[s.next]? with
  | none =>
    simp only [step, positive, ↓reduceIte, run_bind, run_message, found] at ran
    cases ran
  | some m =>
    cases data : m.data with
    | nonce n canon =>
      simp only [step, positive, ↓reduceIte, run_bind, run_message, found, data] at ran
      split at ran
      · rename_i ok
        refine ⟨m, n, rfl, by rw [data, ok.1], ok.2, ?_⟩
        simp only [run_bind, run_absorb, run_squeeze, run_modify] at ran
        split at ran
        · assumption
        · cases ran
      · cases ran
    | _ =>
      simp only [step, positive, ↓reduceIte, run_bind, run_message, found, data] at ran
      cases ran

theorem grindingOfRun {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (accepted : runProof pub proof = .verdict .accept)
    (cp : Checkpoints E pub proof messages full z) :
    ∃ n, Grinding pub proof messages n := by
  obtain ⟨nonce, paid⟩ := terminal_ops (layout ▸ verifyProof_scripted accepted)
  obtain ⟨n, found, valid⟩ := response (replay_step_ok pub proof messages cp.replayed nonce).2
  exact ⟨n, found, valid, work (replay_step_ok pub proof messages cp.replayed paid).2⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.terminal_ops
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Terminal.grindingOfRun

end
end ProtogaLattice.Akita.Fresh24.W24Terminal
