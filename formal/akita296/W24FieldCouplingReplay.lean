import W24FieldCoupling

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
namespace ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work (index bits state)

noncomputable section

def workBytes (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :=
  let s := state pub proof messages (index k)
  ((s.sponge.absorb (le64 (Work.nonce messages s))).squeeze 8).1

def pool (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :=
  ((state pub proof messages (index k + 1)).sponge.squeeze (poolBytes (2 * width k))).1

variable {pub : Public} {proof : ByteArray} {messages : Array Message} {zMax rice k : ℕ}

private theorem passed {i level g : ℕ} {site : Site} {s : Replayer} (positive : g ≠ 0)
    (ran : (((step pub proof messages i (.work site level g)).run).run s).1 = .ok ()) :
    worked ((s.sponge.absorb (le64 (Work.nonce messages s))).squeeze 8).1 g = true := by
  obtain ⟨m, got, ok⟩ := step_work_passed pub proof messages i site level g s positive ran
  cases data : m.data with
  | nonce n canonical => simpa only [Op.input, data, Work.nonce, got] using ok
  | _ =>
    simp only [step, positive, ↓reduceIte, run_bind, run_message, got, data] at ran
    cases ran

variable (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none) (lo : 75 ≤ k) (hi : k < 568)

include layout scripted replayed lo hi

theorem workPassed : worked (workBytes pub proof messages k) (bits k) = true := by
  obtain ⟨pos, _, site, level, op⟩ := Work.workOp layout scripted k lo hi
  exact passed (Nat.ne_of_gt pos) (replay_step_ok pub proof messages replayed op).2

theorem bucket_eq {E : Type} [Fintype E] {reply : Answer E}
    (paid : reply none ∈ Extract.workZeros (CodeSlot E) (bits k)) :
    Work.bucket (bits k) (reply none) =
      Work.word messages (state pub proof messages (index k)) % 2 ^ bits k := by
  have small := (Work.workOp layout scripted k lo hi).2.1
  rw [(Work.passes_iff (show bits k ≤ 131 by omega) _).mp paid]
  exact (of_decide_eq_true (workPassed layout scripted replayed lo hi)).symm

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] [Fintype E]
  (field : IsField k) {reply : Answer E} {u : BytesFor k}
  (reads : Reads k reply u)
  (work : workBytes pub proof messages k = Bytes.array u.1)
  (draw : pool pub proof messages k = Bytes.array u.2)

include field reads work draw

theorem recorded {c : ℕ} (later : index k + 2 ≤ c) :
    ∃ key out, pub.ops[index k + 1]? = some (.challenge key (width k)) ∧
      decodePool (pool pub proof messages k) (width k) = some out ∧
      reply none ∈ Extract.workZeros (CodeSlot E) (bits k) ∧ Draw (width k) reply out ∧
      ((recordedIn (state pub proof messages c) key).toList.drop
        (recordedIn (state pub proof messages (index k + 1)) key).size).take (width k) = out.toList := by
  obtain ⟨_, _, _, _, _, key, _, op⟩ := operations layout scripted lo hi field
  obtain ⟨first, _, cut⟩ := stateBefore_le pub proof messages pub.ops later
    (before_of_replay pub proof messages replayed c)
  obtain ⟨ran, after⟩ := stateBefore_succ pub proof messages pub.ops op first
  obtain ⟨out, decoded, same, _⟩ := step_challenge_values pub proof messages _ _ _ _ ran
  change decodePool (pool pub proof messages k) (width k) = some out at decoded
  obtain ⟨paid, right⟩ := reads out (work ▸ workPassed layout scripted replayed lo hi) (draw ▸ decoded)
  refine ⟨key, out, op, decoded, paid, right, ?_⟩
  obtain ⟨extra, grown⟩ := (runFrom_grows pub proof messages
    ((pub.ops.zipIdx.toList.take c).drop (index k + 2))
    (state pub proof messages (index k + 2))).prefix_ key
  unfold Work.state at grown ⊢
  rw [← cut, after, same, Array.toList_append] at grown
  rw [← grown, List.append_assoc, List.drop_left' (by rw [Array.length_toList]),
    List.take_left' (by rw [Array.length_toList, decodePool_size decoded])]

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.workPassed
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.bucket_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling.recorded

end
end ProtogaLattice.Akita.Fresh24.W24Link.FieldCoupling
