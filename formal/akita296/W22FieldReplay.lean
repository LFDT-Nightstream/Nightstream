import W22Field
import W22ReceivePresentation

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
namespace ProtogaLattice.Akita.W22.Native.FieldDraw
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work (bits)
open Fresh24.W24Link.Work (state)

noncomputable section

def workBytes (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ) :=
  let s := state pub proof messages (index k)
  ((s.sponge.absorb (le64 (Fresh24.W24Link.Work.nonce messages s))).squeeze 8).1

variable {pub : Public} {proof : ByteArray} {messages : Array Message} {k : ℕ}

theorem operations (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (lo : 71 ≤ k) (hi : k < 507) (field : IsField k) :
    1 ≤ bits k ∧ bits k ≤ 64 ∧ index k + 2 ≤ 1396 ∧
    ∃ site level key, pub.ops[index k]? = some (.work site level (bits k)) ∧
      pub.ops[index k + 1]? = some (.challenge key (width k)) := by
  obtain ⟨pos, small, site, level, found⟩ := Work.workOp layout scripted k lo hi
  obtain ⟨cut, key, draw⟩ := atIndex lo hi field
  exact ⟨pos, small, cut, site, level, key, found, challenge_of_script layout scripted draw⟩

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] [Fintype E]

def Decoded (pub : Public) (proof : ByteArray) (messages : Array Message) (k : ℕ)
    (reply : Answer E) : Prop :=
  ∀ cut, index k + 2 ≤ cut →
    ∃ key out, pub.ops[index k + 1]? = some (.challenge key (width k)) ∧
      decodePool (pool pub proof messages k) (width k) = some out ∧ Draw (width k) reply out ∧
      ((recordedIn (state pub proof messages cut) key).toList.drop
        (recordedIn (state pub proof messages (index k + 1)) key).size).take (width k) = out.toList

theorem Decoded.projection {Wire : Type} {p : Path E Wire} {reply : Answer E}
    (h : Decoded pub proof messages k reply) (found : p.reply k = some reply) :
    FieldProjection p pub proof messages k := by
  obtain ⟨_, out, _, decoded, draw, _⟩ := h _ le_rfl
  exact ⟨reply, out, found, decoded, draw⟩

theorem projections {Wire : Type} {p : Path E Wire} (complete : p.rest.length = 507)
    (decoded : ∀ k, 71 ≤ k → k < 507 → IsField k →
      ∀ reply, p.reply k = some reply → Decoded pub proof messages k reply) :
    FieldProjections p pub proof messages := by
  intro l j lt
  obtain ⟨lo, before, hi⟩ := startBounds l
  let i := start l.castSucc + 1 + j
  have inside : i < p.rest.length := by unfold i; omega
  have found : p.reply i = some (p.rest[i].1) := by simp [Extract.Prefix.reply, inside]
  exact (decoded i (by unfold i; omega) (by omega) (interval l ⟨j, lt⟩) _ found).projection found

section Accepted

private theorem passed {i level g : ℕ} {site : Site} {s : Replayer} (positive : g ≠ 0)
    (ran : (((step pub proof messages i (.work site level g)).run).run s).1 = .ok ()) :
    worked ((s.sponge.absorb (le64 (Fresh24.W24Link.Work.nonce messages s))).squeeze 8).1 g = true := by
  obtain ⟨m, got, ok⟩ := step_work_passed pub proof messages i site level g s positive ran
  cases data : m.data with
  | nonce n canonical => simpa only [Op.input, data, Fresh24.W24Link.Work.nonce, got] using ok
  | _ =>
    simp only [step, positive, ↓reduceIte, run_bind, run_message, got, data] at ran
    cases ran

variable (layout : pub.layout = Registered.layout) (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none) (lo : 71 ≤ k) (hi : k < 507)

include layout scripted replayed lo hi

theorem workPassed : worked (workBytes pub proof messages k) (bits k) = true := by
  obtain ⟨pos, _, site, level, op⟩ := Work.workOp layout scripted k lo hi
  exact passed (Nat.ne_of_gt pos) (replay_step_ok pub proof messages replayed op).2

theorem bucket_eq {E : Type} [Fintype E] {reply : Answer E}
    (paid : reply none ∈ Extract.workZeros (CodeSlot E) (bits k)) :
    Fresh24.W24Link.Work.bucket (bits k) (reply none) =
      Fresh24.W24Link.Work.word messages (state pub proof messages (index k)) % 2 ^ bits k := by
  have small := (Work.workOp layout scripted k lo hi).2.1
  rw [(Fresh24.W24Link.Work.passes_iff (show bits k ≤ 131 by omega) _).mp paid]
  exact (of_decide_eq_true (workPassed layout scripted replayed lo hi)).symm

variable (field : IsField k) {reply : Answer E} {u : BytesFor k}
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
  unfold Fresh24.W24Link.Work.state at grown ⊢
  rw [← cut, after, same, Array.toList_append] at grown
  rw [← grown, List.append_assoc, List.drop_left' (by rw [Array.length_toList]),
    List.take_left' (by rw [Array.length_toList, decodePool_size decoded])]


theorem decoded_of_replay :
    reply none ∈ Extract.workZeros (CodeSlot E) (bits k) ∧ Decoded pub proof messages k reply := by
  have h {cut : ℕ} (later : index k + 2 ≤ cut) :=
    recorded layout scripted replayed lo hi field reads work draw later
  obtain ⟨_, _, _, _, paid, _⟩ := h le_rfl
  refine ⟨paid, fun cut later => ?_⟩
  obtain ⟨key, out, op, got, _, sampled, slice⟩ := h later
  exact ⟨key, out, op, got, sampled, slice⟩

end Accepted

#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.operations
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.Decoded.projection
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.projections
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.workPassed
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.bucket_eq
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.recorded
#audit_axioms ProtogaLattice.Akita.W22.Native.FieldDraw.decoded_of_replay

end
end ProtogaLattice.Akita.W22.Native.FieldDraw
