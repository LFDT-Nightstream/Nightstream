import W24ReplayWorkScript

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.W24Link

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer

noncomputable section

namespace Work

def nonce (messages : Array Message) (s : Replayer) : ℕ :=
  match messages[s.next]? with
  | some m => match m.data with
    | .nonce n _ => n
    | _ => 0
  | none => 0

def word (messages : Array Message) (s : Replayer) : ℕ :=
  (Replay.Wire.word ((s.sponge.absorb (le64 (nonce messages s))).squeeze 8).1 0).toNat

def state (pub : Public) (proof : ByteArray) (messages : Array Message) (i : ℕ) :=
  stateBefore pub proof messages pub.ops i

variable {pub : Public} {proof : ByteArray} {messages : Array Message} {s : Replayer}
  {i level : ℕ} {site : Site} {g : ℕ}

theorem lowResponse
    (ran : (((step pub proof messages i (.foldNonce level 12)).run).run s).1 = .ok ()) :
    nonce messages s < responseTries := by
  unfold nonce
  cases found : messages[s.next]? with
  | none =>
    simp only [step, run_bind, run_message, found] at ran
    cases ran
  | some m =>
    cases data : m.data with
    | nonce n canonical =>
      simp only [step, run_bind, run_message, found, data] at ran
      split at ran
      · rename_i ok
        simp only [data]
        exact ok.2.resolve_left (by decide)
      · cases ran
    | _ =>
      simp only [step, run_bind, run_message, found, data] at ran
      cases ran

private theorem lowWork (positive : g ≠ 0)
    (ran : (((step pub proof messages i (.work site level g)).run).run s).1 = .ok ()) :
    nonce messages s < 2 ^ (g + 7) ∧ word messages s % 2 ^ g = 0 := by
  cases found : messages[s.next]? with
  | none =>
    simp only [step, positive, ↓reduceIte, run_bind, run_message, found] at ran
    cases ran
  | some m =>
    cases data : m.data with
    | nonce n canonical =>
      simp only [step, positive, ↓reduceIte, run_bind, run_message, found, data] at ran
      split at ran
      · rename_i ok
        simp only [word, nonce, found, data]
        refine ⟨ok.2, ?_⟩
        simp only [run_bind, run_absorb, run_squeeze, run_modify] at ran
        split at ran
        · rename_i passed
          exact of_decide_eq_true passed
        · cases ran
      · cases ran
    | _ =>
      simp only [step, positive, ↓reduceIte, run_bind, run_message, found, data] at ran
      cases ran

variable {E : Type} [Fintype E]

def bucket (g : ℕ) (slot : CodeSlot E) :=
  (Fintype.equivFin (CodeSlot E) slot).val / (Fintype.card (CodeSlot E) / 2 ^ g)

private theorem divides (h : g ≤ 131) :
    2 ^ g ∣ Fintype.card (CodeSlot E) := by
  refine (pow_dvd_pow 2 h).trans ?_
  simp only [CodeSlot, Fintype.card_prod, Fintype.card_fin]
  exact (Nat.dvd_mul_right _ _).mul_left _

def splitSlot (E : Type) [Fintype E] (h : g ≤ 131) :
    CodeSlot E ≃ Fin (2 ^ g) × Fin (Fintype.card (CodeSlot E) / 2 ^ g) :=
  (Fintype.equivFin _).trans ((finCongr (Nat.mul_div_cancel' (divides h)).symm).trans finProdFinEquiv.symm)

theorem splitSlot_bucket (h : g ≤ 131) (slot : CodeSlot E) :
    ((splitSlot E h) slot).1.val = bucket g slot := rfl

theorem passes_iff (h : g ≤ 131) (slot : CodeSlot E) :
    slot ∈ workZeros (CodeSlot E) g ↔ bucket g slot = 0 := by
  have pos := (splitSlot E h slot).2.isLt
  have large : 0 < Fintype.card (CodeSlot E) / 2 ^ g := Nat.zero_lt_of_lt pos
  simp only [workZeros, Finset.mem_filter, Finset.mem_univ, true_and, bucket]
  exact ⟨Nat.div_eq_of_lt, fun zero => (Nat.div_lt_iff_lt_mul large).mp
    (show _ < 1 by rw [zero]; decide) |>.trans_le (by rw [one_mul])⟩

variable {Wire : Type} (read : Reader Wire) (p : Path E Wire)

/-- At each work site, the low bits of the replay squeeze select the bucket
of the typed work slot. `splitSlot_bucket` gives every bucket the same size. -/
structure Match (pub : Public) (proof : ByteArray) (messages : Array Message) : Prop where
  response : ∀ j : Fin 6, read.nonce (p.wire (start j.castSucc)) =
    nonce messages (state pub proof messages (index (start j.castSucc) - 1))
  answer : ∀ k, 75 ≤ k → k < 568 → ∀ reply, p.reply k = some reply →
    bucket (bits k) (reply none) = word messages (state pub proof messages (index k)) % 2 ^ bits k

variable [Field E] [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {full : Array Fq} {z : Array ℤ} {zMax rice : ℕ}
  {p read}

theorem Match.response_lt (h : Match read p pub proof messages)
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z) (j : Fin 6) :
    read.nonce (p.wire (start j.castSucc)) < responseTries := by
  rw [h.response]
  exact lowResponse (replay_step_ok pub proof messages cp.replayed (responseOp layout scripted j.castSucc)).2

theorem Match.paid (h : Match read p pub proof messages)
    (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
    (cp : Checkpoints E pub proof messages full z) {k : ℕ} (lo : 75 ≤ k) (hi : k < 568)
    {reply : Reply (CodeSlot E)} (answered : p.reply k = some reply) :
    reply none ∈ workZeros (CodeSlot E) (bits k) := by
  obtain ⟨pos, small, site, level, op⟩ := workOp layout scripted k lo hi
  have passed := lowWork (Nat.ne_of_gt pos) (replay_step_ok pub proof messages cp.replayed op).2
  rw [passes_iff (by omega : bits k ≤ 131), h.answer _ lo hi _ answered]
  exact passed.2

end Work

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.splitSlot_bucket
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.passes_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.lowResponse
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Match.response_lt
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Match.paid

end
end ProtogaLattice.Akita.Fresh24.W24Link
