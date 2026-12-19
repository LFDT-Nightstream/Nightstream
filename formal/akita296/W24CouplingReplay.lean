import W24Coupling

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Coupling

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Work.Law (Stage stage)
open Work (bits index state)

noncomputable section

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

def Kind.Squeezes : (c : Kind) → c.Bytes → Prop
  | .sparse j, u =>
    FieldCoupling.workBytes pub proof messages (Work.start j) = Bytes.array u.1 ∧
    SparseCoupling.SameDraws pub proof messages j u.2
  | .field k .., u =>
    FieldCoupling.workBytes pub proof messages k = Bytes.array u.1 ∧
    FieldCoupling.pool pub proof messages k = Bytes.array u.2

def Squeezes (i : Stage) (u : BytesFor i) := (route i).Squeezes pub proof messages u

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] [Fintype E]

def Kind.Decoded : Kind → Answer E → Prop
  | .sparse j, reply => ∃ cs,
      (SparseCoupling.draws j).decoded reply (SparseCoupling.samples j cs) ∧
      SparseCoupling.Recorded pub proof messages j cs
  | .field k .., reply => ∀ cut, index k + 2 ≤ cut →
      ∃ key out, pub.ops[index k + 1]? = some (.challenge key (FieldCoupling.width k)) ∧
        decodePool (FieldCoupling.pool pub proof messages k) (FieldCoupling.width k) = some out ∧
        FieldCoupling.Draw (FieldCoupling.width k) reply out ∧
        ((recordedIn (state pub proof messages cut) key).toList.drop
          (recordedIn (state pub proof messages (index k + 1)) key).size).take
            (FieldCoupling.width k) = out.toList

def Decoded (i : Stage) (reply : Answer E) := (route i).Decoded pub proof messages reply

variable {pub proof messages} {zMax rice : ℕ}
  (layout : pub.layout = layout24 zMax rice) (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)

include layout scripted replayed

theorem Kind.accepted {c : Kind} {reply : Answer E} {u : c.Bytes}
    (reads : c.Reads reply u) (squeezes : c.Squeezes pub proof messages u) :
    reply none ∈ Extract.workZeros (CodeSlot E) (bits c.position) ∧
      c.Decoded pub proof messages reply := by
  cases c with
  | sparse j =>
    have lo : 75 ≤ Work.start j := by fin_cases j <;> decide
    have hi : Work.start j < 568 := by fin_cases j <;> decide
    have passed := FieldCoupling.workPassed layout scripted replayed lo hi
    obtain ⟨work, draws⟩ := squeezes
    obtain ⟨cs, ok, pushed⟩ := SparseCoupling.recorded_of_replay layout scripted replayed draws
    rw [work] at passed
    obtain ⟨paid, right⟩ := reads _ passed ok
    exact ⟨paid, cs, right, pushed⟩
  | field k lo hi only =>
    obtain ⟨work, draw⟩ := squeezes
    have h {cut : ℕ} (later : index k + 2 ≤ cut) :=
      FieldCoupling.recorded layout scripted replayed lo hi only reads work draw later
    obtain ⟨_, _, _, _, paid, _⟩ := h le_rfl
    refine ⟨paid, fun cut later => ?_⟩
    obtain ⟨key, out, op, got, _, draw, slice⟩ := h later
    exact ⟨key, out, op, got, draw, slice⟩

theorem accepted {i : Stage} {reply : Answer E} {u : BytesFor i}
    (matched : Reads i reply u) (squeezes : Squeezes pub proof messages i u) :
    reply none ∈ Extract.workZeros (CodeSlot E) (bits (stage i)) ∧
      Decoded pub proof messages i reply := by
  have h := Kind.accepted layout scripted replayed (c := route i) matched squeezes
  rw [position] at h
  exact h

theorem from_update {i : Stage} (reply : Answer E) (u : Y)
    (squeezes : Squeezes pub proof messages i (update E i (reply, u) i)) :
    Work.bucket (bits (stage i)) (reply none) =
      Work.word messages (state pub proof messages (index (stage i))) % 2 ^ bits (stage i) ∧
    Decoded pub proof messages i reply := by
  obtain ⟨paid, result⟩ := accepted layout scripted replayed (update_reads E i reply u) squeezes
  exact ⟨FieldCoupling.bucket_eq layout scripted replayed (Nat.le_add_right _ _)
    (Nat.add_lt_add_left i.isLt 75) paid, result⟩

theorem workMatch {Wire : Type} (read : Extract.Reader Wire) (path : Path E Wire)
    (response : ∀ j : Fin 6, read.nonce (path.wire (Work.start j.castSucc)) =
      Work.nonce messages (state pub proof messages (index (Work.start j.castSucc) - 1)))
    (coupled : ∀ i : Stage, ∀ reply, path.reply (stage i) = some reply →
      ∃ u, Reads i reply u ∧ Squeezes pub proof messages i u) :
    Work.Match read path pub proof messages ∧
      ∀ i : Stage, ∀ reply, path.reply (stage i) = some reply → Decoded pub proof messages i reply := by
  refine ⟨⟨response, ?_⟩, ?_⟩
  · intro k lo hi reply got
    obtain ⟨i, rfl⟩ := Work.Law.covered k lo hi
    obtain ⟨_, ok, seen⟩ := coupled i reply got
    exact FieldCoupling.bucket_eq layout scripted replayed lo hi (accepted layout scripted replayed ok seen).1
  · intro i reply got
    obtain ⟨_, ok, seen⟩ := coupled i reply got
    exact (accepted layout scripted replayed ok seen).2

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.accepted
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.from_update
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Coupling.workMatch

end
end ProtogaLattice.Akita.Fresh24.W24Link.Coupling
