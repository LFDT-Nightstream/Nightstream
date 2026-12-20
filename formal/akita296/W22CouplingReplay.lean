import W22Coupling

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000

namespace ProtogaLattice.Akita.W22.Native.Coupling

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Timeline (Stage stage)
open Work (bits)
open Fresh24.W24Link.Work (state)

noncomputable section

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

def Kind.Squeezes : (c : Kind) → c.Bytes → Prop
  | .sparse j, u =>
    FieldDraw.workBytes pub proof messages (start j) = Bytes.array u.1 ∧
    Native.Sparse.SameDraws pub proof messages j u.2
  | .field k .., u =>
    FieldDraw.workBytes pub proof messages k = Bytes.array u.1 ∧
    pool pub proof messages k = Bytes.array u.2

def Squeezes (i : Stage) (u : BytesFor i) := (route i).Squeezes pub proof messages u

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E] [Fintype E]

def Kind.Decoded : Kind → Answer E → Prop
  | .sparse j, reply => ∃ cs,
      (Native.Sparse.draws j).decoded reply (Native.Sparse.samples j cs) ∧
      Native.Sparse.Recorded pub proof messages j cs
  | .field k .., reply => FieldDraw.Decoded pub proof messages k reply

def Decoded (i : Stage) (reply : Answer E) := (route i).Decoded pub proof messages reply

variable {pub proof messages}
  (layout : pub.layout = Registered.layout) (scripted : script pub.layout pub.plan = .ok pub.ops)
  (replayed : (replay pub pub.ops proof messages).1 = none)

include layout scripted replayed

theorem Kind.accepted {c : Kind} {reply : Answer E} {u : c.Bytes}
    (reads : c.Reads reply u) (squeezes : c.Squeezes pub proof messages u) :
    reply none ∈ Extract.workZeros (CodeSlot E) (bits c.position) ∧
      c.Decoded pub proof messages reply := by
  cases c with
  | sparse j =>
    have lo : 71 ≤ start j := by fin_cases j <;> decide
    have hi : start j < 507 := by fin_cases j <;> decide
    have passed := FieldDraw.workPassed layout scripted replayed lo hi
    obtain ⟨work, draws⟩ := squeezes
    obtain ⟨cs, ok, pushed⟩ := Native.Sparse.recorded_of_replay layout scripted replayed draws
    rw [work] at passed
    obtain ⟨paid, right⟩ := reads _ passed ok
    exact ⟨paid, cs, right, pushed⟩
  | field k lo hi only =>
    obtain ⟨work, draw⟩ := squeezes
    exact FieldDraw.decoded_of_replay layout scripted replayed lo hi only reads work draw

theorem accepted {i : Stage} {reply : Answer E} {u : BytesFor i}
    (matched : Reads i reply u) (squeezes : Squeezes pub proof messages i u) :
    reply none ∈ Extract.workZeros (CodeSlot E) (bits (stage i)) ∧
      Decoded pub proof messages i reply := by
  have h := Kind.accepted layout scripted replayed (c := route i) matched squeezes
  rw [position] at h
  exact h


end
end ProtogaLattice.Akita.W22.Native.Coupling

#audit_axioms ProtogaLattice.Akita.W22.Native.Coupling.accepted
