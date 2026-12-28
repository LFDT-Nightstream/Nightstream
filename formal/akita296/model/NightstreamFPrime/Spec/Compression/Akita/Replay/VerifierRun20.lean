import NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib
open NightstreamFPrime.Spec.Compression.Akita
open Sponge (split answerOf spongeOf)
open Replayer

theorem isWork_erase (op : Op) : isWork op.erase = isWork op := by cases op <;> rfl

theorem Op.isTerminal_erase (op : Op) : op.erase.isTerminal = op.isTerminal := by
  cases op <;> rfl

theorem Verifier.askCount_erase : ∀ (l : List (Op × ℕ)) (covered : Bool),
    Verifier.askCount (l.map eraseAt) covered = Verifier.askCount l covered
  | [], _ => rfl
  | x :: l, covered => by
      show (if isWork x.1.erase then Verifier.askCount (l.map eraseAt) true + 1
        else if isDraw x.1.erase then
          Verifier.askCount (l.map eraseAt) true + (if covered then 0 else 1)
        else Verifier.askCount (l.map eraseAt) false) =
        (if isWork x.1 then Verifier.askCount l true + 1
        else if isDraw x.1 then Verifier.askCount l true + (if covered then 0 else 1)
        else Verifier.askCount l false)
      rw [isWork_erase, isDraw_erase, Verifier.askCount_erase l true,
        Verifier.askCount_erase l false]

theorem Verifier.digestCount_erase : ∀ l : List (Op × ℕ),
    Verifier.digestCount (l.map eraseAt) = Verifier.digestCount l
  | [] => rfl
  | x :: l => by
      show Verifier.digestCount (l.map eraseAt) + (if x.1.erase.isTerminal then 2 else 0) =
        Verifier.digestCount l + (if x.1.isTerminal then 2 else 0)
      rw [Op.isTerminal_erase, Verifier.digestCount_erase l]

/-- The skeleton of `layout20` has 473 works, and each draw is directly after a work or a
draw. -/
theorem askCount20 : Verifier.askCount sk20 false = 473 := by decide +kernel

/-- The skeleton of `layout20` has one terminal. -/
theorem digestCount20 : Verifier.digestCount sk20 = 2 := by decide +kernel

variable {L B C S D : ℕ} (pub : Public) (proof : ByteArray)
  (fs : Sponge.Base L B C → Sponge.Y S C) (hash : Sponge.Str D → Bytes 32) {zMax rice : ℕ}
  {messages : Array Message} {rest : ℕ}

/-- An accepted proof: the statement has the shape of the schedule row, the layout takes the
plan, and the replay of the decoded messages has no stop. -/
theorem replay_of_accepted
    (accepted : verifyProof (pub.withOracles fs hash) proof = .verdict .accept)
    (decoded : decode (pub.withOracles fs hash).sealed.ops proof = .ok (messages, rest)) :
    pub.shaped = true ∧
      script pub.layout pub.plan = .ok (pub.withOracles fs hash).sealed.ops ∧
      (replay (pub.withOracles fs hash).sealed (pub.withOracles fs hash).sealed.ops proof
        messages).1 = none := by
  obtain ⟨shaped, ran⟩ := (verifyProof_accept_iff _ _).mp accepted
  have scripted : script (pub.withOracles fs hash).sealed.layout
      (pub.withOracles fs hash).sealed.plan = .ok (pub.withOracles fs hash).sealed.ops :=
    verifyProof_scripted ran
  refine ⟨shaped, scripted, ?_⟩
  rw [verifyProof_script _ proof scripted] at ran
  obtain ⟨messages', rest', decoded', -, stops⟩ := (verifyBytes_accept _ _ _).mp ran
  rw [decoded] at decoded'
  cases decoded'
  rcases stop : (replay (pub.withOracles fs hash).sealed (pub.withOracles fs hash).sealed.ops
    proof messages).1 with _ | (_ | _ | _)
  · rfl
  · exact absurd stop (stops _ _).1
  · exact absurd stop (stops _ _).2.1
  · exact absurd stop (stops _ "").2.2

end NightstreamFPrime.Spec.Compression.Akita.Replay
