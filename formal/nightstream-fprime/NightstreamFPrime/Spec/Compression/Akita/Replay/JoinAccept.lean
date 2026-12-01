import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinPresent

/-! Theorem B of the join, direction "→": the steps of the replay of an accepted proof (Akita
revision `d50f700`).

- `stepOk_of_accept`: each step of the replay of an accepted proof has no stop.
- `ofFn_getD_map`: the points of the public groups as lists of `E`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

/-- Each step of the replay of an accepted proof has no stop. -/
theorem stepOk_of_accept {pub : Public} {proof : ByteArray}
    (scripted : script pub.layout pub.plan = .ok pub.ops) (ends : endsFit pub.ops.zipIdx.toList = true)
    {full : Array Fq} (terminalSetup : pub.setupFor pub.layout.terminal.setupCount = some full)
    (accepted : runProof pub proof = .verdict .accept) {messages : Array Message} {rest : ℕ}
    (decoded : decode pub.ops proof = .ok (messages, rest)) (c : ℕ) :
    StepOk pub proof messages c := fun _ at_ =>
  (replay_step_ok pub proof messages
    (replay_of_decoded pub proof scripted ends terminalSetup accepted decoded).2 at_).2

/-- A list of `n` elements as the function of its entries. -/
theorem ofFn_getD_map {E : Type} [Field E] [Algebra Zq E] [Degree2 E] {l : List Ext} {n : ℕ}
    (length : l.length = n) :
    List.ofFn (fun i : Fin n => ((l.getD i Ext.zero).into : E)) = l.map Ext.into := by
  subst length
  refine List.ext_getElem (by simp) fun i inside _ => ?_
  simp [List.getD_eq_getElem?_getD]

end NightstreamFPrime.Spec.Compression.Akita.Replay
