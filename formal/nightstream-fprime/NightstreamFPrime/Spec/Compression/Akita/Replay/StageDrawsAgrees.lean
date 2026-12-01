import NightstreamFPrime.Spec.Compression.Akita.Replay.StageDraws

/-! The weights of a batching root on a transcript with the answer of its stage
(`Root.weights_of_reply`; Akita revision `d50f700`; `Replay/StageDraws.lean`). -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix Packs Samples
  countDraws draws)

open Replayer

/-- The weights of a batching root on a transcript with the answer of its stage. -/
theorem Root.weights_of_reply {E : Type} [Field E] [Fintype E] [DecidableEq E]
    {Wire Coord Slot Cand : Type} {count total : ℕ} [Fintype Slot] [Nonempty Slot]
    [Fintype Coord] [DecidableEq Coord] (R : Extract.Root E Wire Coord Slot Cand count total)
    {point : Prefix Wire (Option Coord → Slot) total} {reply : Option Coord → Slot}
    (answered : point.reply R.start = some reply) :
    R.weights point = Extract.sample (Coord → Slot) (Fin count → E) (view reply) := by
  simp [Extract.Root.weights, answered]

end NightstreamFPrime.Spec.Compression.Akita.Replay
