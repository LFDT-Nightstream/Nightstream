import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinShape
import NightstreamFPrime.Spec.Compression.Akita.Extract.PresentPage

/-! A transcript of the model that presents the bytes of a proof of `key20.aks` (Akita revision
`d50f700`; ePrint 2026/1983, revision of 2026-11-23, Section 10.3).

- `StepOk` is the step of the replay at an index without a stop: the check of the code there
  holds.
- `Tier.Shows T c path source point`: the answer of the fold stage decodes at each coordinate to
  `c`, and the checks of `T` present `path` on the stages of `T`. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

section Indices

/-- The operation is a work. -/
def isWork : Op → Bool
  | .work .. => true
  | _ => false

/-- The operation is a response nonce. -/
def isFoldNonce : Op → Bool
  | .foldNonce .. => true
  | _ => false

end Indices

section Code

variable (pub : Public) (proof : ByteArray) (messages : Array Message)

/-- The step of the replay at the index `c` has no stop: the check of the code at `c` holds on the
state before it. -/
def StepOk (c : ℕ) : Prop :=
  ∀ op, pub.ops[c]? = some op →
    (((step pub proof messages c op).run).run (stateBefore pub proof messages pub.ops c)).1 = .ok ()

/-- The state of the replay before the `fused.end` of the level `ℓ`. -/
abbrev fused20 (ℓ : ℕ) : Replayer := stateBefore pub proof messages pub.ops (fusedIndex pub.layout ℓ)

variable (E : Type) [Field E] [Fintype E] [DecidableEq E] [Algebra Zq E] [Degree2 E]

/-- The fold challenges that the sampler of the code drew at the trace level `ℓ` of the shape
`L`. -/
noncomputable def challengeTrace20 (ℓ : ℕ) (L : Key20.Level) (i : Fin L.shape.blocks) :
    Rq L.shape.innerDegree :=
  Poly.toRq L.shape.innerDegree (((drawnIn (fused20 pub proof messages ℓ) ℓ 0).map
    (Poly.ofSparse L.shape.innerDegree)).getD i (Poly.zero L.shape.innerDegree))

end Code

section Shows

variable {Block : Type} {Ring : Block → Type} [∀ b, Zero (Ring b)]
  {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Coord] [DecidableEq Coord]
  [Fintype Slot] [Nonempty Slot] {total : ℕ}

/-- A level shows the challenges `c` and the path `path` of the code on a transcript: the answer of
its fold stage decodes at each fold coordinate to `c`, and its checks for the source `source`
present `path` on its stages. -/
def Tier.Shows (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)
    (c : (b : Block) → Ring b) (path : List Move) (source : Source)
    (point : Prefix Wire (Option Coord → Slot) total) : Prop :=
  (∃ reply, point.reply T.start = some reply ∧ ∀ b, T.decode b (reply (T.block b)) = some (c b)) ∧
    Presents T.read (point.wire (T.start + 1))
      (((point.rest.take T.finish).drop (T.start + 1)).map fun move => (view move.1, move.2)) path
      (T.check (point.wire T.start) (T.challenge point) source)

end Shows

end NightstreamFPrime.Spec.Compression.Akita.Replay
