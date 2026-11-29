import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinConverseTerminal
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinConverseLevels
import NightstreamFPrime.Spec.Compression.Akita.Replay.JoinConverseRange

/-! Theorem B of the join, direction "←", for `key20.aks`: the works (Akita revision `d50f700`,
`VerifierTranscript::check_grind`, `read_fold_response`, `VerifierFoldDraw`; ePrint 2026/1983,
revision of 2026-11-23, (146) and Figure 4, step 2).

- `Tier.works_of_decodes`, `Tier.tried_of_decodes`: the check `Tier.Decodes` of a level gives
  the work bits of each of its stages and the bound of the nonce of its response search. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Tier Presents view Prefix)

open Replayer

section Works

variable {Block : Type} {Ring : Block → Type}
  {Stmt Brk Wit Weak Wire Coord Slot Result Source : Type} [Fintype Slot] {total : ℕ}

/-- The check `Tier.Decodes` of a level with the fold stage `start`, `len` check stages and the
work bits `bits` of its stages: the work slot of the answer of each stage of the level has its
work bits. -/
theorem Tier.works_of_decodes (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)
    {point : Prefix Wire (Option Coord → Slot) total} (decodes : T.Decodes point)
    {start len : ℕ} {bits : ℕ → ℕ} (started : T.start = start) (length : T.costs.length = len)
    (fold : T.foldBits = bits start)
    (checks : ∀ index < len, T.bits.getD index 0 = bits (start + 1 + index)) {k : ℕ}
    (lo : start ≤ k) (hi : k < start + 1 + len) {reply : Option Coord → Slot}
    (answered : point.reply k = some reply) :
    reply none ∈ Extract.workZeros Slot (bits k) := by
  obtain ⟨⟨first, firstAt, firstWork, -⟩, later, -⟩ := decodes
  rw [started] at firstAt later
  rw [length] at later
  by_cases same : k = start
  · subst same
    obtain rfl := Option.some.inj (firstAt.symm.trans answered)
    rw [← fold]
    exact firstWork
  · have at_ : start + 1 + (k - (start + 1)) = k := by omega
    have known := later (k - (start + 1)) (by omega) reply (by rw [at_]; exact answered)
    rw [checks _ (by omega), at_] at known
    exact known

/-- The check `Tier.Decodes` of a level with the fold stage `start`: the nonce of the response
search in the message before the stage `start` is below `responseTries`. -/
theorem Tier.tried_of_decodes (T : Tier Block Ring Stmt Brk Wit Weak Wire Coord Slot Result Source)
    {point : Prefix Wire (Option Coord → Slot) total} (decodes : T.Decodes point) {start : ℕ}
    (started : T.start = start) : T.read.nonce (point.wire start) < Extract.responseTries := by
  subst started
  exact decodes.2.2

end Works

/-- The operation is a squeeze of field challenges or the draw of the fold challenges of a
group. -/
def isPool : Op → Bool
  | .challenge .. | .squeeze .. => true
  | _ => false

/-- The operation is a `fused.end` check. -/
def isFusedOp : Op → Bool
  | .check _ (.fused ..) => true
  | _ => false

/-- The operation is a `tensor.opening` check. -/
def isOpeningOp : Op → Bool
  | .check _ (.tensorOpening ..) => true
  | _ => false

/-- The operation is a `tensor.end` check. -/
def isTensorOp : Op → Bool
  | .check _ (.tensor ..) => true
  | _ => false

/-- The operation is a `stage3.end` check. -/
def isStage3Op : Op → Bool
  | .check _ (.stage3 ..) => true
  | _ => false

/-- The operation is the terminal. -/
def isTerminalOp : Op → Bool
  | .terminal _ => true
  | _ => false

/-- The operation is a check of the range proof of a level: `range.k.end`, the last check
`range.leaf.end` or `norm.end`, or `norm.integer`. -/
def isRangeOp : Op → Bool
  | .check _ (.range ..) | .check _ (.rangeNorm ..) | .check _ (.stage ..)
  | .check _ (.energy ..) => true
  | _ => false

end NightstreamFPrime.Spec.Compression.Akita.Replay
