import NightstreamFPrime.Spec.Compression.Akita.Replay.StageTrace

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Replay

open NightstreamFPrime.Spec.Compression.Lib NightstreamFPrime.Spec.Compression.Game
open NightstreamFPrime.Spec.Compression (Game)
open NightstreamFPrime.Spec.Compression.Akita

/-- The operation squeezes challenges from the sponge. -/
def isDraw : Op → Bool
  | .challenge .. | .squeeze .. => true
  | _ => false

/-- The operations of the skeleton of `layout20` after the work of the stage `k - 1` and before
the work of the stage `k`. -/
def between20 (k : ℕ) : List (Op × ℕ) :=
  (sk20.take (workIndices20.getD k 0)).drop (if k = 0 then 0 else workIndices20.getD (k - 1) 0 + 1)

/-- No operation between the works of the stages `k - 1` and `k` is a work, and none squeezes
challenges after an operation that reads a message. -/
def ordered20 (k : ℕ) : Bool :=
  (between20 k).all (fun x => !isWork x.1) &&
    ((between20 k).dropWhile fun x => !x.1.reads).all fun x => !isDraw x.1

/-- Each message of the prover that the script of `layout20` reads is between the works of two
stages `k - 1` and `k`, after each squeeze of challenges between them: the code absorbs it
before the work of the stage `k`. -/
theorem skeleton20_ordered : (List.range 473).all ordered20 = true := by decide +kernel

end NightstreamFPrime.Spec.Compression.Akita.Replay
