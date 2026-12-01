import NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

/-! The packed histogram without the entries that cannot reach the entry `(U, V)` in the
coefficients that remain. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

def clip (U V remaining : Nat) (state : Array (Array Nat)) : Array (Array Nat) :=
  Array.ofFn fun u : Fin (U+1) =>
    Array.ofFn fun v : Fin (V+1) =>
      if (U-u.val)+(V-v.val) ≤ remaining then (state[u.val]!).getD v.val 0 else 0

def nextPruned (bits U V remaining : Nat) (state : Array (Array Nat)) (w : Weights) :
    Array (Array Nat) :=
  clip U V remaining (next bits U V state w)

def pruned (bits U V remaining : Nat) : List Weights → Array (Array Nat)
  | [] => initial U V
  | w::rows => nextPruned bits U V remaining (pruned bits U V (remaining+1) rows) w

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram
