/-! The packed histogram of a sparse challenge family (Akita Appendix H.2, the base family
`C_0`). The entry `(u, v)` is the sum of `2^(bits·score)` over the assignments with `u`
coefficients of magnitude 1 and `v` of magnitude 2. -/

namespace NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram

/-- The exponents of one coefficient for the values 1, −1, 2 and −2. -/
structure Weights where
  posOne : Nat
  negOne : Nat
  posTwo : Nat
  negTwo : Nat

def initial (U V : Nat) : Array (Array Nat) :=
  Array.ofFn fun u : Fin (U+1) =>
    Array.ofFn fun v : Fin (V+1) => if u.val=0 ∧ v.val=0 then 1 else 0

def next (bits U V : Nat) (prev : Array (Array Nat)) (w : Weights) : Array (Array Nat) :=
  Array.ofFn fun u : Fin (U+1) =>
    Array.ofFn fun v : Fin (V+1) =>
      let prevVal := fun i j => (prev[i]!).getD j 0
      let singles := if u.val=0 then 0 else
        let previous := prevVal (u.val-1) v.val
        (previous <<< (bits*w.posOne)) + (previous <<< (bits*w.negOne))
      let doubles := if v.val=0 then 0 else
        let previous := prevVal u.val (v.val-1)
        (previous <<< (bits*w.posTwo)) + (previous <<< (bits*w.negTwo))
      prevVal u.val v.val + singles + doubles

def compute (bits U V : Nat) (rows : List Weights) : Array (Array Nat) :=
  rows.foldr (fun w hist => next bits U V hist w) (initial U V)

end NightstreamFPrime.Spec.Compression.Akita.ChallengeCount.Histogram
