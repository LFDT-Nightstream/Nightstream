import tests.Whiteout.Opening

/-! # Product and fused sumcheck verification -/

namespace Whiteout.Completion

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.Circuit ProtogaLattice.Compression ProtogaLattice.Compression.Lib
attribute [local instance] fact_nonSquare_v1

structure Challenges where
  product : Chunk 5
  fused : Chunk 21
  weights : Chunk 160
  tauPad : Chunk 21
  tauAux : Chunk 21
  bEta : E
  gamma : E
  zeta : E
  tauGroup : E
  projectionAt : E
  linearZ : E
  linearAux : E

def quadratic (c : E) (t : Chunk 2) (r : E) : E :=
  let linear := c - t 0 - t 0 - t 1
  t 0 + (t 1 * r + linear) * r

def cubic (c : E) (t : Chunk 3) (r : E) : E :=
  let linear := c - t 0 - t 0 - t 1 - t 2
  t 0 + ((t 2 * r + t 1) * r + linear) * r

def reduce {n d : Nat} (step : E → Chunk d → E → E)
    (wire : Fin n → Chunk d) (point : Chunk n) (claim : E) : E :=
  (List.finRange n).foldl (fun c i => step c (wire i) (point i)) claim

def fusedInput (p : Opening.Payload) (c : Challenges) : E :=
  let bits := wordValue p.completion.projection.val
  let y (i : Fin 160) := Int.ofNat ((bits >>> (35*i.val)) % 2^35) - 9855725433
  ((bits >>> 5600 : Nat) : E) + (∑ i, c.weights i * (y i : E)) + c.gamma * c.bEta

def suffix (active : Nat) (tau r : Chunk 21) : E :=
  if active ≥ 2^21 then 0 else
  let result := (List.finRange 21).foldl (fun state i =>
    let zero := (1 - tau i) * (1 - r i)
    let one := tau i * r i
    let all := state.1 * (zero + one)
    let ge := if active.testBit i.val then one * state.2 else one * state.1 + zero * state.2
    (all, ge)) ((1, 1) : E × E)
  result.2

def fusedCombination {R : Type} [CommRing R] (gamma zeta : R) (v : Fin 6 → R) : R :=
  v 0 * (v 0 + v 2) + gamma * (v 3 * v 0 + v 4 * v 1) + zeta * v 5 * v 1 * (v 1 + 1)

def zPad (c : Challenges) := (1 - c.tauGroup) * suffix 1410304 c.tauPad c.fused

def auxPad (c : Challenges) := c.tauGroup * suffix 1666944 c.tauPad c.fused

def auxEq (c : Challenges) := eqEval (List.ofFn c.tauAux) (List.ofFn c.fused)

def fusedPoint (p : Opening.Payload) (c : Challenges) : Chunk 6 :=
  ![p.completion.fused.terminal 0, p.completion.fused.terminal 1, c.projectionAt,
    c.linearZ + zPad c, c.linearAux + auxPad c, auxEq c]

def productClaim (p : Opening.Payload) (c : Challenges) : E :=
  reduce quadratic p.completion.product.rounds c.product p.completion.claim

def fusedClaim (p : Opening.Payload) (c : Challenges) : E :=
  reduce cubic p.completion.fused.rounds c.fused (fusedInput p c)

/-- Check the product and fused reductions for a parsed cut-2 payload. The caller must verify
the transcript, PoW, affine weights, projection transpose and terminal openings separately. -/
def check (p : Opening.Payload) (c : Challenges) : Bool :=
  decide (productClaim p c = p.completion.product.terminal 0 * p.completion.product.terminal 1 ∧
    fusedClaim p c = fusedCombination c.gamma c.zeta (fusedPoint p c))

end Whiteout.Completion
