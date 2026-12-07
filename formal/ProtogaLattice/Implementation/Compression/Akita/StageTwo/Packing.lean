import ProtogaLattice.Implementation.Compression.Akita.StageTwo.Replay
import ProtogaLattice.Implementation.Compression.Akita.Packing.PackingShapes

/-!
# Stage 2 coefficient-packing linear weight

Akita d50f700, `akita-verifier/src/coefficient_packing_relation/compact.rs`.
The four contributions are the consistency E term, its quotient term, the
direct E opening, and the consistency Z term. Addresses follow
`akita-params/src/witness.rs`; the setup supplies the resolved witness ranges.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoPacking

open CompressedArgument Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

structure Gadget where
  depth : ℕ
  logBasis : ℕ

def Gadget.weight (g : Gadget) (i : ℕ) : E := (2 : E) ^ (g.logBasis * i)

structure GroupLayout where
  eStart : ℕ
  zStart : ℕ
  quotientStart : ℕ
  consistencyRow : ℕ
  shape : AkitaCoefficientPacking.Shape
  witness : Gadget
  foldDepth : ℕ

def GroupLayout.subring (g : GroupLayout) := 2 ^ g.shape.tailBits
def GroupLayout.stride (g : GroupLayout) := 2 ^ g.shape.packBits
def GroupLayout.positions (g : GroupLayout) := 2 ^ g.shape.positionBits
def GroupLayout.blocks (g : GroupLayout) := 2 ^ g.shape.blockBits

def openingGadget : Gadget := ⟨22,3⟩
def quotientGadget : Gadget := ⟨22,3⟩

private def sum (n : ℕ) (f : ℕ → E) : E :=
  (List.range n).foldl (fun acc i => acc + f i) 0

private def basis (plane : ℕ) : E := if plane = 0 then 1 else ⟨0,1⟩

private def challengeAtPowers (powers : Array E) (challenge : AkitaSparseGroup.Challenge) : E :=
  challenge.signed.foldl (fun acc (i,c) =>
    let coefficient := powers[i]?.getD 0
    if c < 0 then acc - coefficient else acc + coefficient) 0

/-- The registered root packs both planes in one digit ring. The low coefficient
bits are shared across all opening digits and blocks. -/
def GroupLayout.eWeight (g : GroupLayout) (alpha scalar consistency claimWeight : E)
    (openingPoint finalPoint : List E) (challenge : ℕ → E) : E :=
  let axes := g.shape.prepare openingPoint
  let lowPoint := finalPoint.take g.shape.tailBits
  let highPoint := finalPoint.drop g.shape.tailBits
  let alphaSum := sum g.subring fun i => alpha ^ i * eqAt lowPoint i
  let tailSum := eqEval axes.tail lowPoint
  sum g.blocks fun block =>
    let coefficientWeight :=
      consistency * challenge block * alphaSum +
      scalar * claimWeight * eqAt axes.block block * tailSum
    coefficientWeight * sum openingGadget.depth fun digit =>
      openingGadget.weight digit * sum 2 fun plane =>
        basis plane * eqAt highPoint (g.eStart / g.subring +
          2 * (block * openingGadget.depth + digit) + plane)

def GroupLayout.qWeight (g : GroupLayout) (alpha consistency : E) (finalPoint : List E) : E :=
  let lowPoint := finalPoint.take g.shape.tailBits
  let highPoint := finalPoint.drop g.shape.tailBits
  let alphaSum := sum g.subring fun i => alpha ^ i * eqAt lowPoint i
  let highSum := sum quotientGadget.depth fun digit =>
    quotientGadget.weight digit * sum 2 fun plane =>
      basis plane * eqAt highPoint (g.quotientStart / g.subring + 2 * digit + plane)
  Neg.neg (consistency * (alpha ^ g.subring + 1) * alphaSum * highSum)

def GroupLayout.zWeight (g : GroupLayout) (alpha consistency : E)
    (openingPoint finalPoint : List E) : E :=
  let axes := g.shape.prepare openingPoint
  let sourceDimension := g.stride * g.subring
  let lowPoint := finalPoint.take g.shape.packBits
  let coefficientPoint := (finalPoint.drop g.shape.packBits).take g.shape.tailBits
  let highPoint := finalPoint.drop (g.shape.packBits + g.shape.tailBits)
  let alphaSum := sum g.subring fun i => alpha ^ i * eqAt coefficientPoint i
  let packSum := eqEval axes.pack lowPoint
  let highSum := sum g.positions fun position =>
    eqAt axes.position position * sum g.witness.depth fun witnessDigit =>
      g.witness.weight witnessDigit * sum g.foldDepth fun foldDigit =>
        openingGadget.weight foldDigit * eqAt highPoint (g.zStart / sourceDimension +
          (position * g.witness.depth + witnessDigit) * g.foldDepth + foldDigit)
  Neg.neg (consistency * packSum * alphaSum * highSum)

def GroupLayout.evaluate (g : GroupLayout) (scalarRow : ℕ) (alpha claimWeight : E)
    (tau1 openingPoint finalPoint : List E) (challenge : ℕ → E) : E :=
  let scalar := eqAt tau1 scalarRow
  let consistency := eqAt tau1 g.consistencyRow
  g.eWeight alpha scalar consistency claimWeight openingPoint finalPoint challenge +
    g.qWeight alpha consistency finalPoint + g.zWeight alpha consistency openingPoint finalPoint

def rootChallenges {r : AkitaRootVerifier.Root} (fold : AkitaFoldChallengeVerifier.Decoded r)
    (group : Fin 3) : List AkitaSparseGroup.Challenge :=
  ![List.ofFn fold.key,List.ofFn fold.witness,List.ofFn fold.inverse] group

/-- Evaluate from the supplied registered witness layout and the replayed root draws.
The caller supplies the setup correspondence for each geometry and gadget. -/
def rootWeight (r : AkitaRootVerifier.Root) (layout : Fin 3 → GroupLayout)
    (d : AkitaRootSponge.Draw) (fold : AkitaFoldChallengeVerifier.Decoded r)
    (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint) (c : AkitaStageTwoReplay.Checkpoint) : E :=
  let powers := (List.scanl (fun power _ => power * s.alpha) 1 (List.range 127)).toArray
  (List.finRange 3).foldl (fun acc group =>
    let challenges := ((rootChallenges fold group).map (challengeAtPowers powers)).toArray
    acc + (layout group).evaluate (AkitaStageTwoInput.scalarRow r) s.alpha (d.weights group) t.tau1
      (r.statement.requests group).point c.point (fun j => challenges[j]?.getD 0)) 0

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoPacking
