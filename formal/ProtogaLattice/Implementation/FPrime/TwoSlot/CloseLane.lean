import ProtogaLattice.Implementation.FPrime.TwoSlot.RStep
import ProtogaLattice.Implementation.Circuits.Gadgets.Ternary

/-!
# The closing lane of variant R, as a formal circuit

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). The
closing lane is the part of a final proof's check that reads Poseidon2 and no codeword: it opens
the last state hash to the running instance and the side state, each kind's pending digest to
its list of public inputs, each kind's accumulator digest to an accumulator's instance, and
that instance's root at the positions of a spot check. It is built from the gadgets of the step
circuit of variant R (`Implementation.FPrime.TwoSlot.RStep`) and from the opening of
`Implementation.Circuits.Gadgets.Ternary`. No step folds it. Definitions only;
`Proofs.FPrime.TwoSlot.CloseLane` proves their meaning and `Proofs.FPrime.TwoSlot.CloseLaneSize`
their size.

* `eachFC`, `eqsFC`: circuits with no result in turn, and equal vectors.
* `pendSlotsFC`: the digest of the live members of `cap` places, each place a bit and a member.
* `CloseKindIn`, `CloseIn`: a kind's inputs and the lane's.
* `closePendFC`: a kind's pending digest opens to the live members of its `cap` places.
* `closeAccFC`: a kind's accumulator digest, when present, is the hash of an instance.
* `CloseMode`, `CloseMode.deployed`, `CloseMode.ideal`, `CloseMode.Hashed`: whether the lane
  holds the rows of the tree's hashes. The deployed lane does, and it is the default. The ideal
  lane of `paper/decisions/DR-048-ideal-closing-lane.md` does not: its final verifier checks
  the hashes in the clear.
* `closeOpensFC`: `tq` openings of the instance's root, each at the position a squeezed element
  names, as the spot check reads it. In the ideal mode it is the positions alone.
* `closeHashFC`, `closeStateFC`: the state hash of both running accumulators and the side
  state, equal to the lane's hash.
* `closeKindFC`, `closeLaneFC`: **the closing lane**.

## What the lane does not check

The lane is one part of the clear final verifier of the direct close
(`VariantR.DirectCloseAccepts`), and by itself it shows none of the following. The compression
game of `Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression` supplies each of them, and
`VariantR.directCloseAccepts_of_checks` names the part that does.

* The squeezed elements `draws` and the opened `leaves` are free inputs. The lane does not
  compute the sponge that draws the positions, so it does not show that a position is the one
  that the spot-check decider draws from the root, the claim and the message.
* It does not show that an opened leaf is the symbol of the message's codeword at its position.
* It does not check the accumulator's claim: neither the evaluation of the codeword nor the
  bundled-system part.
* It checks no step circuit, so no uncertified step's assignment.
* It does not compare the last public input's output half with the state hash, and it has no
  input for the step count, so it checks neither `n ≥ 1` nor `n < q`.
* It does not check that the depths are within the cap.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.HashTree

local notation "Q" => Params.v1Modulus

attribute [local instance] fact_five_lt_v1

/-- **Whether the closing lane holds the rows of the hashes of the tree `T`.** -/
class CloseMode (T : SpongeTree (ZMod Q) 4) where
  hashed : Bool

/-- The deployed lane: every opened path's hashes are rows of the lane. It is the default. -/
@[reducible] instance CloseMode.deployed {T : SpongeTree (ZMod Q) 4} : CloseMode T := ⟨true⟩

/-- The ideal lane: no row of the lane is a hash of the tree. -/
@[reducible] def CloseMode.ideal {T : SpongeTree (ZMod Q) 4} : CloseMode T := ⟨false⟩

/-- `P` in the deployed mode and nothing in the ideal mode: what the tree's hash rows give. -/
@[reducible] def CloseMode.Hashed (T : SpongeTree (ZMod Q) 4) [mode : CloseMode T] (P : Prop) :
    Prop :=
  match mode.hashed with
  | true => P
  | false => True

/-- Circuits with no result, one for each index in turn. -/
def eachFC {k : ℕ} (f : Fin k → FormalCircuit Q Unit) : FormalCircuit Q Unit :=
  (forFC () f).mapOut fun _ => ()

/-- `x = y` on every element, one row each. -/
def eqsFC {k : ℕ} (x y : Fin k → Lin Q) : FormalCircuit Q Unit :=
  eachFC fun j => eqCircuit (x j) (y j)

/-- **The digest of the live members of a list of places** from the digest `d` of the list
before: for each place in turn, the digest with the place's member appended, taken when the
place's bit is `1` and passed over when it is `0`. -/
def pendSlotsFC (tag : Fin Q × Fin Q) :
    (Fin 4 → Lin Q) → List (Lin Q × List (Lin Q)) → FormalCircuit Q (Fin 4 → Lin Q)
  | d, [] => FormalCircuit.pureFC d
  | d, place :: places =>
    (digestFC tag (Lin.ofConst 1 :: (List.ofFn d ++ place.2))).andThen fun appended =>
    (pickFC place.1 d appended).andThen fun d' => pendSlotsFC tag d' places

/-- **A kind's inputs of the closing lane**: `cap` places for pending public inputs of `pw`
elements with their bits, an accumulator's instance, and for each of `tq` queries a squeezed
element, the opened leaf and the children of the `h` nodes on its path. -/
structure CloseKindIn (T : SpongeTree (ZMod Q) 4) (cap pw m' κ' ν h tq : ℕ) where
  live : Fin cap → Lin Q
  pubs : Fin cap → Fin pw → Lin Q
  inst : AccInstForms T.digest m' κ' ν
  draws : Fin tq → Lin Q
  leaves : Fin tq → Fin T.width → Lin Q
  kids : Fin tq → Fin h → Fin T.arity → Fin T.digest → Lin Q

variable {r : ℕ} [Fact (NonSquare Q r)] {N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero N]

/-- **The closing lane's inputs** over a two-slot IVC: the state hash, what it absorbs of the
two-slot scheme's state with both running accumulators, both kinds' side states, and each
kind's inputs. -/
structure CloseIn (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (T : SpongeTree (ZMod Q) 4)
    (cap pw m' κ' ν h tq : ℕ) where
  hash : Fin X.w → Lin Q
  keys : Slots (Fin 4 → Lin Q)
  iter : Lin Q
  z0 : Fin X.zw → Lin Q
  zi : Fin X.zw → Lin Q
  prev : Lin Q
  depths : Slots (Lin Q)
  accs : Slots (LaneAccC (RLin Q N) (ELin Q) κ ℓ₀ ℓ₁ s ℓ₂ t N)
  sides : Slots (Fin 13 → Lin Q)
  kinds : Slots (CloseKindIn T cap pw m' κ' ν h tq)

section Kind

variable (C : RConsts) (T : SpongeTree (ZMod Q) 4) (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q)
  {cap pw m' κ' ν h tq : ℕ}

/-- **A kind's pending digest opens to the live members of its places**: every bit is a bit,
and the digest of the live members from the digest of the empty list is the side state's. -/
def closePendFC (side : Fin 13 → Lin Q) (live : Fin cap → Lin Q)
    (pubs : Fin cap → Fin pw → Lin Q) : FormalCircuit Q Unit :=
  (eachFC fun j => bitCircuit (live j)).andThen fun _ =>
  (pendSlotsFC C.pend (constForms C.pnone)
    (List.ofFn fun j => (live j, List.ofFn (pubs j)))).andThen fun d =>
  eqsFC d (sidePend side)

/-- **A kind's accumulator digest is the hash of an instance** when the side state's flag is
not `0`. -/
def closeAccFC {d : ℕ} (side : Fin 13 → Lin Q) (inst : AccInstForms d m' κ' ν) :
    FormalCircuit Q Unit :=
  (digestFC C.acc (List.ofFn inst.root ++ inst.claim.enc)).andThen fun digest =>
  eachFC fun j : Fin 4 => condEqCircuit (sideFlag side) (digest j) (sideHacc side j)

/-- **The openings of a spot check**: for each query, `openFC` of the tree at the position the
query's squeezed element names, from the opened leaf to `root`. In the ideal mode it is
`positionFC` alone: the position's digits and no hash. -/
def closeOpensFC [mode : CloseMode T] (ν : ℕ) (root : Fin T.digest → Lin Q)
    (draws : Fin tq → Lin Q) (leaves : Fin tq → Fin T.width → Lin Q)
    (kids : Fin tq → Fin h → Fin T.arity → Fin T.digest → Lin Q) : FormalCircuit Q Unit :=
  eachFC fun k =>
    match mode.hashed with
    | true =>
      (openFC T hT hT2 (draws k) ν h root (leaves k) (List.ofFn (kids k))).mapOut fun _ => ()
    | false => (positionFC (draws k) ν T.arity h hT hT2).mapOut fun _ => ()

/-- **A kind's part of the closing lane**: its pending digest, its accumulator digest and the
openings of the accumulator's root. -/
def closeKindFC [mode : CloseMode T] (side : Fin 13 → Lin Q) (I : CloseKindIn T cap pw m' κ' ν h tq) :
    FormalCircuit Q Unit :=
  (closePendFC C side I.live I.pubs).andThen fun _ =>
  (closeAccFC C side I.inst).andThen fun _ =>
  closeOpensFC T hT hT2 ν I.inst.root I.draws I.leaves I.kids

end Kind

section Lane

variable (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (C : RConsts)
  (T : SpongeTree (ZMod Q) 4) (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q)
  {cap pw m' κ' ν h tq : ℕ} (I : CloseIn X T cap pw m' κ' ν h tq)

/-- **The state hash of the lane's inputs**: the digests of both running accumulators, and the
state hash of variant R on them with the side states' elements. -/
def closeHashFC : FormalCircuit Q (List (Lin Q)) :=
  (laneAccDigestFC X.params I.accs.light).andThen fun light =>
  (laneAccDigestFC X.params I.accs.refresh).andThen fun refresh =>
  rStateHashFC X C.state I.keys I.iter I.z0 I.zi (Lin.ofConst 0) I.depths.light
    I.depths.refresh (fun j => light.getD j 0) (fun j => refresh.getD j 0) I.prev
    (sideElems I.sides.light I.sides.refresh)

/-- **The state hash opens to the running instance and the side state**: both side states are
well formed, the kind that ran last is a bit, and the state hash of the inputs is the lane's. -/
def closeStateFC : FormalCircuit Q Unit :=
  (wfFC I.sides.light).andThen fun _ =>
  (wfFC I.sides.refresh).andThen fun _ =>
  (bitCircuit I.prev).andThen fun _ =>
  (closeHashFC X C T I).andThen fun digest =>
  eqsFC (fun j => digest.getD j 0) I.hash

/-- **The closing lane**: the state hash's opening, then each kind's part on its side state. -/
def closeLaneFC [mode : CloseMode T] : FormalCircuit Q Unit :=
  (closeStateFC X C T I).andThen fun _ =>
  (closeKindFC C T hT hT2 I.sides.light I.kinds.light).andThen fun _ =>
  closeKindFC C T hT hT2 I.sides.refresh I.kinds.refresh

end Lane

end ProtogaLattice.Exec.Circuit.TwoSlotStep
