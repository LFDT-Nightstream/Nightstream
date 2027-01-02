import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseCoin
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.OffTagHash

/-!
# The ideal direct close at given positions queries off a sponge's tag

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Game.compiled_aux_checked` (`Proofs.Transcript.Duplex.GameCompile.JointAux`) runs a check
after the compiled verifier on the same permutation, and asks that each query of the check is
at a state with a chain from a root other than the compiled verifier's tag (`OffTag`). Here
that is shown of the ideal direct close at given positions, `coinCheckM`.

The roots that `coinCheckM` hashes from, for each kind's compiled step `Z`: the step
verifier's transcript runs from `Z.tag`; the openings of the fresh tree hash leaves from
`Z.fresh.leafRoot` and nodes from `Z.fresh.nodeRoot`; and the openings of the old
accumulators' trees and the decider's openings hash from `Z.acc.leafRoot` and `Z.acc.nodeRoot`.
So five roots a kind, and no other.

* `StepRootsOff`: a compiled step's five roots are among `roots` and none is `tag`.
* `offTag_opensM`, `offTag_verify`, `offTag_verifyAll`, `offTag_coinDecideM`,
  `offTag_coinKindCheckM`: the parts.
* `offTag_coinCheckM`: **the ideal direct close at given positions is off the tag** when
  each kind's five roots are.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.Compression.Game

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)
  {roots : Finset (Fin c → F)} {tag : Fin c → F}

omit [DecidableEq F] in
/-- **A compiled step's five roots are roots other than `tag`**: the transcript's, and each
tree's leaf root and node root. -/
structure StepRootsOff (roots : Finset (Fin c → F)) (tag : Fin c → F) : Prop where
  transcript : Z.tag ∈ roots ∧ Z.tag ≠ tag
  freshLeaf : Z.fresh.leafRoot ∈ roots ∧ Z.fresh.leafRoot ≠ tag
  freshNode : Z.fresh.nodeRoot ∈ roots ∧ Z.fresh.nodeRoot ≠ tag
  accLeaf : Z.acc.leafRoot ∈ roots ∧ Z.acc.leafRoot ≠ tag
  accNode : Z.acc.nodeRoot ∈ roots ∧ Z.acc.nodeRoot ≠ tag

/-- The checks of openings of a tree whose two roots are roots other than the tag. -/
theorem offTag_opensM (T : SpongeTree F c) (leaf : T.leafRoot ∈ roots ∧ T.leafRoot ≠ tag)
    (node : T.nodeRoot ∈ roots ∧ T.nodeRoot ≠ tag) :
    ∀ os : List (T.Digest × T.Leaf × List (HashTree.Step T.Digest T.arity)),
      OffTag roots tag (opensM (r := r) T os)
  | [] => OffTag.pure _
  | o :: os =>
    (OffTag.pathDigestM T leaf.1 leaf.2 node.1 node.2 o.2.1 o.2.2).bind fun _ =>
      (offTag_opensM T leaf node os).map _

variable {Z}

/-- The compiled verifier of a step whose five roots are roots other than the tag. -/
theorem offTag_verify (off : Z.StepRootsOff roots tag) (x : Z.Statement)
    (new : AccInstance Z.acc.Digest K m κ ν) (π : Z.Proof) :
    OffTag roots tag (Z.verify (r := r) x new π) := by
  classical
  unfold verify
  refine OffTag.bind ((OffTag.run off.transcript.1 off.transcript.2 _).of_trace fun O =>
    trace_squeezesM O _ _) fun outs => ?_
  refine OffTag.ite _ ?_ (OffTag.pure _)
  exact (offTag_opensM Z.fresh off.freshLeaf off.freshNode _).bind fun _ =>
    (offTag_opensM Z.acc off.accLeaf off.accNode _).bind fun _ => OffTag.pure _

/-- The compiled verifier on each certificate in turn. -/
theorem offTag_verifyAll (off : Z.StepRootsOff roots tag) :
    ∀ os : List (Z.Statement × AccInstance Z.acc.Digest K m κ ν × Z.Proof),
      OffTag roots tag (Z.verifyAll (r := r) os)
  | [] => OffTag.pure _
  | o :: os =>
    (offTag_verify off o.1 o.2.1 o.2.2).bind fun _ => (offTag_verifyAll off os).map _

/-- The decider's checks at given positions. -/
theorem offTag_coinDecideM (off : Z.StepRootsOff roots tag) (D : SpotDecider F c)
    (a : AccInstance Z.acc.Digest K m κ ν) (W : Z.SpotOpening D) (l : List F) :
    OffTag roots tag (Z.coinDecideM (r := r) D a W l) := by
  classical
  unfold coinDecideM
  exact OffTag.ite _ ((offTag_opensM Z.acc off.accLeaf off.accNode _).bind fun _ =>
    OffTag.pure _) (OffTag.pure _)

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep

namespace ProtogaLattice.Protocols.IVC

open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.RoK.HashTree ProtogaLattice.Compression.Game

variable {T : Types} {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F]
  {r c m κ k ν lam l₂ s t ρ : ℕ} {Zs : CircuitKind → CompiledStep F K c m κ k ν lam l₂ s t ρ}
  {Ds : CircuitKind → SpotDecider F c} {PD AD ED : Type} {hl : 0 < l₂}
  {roots : Finset (Fin c → F)} {tag : Fin c → F}

/-- The check of one kind. -/
theorem offTag_coinKindCheckM (off : ∀ kind, (Zs kind).StepRootsOff roots tag)
    (kind : CircuitKind) (E : List (Zs kind).Entry)
    (acc : Option (AccInstance (Zs kind).acc.Digest K m κ ν × SpotOpenings Zs Ds kind))
    (l : List F) : OffTag roots tag (coinKindCheckM (r := r) kind E acc l) := by
  unfold coinKindCheckM
  refine (offTag_verifyAll (off kind) E).bind fun _ => OffTag.bind ?_ fun _ => OffTag.pure _
  cases acc with
  | none => exact OffTag.pure _
  | some aW => exact offTag_coinDecideM (off kind) _ _ _ _

/-- **The ideal direct close at given positions queries off the tag**: when each kind's
transcript root and four tree roots are among `roots` and none is `tag`, each query of
`coinCheckM` on any claim is at a state with a chain, among its own calls, from a root other
than `tag`. -/
theorem offTag_coinCheckM (off : ∀ kind, (Zs kind).StepRootsOff roots tag)
    (bound : CircuitKind → ℕ)
    (claim : (DirectCloseClaim T (idealShape Zs PD AD ED hl) (SpotOpenings Zs Ds) ×
      (∀ kind, List (Zs kind).Entry)) × (CircuitKind → List F)) :
    OffTag roots tag (coinCheckM (r := r) bound claim) := by
  unfold coinCheckM
  cases claim.1.1.proof with
  | none => exact OffTag.pure _
  | some p =>
    dsimp only
    refine OffTag.ite _ ?_ (OffTag.pure _)
    exact (offTag_coinKindCheckM off .light _ _ _).bind fun _ =>
      (offTag_coinKindCheckM off .refresh _ _ _).bind fun _ => OffTag.pure _

end ProtogaLattice.Protocols.IVC
