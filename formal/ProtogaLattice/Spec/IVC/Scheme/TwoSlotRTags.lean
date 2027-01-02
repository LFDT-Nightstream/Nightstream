import ProtogaLattice.Spec.IVC.Scheme.TwoSlotR

/-!
# The capacities of a certificate's hashes in variant R

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R).
Specification only.

A certificate of variant R runs five hashes on the scheme's permutation: its transcript, and the
leaf and node hashes of the tree of fresh words and of an accumulator's tree. Each starts from a
capacity of 4 elements. Every other hash of the scheme starts from `Duplex.rootOf` of a tag of
two elements, whose third and fourth elements are `0`.

A certificate hash's capacity holds a tag in its first two elements and the index of its hash,
from `1` to `5`, in the third (`certRoot`). So the five capacities differ from each other, and
from `Duplex.rootOf` of every tag, by their third element alone. Nothing is asked of SHAKE256
for this: the tag binds the parameter words, and the index separates.

* `CertRole`, `CertRole.index`, `CertRole.label`: the five hashes, their indices and labels.
* `certDomainLabel`, `certPattern`, `certRoot`: the domain of a certificate's tags, a hash's
  pattern, and its capacity over the parameter words.
* `VariantR.certRoots`, `VariantR.otherTags`: a kind's five capacities, and the tags of the
  scheme's other hashes.
* `VariantR.TagsSeparated`: the five capacities of each kind are pairwise different and none is
  `Duplex.rootOf` of a tag of another hash of the scheme.
* `VariantR.KindsSeparated`: the transcript's capacity of one kind is none of the five capacities
  of the other kind.
* `VariantR.TagsOffRoots`: none of the five capacities of a kind is `Duplex.rootOf` of any tag.
-/

namespace ProtogaLattice.Exec.IVC

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.TwoSlot

namespace LaneTwoSlotIVC

/-- The five hashes of a certificate: the transcript, and the leaf and node hashes of the tree
of fresh words and of an accumulator's tree. -/
inductive CertRole where
  | transcript
  | freshLeaf
  | freshNode
  | accLeaf
  | accNode
  deriving DecidableEq

/-- A certificate hash's index, from `1` to `5`. No hash has the index `0`, the third element
of `Duplex.rootOf`. -/
def CertRole.index : CertRole → ℕ
  | .transcript => 1
  | .freshLeaf => 2
  | .freshNode => 3
  | .accLeaf => 4
  | .accNode => 5

/-- A certificate hash's label. -/
def CertRole.label : CertRole → String
  | .transcript => "certificate/transcript"
  | .freshLeaf => "certificate/fresh-leaf"
  | .freshNode => "certificate/fresh-node"
  | .accLeaf => "certificate/accumulator-leaf"
  | .accNode => "certificate/accumulator-node"

/-- The domain of a certificate's tags. -/
def certDomainLabel : String := "ProtogaLattice/v1/certificate/poseidon2"

/-- A certificate hash's pattern: one entry that names the hash. The sizes of the hash's
operations are not in it. -/
def certPattern (role : CertRole) : List Op :=
  [Duplex.absorbPattern role.label 0]

/-- **A certificate hash's capacity** over the parameter words: DR-008's tag of the hash under
the certificates' domain in the first two elements, the hash's index in the third, and `0` in
the fourth. -/
def certRoot (q : ℕ) [NeZero q] (params : List ℕ) (role : CertRole) : Fin 4 → ZMod q :=
  fun j =>
    if j.val = 0 then toZ (Duplex.tag (q := q) certDomainLabel params (certPattern role)).1
    else if j.val = 1 then toZ (Duplex.tag (q := q) certDomainLabel params (certPattern role)).2
    else if j.val = 2 then (role.index : ZMod q)
    else 0

namespace VariantR

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K 4 ν lam l₂ sp tq ρ)

/-- The five capacities of a kind's compiled step: the transcript's, and the leaf and node
capacities of the fresh tree and of the accumulator's tree. -/
def certRoots (kind : CircuitKind) : List (Fin 4 → ZMod q) :=
  [(R.steps kind).tag, (R.steps kind).fresh.leafRoot, (R.steps kind).fresh.nodeRoot,
    (R.steps kind).acc.leafRoot, (R.steps kind).acc.nodeRoot]

variable [Fact (NonSquare q r)] [NeZero N]

/-- The tags of the scheme's other hashes, with `other` the kind of the accumulator hash and of
the folds' equation system: the state hash, the lattice accumulator's digest, the pending hash,
the accumulator hash, the export hash, and the transcripts of the light fold and of the refresh
fold. -/
def otherTags (other : CircuitKind) : List (Fin q × Fin q) :=
  [R.stateTag, X.digestTag, R.pendTag, R.accTag other, R.expTag,
    Duplex.tag domainLabel X.params (stackStepPattern N κ ℓ₀ ℓ₁
      (mergedKh X.b (X.cs other).degree) (mergedKh X.b (X.cs other).degree) (s + 2) ℓ₂ t X.w),
    Duplex.tag refreshDomainLabel X.params (laneRefreshStepPattern N κ ℓ₀ ℓ₁
      (mergedKh X.b (X.cs other).degree) (s + 2) ℓ₂ t X.w X.K)]

/-- **The certificates' capacities are separated**: for each kind the five capacities are
pairwise different, and none is `Duplex.rootOf` of a tag of another hash of the scheme
(`otherTags`). A condition on one instance and no probability. -/
def TagsSeparated : Prop :=
  ∀ kind, (R.certRoots kind).Nodup ∧
    ∀ c ∈ R.certRoots kind, ∀ other, ∀ tag ∈ R.otherTags other,
      c ≠ fun j => toZ (Duplex.rootOf tag j)

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **The kinds' transcripts are separated**: the capacity that the transcript of one kind's
certificates starts from is none of the five capacities of the other kind's certificates. The
trees' capacities are not in the statement, and two kinds may share them. -/
def KindsSeparated : Prop :=
  ∀ kind other, kind ≠ other → (R.steps kind).tag ∉ R.certRoots other

omit [Fact (NonSquare q r)] [NeZero N] in
/-- **No capacity of a certificate is the capacity of a tagged hash**: for each kind none of the
five is `Duplex.rootOf` of any tag of two elements. This covers every hash that starts from
`Duplex.rootOf`, in the scheme or not. -/
def TagsOffRoots : Prop :=
  ∀ kind, ∀ c ∈ R.certRoots kind, ∀ tag : Fin q × Fin q,
    c ≠ fun j => toZ (Duplex.rootOf tag j)

end VariantR

end LaneTwoSlotIVC

end ProtogaLattice.Exec.IVC
