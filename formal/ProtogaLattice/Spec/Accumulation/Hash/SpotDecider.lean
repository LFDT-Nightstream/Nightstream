import ProtogaLattice.Spec.Accumulation.Hash.CertificateLog
import ProtogaLattice.Spec.Accumulation.Hash.CompiledPath

/-!
# A spot-check decider for a hash accumulator

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R), whose
final decider this one relaxes. Paper: ePrint 2025/753,
Definition 10.2, which asks for a relaxed decider and does not define one. Specification only.

The decider of `Spec.Accumulation.Hash.CertificateLog` (`decideM`) reads the accumulated word and
recomputes its tree. The spot-check decider reads the accumulated message `w` and `queries`
opened paths. It absorbs the accumulator's root, its claim and `w` into a sponge on the
certificates' permutation with its own tag, squeezes `queries` positions, checks that each path
opens the symbol of `Enc(w)` at its position under the root, and checks the claim on `Enc(w)`.

* `SpotDecider`: the tag of the decider's sponge and the number of positions.
* `CompiledStep.SpotOpening`: the message and one path a position.
* `spotInput`, `spotOps`, `spotSqueezeOn`, `spotPositions`: what the sponge absorbs, its
  operations, the squeezed elements on an oracle, and the positions they name.
* `SpotAcceptsOn`, `spotOpenings`, `spotDecideM`: **the spot-check decider**, as a predicate on
  an oracle and as a computation whose queries are the permutation's calls.
* `spotOpen`: **the honest opening** of an accumulator's witness: its message, and the honest
  path to each position that the oracle gives.
* `SpotNamed`, `SpotFar`, `spotBad`: the accumulator and message that BackTrack names at a state,
  a message whose codeword is farther than the radius from the word read under the root, and
  **the bad set of the squeeze, fixed at its query**: the lists whose every position is one where
  the codeword of a far message agrees with the read word.
* `spotTargets`, `spotEsc`: the roots that a named input has absorbed, and **the escape sets of
  the spot-check decider**: for the accumulators' tree a known capacity or a known output's
  digest, a child of a known input, and a digest that is a root some named input has absorbed.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree ProtogaLattice.Exec

/-- The parameters of a spot-check decider: the capacity its sponge starts from and the number
of positions it opens. -/
structure SpotDecider (F : Type) (c : ℕ) where
  tag : Fin c → F
  queries : ℕ

namespace CompiledStep

variable {F K : Type} [Field F] [Field K] [Algebra F K] {r c m κ k ν lam l₂ s t ρ : ℕ}
  (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ) (D : SpotDecider F c)

/-- **What the spot-check decider reads for an accumulator**: the accumulated message, and for
each position an authentication path of the accumulators' tree. -/
structure SpotOpening where
  msg : Fin k → K
  paths : Fin D.queries → List (Step Z.acc.Digest Z.acc.arity)

/-- What the decider's sponge absorbs: the accumulator's root, its claim and the message. -/
def spotInput (a : AccInstance Z.acc.Digest K m κ ν) (w : Fin k → K) : List F :=
  List.ofFn a.root ++ Z.encClaim a.claim ++ Z.encVec w

/-- The operations of the decider's sponge: one absorb, then a squeeze of one element a
position. -/
def spotOps (a : AccInstance Z.acc.Digest K m κ ν) (w : Fin k → K) : List (SpongeOp F) :=
  [.absorb (Z.spotInput a w), .squeeze D.queries]

/-- The elements that the decider's sponge squeezes on `O`. -/
def spotSqueezeOn (O : Block F r c → Block F r c) (a : AccInstance Z.acc.Digest K m κ ν)
    (w : Fin k → K) : List F :=
  ((Duplex.run D.tag (Z.spotOps D a w)).run O).2

/-- The positions that squeezed elements name: element `j` read as its value modulo `2^ν`, as
the compiled step reads a shift query (`decodeMid`). -/
def spotPositions (l : List F) (j : Fin D.queries) : Fin ν → Bool :=
  (binEquiv ν).symm (IndexDraw.position Z.val (2 ^ ν) (l.getD j 0))

variable {Z D}

/-- The openings that the decider checks for squeezed elements `l`: at each position the symbol
of the message's codeword, with the given path, against the accumulator's root. -/
def SpotOpening.openings (W : Z.SpotOpening D) (a : AccInstance Z.acc.Digest K m κ ν)
    (l : List F) : List (Z.acc.Digest × Z.acc.Leaf × List (Step Z.acc.Digest Z.acc.arity)) :=
  List.ofFn fun j =>
    (a.root, Z.coords (Z.step.code.encode W.msg (Z.spotPositions D l j)), W.paths j)

/-- **The decision after the openings**, at squeezed elements `l`: every path is a path to its
position, and the accumulator's claim holds of the message's codeword. -/
def SpotOpening.Decides (W : Z.SpotOpening D) (a : AccInstance Z.acc.Digest K m κ ν)
    (l : List F) : Prop :=
  (∀ j, (W.paths j).map Prod.fst =
      digits Z.acc.arity Z.accHeight (binEquiv ν (Z.spotPositions D l j))) ∧
    a.claim.Holds Z.step.code Z.step.system (Z.step.code.encode W.msg)

variable (Z D)

/-- **The spot-check decider accepts on `O`**: every path has the tree's height, every opening
verifies against the accumulator's root, and the decision holds at the positions that `O` gives
the root, the claim and the message. -/
def SpotAcceptsOn (O : Block F r c → Block F r c) (a : AccInstance Z.acc.Digest K m κ ν)
    (W : Z.SpotOpening D) : Prop :=
  (∀ j, (W.paths j).length = Z.accHeight) ∧
    (∀ j, Z.acc.VerifiesOn O a.root
      (Z.coords (Z.step.code.encode W.msg (Z.spotPositions D (Z.spotSqueezeOn D O a W.msg) j)))
      (W.paths j)) ∧
    W.Decides a (Z.spotSqueezeOn D O a W.msg)

/-- **The honest opening** of an accumulator's witness on `O`: the witness's message, and for
each position that `O` gives the root, the claim and the message, the honest path to that
position in the tree of the witness's word. -/
def spotOpen (O : Block F r c → Block F r c) (a : AccInstance Z.acc.Digest K m κ ν)
    (W : AccWitness K k ν) : Z.SpotOpening D :=
  ⟨W.msg, fun j => Z.acc.openAt O Z.accHeight (fun i => Z.coords ((cubeWord ν).symm W.word i))
    (binEquiv ν (Z.spotPositions D (Z.spotSqueezeOn D O a W.msg) j))⟩

section Verifier

variable [DecidableEq F]

open Classical in
/-- **The spot-check decider**, a computation whose queries are the permutation's calls: run the
sponge on the root, the claim and the message, reject an opening with a path of another length
than the tree's height, check the openings and decide. The lengths are compared before any path
is hashed, so the calls for the tree are those of `queries` paths of `accHeight` steps, or
none. -/
noncomputable def spotDecideM (a : AccInstance Z.acc.Digest K m κ ν) (W : Z.SpotOpening D) :
    BlockComp F r c Bool :=
  (Duplex.run D.tag (Z.spotOps D a W.msg)).bind fun out =>
    if ∀ j, (W.paths j).length = Z.accHeight then
      (opensM Z.acc (W.openings a out.2)).bind fun ob =>
        .pure (ob && decide (W.Decides a out.2))
    else .pure false

/-! ## The bad set and the escape sets -/

/-- **BackTrack names the accumulator and the message at the state.** On the known pairs `h`,
the state `x` has the decider's tag and the blocks that the absorb of the root, the claim and
the message adds. -/
def SpotNamed (roots : Finset (Fin c → F)) (h : List (Block F r c × Block F r c))
    (x : Block F r c) (a : AccInstance Z.acc.Digest K m κ ν) (w : Fin k → K) : Prop :=
  backTrack roots h x =
    .found (D.tag, (Duplex.blocks D.tag [SpongeOp.absorb (Z.spotInput a w)]).reverse)

variable [DecidableEq K]

/-- **A message is far from the accumulator** on the trace `tr`: its codeword is farther than
the radius from the word read under the accumulator's root. -/
def SpotFar (tr : List (PermQuery (Block F r c) × Block F r c))
    (a : AccInstance Z.acc.Digest K m κ ν) (w : Fin k → K) : Prop :=
  Z.step.radius < hammingDist (Z.readAcc tr a.root) (Z.step.code.encode w)

variable [Fintype F]

/-- **The bad set of the decider's squeeze, fixed at the query.** For the pairs `h` known before
a query at the state `x`: the lists of `queries` elements whose every position is one where the
word read from `h` under the root has the symbol of the message's codeword, for an accumulator
and a far message named at `x`. -/
noncomputable def spotBad (roots : Finset (Fin c → F)) (h : List (Block F r c × Block F r c))
    (x : Block F r c) : Finset (List F) :=
  listSet D.queries fun l => ∃ a w, Z.SpotNamed D roots h x a w ∧ Z.SpotFar (pairsTrace h) a w ∧
    ∀ j, Z.readAcc (pairsTrace h) a.root (Z.spotPositions D l j) =
      Z.step.code.encode w (Z.spotPositions D l j)

open Classical in
/-- The roots that an input named at the queried state or at a known input has absorbed. -/
noncomputable def spotTargets (roots : Finset (Fin c → F))
    (h : List (Block F r c × Block F r c)) (q : PermQuery (Block F r c)) :
    Finset Z.acc.Digest :=
  Finset.univ.filter fun g => ∃ y ∈ insert q.point (dom h), ∃ a w,
    Z.SpotNamed D roots h y a w ∧ g = a.root

/-- **The escape sets of the spot-check decider**, apart from a squeeze in its bad set: for the
accumulators' tree a known capacity or a known output's digest (`treeEsc`) and a child of a
known input (`chunkEsc`), and a digest that is a root some named input has absorbed. -/
noncomputable def spotEsc (roots : Finset (Fin c → F)) (h : List (Block F r c × Block F r c))
    (q : PermQuery (Block F r c)) : Finset (Block F r c) :=
  treeEsc roots (digestOf Z.acc.digest) h q ∪ chunkEsc Z.acc.arity Z.acc.digest h q ∪
    Finset.univ.filter fun y => digestOf Z.acc.digest y.1 ∈ Z.spotTargets D roots h q

end Verifier

end CompiledStep

end ProtogaLattice.Protocols.HashAccumulation
