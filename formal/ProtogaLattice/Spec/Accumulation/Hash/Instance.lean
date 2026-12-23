import ProtogaLattice.Spec.Accumulation.Hash.Code
import ProtogaLattice.Spec.Accumulation.Hash.Decider
import ProtogaLattice.Spec.Transcript.Code.Commit
import ProtogaLattice.Proofs.Transcript.Code.ReedSolomon

/-!
# The accumulation relation on a hash tree and a Reed-Solomon code

Paper: ePrint 2025/753, Construction 10.4 (`acc.x = (rt, α, µ, β, η)` with
`(rt, td) = MT.Commit(f)`) and Definition 5.7. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 1, steps 2 and 3, and section 2.

`Spec.Accumulation.Hash.Relation` states the accumulation relation against an abstract commitment
and an abstract code. Here both are the ones DR-041 names: the hash tree of
`Spec.Transcript.Code.Commit` and the Reed-Solomon code of `Spec.Transcript.Code.ReedSolomon`.

`F` is the field that the sponge hashes, `K` the field of an accumulator's word. A leaf of the
tree is a row of `T.width` elements of `F`, so a symbol of `K` is written as a row by a map
`sym : K → T.Leaf`. At `K = F` it is the row of one element. For an extension `K` of `F` it is
the symbol's coordinates in a basis (`Spec.Accumulation.Hash.Fields`).

* `treeCommit T O h sym f`: the root of the tree of height `h` whose leaf `j` is the row of the
  symbol of `f` at the point `(binEquiv ν).symm j`.
* `treeAccRelation T O h sym C S`: the accumulation relation with this commitment and the code
  `C.onCube` of a linear code `C` of length `2^ν`.
* `rsAccRelation T O h sym x hx hk S`: the same at the Reed-Solomon code on the points `x`.
* `treeDecider`: Construction 10.4's decider at this commitment and code.

The commitment takes the oracle `O` that answers the permutation's calls as an argument. Nothing
here says who chooses `O`.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

open ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree

variable {F K : Type*} [Field F] [Field K] {r c m κ k ν : ℕ}

/-- The commitment to a word on the cube: the root of the hash tree of height `h` whose `j`-th
leaf is the row `sym` writes for the word's symbol at the point `(binEquiv ν).symm j`. -/
def treeCommit (T : SpongeTree F c) (O : Block F r c → Block F r c) (h : ℕ) (sym : K → T.Leaf)
    (f : (Fin ν → Bool) → K) : T.Digest :=
  T.commit O h fun j => sym ((cubeWord ν).symm f j)

variable [Algebra F K]

/-- The accumulation relation of Construction 10.4 with the hash tree `T` as the commitment and
the linear code `C` of length `2^ν`, read on the cube, as the code. -/
def treeAccRelation (T : SpongeTree F c) (O : Block F r c → Block F r c) (h : ℕ)
    (sym : K → T.Leaf) (C : Code.LinearCode K k (2 ^ ν)) (S : EquationSystem F m κ k)
    (a : AccInstance T.Digest K m κ ν) (W : AccWitness K k ν) : Prop :=
  AccRelation (treeCommit T O h sym) C.onCube S a W

/-- The accumulation relation with the hash tree `T` and the Reed-Solomon code of message length
`k` on the `2^ν` distinct points `x`. -/
def rsAccRelation (T : SpongeTree F c) (O : Block F r c → Block F r c) (h : ℕ)
    (sym : K → T.Leaf) (x : Fin (2 ^ ν) → K) (hx : Function.Injective x) (hk : k ≤ 2 ^ ν)
    (S : EquationSystem F m κ k) (a : AccInstance T.Digest K m κ ν) (W : AccWitness K k ν) :
    Prop :=
  treeAccRelation T O h sym (ReedSolomon.code x hx hk) S a W

/-- Construction 10.4's decider with the hash tree `T` and the linear code `C`. -/
noncomputable def treeDecider [DecidableEq F] [DecidableEq K] (T : SpongeTree F c)
    (O : Block F r c → Block F r c) (h : ℕ) (sym : K → T.Leaf) (C : Code.LinearCode K k (2 ^ ν))
    (S : EquationSystem F m κ k) (a : AccInstance T.Digest K m κ ν) (W : AccWitness K k ν) :
    Bool :=
  decider (treeCommit T O h sym) C.onCube S a W

end ProtogaLattice.Protocols.HashAccumulation
