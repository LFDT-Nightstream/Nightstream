import ProtogaLattice.Spec.Accumulation.Hash.Relation

/-!
# The decider of hash-based accumulation

Paper: ePrint 2025/753, Construction 10.4, the algorithm `D_ACC`. Decision record:
`paper/decisions/DR-041-refresh-certificate.md`, section 2: the decider reads the equations once,
at the end of a run, on the accumulated witness.

`decider commit C S a W` runs the paper's checks on `acc.x = (rt, α, µ, β, η)` and
`acc.w = (f, w)`, in its order: `rt = commit f`, then `f̂(α) = µ`, `P̂(β, w) = η` and `f = C(w)`.
The commitment is abstract, so `(rt, td) = MT.Commit(f)` is `rt = commit f`
(`Spec.Accumulation.Hash.Relation`). The function is a specification: `P̂` is a sum over the
system's polynomials and is not compiled.
-/

namespace ProtogaLattice.Protocols.HashAccumulation

variable {F K Root : Type*} [Field F] [Field K] [Algebra F K] [DecidableEq K] [DecidableEq Root]
  {m κ k ν : ℕ}

/-- Construction 10.4's decider `D_ACC`: the root commits to the word, the word's multilinear
extension has the claimed value at `α`, `P̂(β, w) = η`, and the word encodes the message. -/
noncomputable def decider (commit : ((Fin ν → Bool) → K) → Root) (C : LinearCode K k ν)
    (S : EquationSystem F m κ k) (a : AccInstance Root K m κ ν) (W : AccWitness K k ν) : Bool :=
  decide (a.root = commit W.word) && decide (mleVal W.word a.claim.α = a.claim.μ) &&
    decide (S.bundle a.claim.τ a.claim.x W.msg = a.claim.η) && decide (W.word = C.encode W.msg)

end ProtogaLattice.Protocols.HashAccumulation
