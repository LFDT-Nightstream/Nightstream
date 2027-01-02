import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Coins

/-!
# One query fixes a root

`RootFixed` holds of a root that is the digest of a known output or a child in the rate of a
known input. A prover that built the tree under the root has the first. Here one forward query
gives the second for any root, so an experiment can fix a root it has not built a tree under.

* `CompiledStep.touch`: **the query.** A forward query on the block whose rate holds the root
  as its first child, zero elsewhere, with the zero capacity.
* `CompiledStep.rootFixed_touch`: after that query, whatever the answer, the root is fixed.
* `CompiledStep.RootFixed.append`: a fixed root stays fixed as the queries grow.
-/

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Exec
open ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- **The forward query that reads a root as a child**: on the block whose rate holds the
root as its first child and zero after it, with the zero capacity. -/
def touch (rt : Z.acc.Digest) : PermQuery (Block F r c) :=
  Sum.inl ((fun j : Fin r => if h : (j : ℕ) < Z.acc.digest then rt ⟨j, h⟩ else 0), 0)

/-- **After the query `touch rt`, the root is fixed**, whatever the answer and whatever was
asked before: it is the first child in the rate of a known input. `hd` says that a digest fits
the rate and `ha` that a node has a child. -/
theorem rootFixed_touch (hd : Z.acc.digest ≤ r) (ha : 0 < Z.acc.arity) (rt : Z.acc.Digest)
    (pre : List (PermQuery (Block F r c) × Block F r c)) (u : Block F r c) :
    Z.RootFixed (pre ++ [(Z.touch rt, u)]) rt := by
  refine ⟨(((fun j : Fin r => if h : (j : ℕ) < Z.acc.digest then rt ⟨j, h⟩ else 0), 0), u),
    mem_known.mpr (Or.inr ⟨_, List.mem_append_right _ (List.mem_singleton_self _), rfl⟩),
    Or.inr ⟨0, ha, ?_⟩⟩
  funext j
  have hj : (j : ℕ) < r := lt_of_lt_of_le j.2 hd
  simp [chunkOf, List.getD, hj, j.2]

variable {Z}

/-- A fixed root stays fixed as the queries grow. -/
theorem RootFixed.append {tr : List (PermQuery (Block F r c) × Block F r c)}
    {rt : Z.acc.Digest} (fixed : Z.RootFixed tr rt)
    (more : List (PermQuery (Block F r c) × Block F r c)) : Z.RootFixed (tr ++ more) rt := by
  obtain ⟨p, known, root⟩ := fixed
  exact ⟨p, mem_known_append known, root⟩

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
