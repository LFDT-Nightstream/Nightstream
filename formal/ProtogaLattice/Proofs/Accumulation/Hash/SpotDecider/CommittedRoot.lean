import ProtogaLattice.Proofs.Accumulation.Hash.SpotDecider.Coins
import ProtogaLattice.Proofs.Transcript.HashTree.Root
import ProtogaLattice.Proofs.Transcript.HashTree.Extract

/-!
# A prover that recomputed a commitment has fixed its root

`CompiledStep.RootFixed` asks that a root is the digest of a known output or a child of a
known input. A prover that hashed the tree under the root has the first: the last call of the
top hash outputs the root. No property of the permutation is used.

* `SpongeTree.rootM_last_call`: the root that `rootM` returns is the digest of the answer to
  one of its calls.
* `CompiledStep.rootFixed_commit`: **queries that hold the calls of recomputing a commitment
  fix the commitment.**
-/

namespace ProtogaLattice.RoK.HashTree.SpongeTree

variable {F : Type*} [AddMonoid F] {r c : ℕ} (T : SpongeTree F c)
  (O : Block F r c → Block F r c)

/-- **The recomputed root is the digest of the answer to one of the calls**, for a digest of
`1` to `r` elements: the last call of the top hash. -/
theorem rootM_last_call (hd : 0 < T.digest) (hdr : T.digest ≤ r) (h : ℕ)
    (leaves : List (Fin T.arity) → T.Leaf) :
    ∃ q, (q, O q) ∈ (T.rootM h leaves).trace O ∧
      (T.rootM h leaves).run O = digestOf T.digest (O q).1 := by
  cases h with
  | zero =>
      obtain ⟨before, q, blocks, trace, run, -⟩ :=
        hashVec_anatomy O T.leafRoot (leaves []) hd hdr
      exact ⟨q, by rw [rootM, leafHash, trace]; simp, by rw [rootM, leafHash, run]⟩
  | succ h =>
      obtain ⟨before, q, blocks, trace, run, -⟩ := hashVec_anatomy O T.nodeRoot
        (Duplex.flat ((OracleComp.collect T.arity fun i =>
          T.rootM h fun pos => leaves (i :: pos)).run O)) hd hdr
      refine ⟨q, ?_, ?_⟩
      · rw [rootM, OracleComp.trace_bind]
        exact List.mem_append_right _ (by rw [nodeHash, trace]; simp)
      · rw [rootM, OracleComp.run_bind]
        exact run

end ProtogaLattice.RoK.HashTree.SpongeTree

namespace ProtogaLattice.Protocols.HashAccumulation.CompiledStep

open ProtogaLattice.RoK ProtogaLattice.RoK.HashTree ProtogaLattice.RoK.PermQuery

variable {F K : Type} [Field F] [Field K] [Algebra F K]
  {r c m κ k ν lam l₂ s t ρ : ℕ} (Z : CompiledStep F K c m κ k ν lam l₂ s t ρ)

/-- **Queries that hold the calls of recomputing a commitment fix the commitment.** Let `O'`
answer forward queries as `O`, and let the queries `ts` hold, as forward queries, the calls of
recomputing on `O` the commitment to the word `W`. Then the commitment is `RootFixed` on `ts`
with their answers: it is the digest of the answer to the last call of the top hash. No
property of `O` is used. -/
theorem rootFixed_commit (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r)
    (O : Block F r c → Block F r c) (O' : PermQuery (Block F r c) → Block F r c)
    (forward : ∀ x, O' (Sum.inl x) = O x) (h : ℕ) {n : ℕ} (W : Fin n → Z.acc.Leaf)
    (ts : List (PermQuery (Block F r c)))
    (asked : ∀ p ∈ (Z.acc.commitM h W).trace O, Sum.inl p.1 ∈ ts) :
    Z.RootFixed (ts.map fun t => (t, O' t)) (Z.acc.commit O h W) := by
  obtain ⟨q, member, run⟩ := Z.acc.rootM_last_call O had har h (Z.acc.wordLeaves W)
  refine ⟨(q, O q), mem_known.mpr (Or.inr ⟨(Sum.inl q, O' (Sum.inl q)),
    List.mem_map.mpr ⟨_, asked _ member, rfl⟩, ?_⟩), Or.inl ?_⟩
  · rw [forward]
    rfl
  · rw [← Z.acc.run_commitM O h W]
    exact run.symm

end ProtogaLattice.Protocols.HashAccumulation.CompiledStep
