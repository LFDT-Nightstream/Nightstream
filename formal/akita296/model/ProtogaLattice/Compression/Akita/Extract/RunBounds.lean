import ProtogaLattice.Compression.Akita.Extract.Recursion
import ProtogaLattice.Compression.Checkpoint.Runs

namespace ProtogaLattice.Compression.Akita.Extract.Tier

open scoped BigOperators
open ProtogaLattice.Compression.Checkpoint
open ProtogaLattice.RoK (OracleComp)

attribute [local instance low] Classical.propDecidable

variable {Wire Coord Slot : Type} {total : ℕ} [Fintype Slot] [Nonempty Slot] [Fintype Coord]
  [DecidableEq Coord] {Inner BreakT CandT KeyT Wit : Type}
  {accept : Prefix Wire (Option Coord → Slot) total → Prop} {start : ℕ}
  {Opens : Prefix Wire (Option Coord → Slot) total → Wit → Prop}
  {body : Structure (Address Wire total) (Prefix Wire (Option Coord → Slot) total) (Option Coord) Slot (ℕ → Wire) Inner
    BreakT CandT
    KeyT Wit}
  {error : ℝ} {loops tree : ℕ}

variable [Finite Wire]

/-- The expected number of runs of the prover in the extraction of a suffix from the stage 0 is
at most `K̂ + (Q + 1)·(K̂ − 1)` for the tree size `K̂ = tree` (Akita Theorem 10.17, the cost). -/
theorem Suffix.runs_le (suffix : Suffix accept start Opens body error loops tree)
    (root : start = 0)
    (prover : OracleComp (Address Wire total) (Option Coord → Slot) (ℕ → Wire))
    {queries : ℕ} (bounded : prover.QueryBound queries) (budget : ℕ) :
    𝔼 table, 𝔼 tape : Tape (Address Wire total) (Option Coord) Slot budget
          body.protocol.stages,
        (extractRuns body prover budget table tape : ℝ) ≤
      tree + (queries + 1) * (tree - 1) := by
  have bound := extract_runs_le body prover bounded budget
  have size := suffix.treeSize
  rw [root] at size
  unfold Structure.treeSize at bound
  rw [size] at bound
  exact bound

end ProtogaLattice.Compression.Akita.Extract.Tier
