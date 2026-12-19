import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SeededReports

/-! # Public observations indexed by the original seed, tapes and shared forward permutation -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open SeededRecursiveUpdate (Seed)
open CheckpointPermutation (Block)
open CheckpointFullOutput (blockCodec)

abbrev Observer (b cap J : ℕ) :=
  Seed → Word b → Word cap → {P : RoK.OracleComp Block Block Unit // P.QueryBound J}

def logBits (log : List (Block × Block)) :=
  log.flatMap fun e => Cache.path blockCodec block_fits e.1 ++ Cache.path blockCodec block_fits e.2

theorem log_size (log : List (Block × Block)) : (logBits log).length = 2048 * log.length := by
  induction log with
  | nil => rfl
  | cons h t ih =>
    unfold logBits at *
    rw [List.flatMap_cons,List.length_append,ih,List.length_append,List.length_cons]
    simp only [Cache.path,List.length_ofFn]
    omega

variable {b cap J : ℕ} (observe : Observer b cap J)

def observed (x : Trial b cap) : List Bool :=
  let program := observe x.1 x.2.1 x.2.2.2
  seedBits (List.ofFn x.1) ++ List.ofFn x.2.1 ++ List.ofFn x.2.2.2 ++
    logBits (program.val.trace x.2.2.1)

theorem observed_size (x : Trial b cap) :
    (observed observe x).length ≤ 256 + b + cap + 2048*J := by
  simp only [observed,List.length_append,seedBits_length,List.length_ofFn,log_size]
  exact Nat.add_le_add_left (Nat.mul_le_mul_left _
    (CheckpointPermutation.trace_bound _ (observe x.1 x.2.1 x.2.2.2).property)) _

theorem same_observation (z : Seed) (t : Word b) (u : Word cap) (p q : World)
    (same : RoK.Agrees q ((observe z t u).val.trace p)) :
    observed observe (z,t,q,u) = observed observe (z,t,p,u) := by
  have trace := congrArg Prod.snd (Lazy.record_agrees (observe z t u).val p q same)
  simp only [Lazy.record] at trace
  simp only [observed,trace]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
