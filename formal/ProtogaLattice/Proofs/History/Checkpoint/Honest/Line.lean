import ProtogaLattice.Proofs.History.Checkpoint.Honest.Accepted
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LoggedFork

/-! # Every accepted replay of the honest producer lies on the same affine line -/

namespace ProtogaLattice.Exec.IVC.HistoryHonest
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  InteractiveGame InteractiveGame.Checkpoint InteractiveGame.Checkpoint.Ideal.Byte
  InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open CheckpointBlockChosen (World)
open Math
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (ps : (a.lane seed).ProverState)
local notation "Q" => Params.v1Modulus
local notation "A" => producer a seed ps
open OracleComp HistoryAddressResume CheckpointBlockExposure CheckpointPermutation

theorem row_eq (H : Environment) (r : Submission a seed) (hit : Returned a seed H A r) :
    r = response a seed ps H.bytes := by
  have got := ((returned a seed H A r).mp hit).1
  rw [byte_value,producer,evalWithAnswerFn_map,evalWithAnswerFn_simulateQ] at got
  exact (Option.some.inj got).symm.trans (issue_agrees a seed ps H.bytes).1

abbrev Vector := Fin (2^19) → RqC Q 64
noncomputable def lift (w : Vector) : Fin (2^19) → NegaQ Q 64 := fun j => RqC.toRq (w j)

theorem end_challenge (H : Environment) (f : File a seed) :
    finalValue H (HistoryAdaptiveFork.checkpoint a seed f) = RqC.toRq (draws a seed H f).c := by
  rw [show finalValue H (HistoryAdaptiveFork.checkpoint a seed f) =
    (value a seed H f).val from (terminal a seed H f).symm]
  exact congrArg (fun y => y.2.2.2) (leaf_eq a seed H f)

theorem pack_line (z : Draw a seed) : lift (pack a seed ps z).2 =
    lift ps.run.w + RqC.toRq z.2.c • lift ps.w := by
  funext j
  simp only [lift,pack,Pi.add_apply,Pi.smul_apply,smul_eq_mul,RqC.toRq_add,RqC.toRq_mul]

theorem pack_proof (z : Draw a seed) : (pack a seed ps z).1.proof = z.1 := by
  simp only [pack]
  rfl

attribute [local irreducible] laneChallenges proof pack foldInput finalValue

theorem affine (H : Environment) (r : Submission a seed) (hit : Returned a seed H A r) :
    lift r.2 = lift ps.run.w + finalValue H (HistoryAdaptiveFork.checkpoint a seed r.1) • lift ps.w := by
  rw [end_challenge,row_eq a seed ps H r hit]
  unfold draws response
  rw [pack_input,pack_proof,pack_line]
  dsimp only
  rfl

theorem same_running (H : Environment) (r : Submission a seed) (hit : Returned a seed H A r) :
    r.1.running = ps.run.acc := by
  rw [row_eq a seed ps H r hit]
  simp only [response,pack]

theorem same_statement (H G : Environment) (r t : Submission a seed)
    (first : Returned a seed H A r) (second : Returned a seed G A t) :
    statement a seed r.1 = statement a seed t.1 := by
  rw [row_eq a seed ps H r first,row_eq a seed ps G t second]
  simp only [statement,response,pack]

end ProtogaLattice.Exec.IVC.HistoryHonest
