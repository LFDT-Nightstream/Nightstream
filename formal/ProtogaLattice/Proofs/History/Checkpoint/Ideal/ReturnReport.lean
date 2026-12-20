import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitRecovery
import ProtogaLattice.Proofs.History.Checkpoint.Physical.Outcome
import ProtogaLattice.Proofs.History.Recovery.Evidence.Length

/-! # Projecting a capped return into witnesses or canonical checked break reports -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus

abbrev Pair := WitnessVector (2^19) × WitnessVector (2^19)

variable {a : Application} {seed : List UInt8}

def witnesses : Option (ReturnProof a seed) → Option Pair
  | some (.inl (.inl pair)) => some pair
  | _ => none

def reportBytes : Option (ReturnProof a seed) → Option (List UInt8)
  | some (.inl (.inr b)) => some (CheckpointPhysicalReport.encode (.msis b))
  | some (.inr (f,g)) => some (CheckpointPhysicalReport.encode (.digest f.running g.running))
  | _ => none

def ValidPair (a : Application) (seed : List UInt8) (f : File a seed) (pair : Pair) : Prop :=
  (a.relation seed).running f.folds f.running pair.1 ∧ (a.relation seed).fresh f.fresh pair.2

theorem opening_valid (f : File a seed) (o : Opening (2^19))
    (proof : Proves (a := a) (statement a seed f) (.inl o)) :
    match o with
    | .inl pair => ValidPair a seed f pair
    | .inr b => (a.relation seed).breaks b := by
  obtain ⟨z,read,valid⟩ := proof
  have eq : o = z := Option.some.inj (((openingEncoding.canonical _ o).mpr rfl).symm.trans read)
  subst z
  cases o with
  | inl pair => exact valid
  | inr b => exact valid

theorem left_running (f g : File a seed) (eq : statement a seed f = statement a seed g) :
    f.running = g.running := by
  have same := eq_of_heq (Sigma.mk.inj eq).2
  exact congrArg Instances.running same

theorem report_checked (f : File a seed) (e : ReturnProof a seed)
    (proof : Proves (statement a seed f) e) (bs : List UInt8) (out : reportBytes (some e) = some bs) :
    checkBytes a seed bs = true := by
  cases e with
  | inl o =>
    have h := opening_valid f o proof
    cases o with
    | inl => contradiction
    | inr b =>
      cases Option.some.inj out
      rw [checkBytes_encode]
      exact (msis_iff a seed b).mpr h
  | inr files =>
    obtain ⟨x,y⟩ := files
    cases Option.some.inj out
    rw [checkBytes_encode]
    exact (digest_iff a seed x.running y.running).mpr proof.2

theorem empty_solution (seed : List UInt8) :
    ¬keySolutionWins 17 (2^19) Params.v1.chainMSIS seed [] := by
  intro h
  have size := seeded_solution_length seed [] h
  exact (by decide : (0:ℕ) ≠ 2^31) size

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
