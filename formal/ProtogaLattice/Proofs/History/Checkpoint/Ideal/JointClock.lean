import ProtogaLattice.Proofs.History.Checkpoint.Ideal.GammaStep
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ClockSampler

/-! # Debit each gamma oracle call before handing the remaining clock to the sampler -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Clock
open RoK (OracleComp)
variable {S α β : Type} (p : S → S) (next : α → ℕ → Option β)

def beforeSampler : OracleComp S S α → ℕ → Option β
  | .pure x,i => next x i
  | .query _ _,0 => none
  | .query x k,i+1 => beforeSampler (k (p x)) i

theorem before_cost (c : OracleComp S S α) (ticks : ℕ) :
    beforeSampler p next c ticks =
      if (c.trace p).length ≤ ticks then next (c.run p) (ticks-(c.trace p).length) else none := by
  induction c generalizing ticks with
  | pure => simp [beforeSampler,OracleComp.run,OracleComp.trace]
  | query x k ih =>
    cases ticks with
    | zero => simp [beforeSampler,OracleComp.trace]
    | succ i =>
      simp only [beforeSampler,ih,OracleComp.run,OracleComp.trace,List.length_cons,
        Nat.succ_le_succ_iff,Nat.succ_sub_succ_eq_sub]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Clock

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open Lazy
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
open CheckpointGamma (E)
variable (L : ℕ) (p : World) (B : ℕ) (b : Word B)

local notation "replay" => Restoration.step a seed A
local notation "samplerRun" => timed a seed A slack m n N d L p B b

noncomputable def jointRun (ticks : ℕ) : Option (Option E × Option (Option (ReturnProof a seed))) :=
  Clock.beforeSampler p (fun z left => (samplerRun left).map fun out => (z.1,out)) replay ticks

def jointLimit (N n L B : ℕ) := 2*N + 6 + clockLimit N n L B

attribute [local irreducible] timed compact Restoration.step

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
include budget

theorem joint_cutoff :
    ∃ used ≤ jointLimit N n L B, ∀ ticks,
      jointRun a seed A slack m n N d L p B b ticks =
        if used ≤ ticks then some (((replay).run p).1,compact a seed A slack m n N d L p B b)
        else none := by
  obtain ⟨u,cap,eq⟩ := timed_cutoff a seed A slack m n N d L p budget B b
  have trace := Restoration.step_queries a seed A p N budget
  refine ⟨((replay).trace p).length + u,Nat.add_le_add trace cap,fun ticks => ?_⟩
  rw [jointRun,Clock.before_cost]
  rw [eq]
  split_ifs <;> first | rfl | omega

theorem joint_exact (ticks : ℕ) (enough : jointLimit N n L B ≤ ticks) :
    jointRun a seed A slack m n N d L p B b ticks =
      some (((replay).run p).1,compact a seed A slack m n N d L p B b) := by
  obtain ⟨u,cap,eq⟩ := joint_cutoff a seed A slack m n N d L p B b budget
  rw [eq,ite_eq_left (cap.trans enough)]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
