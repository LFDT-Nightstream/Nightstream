import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PublicDraw

/-! # A bit-only sampler for the observer input and evidence for the same public run -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointPairFuel (limit)
open SeededRecursiveUpdate (Seed)
variable {b : ℕ} (F : Family b) (slack m n N k cap h : ℕ)
local notation "obs" => watch F slack m N cap
local notation "L" => limit N m
local notation "extraBits" => publicWords (limit N m) h
local notation "stage" => checkedEntry F slack m n N k cap
local notation "replay" => replayBits F slack m n N k cap
attribute [local irreducible] replayBits checkedEntry publicDraw watch
variable (z : Seed) (t : Word b) (u : Word cap)

def encodePublic {cap : ℕ} (z : Seed) (t : Word b) (u : Word cap) (y : PublicRecord) :=
  seedBits (List.ofFn z) ++ List.ofFn t ++ List.ofFn u ++ logBits y.2

noncomputable def simulate (r : Word extraBits) : Option CheckedEntry :=
  (publicDraw (obs z t u) h r).bind (fun y => replay (encodePublic z t u y))

local notation "sim" => simulate F slack m n N k cap h

theorem simulated_run (budget : Guarded F N) (r : Word extraBits) (e : CheckedEntry)
    (hit : sim z t u r = some e) :
    ∃ p : World, stage (z,t,p,u) = e := by
  obtain ⟨y,out,read⟩ := Option.bind_eq_some_iff.mp hit
  obtain ⟨p,rfl⟩ := draw_real (obs z t u) h r y out
  have restored := reconstruct F slack m n N k cap budget (z,t,p,u)
  exact ⟨p,Option.some.inj (restored.symm.trans read)⟩

theorem simulated_lower (budget : Guarded F N) (g : CheckedEntry → ℝ) (le : ∀ e, g e ≤ 1) :
    (𝔼 p : World, g (stage (z,t,p,u))) ≤
      (𝔼 r, score g (sim z t u r)) + drawRate L h * (𝔼 p : World, (((obs z t u).val.trace p).length : ℝ)) := by
  let pay := fun y => score g (replay (encodePublic z t u y))
  have upper (y : PublicRecord) : pay y ≤ 1 := by
    unfold pay
    cases replay (encodePublic z t u y) with
    | none => exact zero_le_one
    | some e => exact le e
  have law := public_lower (obs z t u) h pay upper
  have origin (p : World) : pay (Lazy.record (obs z t u).val p) = g (stage (z,t,p,u)) := by
    change score g (replay (observed obs (z,t,p,u))) = _
    rw [reconstruct F slack m n N k cap budget]
    rfl
  have finite (r : Word extraBits) : score pay (publicDraw (obs z t u) h r) = score g (sim z t u r) := by
    unfold simulate
    cases publicDraw (obs z t u) h r <;> rfl
  simp only [origin,finite] at law
  exact law

noncomputable def simMass (g : CheckedEntry → ℝ) :=
  𝔼 z, 𝔼 t, 𝔼 u, 𝔼 r, score g (sim z t u r)

noncomputable def idealMass (g : CheckedEntry → ℝ) :=
  𝔼 z, 𝔼 t, 𝔼 p, 𝔼 u, g (stage (z,t,p,u))

noncomputable def publicLoss := drawRate L h * queryMean F slack m N cap

theorem transfer (budget : Guarded F N) (g : CheckedEntry → ℝ) (le : ∀ e, g e ≤ 1) :
    idealMass F slack m n N k cap g ≤ simMass F slack m n N k cap h g + publicLoss F slack m N cap h := by
  unfold idealMass simMass publicLoss queryMean
  simp only [Finset.mul_expect,← expect_add_distrib]
  refine expect_le_expect fun z _ => expect_le_expect fun t _ => ?_
  rw [expect_comm,expect_comm (ι := World) (κ := Word cap)]
  simp only [← expect_add_distrib]
  refine expect_le_expect fun u _ => ?_
  rw [← Finset.mul_expect]
  exact simulated_lower F slack m n N k cap h z t u budget g le

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
