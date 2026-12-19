import ProtogaLattice.Proofs.History.Checkpoint.Deployed.DeployedMass

/-! # Witness-only loss for capped replay at the deployed permutation -/

namespace ProtogaLattice.Exec.IVC.CheckpointDeployedMass

open AdaptiveFoldGame CheckpointHistoryReplay CheckpointReachedPair LaneCost Protocols.IVC
  AdaptiveChildStage Finset Fintype
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1

variable (setup : KeyInput) (schedule : ℕ → Limits) (cutoff : ℕ → ℕ)
  (A : CheckpointClearHistory.Producer setup)
local notation "pinned" => CheckpointDeployedWorld.world

def Returns (bits : Tapes schedule 64) (result : Extraction setup.lane.types) : Prop :=
  let claim := CheckpointClearHistory.original setup A pinned
  let final := stateAt setup (CheckpointCappedHistory.finish setup schedule cutoff 64
    (CheckpointClearHistory.start setup A) bits) pinned
  final.2.2 = .done result ∧ Reached setup.app (List.ofFn setup.seed) claim (.done result) ∧
    result.Valid setup.lane.scheme (setup.app.relation (List.ofFn setup.seed)) claim

def Witnesses (bits : Tapes schedule 64) : Prop :=
  ∃ ws, Returns setup schedule cutoff A bits (.history ws)

def Collision (bits : Tapes schedule 64) : Prop :=
  ∃ x y, Returns setup schedule cutoff A bits (.collision x y)

def Break (bits : Tapes schedule 64) : Prop :=
  ∃ v, Returns setup schedule cutoff A bits (.broken v)

theorem witness_loss_exact :
    (𝔼 bits, if Witnesses setup schedule cutoff A bits then (0:ℝ) else 1) =
      (𝔼 bits, if ValidTerminal setup schedule cutoff A bits then (0:ℝ) else 1) +
      (𝔼 bits, if Collision setup schedule cutoff A bits then (1:ℝ) else 0) +
      (𝔼 bits, if Break setup schedule cutoff A bits then (1:ℝ) else 0) := by
  rw [← expect_add_distrib, ← expect_add_distrib]
  apply expect_congr rfl
  intro bits _
  have unique {x y} (hx : Returns setup schedule cutoff A bits x)
      (hy : Returns setup schedule cutoff A bits y) : x = y :=
    Pending.done.inj (hx.1.symm.trans hy.1)
  by_cases valid : ValidTerminal setup schedule cutoff A bits
  · rw [ite_eq_left valid]
    obtain ⟨result, ok⟩ := valid
    change Returns setup schedule cutoff A bits result at ok
    have only (x) : Returns setup schedule cutoff A bits x ↔ result = x :=
      ⟨unique ok, fun h => h ▸ ok⟩
    cases result <;> simp [Witnesses, Collision, Break, only]
    · exact ⟨_,rfl⟩
    · exact ⟨_,_,rfl⟩
    · exact ⟨_,rfl⟩
  · have none (x) : ¬ Returns setup schedule cutoff A bits x := fun ok => valid ⟨x,ok⟩
    simp [valid, Witnesses, Collision, Break, none]

open InitialHistoryRecord in
/-- Joint mass over a fresh setup seed and the original prover tape. Rejected claims
contribute zero, so this never divides by the probability of acceptance. -/
noncomputable def acceptedMean {k : ℕ}
    (app : SeededRecursiveUpdate.Seed → Coins k → Application)
    (produce : ∀ z t, CheckpointClearHistory.Producer ⟨z,app z t⟩)
    (score : ∀ key, CheckpointClearHistory.Producer key → ℝ) : ℝ :=
  𝔼 z, 𝔼 t,
    let key : KeyInput := ⟨z,app z t⟩
    let prover := produce z t
    if clearAccepts key.app (List.ofFn z) (CheckpointClearHistory.original key prover pinned)
    then score key prover else 0

open InitialHistoryRecord in
open scoped Classical in
/-- At the pinned permutation, only a valid witness history for the original accepted claim
counts as success. Collision and Module-SIS outputs are charged on the same retry tape. -/
theorem deployed_witness_loss
    (accepted : clearAccepts setup.app (List.ofFn setup.seed) (CheckpointClearHistory.original setup A CheckpointDeployedWorld.world)) :
    (𝔼 bits, if Witnesses setup schedule cutoff A bits then (0:ℝ) else 1) ≤
      CheckpointDeployedMass.mass setup schedule cutoff 64 (CheckpointClearHistory.start setup A) +
      (𝔼 bits, if Collision setup schedule cutoff A bits then (1:ℝ) else 0) +
      (𝔼 bits, if Break setup schedule cutoff A bits then (1:ℝ) else 0) := by
  rw [witness_loss_exact]
  exact add_le_add (add_le_add (failure setup schedule cutoff A accepted) le_rfl) le_rfl

open InitialHistoryRecord in
open scoped Classical in
/-- Fix the producer family before sampling the 32-byte seed. The application may depend
on that seed and the original prover tape. Each loss includes only accepted claims. -/
theorem seeded_witness_loss {k : ℕ}
    (app : SeededRecursiveUpdate.Seed → Coins k → Application)
    (produce : ∀ z t, CheckpointClearHistory.Producer ⟨z,app z t⟩) :
    acceptedMean app produce (fun key A => 𝔼 bits, if Witnesses key schedule cutoff A bits then (0:ℝ) else 1) ≤
      acceptedMean app produce (fun key A =>
        CheckpointDeployedMass.mass key schedule cutoff 64 (CheckpointClearHistory.start key A)) +
      acceptedMean app produce (fun key A => 𝔼 bits, if Collision key schedule cutoff A bits then (1:ℝ) else 0) +
      acceptedMean app produce (fun key A => 𝔼 bits, if Break key schedule cutoff A bits then (1:ℝ) else 0) := by
  unfold acceptedMean
  rw [← expect_add_distrib, ← expect_add_distrib]
  apply expect_le_expect
  intro z _
  rw [← expect_add_distrib, ← expect_add_distrib]
  apply expect_le_expect
  intro t _
  dsimp only
  split
  · exact deployed_witness_loss _ schedule cutoff (produce z t) ‹_›
  · simp

end ProtogaLattice.Exec.IVC.CheckpointDeployedMass
