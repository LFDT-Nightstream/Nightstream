import ProtogaLattice.Proofs.Compression.Batch.MatrixGame
import ProtogaLattice.Proofs.Compression.Batch.Reduction

/-! # Acceptance and extraction failure on the same matrix, oracle and original output -/

namespace ProtogaLattice.RoK.Batch

open Math Gates Finset Matrix
open scoped Classical BigOperators

noncomputable scoped instance (priority := high) serializedFinite {J : Type} [Fintype J] :
    Fintype (Serialized J) := by
  let _ : Fintype TagBits := by infer_instance
  infer_instance

noncomputable def ReplayPlan.rate (plan : ReplayPlan) : ℝ :=
  ((plan.cap / fee : ℕ) + 1 : ℝ) * retryLoss 9 128 plan.attempts

noncomputable def replayError : ℝ :=
  ((circuitBudget / fee : ℕ) + 1 : ℝ) * retryLoss 9 128 retries

theorem numerical : replayError + 1/2^12 < 1/2^10 := by
  norm_num [replayError,retryLoss,circuitBudget,fee,retries]

set_option maxRecDepth 4096
attribute [local irreducible] Wins solution candidates evidence kernel scan responses readTables
  first second third Check serialize negaNorm

variable {X I J : Type} [Fintype J]
  (enc : Encoding X I) (allowed : X → Prop) (P : X → (J → Column) → I → Base)
  (A : Producer J)

variable (plan : ReplayPlan)

theorem original_replay (adm : Admitted A plan.cap) (M : Key) :
    (𝔼 O, 𝔼 T : Fin plan.attempts → Coins,
      if shortfall enc allowed P A (M,O) T then (1:ℝ) else 0) ≤ plan.rate := by
  obtain ⟨C,budget,e⟩ := Admitted.realize adm M
  have h := replay_loss C (verify enc allowed P M) plan.attempts budget
  have same (O : Serialized J → Coins) (T : Fin plan.attempts → Coins) :
      Miss C (verify enc allowed P M) O T = shortfall enc allowed P A (M,O) T := by
    have ret : Returns C (verify enc allowed P M) O (A (M,O)).1 =
        kept enc allowed P A (M,O) := by
      funext b
      simp only [Returns,replay,e,kept,rerun,patch]
    simp only [Miss,Accepts,e,shortfall,accepted,ret]
  simp_rw [same] at h
  exact h

theorem shortfall_bound (adm : Admitted A plan.cap) :
    (𝔼 M, 𝔼 O, 𝔼 T : Fin plan.attempts → Coins,
      if shortfall enc allowed P A (M,O) T then (1:ℝ) else 0) ≤ plan.rate :=
  (expect_le_expect (g := fun _ => plan.rate)
    (fun M _ => original_replay enc allowed P A plan adm M)).trans_eq (Fintype.expect_const _)

theorem collision_bound (small : Fintype.card J ≤ 2048)
    (adm : Admitted A plan.cap) {δ : ℝ} (hard : MatrixMSIS solverBudget δ) :
    (𝔼 M, 𝔼 O, 𝔼 T : Fin plan.attempts → Coins,
      if Wins M (solution A (M,O) T) then (1:ℝ) else 0) ≤ δ := by
  simp_rw [expect_comm (univ : Finset (Serialized J → Coins)) (univ : Finset (Fin plan.attempts → Coins))]
  rw [expect_comm]
  refine (expect_le_expect (g := fun _ => δ) fun T _ => ?_).trans_eq (Fintype.expect_const _)
  have bound := hard.simulated (address_width small)
    (fun ω => solution A ω T) (solver_cost A plan small adm T)
  exact bound

theorem extraction_loss (small : Fintype.card J ≤ 2048) (deg : ∀ x, Along (P x))
    (adm : Admitted A plan.cap) {δ : ℝ} (hard : MatrixMSIS solverBudget δ)
    (Good : SampleSpace J → (J → Column) → Prop)
    (link : ∀ ω W, accepted enc allowed P A ω →
      (∀ i, P (decode enc (A ω).1).statement W i = 0) →
      (∀ j, ω.1 *ᵥ W j = witnessTag (A ω).1 j) → Good ω W) :
    (𝔼 M, 𝔼 O, 𝔼 T : Fin plan.attempts → Coins,
      if accepted enc allowed P A (M,O) ∧
        ¬Good (M,O) (readTables A (M,O) T) then (1:ℝ) else 0)
      ≤ plan.rate + δ := by
  refine le_trans ?_ (add_le_add (shortfall_bound enc allowed P A plan adm)
    (collision_bound A plan small adm hard))
  rw [← expect_add_distrib]
  refine expect_le_expect fun M _ => ?_
  rw [← expect_add_distrib]
  refine expect_le_expect fun O _ => ?_
  rw [← expect_add_distrib]
  refine expect_le_expect fun T _ => ?_
  by_cases miss : shortfall enc allowed P A (M,O) T
  · rw [ite_eq_left miss]
    split_ifs <;> norm_num
  by_cases broke : Wins M (solution A (M,O) T)
  · rw [ite_eq_left broke]
    split_ifs <;> norm_num
  have inv (ok : accepted enc allowed P A (M,O)) := original_opening enc allowed P A (M,O) T deg ok miss broke
  have clear : ¬(accepted enc allowed P A (M,O) ∧
      ¬Good (M,O) (readTables A (M,O) T)) :=
    fun h => h.2 (link _ _ h.1 (inv h.1).1 (inv h.1).2)
  simp only [ite_eq_right clear,ite_eq_right miss,ite_eq_right broke,add_zero,le_refl]

end ProtogaLattice.RoK.Batch
