import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PairCharge

/-! # Comparing continuation and spent work at the same visited key -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPermutation CheckpointFinalBlock CheckpointBlockExposure CheckpointBlockChronology
  CheckpointBlockMatch CheckpointBlockFamily CheckpointBlockLeaf
  CheckpointBlockWork CheckpointNestedBlock CheckpointSelectedCharge
  _root_.OracleComp _root_.OracleSpec RoK.SelectedCheckpoint Finset Fintype
open CheckpointBlockChosen (World Producer checkedProgram escape report)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointFullOutput CheckpointPairFuel

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m : ℕ)
local notation "V" => visited a seed A slack m
variable (i : Sample slack m) (key : VisitKey) (hit : route a seed A slack m i = some key)
include hit


theorem draw_price (N k : ℕ) (r : Prices) :
    (𝔼 c, ((measuredDraw a seed A slack m N k r key c).2:ℝ)) ≤
      𝔼 j : pool V key, (allowance a seed A slack m r j.val:ℝ) := by
  let base : Completion key.2 := ⟨i.1,saved_base a seed A slack m i key hit⟩
  let : Nonempty (Completion key.2) := ⟨base⟩
  rw [pool_mean a seed A slack m i key hit (fun j => (allowance a seed A slack m r j:ℝ))]
  unfold Coins
  rw [← univ_product_univ,expect_product]
  apply expect_le_expect
  intro b _
  simp only [measuredDraw,← pair_ideal,Nat.cast_add,expect_add_distrib,Fintype.expect_const]
  exact add_le_add le_rfl (Plan.spent_mean blockCodec block_fits k r
    (Plan.pair a seed A slack m b) base (limit N m))

theorem draw_score (N k : ℕ) (g : View a seed slack m → ℝ) (pos : ∀ v, 0 ≤ g v) :
    (𝔼 c, score g (draw a seed A slack m N k key c)) ≤
      𝔼 j : pool V key, g (observe a seed A slack m j.val) := by
  let base : Completion key.2 := ⟨i.1,saved_base a seed A slack m i key hit⟩
  rw [pool_mean a seed A slack m i key hit (fun j => g (observe a seed A slack m j))]
  unfold Coins
  rw [← univ_product_univ,expect_product]
  apply expect_le_expect
  intro b _
  let P := CheckpointPairProgram.run a seed A slack m b
  have rewrite (t : Tape 1024 k (limit N m)) : score g (draw a seed A slack m N k key (b,t)) =
      score (fun z => g (b,z)) (run blockCodec k P key.2 (limit N m) t) := by
    change score g ((run blockCodec k P key.2 (limit N m) t).map (Prod.mk b)) = _
    cases run blockCodec k P key.2 (limit N m) t <;> rfl
  simp_rw [rewrite]
  rw [trace_law blockCodec block_fits k P base]
  apply expect_le_expect
  intro p _
  have fits : Fintype.card Block ≤ 2^1024 := CheckpointLambdaUniform.block_card.le.trans block_fits
  exact mul_le_of_le_one_left (pos (b,record P p.val))
    (survival_range fits k (limit N m) key.2 (P.trace p.val)).2

omit hit in
theorem continue_score {X : Type} (test : X → Bool) (v : Option X) :
    (if done test v then (0:ℝ) else 1) ≤ score (fun x => if test x then 0 else 1) v := by
  cases v <;> simp [done,score]
  exact le_rfl

theorem draw_continue (N k : ℕ) :
    Retry.rejects (done (select a seed A slack m key i) ∘ draw a seed A slack m N k key) ≤
      Retry.rejects (returns V (route a seed A slack m) key) := by
  let g := fun v => if select a seed A slack m key i v then (0:ℝ) else 1
  refine le_trans ?_ ((draw_score a seed A slack m i key hit N k g
    (by intro v; unfold g; split <;> norm_num)).trans_eq ?_)
  · apply expect_le_expect
    intro c _
    exact continue_score _ _
  · apply expect_congr rfl
    intro j _
    unfold g
    rw [recognizes a seed A slack m i key hit j]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
