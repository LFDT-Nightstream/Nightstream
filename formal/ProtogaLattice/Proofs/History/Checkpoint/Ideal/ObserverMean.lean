import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LogWitness

/-! # Mean public query count on the actual replay tape -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
open Protocols.IVC AdaptiveFoldGame HistoryFoldCollision HistoryAdaptiveFork.ChosenFile
  CheckpointPhysicalReport CheckpointPhysicalOutcome CheckpointBlockWork
  Finset Fintype
open CheckpointBlockChosen (World Producer)
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
open CheckpointNestedBlock (Coin)
open SeededRecursiveUpdate (Seed)

theorem first_uniform (slack m cap : ℕ) (fits : (320+slack)*m ≤ cap) (g : Bits slack m → ℝ) :
    (𝔼 t : Word cap, g (firstCoins slack m t)) = 𝔼 s, g s := by
  induction m generalizing cap with
  | zero =>
    have unique (s : Bits slack 0) : g s = g () := by cases s; rfl
    simp only [firstCoins,Source.decodeCoins,unique,Fintype.expect_const]
  | succ m ih =>
    rw [Nat.mul_succ] at fits
    have enough : 320+slack ≤ cap := by omega
    let f (c : Coin slack) (r : Word (cap-(320+slack))) := g (c,firstCoins slack m r)
    let coin := Equiv.refl (Coin slack)
    have step (t : Word cap) : g (firstCoins slack (m+1) t) =
        f (Source.pull coin enough t).1 (Source.pull coin enough t).2 := by
      simp only [firstCoins,blankCoins,Source.decodeCoins,enough,↓reduceDIte]
      rfl
    simp only [step]
    rw [Source.pull_mean coin enough f]
    have prod : (𝔼 s : Bits slack (m+1), g s) = 𝔼 c, 𝔼 t : Bits slack m, g (c,t) := by
      change (𝔼 s : Coin slack × Bits slack m, g s) = _
      erw [← univ_product_univ,expect_product]
    rw [prod]
    exact expect_congr rfl fun c _ => ih _ (by omega) (fun t => g (c,t))

variable {b : ℕ} (F : Family b) (slack m N cap : ℕ)
local notation "obs" => watch F slack m N cap

noncomputable def queryMean :=
  𝔼 z, 𝔼 t, 𝔼 p : World, 𝔼 u, (((obs z t u).val.trace p).length : ℝ)

theorem query_mean (budget : Guarded F N) (room : N < Q^5) (fits : (320+slack)*m ≤ cap) :
    queryMean F slack m N cap ≤ replayCalls N m slack := by
  unfold queryMean
  refine expect_le univ_nonempty fun z _ => expect_le univ_nonempty fun t _ => ?_
  have bound := mean_calls (F z t).1 (List.ofFn z) (F z t).2 slack m N (budget z t) room
  rw [← univ_product_univ,expect_product] at bound
  refine le_trans (le_of_eq ?_) bound
  apply expect_congr rfl
  intro p _
  simp only [watch_trace F slack m N cap _ _ _ _ budget]
  exact first_uniform slack m cap fits (fun s => (pairCalls (F z t).1 (List.ofFn z) (F z t).2 slack m (p,s) : ℝ))

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery
