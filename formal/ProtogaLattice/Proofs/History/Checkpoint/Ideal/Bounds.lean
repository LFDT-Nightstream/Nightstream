import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Search

/-! # Loss and execution allowance for the two stopped byte searches -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
open Math Relations Protocols Protocols.IVC AdaptiveFoldGame HistoryFoldCollision
  HistoryAdaptiveFork.ChosenFile HistoryCheckpointBytes HistoryAddressResume HistoryByteSubmission
  ChallengeWords FinalResponse
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] paths fieldChallenges Params.nega64ChallengeSet
local notation "Q" => Params.v1Modulus
local notation "C" => Params.nega64ChallengeSet.C

open HistoryAdaptiveFork.ChosenFile.Retry Finset Fintype
open scoped BigOperators
attribute [local irreducible] Hit fails Good candidate trial result attempt BadRead

abbrev Coins (I B : Type) (m : ℕ) := I × Tape B m

variable {a : Application} {seed : List UInt8} {I B : Type}
  (A : Prover a seed) (H : I → Environment) (G : I → B → Environment) (s : Statement seed) (m n : ℕ)

noncomputable def copies (i : Coins I B m) := retry A (H i.1) (G i.1) s m i.2

noncomputable def recover (i : Coins I B m) (t : Tape (Coins I B m) n) :=
  extract A (H ∘ Prod.fst) (copies A H G s m) s n i t

theorem sound (i : Coins I B m) (t : Tape (Coins I B m) n) (e : Opening (2^19))
    (out : (recover A H G s m n i t).1 = some e) :
    ∃ r, result A (H i.1) = some r ∧ statement a seed r.1 = s ∧
      recovered seed (statement a seed r.1) (openingEncoding.encode e) :=
  evidence A (H ∘ Prod.fst) (copies A H G s m) s n i t e out

noncomputable def price (i : Coins I B m) := 1 + (stop A (H i.1) (G i.1) s m i.2).2

noncomputable def work (i : Coins I B m) (t : Tape (Coins I B m) n) :=
  price A H G s m i + prefixCost (price A H G s m) n t (recover A H G s m n i t).2

variable [Fintype I] [Nonempty I] [Fintype B] [Nonempty B]

theorem cost_bound :
    (𝔼 i, 𝔼 t, (work A H G s m n i t:ℝ)) ≤ 2 * (1 + 𝔼 i, innerWork A (H i) (G i) s m) := by
  have first : (𝔼 i, (price A H G s m i:ℝ)) = 1 + 𝔼 i, innerWork A (H i) (G i) s m := by
    rw [← univ_product_univ,expect_product]
    simp only [price,Nat.cast_add,Nat.cast_one,expect_add_distrib,Fintype.expect_const,inner_work]
  have bound := outer_cost (price A H G s m) (draw A (H ∘ Prod.fst) (copies A H G s m) s) n
  simp only [work,Nat.cast_add,expect_add_distrib,Fintype.expect_const,recover,extract]
  linarith only [bound,first]

omit [Nonempty I] in
theorem same_rate (w : Openings) :
    hitRate A (fun i : Coins I B m => H i.1) s w = hitRate A H s w := by
  unfold hitRate
  rw [← univ_product_univ,expect_product]
  simp only [Fintype.expect_const]

omit [Nonempty I] in
theorem same_worst :
    worstRead A (fun i : Coins I B m => H i.1) s = worstRead A H s := by
  have e : hitRate A (fun i : Coins I B m => H i.1) s = hitRate A H s :=
    funext (same_rate (B := B) A H s m)
  rw [worstRead,worstRead,e]

theorem failure_bound :
    (𝔼 i : Coins I B m, 𝔼 t, indicator
      (Selected A (H i.1) s ∧ (recover A H G s m n i t).1 = none)) ≤
      (𝔼 i, innerLoss A (H i) (G i) s m) + worstRead A H s + 1/((n:ℝ)+1) := by
  let U : Coins I B m → Environment := fun i => H i.1
  let V := copies A H G s m
  have first : (𝔼 i, indicator (NoPair A U V s i)) + (𝔼 i, indicator (Alias A U V s i)) =
      𝔼 i, innerLoss A (H i) (G i) s m := by
    rw [← expect_add_distrib,← univ_product_univ,expect_product]
    exact expect_congr rfl fun i _ => inner_loss A (H i) (G i) s m
  have h := recovery_loss A U V s n
  rw [first,show worstRead A U s = worstRead A H s from same_worst (B := B) A H s m] at h
  exact h

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte
