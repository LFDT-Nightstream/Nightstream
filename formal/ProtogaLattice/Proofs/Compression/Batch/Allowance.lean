import ProtogaLattice.Proofs.Compression.Batch.Posted

/-! # Retry schedules chosen before setup, with overruns charged in full -/

namespace ProtogaLattice.RoK.Batch

open Gates Finset
open scoped Classical BigOperators

noncomputable section

def planFor (n : ℕ) : ReplayPlan :=
  if n ≤ 2^72 then regular else extended

theorem plan_room {n : ℕ} (fits : n ≤ 2^76) : n ≤ (planFor n).cap := by
  unfold planFor
  split
  · assumption
  · exact fits

theorem plan_rate (n : ℕ) : (planFor n).rate ≤ replayError + n / (2:ℝ)^76 := by
  unfold planFor
  split
  · exact le_add_of_nonneg_right (by positivity)
  · have lower : (2:ℝ)^72 ≤ n := by exact_mod_cast (by omega : 2^72 ≤ n)
    refine le_trans ?_ (add_le_add le_rfl (div_le_div_of_nonneg_right lower (by positivity)))
    norm_num [ReplayPlan.rate,extended,replayError,circuitBudget,fee,retries,retryLoss]

namespace Profile

attribute [local irreducible] Verify Check verify decode readTables
set_option maxRecDepth 4096

variable {e k : ℕ} (P : Profile e k) (A : Prover k)
  (header : SampleSpace (Row k) → List UInt8)

def falsePosted : ℝ :=
  𝔼 M, 𝔼 O, if ∃ s, P.Posted M O (header (M,O)) (A (M,O)) s ∧ P.Invalid s
    then (1:ℝ) else 0

def deliveryLoss (n : ℕ) : ℝ :=
  if n ≤ 2^76 then
    𝔼 M, 𝔼 O, 𝔼 T : Fin (planFor n).attempts → Coins,
      if ∃ s, P.Posted M O (header (M,O)) (A (M,O)) s ∧
        ¬P.Recovered P.encoding s M O (A (M,O)) (readTables A (M,O) T)
        then (1:ℝ) else 0
  else 1

theorem posted_le_loss (n : ℕ) : P.falsePosted A header ≤ P.deliveryLoss A header n := by
  unfold falsePosted deliveryLoss
  split
  · refine expect_le_expect fun M _ => expect_le_expect fun O _ => ?_
    refine le_trans (Fintype.expect_const (ι := Fin (planFor n).attempts → Coins) _).symm.le ?_
    refine expect_le_expect fun T _ => ?_
    split_ifs with bad no
    · exact le_rfl
    · obtain ⟨s,ok,fail⟩ := bad
      refine False.elim (no ⟨s,ok,fun read => ?_⟩)
      obtain ⟨c,invalid⟩ := fail
      exact invalid ⟨_,read.2.2.2.2 c⟩
    · norm_num
    · exact le_rfl
  · refine le_trans ?_ (Fintype.expect_const (ι := Key) (1:ℝ)).le
    refine expect_le_expect fun M _ => ?_
    refine le_trans ?_ (Fintype.expect_const (ι := Oracle k) (1:ℝ)).le
    refine expect_le_expect fun O _ => ?_
    split_ifs <;> norm_num

theorem delivery_bound {n : ℕ} (adm : Admitted A n) (hard : MatrixMSIS (2^116) (1/2^12)) :
    P.deliveryLoss A header n ≤ replayError + 1/2^12 + n/(2:ℝ)^76 := by
  unfold deliveryLoss
  split
  · rename_i fits
    let s (ω : SampleSpace (Row k)) : Request k :=
      (readHeader (header ω)).getD (P.statement (decode P.encoding (A ω).1).statement)
    have cap : Admitted A (planFor n).cap := Build.pad adm (plan_room fits)
    have loss := P.lost_bound P.encoding A (planFor n) cap s hard
    refine le_trans ?_ (loss.trans ?_)
    · refine expect_le_expect fun M _ => expect_le_expect fun O _ => expect_le_expect fun T _ => ?_
      split_ifs with miss hit
      · exact le_rfl
      · obtain ⟨st,⟨read,accept⟩,no⟩ := miss
        have same : s (M,O) = st := by simp only [s,read,Option.getD_some]
        exact False.elim (hit (same.symm ▸ (show Lost P P.encoding A st (M,O) T from ⟨accept,no⟩)))
      · norm_num
      · exact le_rfl
    · rw [add_right_comm]
      exact add_le_add (plan_rate n) le_rfl
  · have high : (2:ℝ)^76 ≤ n := by exact_mod_cast (by omega : 2^76 ≤ n)
    have min : (1:ℝ) ≤ n/(2:ℝ)^76 := (one_le_div (by positivity)).mpr high
    exact min.trans (le_add_of_nonneg_left (by unfold replayError retryLoss; positivity))

end Profile
end
end ProtogaLattice.RoK.Batch
