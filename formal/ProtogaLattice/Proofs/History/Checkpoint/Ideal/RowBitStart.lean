import ProtogaLattice.Proofs.History.Checkpoint.Ideal.RowBitLoop

/-! # Bit use on the original execution and its selected continuation -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointFullOutput (blockCodec)
open Lazy (Plan Demand Source pairDraws)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N d : ℕ)
local notation "u" => 320+slack
local notation "v" => 1024*d
local notation "V" => visited a seed A slack m
local notation "P" => pick a seed A slack m
local notation "drawsUsed" => pairDraws a seed A slack m
local notation "front" => scanPrice a seed A slack m d
local notation "back" => replayPrice a seed A slack m d
local notation "bill" => searchBill V P front back
variable (k : VisitKey) (i : Sample slack m)
attribute [local irreducible] Finset.expect pairDraws replayPrice scanPrice attempts originalPlan

noncomputable def publicPrice : ℝ := ((u:ℕ):ℝ) * drawsUsed i + atReturn P (bill n) i

local notation "price" => trialBits a seed A slack m d
local notation "work" => visitWork V P price

noncomputable def freshPrice : ℝ := ((u:ℕ):ℝ) * drawsUsed i + atReturn P (work n) i

attribute [local irreducible] trialBits

theorem option_charge {K R : Type} (f : K → ℝ) (pos : ∀ h, 0 ≤ f h) (x : Option (K × R)) :
    0 ≤ (x.map fun z => f z.1).getD 0 := by
  cases x with
  | none => exact le_rfl
  | some z => exact pos z.1

theorem start_with (L : ℕ) (p : World) (fee : VisitKey → Sample slack m → ℝ)
    (lo : ∀ h j, 0 ≤ fee h j) (same : ∀ h i j, fee h i = fee h j)
    (cap : ∀ h j, P j = some h → ∀ r left, (attempts a seed A slack m N d h r n left).mean u v ≤ fee h j) :
    (requests a seed A slack m n N d L p).mean u v ≤
      𝔼 b, (((u:ℕ):ℝ) * drawsUsed (p,b) + atReturn P fee (p,b)) := by
  let j : Sample slack m := (p,Classical.arbitrary _)
  let pay : Option (VisitKey × Reply a seed) → ℝ := fun z =>
    (z.map fun x => fee x.1 j).getD 0
  have pos : ∀ x, 0 ≤ pay x := option_charge (fun h => fee h j) (fun h => lo h j)
  unfold requests
  refine le_trans (Source.public_mean u v p (originalPlan a seed A slack m) L _ pay pos ?_ ?_) ?_
  · rfl
  · intro t left
    rw [original_plan,start,RoK.OracleComp.run_bind]
    cases hit : (Restoration.selection a seed A).run p with
    | none => simp only [RoK.OracleComp.run,Source.mean_finish,pay,Option.map_none,Option.getD_none,le_refl]
    | some h =>
      simp only [RoK.OracleComp.run_map]
      simp only [pay,Option.map_some,Option.getD_some]
      exact cap h j hit _ left
  · refine expect_le_expect fun b _ => ?_
    refine add_le_add (mul_le_mul_of_nonneg_left (Nat.cast_le.mpr
      (original_retries a seed A slack m (p,b))) (Nat.cast_nonneg u : (0:ℝ) ≤ ((u:ℕ):ℝ))) ?_
    rw [original_plan,start,RoK.OracleComp.run_bind,atReturn,pick]
    dsimp only
    cases (Restoration.selection a seed A).run p with
    | none => simp only [RoK.OracleComp.run,pay,Option.map_none,Option.getD_none,le_refl]
    | some h =>
      simp only [RoK.OracleComp.run_map,pay,Option.map_some,Option.getD_some]
      exact le_of_eq (same h j (p,b))

theorem start_fresh (L : ℕ) (p : World) :
    (requests a seed A slack m n N d L p).mean u v ≤
      𝔼 b, freshPrice a seed A slack m n d (p,b) :=
  start_with a seed A slack m n N d L p (work n)
    (work_nonneg V P price (trial_nonneg a seed A slack m d) n) (fun _ _ _ => rfl)
    (attempts_fresh a seed A slack m n N d)

theorem start_mean (L : ℕ) (p : World) :
    (requests a seed A slack m n N d L p).mean u v ≤
      𝔼 b, publicPrice a seed A slack m n d (p,b) :=
  start_with a seed A slack m n N d L p (bill n)
    (bill_nonneg V P front back (replayPrice_nonneg a seed A slack m d) n) (fun _ _ _ => rfl)
    (attempts_mean a seed A slack m n N d)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
