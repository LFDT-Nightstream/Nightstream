import ProtogaLattice.Proofs.History.Checkpoint.Ideal.PoolLaw
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.StoppedDraw

/-! # Loss for a stopped private search averaged over adaptive return keys -/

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

variable (a : Application) (seed : List UInt8) (A : Producer a seed) (slack m n N k : ℕ)
local notation "V" => visited a seed A slack m
local notation "S" => route a seed A slack m
local notation "cost" => pairCalls a seed A slack m
local notation "O" => observe a seed A slack m
local notation "D" => draw a seed A slack m N k

abbrev Rule := VisitKey → Sample slack m → View a seed slack m → Bool
abbrev Loss := VisitKey → Sample slack m → View a seed slack m → ℝ

variable (test : Rule a seed slack m) (loss : Loss a seed slack m)

noncomputable def privateRisk (key : VisitKey) (i : Sample slack m) :=
  stopped (done (test key i) ∘ D key) (withAbort (loss key i) ∘ D key) n

noncomputable def idealRisk (key : VisitKey) (i : Sample slack m) :=
  stopped (returns V S key) (fun j => loss key i (O j.val)) n

def Recognizes := ∀ i key, S i = some key → ∀ j : pool V key,
    test key i (O j.val) = returns V S key j

theorem pool_live {X K : Type} [Fintype X] (visits : X → Finset K) {x : X} {key : K}
    (seen : key ∈ visits x) : Nonempty ↥(pool visits key) :=
  ⟨⟨x,mem_filter.mpr ⟨mem_univ x,seen⟩⟩⟩

variable (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
  (correct : Recognizes a seed A slack m test) (pos : ∀ key i v, 0 ≤ loss key i v)
include budget correct pos

theorem private_risk (i : Sample slack m) (key : VisitKey) (hit : S i = some key) :
    privateRisk a seed A slack m n N k test loss key i ≤ idealRisk a seed A slack m n loss key i +
      packetLoss N m k * searchPrice V S cost n key i := by
  let live : Nonempty ↥(pool V key) := pool_live V (route_cover a seed A slack m i key hit)
  let view := fun j : pool V key => O j.val
  have h := stopped_loss (D key) view (test key i) (loss key i) (fun j => cost j.val)
    (packetLoss N m k) (draw_bound a seed A slack m i key hit N k budget) (pos key i) n
  have eq : test key i ∘ view = returns V S key := funext (correct i key hit)
  rw [eq] at h
  exact h

noncomputable def samplingFee (N m k slack : ℕ) :=
  packetLoss N m k * (N * replayCalls N m slack)

theorem average_risk (room : N < Q^5) :
    (𝔼 i, atReturn S (privateRisk a seed A slack m n N k test loss) i) ≤
      (𝔼 i, atReturn S (idealRisk a seed A slack m n loss) i) + samplingFee N m k slack := by
  have price := (search_price V S (route_cover a seed A slack m) N
    (fun i => visit_limit a seed A N budget i.1) cost n).trans
    (mul_le_mul_of_nonneg_left (mean_calls a seed A slack m N budget room) (Nat.cast_nonneg N))
  have lo : 0 ≤ packetLoss N m k := pow_nonneg (gap_nonneg block_fits _) k
  refine le_trans ?_ (add_le_add le_rfl (mul_le_mul_of_nonneg_left price lo))
  rw [Finset.mul_expect,← expect_add_distrib]
  apply expect_le_expect
  intro i _
  unfold atReturn
  cases hit : S i with
  | none => simp
  | some key => exact private_risk a seed A slack m n N k test loss budget correct pos i key hit

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
