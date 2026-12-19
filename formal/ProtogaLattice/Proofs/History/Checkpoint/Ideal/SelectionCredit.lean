import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LocalIndexMean
import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ClockSampler

/-! # Every possible answer path funds its own selection before reading a row -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open CheckpointBlockChosen (World Producer)
open CheckpointBlockExposure (verified)
open CheckpointBlockWork (MixedBound)
open CheckpointFullOutput (blockCodec)
open CheckpointNestedBlock (Coin)
open CheckpointPermutation (Block)
open Lazy
open Lazy.Clock (Reader Agrees debit bitReserve)
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
set_option maxRecDepth 4096

open RoK (OracleComp)
open CheckpointReplayCache (record)
open CheckpointPairOracle (Calls)
open CheckpointBlockChosen (checkedProgram)
open CheckpointBlockExposure (forward)
variable {α β S : Type}

def Funded (fee : α → ℕ) : OracleComp S S α → ℕ → Prop
  | .pure x,credit => fee x ≤ credit
  | .query _ k,credit => ∀ y, Funded fee (k y) (credit+5388)

theorem funded_map (P : OracleComp S S α) (f : α → β) (fee : β → ℕ) (credit : ℕ) :
    Funded fee (f <$> P) credit ↔ Funded (fun x => fee (f x)) P credit := by
  induction P generalizing credit with
  | pure => rfl
  | query x k ih => exact forall_congr' fun y => ih y _

theorem funded_record (P : Calls α) (fee : α × List (Block × Block) → ℕ) (credit : ℕ)
    (price : ∀ z, fee z ≤ credit + 5388*z.2.length) :
    Funded fee (record P) credit := by
  induction P generalizing fee credit with
  | pure x => exact price (x,[])
  | query x k ih =>
    rw [CheckpointReplayCache.record,Funded]
    intro y
    rw [funded_map]
    apply ih
    intro z
    exact (price (z.1,(x,y)::z.2)).trans (by simp only [List.length_cons]; omega)

theorem map_twice {γ : Type} (P : OracleComp S S α) (f : α → β) (g : β → γ) :
    g <$> (f <$> P) = (fun x => g (f x)) <$> P := by
  induction P with
  | pure => rfl
  | query x k ih => exact congrArg (OracleComp.query x) (funext ih)

variable (a : Application) (seed : List UInt8) (A : Producer a seed)

noncomputable def pricedSelection : Calls (Option VisitKey × ℕ) :=
  Restoration.indexed a seed <$> record (CheckpointPairOracle.lower (forward (checkedProgram a seed A)))

theorem selection_funded : Funded Prod.snd (pricedSelection a seed A) 0 := by
  rw [pricedSelection,funded_map]
  exact funded_record _ _ _ fun z => (Restoration.indexed_cost a seed z).trans (Nat.le_add_left _ _)

theorem selection_projection : Prod.fst <$> pricedSelection a seed A = Restoration.selection a seed A := by
  rw [pricedSelection,map_twice]
  rfl

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
