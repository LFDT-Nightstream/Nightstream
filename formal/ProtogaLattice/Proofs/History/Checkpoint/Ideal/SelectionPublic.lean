import ProtogaLattice.Proofs.History.Checkpoint.Ideal.SelectionCredit

/-! # Charge the selected public log before running the remaining demand -/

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
open Lazy.Clock (original_agrees debit_agrees)
open Lazy.Source (stream)
variable {C S X α β D : Type} {m u v : ℕ} (cc : Word u ≃ C) (pc : Word v ≃ D) (p : S → S)
  (k : Option (α × ℕ) → Reader β) (after : X → Demand C S α m)

def publicSelection : OracleComp S S (X × ℕ) → ℕ → Reader β
  | .pure (x,cost),L => debit cost fun _ => Clock.original cc p k (after x) L
  | .query _ _,0 => k none
  | .query x next,L+1 => debit 1 fun _ => publicSelection (next (p x)) L

theorem public_selection (s : Option (α × ℕ) → Source C D β) (base : ℕ)
    (R : α → Prop)
    (done : ∀ x r i, R x → base + 6413*r ≤ i → Agrees cc pc (k (some (x,r))) (s (some (x,r))) i)
    (fail : ∀ i, Agrees cc pc (k none) (s none) i)
    (P : OracleComp S S (X × ℕ)) (L i credit : ℕ)
    (fund : Funded Prod.snd P credit) (room : base + 6413*L + credit ≤ i)
    (valid : ∀ (b : Retry.Tape C m) x r,
      ((Demand.publicRows (D := D) p (Demand.thenDo (Prod.fst <$> P) after) L).run u v b ()).1 =
        some (x,r) → R x) :
    Agrees cc pc (publicSelection cc p k after P L)
      ((stream (Demand.publicRows p (Demand.thenDo (Prod.fst <$> P) after) L)).bind s) i := by
  induction P generalizing L i credit with
  | pure x =>
    obtain ⟨x,cost⟩ := x
    change cost ≤ credit at fund
    rw [publicSelection]
    exact debit_agrees cc pc (by omega)
      (original_agrees cc pc p k s base 6413 (by decide) R done fail (after x) L _ (by omega) valid)
  | query x next ih =>
    rw [Funded] at fund
    cases L with
    | zero => exact fail _
    | succ L =>
      rw [publicSelection]
      exact debit_agrees cc pc (by omega) (ih (p x) L _ _ (fund _) (by omega) valid)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Rows.Sampler
