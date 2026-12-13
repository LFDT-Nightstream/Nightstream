import ProtogaLattice.Proofs.Compression.Transfer.Direct.FoldStep

/-! # Building every reached stage from a message prover and an input comparison -/

namespace ProtogaLattice.Exec.IVC.Lane.FoldInput

open AdaptiveFoldGame Protocols.IVC Compression.Game
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] v1LaneIVC
set_option maxRecDepth 4096

variable (app : Application) (seed : List UInt8) {P : Type}

/-- Only a comparison for the next pending claims is needed. The checkpoint
extractor fixes that next stage and appends its private tapes. -/
inductive Route (q m n : ℕ) : Stage (app.lane seed).types P → ℕ → Type 1
  | done (st : Stage (app.lane seed).types P) : Route q m n st 0
  | advance (st : Stage (app.lane seed).types P) (model : Tree seed q)
      (align : Equiv.Perm (st.Tape × model.Map))
      {k : ℕ} (tail : Route q m n
        (st.next (app.scheme seed) (app.relation seed) (extractor app seed st.nifs model align m n)) k) :
      Route q m n st (k+1)

namespace Route

variable {app : Application} {seed : List UInt8} {q m n : ℕ} {δ : ℝ}

noncomputable def chain :
    {st : Stage (app.lane seed).types P} → {k : ℕ} → Route app seed q m n st k →
      Chain (app.scheme seed) (app.relation seed) st k
  | _, _, .done st => .nil st
  | _, _, .advance st model align tail =>
      .cons st (extractor app seed st.nifs model align m n) tail.chain

noncomputable def mismatchSum :
    {st : Stage (app.lane seed).types P} → {k : ℕ} → Route app seed q m n st k → ℝ
  | _, _, .done _ => 0
  | _, _, .advance st model align tail =>
      chance (mismatch app seed st.nifs model align) + tail.mismatchSum

open Finset InteractiveGame.Checkpoint

local notation "S" => app.scheme seed
local notation "R" => app.relation seed

theorem failures {st : Stage (app.lane seed).types P} {k : ℕ}
    (path : Route app seed q m n st k)
    (acc : Claim (app.lane seed).types P → Prop)
    (sound : (S).CircuitSound R)
    (initial : ((st.bad S R acc k).card : ℝ) ≤ δ * Fintype.card st.Tape) :
    ((path.chain.last.failuresOf S R acc).card : ℝ) ≤
      (δ + k * Adaptive.lossBound q m n + path.mismatchSum) * Fintype.card path.chain.last.Tape := by
  induction path generalizing δ with
  | done st =>
    simp only [chain,mismatchSum,Nat.cast_zero,zero_mul,add_zero]
    exact (Nat.cast_le.mpr (card_le_card (Stage.failures_subset_bad S R acc st))).trans initial
  | @advance st model align k tail ih =>
    let E := extractor app seed st.nifs model align m n
    let loss := Adaptive.lossBound q m n
    let gap := chance (mismatch app seed st.nifs model align)
    have stepBound := step app seed st.nifs model align m n (δ := gap) le_rfl
    have next : (((st.next S R E).bad S R acc k).card : ℝ) ≤
        (δ + (loss + gap)) * Fintype.card (st.next S R E).Tape := by
      have split : (((st.next S R E).bad S R acc k).card : ℝ) ≤
          ((st.bad S R acc (k+1)).card : ℝ) * Fintype.card E.Coins +
          ((E.failures S R).card : ℝ) := by
        exact_mod_cast Stage.card_bad_next acc sound st E k
      refine split.trans ?_
      rw [add_mul]
      refine add_le_add ?_ stepBound
      change _ ≤ δ * (Fintype.card (st.Tape × E.Coins) : ℝ)
      rw [Fintype.card_prod,Nat.cast_mul,← mul_assoc]
      exact mul_le_mul_of_nonneg_right initial (Nat.cast_nonneg _)
    rw [mismatchSum,show δ + ((k+1 : ℕ) : ℝ) * loss + (gap + tail.mismatchSum) =
      (δ + (loss + gap)) + k * loss + tail.mismatchSum by push_cast; ring]
    exact ih next

end Route

end ProtogaLattice.Exec.IVC.Lane.FoldInput
