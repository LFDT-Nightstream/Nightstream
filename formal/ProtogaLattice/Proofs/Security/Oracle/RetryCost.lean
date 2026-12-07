import ProtogaLattice.Proofs.Security.Oracle.Collision
import Mathlib.Tactic.FieldSimp

/-!
# Mean query cost of capped extraction

HyperNova (ePrint 2023/573), Definition 7, requires expected polynomial time.
The ACK21 search in `Proofs.Security.Oracle.Collision` counts queries to the adversary.
-/

namespace ProtogaLattice.RoK

open Finset Fintype

/-- For uniform first-stage coins and independent uniform retries, a minimum of b successful
retry choices on each unresolved win bounds its expected additional queries by |X| / b.
The unconditional bound weights this cost by the first-stage win frequency. -/
theorem mean_extractCost_le {α β : Type*} (W : α → Prop) [DecidablePred W]
    (cost : α → ℕ) (good : α → Prop) [DecidablePred good]
    (hit : α → β → Prop) [∀ a, DecidablePred (hit a)] (coins : Finset α)
    (choices : Finset β) (M b : ℕ) (hcoins : coins.Nonempty) (hchoices : choices.Nonempty)
    (hb : 0 < b) (density : ∀ a ∈ coins, W a → ¬ good a → b ≤ #{x ∈ choices | hit a x}) :
    ((∑ z ∈ coins ×ˢ piFinset (fun _ : Fin M => choices), extractCost W cost good hit z : ℕ) : ℚ) /
        (coins.card * (choices.card : ℚ) ^ M) ≤
      ((∑ a ∈ coins, cost a : ℕ) : ℚ) / coins.card +
        ((#{a ∈ coins | W a} : ℚ) / coins.card) * (choices.card / (b : ℚ)) := by
  have bound := mul_sum_extractCost_le W cost good hit coins choices M b density
  have hc : (0 : ℚ) < coins.card := by exact_mod_cast card_pos.mpr hcoins
  have hx : (0 : ℚ) < choices.card := by exact_mod_cast card_pos.mpr hchoices
  have hp : (0 : ℚ) < b := by exact_mod_cast hb
  have scaled : (b : ℚ) * ((∑ z ∈ coins ×ˢ piFinset (fun _ : Fin M => choices),
      extractCost W cost good hit z : ℕ) : ℚ) ≤
      b * ((∑ a ∈ coins, cost a : ℕ) : ℚ) * (choices.card : ℚ) ^ M +
      (#{a ∈ coins | W a} : ℚ) * (choices.card : ℚ) ^ (M + 1) := by exact_mod_cast bound
  rw [div_le_iff₀ (mul_pos hc (pow_pos hx M))]
  field_simp
  rw [pow_succ] at scaled
  nlinarith only [scaled]

end ProtogaLattice.RoK
