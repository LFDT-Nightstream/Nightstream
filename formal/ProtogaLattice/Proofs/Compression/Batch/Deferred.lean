import ProtogaLattice.Proofs.Compression.Batch.Memory
import ProtogaLattice.Proofs.Security.Oracle.AddressCharge

/-! # Replacing a uniform table by independent defaults at first reads -/

namespace ProtogaLattice.RoK.Batch.Gates.Bank

open Finset
open scoped BigOperators Classical

variable {K : Type} (s : Bank K) (i : K)

def fill (J : K → Coins) : K → Coins := fun k => (s k).getD (J k)

theorem fill_empty (J : K → Coins) : fill empty J = J := rfl

theorem fill_store (w : Coins) (J : K → Coins) :
    fill (store s i w) J = fill s (Function.update J i w) := by
  funext k
  by_cases eq : k = i <;> simp [fill,store,load,eq]

theorem fill_fill (J : K → Coins) : fill s (fill s J) = fill s J := by
  funext k
  cases e : s k <;> simp [fill,e]

theorem preserve {ρ α : Type} {a : ℕ} (c : Local K ρ α a) (r : ρ) (J : K → Coins) :
    fill s (fill (c.run r s).2 J) = fill (c.run r s).2 J := by
  induction c generalizing s J with
  | wire | fixed => exact fill_fill _ _
  | apply _ _ ih | set _ _ ih | pad _ _ ih => exact ih s r _
  | pair c d ih ic =>
    let x := c.run r s
    have e := ic x.2 r J
    rw [Local.run]
    change fill s (fill (d.run r x.2).2 J) = fill (d.run r x.2).2 J
    rw [← e]
    exact ih s r _
  | share c d ih ic =>
    let x := c.run r s
    have e := ic x.2 (r,x.1) J
    rw [Local.run]
    change fill s (fill (d.run (r,x.1) x.2).2 J) = fill (d.run (r,x.1) x.2).2 J
    rw [← e]
    exact ih s r _
  | cell w c ih =>
    simp only [Local.run,fill_store]
    exact ih s r _

theorem cell [Fintype K] (pay : (K → Coins) → Coins → ℝ) :
    (𝔼 w, 𝔼 J, pay (fill (store s i w) J) (load s i w)) =
      𝔼 J, pay (fill s J) (fill s J i) := by
  rw [expect_comm]
  conv_rhs => rw [AddressCharge.expect_update i]
  simp only [fill_store,fill,Function.update_self,load]

end ProtogaLattice.RoK.Batch.Gates.Bank
