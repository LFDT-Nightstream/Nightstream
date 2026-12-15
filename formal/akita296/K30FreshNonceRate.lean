import K30FreshNoncePair

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 1024

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace
attribute [local irreducible] Fresh.encode

namespace Nonce

open Lane NightstreamFPrime.Spec.RandomOracle

variable {Root Proof Link K : Type} {m : ℕ} [Field K]
    (D : Setup Root Proof (Value × Link) K m)
    (P : Local.Pcs Root Proof Link) (id : Scope) (A : Key)

private theorem pair_le {T B : Type} [Fintype T] [Fintype B] [Nonempty T] [Nonempty B]
    (old : T → Prop) (new success : T → B → Value → Prop)
    (combine : ∀ h M n, old h → new h M n → n ≠ 0 → success h M n) :
    (𝔼 h, 𝔼 M, 𝔼 n, if ¬ success h M n then (1 : ℝ) else 0) ≤
      (𝔼 h, if ¬ old h then (1 : ℝ) else 0) +
      (𝔼 h, 𝔼 M, 𝔼 n, if ¬ new h M n then (1 : ℝ) else 0) + 1 / 2 ^ 64 := by
  have rate : (𝔼 n : Value, if n = 0 then (1 : ℝ) else 0) = 1 / 2 ^ 64 := by
    rw [Finset.expect_eq_sum_div_card, Finset.sum_ite_eq']
    norm_num [Value]
  refine le_trans (b := 𝔼 h, 𝔼 M, 𝔼 n : Value, ((if ¬ old h then (1 : ℝ) else 0) +
    (if ¬ new h M n then 1 else 0) + (if n = 0 then 1 else 0))) ?_ ?_
  · refine Finset.expect_le_expect fun h _ => Finset.expect_le_expect fun M _ =>
      Finset.expect_le_expect fun n _ => ?_
    by_cases a : old h
    · by_cases b : new h M n
      · by_cases c : n = 0
        · simp only [ite_eq_left c]
          split_ifs <;> norm_num
        · simp [a, b, c, combine h M n a b c]
      · split_ifs <;> norm_num
    · split_ifs <;> norm_num
  · simp only [Finset.expect_add_distrib, rate, Finset.expect_const Finset.univ_nonempty]
    exact le_rfl

variable [DecidableEq K] [Finite Root] [Finite Proof] [Finite Link] [Fintype K]
    (v : Unmix.Vector) (choose : Choice D)

theorem two_reads (small : m ≤ 3 * 2 ^ 16)
    (short : (negaNorm Params.v1Modulus 64).vecNorm v ≤ 1)
    (follows : ∀ xs u, (negaNorm Params.v1Modulus 64).vecNorm (choose xs u) ≤ 1) :
    (𝔼 h, 𝔼 M, 𝔼 n : Value, if ¬ together D P id A v choose h M n then (1 : ℝ) else 0) <
      11 / 2 ^ 28 := by
  have old : (𝔼 h, if ¬ Local.enough D (wrap P 0) id A v h then (1 : ℝ) else 0) ≤
      5 / 2 ^ 28 := by
    refine le_trans (le_of_eq ?_) (Local.enough_le D (wrap P 0) id A v small)
    refine Finset.expect_congr (congrArg (@Finset.univ _) (Subsingleton.elim _ _)) fun _ _ => ?_
    congr 1
  have later := keeps_le D P id A (selected D P id A v choose) (fun w => w) small
    (selected_bound D P id A v choose)
  have count : ((2 ^ 29 + (32 * m + 1) : ℕ) : ℝ) ≤ 2 ^ 30 := by
    exact_mod_cast (show 2 ^ 29 + (32 * m + 1) ≤ 2 ^ 30 by omega)
  refine lt_of_le_of_lt (pair_le (Local.enough D (wrap P 0) id A v)
    (keeps D P id A (selected D P id A v choose) (fun w => w))
    (fun h M n => together D P id A v choose h M n)
    (fun h M n => combined D P id A v choose h M n short follows)) ?_
  refine lt_of_le_of_lt (add_le_add (add_le_add old later) le_rfl) ?_
  have frac := div_le_div_of_nonneg_right count (by positivity : (0 : ℝ) ≤ 2 ^ 64)
  exact lt_of_le_of_lt (add_le_add (add_le_add le_rfl (add_le_add frac le_rfl)) le_rfl)
    (by norm_num)

end Nonce

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.two_reads
