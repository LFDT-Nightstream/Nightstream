import ProtogaLattice.Proofs.Compression.Batch.Retry

/-! # Replaying just the original Fiat–Shamir address, including the verifier query -/

namespace ProtogaLattice.RoK.Batch

open AddressCharge Finset
open scoped BigOperators Classical

variable {K Y : Type} {r d m Q : ℕ}
  (A : OracleComp K (Draw r d) (K × Y)) (check : K → Draw r d → Y → Prop)

def queried := A.bind fun out => OracleComp.ask out.1

theorem query_bound (budget : A.QueryBound Q) : (queried A).QueryBound (Q+1) :=
  budget.bind (OracleComp.Ensures.of_forall (fun _ => trivial) A)
    (fun out _ => OracleComp.QueryBound.ask out.1)

variable (J : K → Draw r d)

theorem visited_original : (A.run J).1 ∈ visited (queried A) J := by
  simp [visited,queried,OracleComp.trace_bind,OracleComp.trace_ask]

def Accepts : Prop := check (A.run J).1 (J (A.run J).1) (A.run J).2

variable [dec : DecidableEq K]

def replay (k : K) (b : Draw r d) := A.run (Function.update J k b)

def Returns (k : K) (b : Draw r d) : Prop :=
  (replay A J k b).1 = k ∧ check k b (replay A J k b).2

theorem returns_original (ok : Accepts A check J) :
    Returns A check J (A.run J).1 (J (A.run J).1) := by
  simpa [Returns,replay,Accepts] using ok

def Miss (T : Fin m → Draw r d) : Prop :=
  Accepts A check J ∧ ¬Enough (Returns A check J (A.run J).1) T

noncomputable def costAt (m : ℕ) (k : K) : ℝ :=
  𝔼 T : Fin m → Draw r d, if (A.run J).1 = k ∧ Miss A check J T then (1:ℝ) else 0

theorem at_original (m : ℕ) :
    (𝔼 T : Fin m → Draw r d, if Miss A check J T then (1:ℝ) else 0) =
      ∑ k ∈ visited (queried A) J, costAt A check J m k := by
  rw [sum_eq_single_of_mem _ (visited_original A J)]
  · simp [costAt]
  · intro k _ ne
    simp [costAt, Ne.symm ne]

theorem price_retry (m : ℕ) (k : K) [NeZero d] :
    (𝔼 b, costAt A check (Function.update J k b) m k) ≤ retryLoss r d m := by
  refine le_trans (expect_le_expect fun b _ => expect_le_expect fun T _ => ?_)
    (retry (Returns A check J k))
  by_cases h : (A.run (Function.update J k b)).1 = k
  · have still : Returns A check (Function.update J k b) k = Returns A check J k := by
      funext x
      simp [Returns,replay]
    simp [Miss,h,still,Accepts,Returns,replay]
  · simp only [h,false_and,ite_false]
    split <;> norm_num

theorem replay_loss [Fintype K] [NeZero d] (m : ℕ) (budget : A.QueryBound Q) :
    (𝔼 H : K → Draw r d, 𝔼 T : Fin m → Draw r d,
      if Miss A check H T then (1:ℝ) else 0) ≤ (Q+1:ℝ) * retryLoss r d m := by
  cases Subsingleton.elim (fun a b : K => Classical.propDecidable (a = b)) dec
  simp_rw [at_original A check]
  have price := sum_bound (queried A) (fun H => costAt A check H m)
    (fun _ _ => retryLoss r d m) (fun H k => by
      rw [Fintype.expect_const]
      exact price_retry A check H m k)
  refine price.trans ?_
  refine le_trans (expect_le_expect (g := fun _ => (Q+1:ℝ)*retryLoss r d m)
    fun H _ => ?_) (Fintype.expect_const _).le
  rw [sum_const,nsmul_eq_mul]
  have bound := AddressCharge.card_le (queried A) H (Q+1) (query_bound A budget)
  exact mul_le_mul_of_nonneg_right (by exact_mod_cast bound) (by unfold retryLoss; positivity)

end ProtogaLattice.RoK.Batch
