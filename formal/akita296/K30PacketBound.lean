import K30Certificate
import K30ApplicationBound

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1600000

namespace ProtogaLattice.Akita.K30

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open K30Schedule (Registered)
open Fresh24.W24.Opening (miss_le runs_le)
open Bundle.Application (probability)
open scoped BigOperators

noncomputable section
attribute [local instance low] Classical.propDecidable

abbrev retries : ℕ := 2^64
abbrev queries : ℕ := 2^21
abbrev maxStages : ℕ := 2048
abbrev maxTree : ℕ := 4 * 3758027792449536

def proverCalls (q : ℕ) := maxTree + (q + 1) * (maxTree - 1)

namespace Packet

variable {r : Registered} {E Wire Mid : Type} [Field E] [Fintype E] [DecidableEq E]
  [Algebra Zq E] [Degree2 E] {total q : ℕ}
  (x : Packet r E Wire Mid total) (s : Supply) (p : Prover Wire E total)

theorem small : x.track.price + (x.engine s).error ≤ 1 / 2^108 := by
  apply combined _ ((x.engine s).bound.trans (loss_le r E))
  have bound := x.length
  rw [Track.root_eq] at bound
  unfold Track.price rate
  exact mul_le_mul_of_nonneg_right (by exact_mod_cast bound) (by positivity)

def Failed (coins : Coins Wire E total retries) : Prop :=
  x.Accepted s (p.run coins.1) coins.1 ∧ ¬ x.Good s p coins

def Hit (coins : Coins Wire E total retries) : Prop := (x.solve s p coins).isSome

variable [Finite Wire]

theorem expected (bounded : p.QueryBound q) (b : ℕ) :
    (𝔼 coins : Coins Wire E total b, (x.runs s p coins : ℝ)) ≤ (proverCalls q : ℝ) := by
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine le_of_eq_of_le ?_ ((runs_le (x.suffix s) p bounded b).trans ?_)
  · exact Finset.expect_congr rfl fun _ _ =>
      Fintype.expect_equiv (x.tape s b) _ _ fun _ => rfl
  · have h : ((4 * r.tree : ℕ) : ℝ) ≤ maxTree := by
      exact_mod_cast (Nat.mul_le_mul_left 4 (tree_le r))
    unfold proverCalls
    conv_rhs =>
      rw [Nat.cast_add]
      rhs
      rw [Nat.cast_mul, Nat.cast_add, Nat.cast_one, Nat.cast_sub (by decide : 1 ≤ maxTree),
        Nat.cast_one]
    exact add_le_add h (mul_le_mul_of_nonneg_left (sub_le_sub_right h _) (by positivity))

def Skipped (coin : Coins Wire E total retries) : Prop :=
  x.Accepted s (p.run coin.1) coin.1 ∧ x.output s p coin = none

theorem skipped_le (bounded : p.QueryBound q) (limit : q ≤ queries) :
    probability (x.Skipped s p) ≤ 1 / 2^20 := by
  have miss := miss_le (x.suffix s) (Nat.zero_le _) p bounded (by decide : 0 < retries)
  have loops : 2 + r.loops ≤ 4096 := by have := loops_le r; omega
  unfold probability Skipped
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine le_of_eq_of_le ?_ (miss.trans ?_)
  · refine Finset.expect_congr rfl fun table _ =>
      Fintype.expect_equiv (x.tape s retries) _ _ fun _ => ?_
    have final : (x.body s).protocol.final p table = (transcript total (x.Accept s)).final p table := by
      rw [(x.suffix s).protocol]
    rw [final]
    exact ite_congr rfl (fun _ => rfl) (fun _ => rfl)
  · simpa only [retries, Nat.cast_pow, Nat.cast_ofNat] using statistical limit loops (x.small s)

theorem failure_le (bounded : p.QueryBound q) (limit : q ≤ queries) :
    probability (x.Failed s p) ≤ 1 / 2 ^ 20 + probability (x.Hit s p) := by
  have missed := x.skipped_le s p bounded limit
  unfold probability Skipped at missed
  refine le_trans ?_ (add_le_add_left missed _)
  unfold probability Failed
  rw [← Finset.expect_add_distrib]
  refine Finset.expect_le_expect fun coins _ => ?_
  split
  · rename_i bad
    cases found : x.output s p coins with
    | none => simp [bad.1]; split <;> norm_num
    | some out =>
      rcases (x.result s p coins out found).2 with h | h
      · exact (bad.2 h).elim
      · simp [Hit, h]
  · split <;> split <;> norm_num

end Packet
end
end ProtogaLattice.Akita.K30

#audit_axioms ProtogaLattice.Akita.K30.Packet.small
#audit_axioms ProtogaLattice.Akita.K30.Packet.expected
#audit_axioms ProtogaLattice.Akita.K30.Packet.skipped_le
#audit_axioms ProtogaLattice.Akita.K30.Packet.failure_le
