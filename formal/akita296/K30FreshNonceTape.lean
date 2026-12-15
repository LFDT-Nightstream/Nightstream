import K30FreshNonce
import K30FreshTape

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder

namespace Nonce

variable {Addr Out K : Type} {m : ℕ} [Field K] [DecidableEq K]
    (tag : Addr → Value) (decode : Cube m → Option Addr)

def clean (xs : List (Addr ⊕ Wire K m)) (n : Value) : Prop :=
  ∀ a ∈ xs.filterMap Sum.getLeft?, tag a ≠ n

theorem visible (b : Basis K m) (xs : List (Addr ⊕ Wire K m)) (x : Addr)
    (hx : x ∈ xs.filterMap Sum.getLeft?) : x ∈ b.access decode xs := by
  induction xs generalizing b with
  | nil => simp at hx
  | cons q xs ih =>
    cases q with
    | inl a =>
      simp only [List.filterMap_cons, Sum.getLeft?, List.mem_cons] at hx
      rw [Basis.access]
      exact hx.elim (fun he => List.mem_cons.mpr (.inl he))
        (fun mem => List.mem_cons_of_mem _ (ih b mem))
    | inr z =>
      rw [Basis.access]
      exact List.mem_append_right _ (ih _ (by simpa using hx))

variable [Fintype K] [Fintype Addr] [DecidableEq Addr]

theorem adaptive (t : Tree Addr (Wire K m) K Out) {q : ℕ} (count : t.Bounded q)
    (good : Out → Value → (Addr → Ticket) → Prop)
    (stable : ∀ v n h g, (∀ x, tag x = n → h x = g x) → good v n h → good v n g)
    {ε : ℝ} (fixed : ∀ v n, (𝔼 g, if ¬ good v n g then (1 : ℝ) else 0) ≤ ε) :
    (𝔼 h, 𝔼 M, 𝔼 n : Value,
      let view := evaluate M (diagonal K decode h)
      if ¬ (clean tag (t.queries h view) n ∧ good (t.run h view) n h) then (1 : ℝ) else 0) ≤
      (q : ℝ) / 2 ^ 64 + ε := by
  have eq (h : Addr → Ticket) := Sampling.original decode h count (fun v xs =>
    𝔼 n : Value, if ¬ (clean tag xs n ∧ good v n h) then (1 : ℝ) else 0)
  simp_rw [eq]
  rw [Finset.expect_comm]
  refine Finset.expect_le Finset.univ_nonempty fun coins _ => ?_
  let u := Sampling.sampler decode (Sampling.logged t []) coins
  refine le_trans ?_ (fresh tag u
    (Sampling.sampler_bound decode (Sampling.logged_bound count) coins)
    (fun o => good o.1) (fun o => stable o.1) (fun o => fixed o.1))
  refine Finset.expect_le_expect fun h _ => Finset.expect_le_expect fun n _ => ?_
  by_cases bad : n ∈ (u.queries h).map tag ∨ ¬ good (u.run h).1 n h
  · rw [ite_eq_left bad]
    split <;> norm_num
  · push Not at bad
    have free : clean tag (u.run h).2 n := by
      intro x hx matchTag
      apply bad.1
      have order : u.queries h = (Basis.empty K m).access decode (u.run h).2 :=
        Sampling.access decode h t coins
      rw [order]
      exact List.mem_map.mpr ⟨x, visible decode _ _ x hx, matchTag⟩
    rw [ite_eq_right (not_not.mpr (And.intro free bad.2))]
    split <;> norm_num

end Nonce

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.clean
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.visible
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.adaptive
