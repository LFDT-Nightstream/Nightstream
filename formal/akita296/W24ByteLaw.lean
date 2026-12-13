import W24ByteOracle

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

open NightstreamFPrime.Spec.RandomOracle (expect_update)
open scoped BigOperators

noncomputable section

variable {M K R D A : Type} (e : Encoding M) {xs : Finset ByteArray} [Nonempty D]

def answers (c : Cache D) (t : ↥xs → D) (h : M → D) (x : ByteArray) : D :=
  (c x).getD (combined e (frozen t) h x)

private theorem update_outside (c : Cache D) (t : ↥xs → D) (h : M → D) (d : D)
    (x : ↥xs) (miss : e.read x.val = none) :
    answers e c (Function.update t x d) h =
      answers e (store c x.val ((c x.val).getD d)) t h := by
  funext y
  by_cases he : y = x.val
  · subst y
    simp [answers, combined, miss, store, frozen, x.property]
  · simp only [answers, store, ite_eq_right he, combined, frozen]
    split
    · rfl
    · split
      · rw [Function.update_of_ne (fun eq => he (congrArg Subtype.val eq))]
      · rfl

private theorem update_inside [DecidableEq M] (c : Cache D) (t : ↥xs → D) (h : M → D) (d : D)
    {x : ByteArray} {m : M} (seen : e.read x = some m) :
    answers e c t (Function.update h m d) =
      answers e (store c x ((c x).getD d)) t h := by
  funext y
  by_cases he : y = x
  · subst y
    simp [answers, combined, seen, store]
  · simp only [answers, store, ite_eq_right he, combined]
    split
    · rename_i j hj
      have ne : j ≠ m := by
        rintro rfl
        exact he ((e.sound _ _ hj).symm.trans (e.sound _ _ seen))
      rw [Function.update_of_ne ne]
    · rfl

variable [Fintype D] [Fintype M] [DecidableEq M]

private theorem refresh (x : ByteArray) (hx : e.read x = none → x ∈ xs)
    (c : Cache D) (score : (ByteArray → D) → ℝ) :
    (𝔼 t : ↥xs → D, 𝔼 h : M → D, score (answers e c t h)) =
      𝔼 d : D, 𝔼 t : ↥xs → D, 𝔼 h : M → D, score (answers e (store c x ((c x).getD d)) t h) := by
  cases seen : e.read x with
  | some m =>
    rw [Finset.expect_comm (s := Finset.univ (α := D))]
    refine Finset.expect_congr rfl fun t _ => ?_
    rw [expect_update m, Finset.expect_comm (s := Finset.univ (α := M → D))]
    simp_rw [update_inside e _ _ _ _ seen]
  | none =>
    let i : ↥xs := ⟨x, hx seen⟩
    rw [expect_update i, Finset.expect_comm (s := Finset.univ (α := ↥xs → D))]
    simp_rw [update_outside e _ _ _ _ i seen]
    rfl

theorem simulation [Fintype R] (p : Run K R ByteArray D A) (fs : K → R)
    (score : A → ℝ) (c : Cache D) (h : reachable e p ⊆ xs) :
    mean fs score p c = 𝔼 t : ↥xs → D, 𝔼 hash : M → D,
      score (p.eval fs (answers e c t hash)) := by
  induction p generalizing c with
  | done => simp [mean, Run.eval, Finset.expect_const]
  | challenge k next ih =>
    exact ih (fs k) c (fun _ hit => h (by
      rw [reachable]
      exact Finset.mem_biUnion.mpr ⟨_, Finset.mem_univ _, hit⟩))
  | digest x next ih =>
    rw [reachable] at h
    have hx : e.read x = none → x ∈ xs := fun miss => h (by simp [miss])
    have tail (d : D) : reachable e (next d) ⊆ xs := by
      intro y hy
      apply h
      have hit : y ∈ Finset.univ.biUnion (fun d => reachable e (next d)) :=
        Finset.mem_biUnion.mpr ⟨d, Finset.mem_univ _, hy⟩
      split <;> simp [hit]
    have step : mean fs score (.digest x next) c =
        𝔼 d : D, mean fs score (next ((c x).getD d)) (store c x ((c x).getD d)) := by
      cases hd : c x <;> simp [mean, hd, Finset.expect_const]
    rw [step, refresh e x hx c (fun hash => score ((Run.digest x next).eval fs hash))]
    refine Finset.expect_congr rfl fun d _ => ?_
    rw [ih _ _ (tail _)]
    refine Finset.expect_congr rfl fun t _ => Finset.expect_congr rfl fun hash _ => ?_
    have hit : answers e (store c x ((c x).getD d)) t hash x = (c x).getD d := by
      simp [answers, store]
    rw [Run.eval, hit]

end
end NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.simulation
