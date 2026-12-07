import Mathlib.Data.Fintype.Card
import Mathlib.Data.List.Forall2

/-!
# Conditioning an ordered sample from a single filtered pool

For equal-length lists of accepted codes, replacing their first accepted occurrences gives a bijection on the corresponding sets of input pools. This adapts Akita Lemma 10.2 (ePrint 2026/1983) to the shared message in `sampler/stream.rs::first_accepted`.
-/

namespace ProtogaLattice.RoK.FilteredPool

variable {α : Type*} (keep : α → Bool)

def replace : List α → List α → List α
  | [], pool => pool
  | _ :: _, [] => []
  | t :: ts, x :: xs => if keep x then t :: replace ts xs else x :: replace (t::ts) xs

theorem replace_length (target pool : List α) : (replace keep target pool).length = pool.length := by
  induction pool generalizing target with
  | nil => cases target <;> rfl
  | cons x xs ih =>
    cases target with
    | nil => rfl
    | cons t ts => simp only [replace]; split <;> simp [ih]

theorem replace_prefix (source target pool : List α)
    (good : ∀ t ∈ target, keep t = true) (width : source.length = target.length)
    (hit : source <+: pool.filter keep) :
    target <+: (replace keep target pool).filter keep ∧
      replace keep source (replace keep target pool) = pool := by
  induction pool generalizing source target with
  | nil =>
    simp only [List.filter_nil,List.prefix_nil] at hit
    subst source
    cases target <;> simp_all [replace]
  | cons x xs ih =>
    cases target with
    | nil =>
      have empty : source = [] := List.length_eq_zero_iff.mp width
      subst source
      simp [replace]
    | cons t ts =>
      cases source with
      | nil => simp at width
      | cons s ss =>
        have wt : ss.length = ts.length := Nat.succ.inj width
        by_cases kept : keep x = true
        · simp only [List.filter_cons_of_pos kept,List.cons_prefix_cons] at hit
          obtain ⟨rfl,tail⟩ := hit
          obtain ⟨yes,back⟩ := ih ss ts (fun u hu => good u (List.mem_cons_of_mem _ hu)) wt tail
          have kt := good t List.mem_cons_self
          simp [replace,kept,kt,yes,back]
        · have tail : s::ss <+: xs.filter keep := by simpa [kept] using hit
          obtain ⟨yes,back⟩ := ih (s::ss) (t::ts) good width tail
          simp [replace,kept,yes,back]

structure Pool (n : ℕ) (keep : α → Bool) (wanted : List α) where
  words : Vector α n
  prefix_read : wanted <+: words.toList.filter keep

def retarget {n : ℕ} {source target : List α} (ok : ∀ t ∈ target, keep t = true)
    (width : source.length = target.length) (p : Pool n keep source) : Pool n keep target :=
  ⟨⟨(replace keep target p.words.toList).toArray,by simp [replace_length]⟩, by
    simpa using (replace_prefix keep source target _ ok width p.prefix_read).1⟩

@[ext] theorem Pool.ext {n : ℕ} {wanted : List α} {a b : Pool n keep wanted}
    (same : a.words.toList = b.words.toList) : a=b := by
  cases a
  cases b
  simp_all [Vector.toList_inj]

def between {n : ℕ} {source target : List α}
    (okS : ∀ x ∈ source, keep x = true) (okT : ∀ x ∈ target, keep x = true)
    (width : source.length = target.length) : Pool n keep source ≃ Pool n keep target where
  toFun := retarget keep okT width
  invFun := retarget keep okS width.symm
  left_inv p := by
    apply Pool.ext
    simpa [retarget] using (replace_prefix keep source target _ okT width p.prefix_read).2
  right_inv p := by
    apply Pool.ext
    simpa [retarget] using (replace_prefix keep target source _ okS width.symm p.prefix_read).2

theorem decoded_prefix {β : Type*} (f : α → Option β)
    (unique : ∀ a b v, f a = some v → f b = some v → a=b)
    (source : List α) (target : List β) (encodes : List.Forall₂ (fun a b => f a = some b) source target)
    (pool : List α) :
    source <+: pool.filter (fun a => (f a).isSome) ↔ target <+: pool.filterMap f := by
  induction pool generalizing source target with
  | nil => cases encodes <;> simp
  | cons x xs ih =>
    cases encodes with
    | nil => simp
    | cons h tl =>
      rename_i a b as bs
      cases hx : f x with
      | none =>
        simpa [hx] using ih _ _ (List.Forall₂.cons h tl)
      | some v =>
        simp only [List.filter_cons,List.filterMap_cons,hx,Option.isSome_some,ite_true,List.cons_prefix_cons]
        have eqn : a=x ↔ b=v := by
          constructor
          · rintro rfl; exact Option.some.inj (h.symm.trans hx)
          · rintro rfl; exact unique a x b h hx
        exact and_congr eqn (ih _ _ tl)

end ProtogaLattice.RoK.FilteredPool
