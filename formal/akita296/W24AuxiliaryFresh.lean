import W24AuxiliaryDriver

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Adaptive (Table Run)
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open scoped BigOperators

variable {K O Ω : Type} {V : K → Type} [DecidableEq K]
  (draw : Ω → Table V)

def Refreshable (k : K) : Prop :=
  ∃ swap : Ω × V k → Ω × V k, Function.Involutive swap ∧
    ∀ z, draw (swap z).1 = Function.update (draw z.1) k z.2

def Supported (allow : K → Prop) : Run K V O → Prop
  | .done _ => True
  | .query k next => allow k ∧ ∀ x, Supported allow (next x)

variable [∀ k, Fintype (V k)] (score : O → ℝ)

noncomputable def fresh : Run K V O → ℝ
  | .done out => score out
  | .query _ next => 𝔼 x, fresh (next x)

def overlay (c : Cache V) (seed : Table V) : Table V := fun j =>
  (lookup j c).getD (seed j)

omit [∀ k, Fintype (V k)] in
private theorem save_overlay (c : Cache V) (seed : Table V) (k : K) (x : V k)
    (miss : lookup k c = none) :
    overlay c (Function.update seed k x) = overlay (⟨k, x⟩ :: c) seed := by
  funext j
  by_cases h : k = j
  · subst j
    simp [overlay, lookup, miss]
  · simp [overlay, lookup, h, Ne.symm h]

variable [Fintype Ω] [Nonempty Ω] [∀ k, Nonempty (V k)]

omit [Nonempty Ω] in
private theorem refresh (k : K) (h : Refreshable draw k) (f : Table V → ℝ) :
    (𝔼 ω, f (draw ω)) = 𝔼 x : V k, 𝔼 ω, f (Function.update (draw ω) k x) := by
  obtain ⟨swap, inv, law⟩ := h
  rw [Finset.expect_comm (f := fun (x : V k) ω => f (Function.update (draw ω) k x)),
    ← expect_pair (fun z : Ω × V k => f (Function.update (draw z.1) k z.2))]
  symm
  refine (Fintype.expect_equiv inv.toPerm _ (fun z => f (draw z.1))
    (fun z => congrArg f (law z).symm)).trans ?_
  rw [expect_pair]
  simp

variable {allow : K → Prop} (law : ∀ k, allow k → Refreshable draw k)

include law in
private theorem fresh_overlay (p : Run K V O) (h : Supported allow p) (c : Cache V) :
    fresh score (memo p c) = 𝔼 ω, score (p.run (overlay c (draw ω))) := by
  induction p generalizing c with
  | done => simp [memo, fresh, Adaptive.Run.run]
  | query k next ih =>
    rw [Supported] at h
    rw [memo]
    cases hit : lookup k c with
    | some x =>
      simp only [Adaptive.Run.run, show ∀ ω, overlay c (draw ω) k = x from
        fun ω => by simp [overlay, hit]]
      exact ih x (h.2 x) c
    | none =>
      rw [fresh, refresh draw k (law k h.1) (fun seed =>
        score ((Run.query k next).run (overlay c seed)))]
      refine Finset.expect_congr rfl fun x _ => ?_
      rw [ih x (h.2 x)]
      refine Finset.expect_congr rfl fun ω _ => ?_
      rw [save_overlay c _ k x hit, Adaptive.Run.run]
      simp [overlay, lookup]

include law in
theorem fresh_memo (p : Run K V O) (h : Supported allow p) :
    fresh score (memo p []) = 𝔼 ω, score ((memo p []).run (draw ω)) := by
  rw [fresh_overlay draw score law p h]
  refine Finset.expect_congr rfl fun ω _ => ?_
  rw [(memo_exact (draw ω) p [] (by simp [Valid, lookup])).1]
  rfl

end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.fresh_memo
