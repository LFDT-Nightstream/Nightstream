import W24AuxiliaryFresh

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Auxiliary

open Adaptive (Table Run)
open scoped BigOperators

variable {K O Ω : Type} {V : K → Type}

def collect : Run K V O → List K → Run K V (List K × O)
  | .done out, rev => .done (rev.reverse, out)
  | .query k next, rev => .query k fun x => collect (next x) (k :: rev)

theorem collect_run (p : Run K V O) (seed : Table V) (rev : List K) :
    (collect p rev).run seed = (rev.reverse ++ p.queries seed, p.run seed) := by
  induction p generalizing rev with
  | done => simp [collect, Adaptive.Run.run, Adaptive.Run.queries]
  | query _ _ ih =>
    simp [collect, Adaptive.Run.run, Adaptive.Run.queries, ih]

theorem fresh_collect [∀ k, Fintype (V k)] (p : Run K V O) (score : O → ℝ) (rev : List K) :
    fresh (fun z => score z.2) (collect p rev) = fresh score p := by
  induction p generalizing rev with
  | done => rfl
  | query _ _ ih => simp only [collect, fresh, ih]

variable [DecidableEq K]

private def marked : Run K V O → Cache V → List K → Run K V (List K × O)
  | .done out, _, rev => .done (rev.reverse, out)
  | .query k next, c, rev => .query k fun x =>
    match lookup k c with
    | some _ => marked (next x) c rev
    | none => marked (next x) (⟨k, x⟩ :: c) (k :: rev)

private theorem marked_supported {allow : K → Prop} (p : Run K V O) (h : Supported allow p)
    (c : Cache V) (rev : List K) : Supported allow (marked p c rev) := by
  induction p generalizing c rev with
  | done => trivial
  | query k next ih =>
    rw [marked, Supported]
    refine ⟨h.1, fun x => ?_⟩
    split <;> exact ih x (h.2 x) _ _

private theorem memo_marked (p : Run K V O) (c : Cache V) (rev : List K) :
    memo (marked p c rev) c = collect (memo p c) rev := by
  induction p generalizing c rev with
  | done => rfl
  | query k next ih =>
    rw [marked, memo, memo]
    cases hit : lookup k c with
    | some x => exact ih x c rev
    | none =>
      rw [collect]
      exact congrArg (Run.query k) (funext fun x => ih x _ _)

theorem memo_sublist (p : Run K V O) (c : Cache V) (seed : Table V) (valid : Valid seed c) :
    List.Sublist ((memo p c).queries seed) (p.queries seed) := by
  induction p generalizing c with
  | done => exact .slnil
  | query k next ih =>
    rw [memo, Adaptive.Run.queries]
    cases hit : lookup k c with
    | none =>
      apply List.Sublist.cons_cons
      apply ih
      intro j x hx
      by_cases he : k = j
      · subst j
        simpa [lookup] using (congrArg id hx.symm)
      · exact valid _ _ (by simpa [lookup, he] using hx)
    | some x =>
      have eq := valid k x hit
      subst x
      exact .cons _ (ih _ _ valid)

variable [Fintype Ω] [Nonempty Ω] [∀ k, Fintype (V k)] [∀ k, Nonempty (V k)]

theorem fresh_draws (draw : Ω → Table V) (score : List K × O → ℝ)
    {allow : K → Prop} (law : ∀ k, allow k → Refreshable draw k)
    (p : Run K V O) (h : Supported allow p) :
    fresh score (collect (memo p []) []) =
      𝔼 ω, score ((memo p []).queries (draw ω), (memo p []).run (draw ω)) := by
  have exactLaw := fresh_memo draw score law _ (marked_supported p h [] [])
  rw [memo_marked] at exactLaw
  simpa only [collect_run, List.reverse_nil, List.nil_append] using exactLaw

end ProtogaLattice.Akita.Fresh24.Auxiliary

#audit_axioms ProtogaLattice.Akita.Fresh24.Auxiliary.fresh_draws
