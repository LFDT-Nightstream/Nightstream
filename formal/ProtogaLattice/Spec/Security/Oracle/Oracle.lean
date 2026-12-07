import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Group.Action.Defs
import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Finset.Card
import Mathlib.Tactic.Ring

/-!
# Adaptive oracle computations and the random oracle's escape bound

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, item 4. Adapted from
Ironwood's `Zcash/Common/Oracle/OracleComp.lean` (Zcash Protocol Developers, MIT or Apache-2.0;
`NOTICE`), with its measure-theoretic bounds restated as counts, as `Proofs.Security.Oracle.Collision` counts coins: the
random oracle is a uniform table `O : T → F` over finite `T` and `F`, and a probability is a number
of tables divided by `|F|^{|T|}`.

* `OracleComp T F α`: an adaptive computation with one oracle `T → F`, a result or a query whose
  continuation receives the answer. `run` answers from a table, and `QueryBound A Q` says every
  path asks at most `Q` queries. `bind` sequences two computations (the `Monad` instance) and
  `ask t` is one query; `run` is compatible with both (`run_bind`, `run_ask`). `mapQuery f`
  asks each query `t` as `f t`. `Ensures P A` says every path's result satisfies `P`, so that
  `QueryBound.bind` can bound a sequence by what its first part ensures. `runCount` also counts the
  queries on one table's path, at most any bound (`runCount_le`).
* `Escapes esc A O`: some query `t` of the run on `O` gets an answer in `esc t O`, a set that may
  depend on the table but not on its value at `t` itself (blind).
* `card_escapes_le`: if every escape set has at most `b` of the `|F|` answers, a `Q`-query
  computation escapes on at most a `Q b/|F|` fraction of the tables. This is the bound behind
  round-by-round soundness of Fiat–Shamir: each query is a fresh chance to land in a bad set.
  The proof is Ironwood's: answer repeated queries from a cache (`dedup`), then peel the first
  query, whose answer is uniform and independent of everything blind at it.
-/

namespace ProtogaLattice.RoK

open Finset

/-- An adaptive computation with one oracle `T → F`: either a result, or a query whose
continuation receives the answer. -/
inductive OracleComp (T F α : Type*) where
  | pure (a : α)
  | query (t : T) (k : F → OracleComp T F α)

namespace OracleComp

universe u

variable {T F α β : Type*}

/-- Run against the oracle table `O`, answering each query by lookup. -/
def run : OracleComp T F α → (T → F) → α
  | .pure a, _ => a
  | .query t k, O => (k (O t)).run O

/-- Every path asks at most `Q` queries. -/
inductive QueryBound : OracleComp T F α → ℕ → Prop
  | pure (a : α) (Q : ℕ) : QueryBound (.pure a) Q
  | query {t : T} {k : F → OracleComp T F α} {Q : ℕ}
      (h : ∀ u, QueryBound (k u) Q) : QueryBound (.query t k) (Q + 1)

theorem QueryBound.mono {A : OracleComp T F α} {Q Q' : ℕ} (h : QueryBound A Q) (hle : Q ≤ Q') :
    QueryBound A Q' := by
  induction h generalizing Q' with
  | pure a _ => exact .pure a Q'
  | query _ ih =>
    obtain ⟨Q'', rfl⟩ : ∃ Q'', Q' = Q'' + 1 := ⟨Q' - 1, by omega⟩
    exact .query fun u => ih u (by omega)

/-- Run `A`, then `f` on its result. -/
def bind : OracleComp T F α → (α → OracleComp T F β) → OracleComp T F β
  | .pure a, f => f a
  | .query t k, f => .query t fun u => (k u).bind f

instance : Monad (OracleComp T F) where
  pure := .pure
  bind := bind

/-- One query, its answer the result. -/
def ask (t : T) : OracleComp T F F :=
  .query t .pure

@[simp] theorem bind_eq {α β : Type u} (A : OracleComp T F α) (f : α → OracleComp T F β) :
    A >>= f = A.bind f :=
  rfl

@[simp] theorem pure_eq {α : Type u} (a : α) : (pure a : OracleComp T F α) = .pure a :=
  rfl

@[simp] theorem run_pure' (a : α) (O : T → F) : (OracleComp.pure a : OracleComp T F α).run O = a :=
  rfl

@[simp] theorem run_bind (A : OracleComp T F α) (f : α → OracleComp T F β) (O : T → F) :
    (A.bind f).run O = (f (A.run O)).run O := by
  induction A with
  | pure a => rfl
  | query t k ih => exact ih (O t)

@[simp] theorem run_map {α β : Type u} (f : α → β) (A : OracleComp T F α) (O : T → F) :
    (f <$> A).run O = f (A.run O) :=
  run_bind A _ O

@[simp] theorem run_ask (t : T) (O : T → F) : (ask t).run O = O t :=
  rfl

theorem run_foldlM {β γ : Type u} (f : β → γ → OracleComp T F β) (b : β) (xs : List γ)
    (O : T → F) : (xs.foldlM f b).run O = xs.foldl (fun b x => (f b x).run O) b := by
  induction xs generalizing b with
  | nil => rfl
  | cons x xs ih => simp [List.foldlM_cons, ih]

/-- The computation with each query `t` asked as `f t`. -/
def mapQuery {T' : Type*} (f : T → T') : OracleComp T F α → OracleComp T' F α
  | .pure a => .pure a
  | .query t k => .query (f t) fun u => (k u).mapQuery f

@[simp] theorem run_mapQuery {T' : Type*} (f : T → T') (A : OracleComp T F α) (O : T' → F) :
    (A.mapQuery f).run O = A.run (O ∘ f) := by
  induction A with
  | pure a => rfl
  | query t k ih => exact ih (O (f t))

/-- Every path's result satisfies `P`. -/
inductive Ensures (P : α → Prop) : OracleComp T F α → Prop
  | pure {a : α} (h : P a) : Ensures P (.pure a)
  | query {t : T} {k : F → OracleComp T F α} (h : ∀ u, Ensures P (k u)) : Ensures P (.query t k)

theorem Ensures.of_forall {P : α → Prop} (h : ∀ a, P a) (A : OracleComp T F α) : A.Ensures P := by
  induction A with
  | pure a => exact .pure (h a)
  | query t k ih => exact .query ih

theorem Ensures.mono {P R : α → Prop} {A : OracleComp T F α} (h : A.Ensures P)
    (hPR : ∀ a, P a → R a) : A.Ensures R := by
  induction h with
  | pure h => exact .pure (hPR _ h)
  | query _ ih => exact .query ih

theorem Ensures.bind {P : α → Prop} {R : β → Prop} {A : OracleComp T F α}
    {f : α → OracleComp T F β} (hA : A.Ensures P) (hf : ∀ a, P a → (f a).Ensures R) :
    (A.bind f).Ensures R := by
  induction hA with
  | pure h => exact hf _ h
  | query _ ih => exact .query fun u => ih u

theorem Ensures.map {α β : Type u} {R : β → Prop} {A : OracleComp T F α} {f : α → β}
    (hA : A.Ensures (R ∘ f)) : (f <$> A).Ensures R :=
  hA.bind fun _ h => .pure h

theorem Ensures.ask {P : F → Prop} (t : T) (h : ∀ u, P u) : (ask t : OracleComp T F F).Ensures P :=
  .query fun u => .pure (h u)

/-- A sequence asks at most the queries of its first part plus a bound for the second part that
holds on every result of the first. -/
theorem QueryBound.bind {P : α → Prop} {A : OracleComp T F α} {f : α → OracleComp T F β}
    {Q Q' : ℕ} (hA : A.QueryBound Q) (hP : A.Ensures P) (hf : ∀ a, P a → (f a).QueryBound Q') :
    (A.bind f).QueryBound (Q + Q') := by
  induction hA with
  | pure a Q =>
    cases hP with
    | pure h => exact (hf a h).mono (Nat.le_add_left _ _)
  | query _ ih =>
    cases hP with
    | query h => rw [Nat.add_right_comm]; exact .query fun u => ih u (h u)

theorem QueryBound.map {α β : Type u} {A : OracleComp T F α} {f : α → β} {Q : ℕ}
    (hA : A.QueryBound Q) : (f <$> A).QueryBound Q :=
  hA.bind (Ensures.of_forall (fun _ => trivial) A) fun a _ => .pure (f a) 0

theorem QueryBound.ask (t : T) : (ask t : OracleComp T F F).QueryBound 1 :=
  .query fun u => .pure u 0

/-- The result on the table `O`, and the number of queries on its path. -/
def runCount : OracleComp T F α → (T → F) → α × ℕ
  | .pure a, _ => (a, 0)
  | .query t k, O => ((k (O t)).runCount O).map id (· + 1)

theorem runCount_le {A : OracleComp T F α} {Q : ℕ} (h : A.QueryBound Q) (O : T → F) :
    (A.runCount O).2 ≤ Q := by
  induction h with
  | pure a Q => exact Nat.zero_le Q
  | @query t k Q _ ih => exact Nat.succ_le_succ (ih (O t))

/-- Some query's answer on the run lies in that query's escape set. -/
def Escapes (esc : T → (T → F) → Finset F) : OracleComp T F α → (T → F) → Prop
  | .pure _, _ => False
  | .query t k, O => O t ∈ esc t O ∨ (k (O t)).Escapes esc O

/-- Escapes are decidable when membership in the escape sets is. -/
instance decEscapes [DecidableEq F] (esc : T → (T → F) → Finset F) :
    (A : OracleComp T F α) → (O : T → F) → Decidable (A.Escapes esc O)
  | .pure _, _ => isFalse id
  | .query t k, O =>
    haveI := decEscapes esc (k (O t)) O
    inferInstanceAs (Decidable (O t ∈ esc t O ∨ (k (O t)).Escapes esc O))

/-! ## Repeated queries -/

variable [DecidableEq T]

/-- The computation makes no query to a point of the cache `c` or twice on a path. -/
inductive AvoidsCache : List (T × F) → OracleComp T F α → Prop
  | pure (c : List (T × F)) (a : α) : AvoidsCache c (.pure a)
  | query {c : List (T × F)} {t : T} {k : F → OracleComp T F α}
      (ht : t ∉ c.map Prod.fst) (h : ∀ u, AvoidsCache ((t, u) :: c) (k u)) :
      AvoidsCache c (.query t k)

/-- Answer the queries already in the cache `c` from it, and ask each other point once. -/
def dedup (c : List (T × F)) : OracleComp T F α → OracleComp T F α
  | .pure a => .pure a
  | .query t k =>
    match c.find? fun p => p.1 = t with
    | some p => dedup c (k p.2)
    | none => .query t fun u => dedup ((t, u) :: c) (k u)

theorem dedup_avoidsCache (c : List (T × F)) (A : OracleComp T F α) : AvoidsCache c (dedup c A) := by
  induction A generalizing c with
  | pure a => exact .pure c a
  | query t k ih =>
    rw [dedup]
    cases hfind : c.find? (fun p => p.1 = t) with
    | some p => exact ih p.2 c
    | none =>
      refine .query (fun hmem => ?_) fun u => ih u ((t, u) :: c)
      obtain ⟨p, hp, hpt⟩ := List.mem_map.mp hmem
      have := List.find?_eq_none.mp hfind p hp
      simp [hpt] at this

theorem dedup_queryBound {A : OracleComp T F α} {Q : ℕ} (h : A.QueryBound Q)
    (c : List (T × F)) : (dedup c A).QueryBound Q := by
  induction h generalizing c with
  | pure a Q => exact .pure a Q
  | @query t k Q _ ih =>
    rw [dedup]
    cases c.find? (fun p => p.1 = t) with
    | some p => exact (ih p.2 c).mono (Nat.le_succ Q)
    | none => exact .query fun u => ih u ((t, u) :: c)

/-- Deduplicating keeps every escape, when the cache agrees with the table and holds no escaping
answer. -/
theorem escapes_dedup (esc : T → (T → F) → Finset F) {A : OracleComp T F α} {O : T → F}
    {c : List (T × F)} (hcon : ∀ p ∈ c, O p.1 = p.2) (hesc : ∀ p ∈ c, O p.1 ∉ esc p.1 O)
    (h : A.Escapes esc O) : (dedup c A).Escapes esc O := by
  induction A generalizing c with
  | pure a => exact h
  | query t k ih =>
    rw [dedup]
    cases hfind : c.find? (fun p => p.1 = t) with
    | some p =>
      have hpt : p.1 = t := by simpa using List.find?_some hfind
      have hpmem := List.mem_of_find?_eq_some hfind
      subst hpt
      have hval : O p.1 = p.2 := hcon p hpmem
      rcases h with h | h
      · exact absurd h (hesc p hpmem)
      · show (dedup c (k p.2)).Escapes esc O
        rw [← hval]
        exact ih (O p.1) hcon hesc h
    | none =>
      by_cases hOt : O t ∈ esc t O
      · exact Or.inl hOt
      · rcases h with h | h
        · exact absurd h hOt
        · refine Or.inr (ih (O t) (fun p hp => ?_) (fun p hp => ?_) h)
          · rcases List.mem_cons.mp hp with rfl | hp
            · rfl
            · exact hcon p hp
          · rcases List.mem_cons.mp hp with rfl | hp
            · exact hOt
            · exact hesc p hp

end OracleComp

/-! ## Overridden tables -/

section Updates

variable {T F : Type*} [DecidableEq T]

/-- The table `O` with the point-value overrides `σ`, later entries winning. -/
def applyUpdates (σ : List (T × F)) (O : T → F) : T → F :=
  σ.foldl (fun g p => Function.update g p.1 p.2) O

theorem applyUpdates_cons (p : T × F) (σ : List (T × F)) (O : T → F) :
    applyUpdates (p :: σ) O = applyUpdates σ (Function.update O p.1 p.2) := rfl

theorem applyUpdates_apply_not_mem {σ : List (T × F)} {t : T} (h : t ∉ σ.map Prod.fst)
    (O : T → F) : applyUpdates σ O t = O t := by
  induction σ generalizing O with
  | nil => rfl
  | cons p σ ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at h
    rw [applyUpdates_cons, ih h.2, Function.update_of_ne h.1]

theorem applyUpdates_update_not_mem {σ : List (T × F)} {t : T} (h : t ∉ σ.map Prod.fst)
    (O : T → F) (v : F) :
    applyUpdates σ (Function.update O t v) = Function.update (applyUpdates σ O) t v := by
  induction σ generalizing O with
  | nil => rfl
  | cons p σ ih =>
    simp only [List.map_cons, List.mem_cons, not_or] at h
    rw [applyUpdates_cons, applyUpdates_cons, Function.update_comm h.1, ih h.2]

end Updates

/-! ## Counting tables -/

section Count

variable {T F : Type*} [Fintype T] [DecidableEq T] [Fintype F] [DecidableEq F]

/-- A predicate blind at `t` holds on as many tables with `O t = u` as with `O t = u'`: change the
value at `t`. -/
theorem card_filter_eq_blind (t : T) {P : (T → F) → Prop} [DecidablePred P]
    (hP : ∀ O v, P (Function.update O t v) ↔ P O) (u u' : F) :
    #{O : T → F | O t = u ∧ P O} = #{O : T → F | O t = u' ∧ P O} :=
  card_nbij' (fun O => Function.update O t u') (fun O => Function.update O t u)
    (fun O hO => by
      simp only [coe_filter, Set.mem_ofPred_eq, mem_univ, true_and] at hO ⊢
      exact ⟨Function.update_self _ _ _, (hP O u').mpr hO.2⟩)
    (fun O hO => by
      simp only [coe_filter, Set.mem_ofPred_eq, mem_univ, true_and] at hO ⊢
      exact ⟨Function.update_self _ _ _, (hP O u).mpr hO.2⟩)
    (fun O hO => by
      simp only [coe_filter, Set.mem_ofPred_eq, mem_univ, true_and] at hO
      beta_reduce
      rw [Function.update_idem, ← hO.1, Function.update_eq_self])
    (fun O hO => by
      simp only [coe_filter, Set.mem_ofPred_eq, mem_univ, true_and] at hO
      beta_reduce
      rw [Function.update_idem, ← hO.1, Function.update_eq_self])

/-- A predicate blind at `t` holds with the answer `u` at `t` on a `1/|F|` share of its tables. -/
theorem card_filter_point_mul (t : T) {P : (T → F) → Prop} [DecidablePred P]
    (hP : ∀ O v, P (Function.update O t v) ↔ P O) (u : F) :
    #{O : T → F | O t = u ∧ P O} * Fintype.card F = #{O : T → F | P O} := by
  have hsplit : #{O : T → F | P O} = ∑ u' : F, #{O : T → F | O t = u' ∧ P O} := by
    rw [card_eq_sum_card_fiberwise (f := fun O : T → F => O t) (t := univ) fun _ _ => mem_univ _]
    refine sum_congr rfl fun u' _ => ?_
    rw [filter_filter]
    congr 1
    ext O
    simp only [mem_filter, mem_univ, true_and]
    exact and_comm
  rw [hsplit, sum_congr rfl fun u' _ => card_filter_eq_blind t hP u' u, sum_const, card_univ,
    smul_eq_mul, mul_comm]

/-- An answer at `t` lands in a set blind at `t` with at most `b` elements on at most a `b/|F|`
fraction of the tables. -/
theorem card_filter_mem_blind_le (t : T) (f : (T → F) → Finset F)
    (hf : ∀ O v, f (Function.update O t v) = f O) {b : ℕ} (hb : ∀ O, (f O).card ≤ b) :
    #{O : T → F | O t ∈ f O} * Fintype.card F ≤ b * Fintype.card (T → F) := by
  have hfib : ∀ v : F, #{O : T → F | O t = v ∧ v ∈ f O} * Fintype.card F =
      #{O : T → F | v ∈ f O} := fun v =>
    card_filter_point_mul t (P := fun O => v ∈ f O) (fun O w => by rw [hf]) v
  have hS : #{O : T → F | O t ∈ f O} = ∑ v : F, #{O : T → F | O t = v ∧ v ∈ f O} := by
    rw [card_eq_sum_card_fiberwise (f := fun O : T → F => O t) (t := univ) fun _ _ => mem_univ _]
    refine sum_congr rfl fun v _ => ?_
    rw [filter_filter]
    congr 1
    ext O
    simp only [mem_filter, mem_univ, true_and]
    constructor
    · rintro ⟨h1, h2⟩; exact ⟨h2, h2 ▸ h1⟩
    · rintro ⟨h1, h2⟩; exact ⟨h1 ▸ h2, h1⟩
  calc #{O : T → F | O t ∈ f O} * Fintype.card F
      = ∑ v : F, #{O : T → F | v ∈ f O} := by rw [hS, sum_mul]; exact sum_congr rfl fun v _ => hfib v
    _ = ∑ O : T → F, (f O).card := by
        simp only [card_filter]
        rw [sum_comm]
        exact sum_congr rfl fun O _ => by rw [sum_boole, Nat.cast_id]; simp
    _ ≤ ∑ _O : T → F, b := sum_le_sum fun O _ => hb O
    _ = b * Fintype.card (T → F) := by rw [sum_const, card_univ, smul_eq_mul, mul_comm]

end Count

/-! ## The escape bound -/

section Escape

variable {T F α : Type*} [Fintype T] [DecidableEq T] [Fintype F] [DecidableEq F]

open Classical in
/-- The escape bound for a computation that avoids its cache `σ`: on the tables overridden by `σ`,
a `Q`-query computation escapes on at most a `Q b/|F|` fraction, when every escape set is blind at
its point and has at most `b` elements. -/
theorem card_escapes_le_of_avoids (esc : T → (T → F) → Finset F)
    (hblind : ∀ t O v, esc t (Function.update O t v) = esc t O) {b : ℕ}
    (hb : ∀ t O, (esc t O).card ≤ b) {A : OracleComp T F α} {Q : ℕ} (hQ : A.QueryBound Q)
    {σ : List (T × F)} (hσ : OracleComp.AvoidsCache σ A) :
    #{O : T → F | A.Escapes esc (applyUpdates σ O)} * Fintype.card F ≤
      Q * b * Fintype.card (T → F) := by
  induction hQ generalizing σ with
  | pure a Q =>
    have h0 : (univ.filter fun O : T → F =>
        (OracleComp.pure a : OracleComp T F α).Escapes esc (applyUpdates σ O)) = ∅ :=
      filter_eq_empty_iff.mpr fun _ _ h => h
    rw [h0, card_empty, zero_mul]
    exact Nat.zero_le _
  | @query t k Q _ ih =>
    cases hσ with
    | query ht hk =>
    have happ : ∀ O : T → F, applyUpdates σ O t = O t := applyUpdates_apply_not_mem ht
    -- The first query's answer, then the continuation on each answer.
    have hsub : #{O : T → F | (OracleComp.query t k).Escapes esc (applyUpdates σ O)} ≤
        #{O : T → F | O t ∈ esc t (applyUpdates σ O)} +
          ∑ u : F, #{O : T → F | O t = u ∧
            (k u).Escapes esc (applyUpdates ((t, u) :: σ) O)} := by
      have hcover :
          (univ.filter fun O : T → F => (OracleComp.query t k).Escapes esc (applyUpdates σ O)) ⊆
            (univ.filter fun O : T → F => O t ∈ esc t (applyUpdates σ O)) ∪
              univ.biUnion fun u : F => univ.filter fun O : T → F => O t = u ∧
                (k u).Escapes esc (applyUpdates ((t, u) :: σ) O) := by
        intro O hO
        have hO' := (mem_filter.mp hO).2
        simp only [OracleComp.Escapes, happ O] at hO'
        simp only [mem_union, mem_filter, mem_univ, true_and, mem_biUnion]
        rcases hO' with h | h
        · exact Or.inl h
        · refine Or.inr ⟨O t, rfl, ?_⟩
          rwa [applyUpdates_cons, Function.update_eq_self]
      refine (card_le_card hcover).trans ((card_union_le _ _).trans (Nat.add_le_add_left ?_ _))
      exact card_biUnion_le
    have hfirst : #{O : T → F | O t ∈ esc t (applyUpdates σ O)} * Fintype.card F ≤
        b * Fintype.card (T → F) :=
      card_filter_mem_blind_le t (fun O => esc t (applyUpdates σ O))
        (fun O v => by rw [applyUpdates_update_not_mem ht, hblind]) fun O => hb t _
    have hrest : ∀ u : F, #{O : T → F | O t = u ∧
        (k u).Escapes esc (applyUpdates ((t, u) :: σ) O)} * Fintype.card F * Fintype.card F ≤
          Q * b * Fintype.card (T → F) := fun u => by
      rw [card_filter_point_mul t (P := fun O => (k u).Escapes esc (applyUpdates ((t, u) :: σ) O))
        (fun O v => by rw [applyUpdates_cons, applyUpdates_cons, Function.update_idem]) u]
      exact ih u (hk u)
    rcases Nat.eq_zero_or_pos (Fintype.card F) with hF0 | hF
    · rw [hF0, mul_zero]
      exact Nat.zero_le _
    have hsum : (∑ u : F, #{O : T → F | O t = u ∧
        (k u).Escapes esc (applyUpdates ((t, u) :: σ) O)}) * Fintype.card F ≤
          Q * b * Fintype.card (T → F) := by
      refine Nat.le_of_mul_le_mul_right ?_ hF
      calc (∑ u : F, #{O : T → F | O t = u ∧
            (k u).Escapes esc (applyUpdates ((t, u) :: σ) O)}) * Fintype.card F * Fintype.card F
          = ∑ u : F, #{O : T → F | O t = u ∧
              (k u).Escapes esc (applyUpdates ((t, u) :: σ) O)} * Fintype.card F *
                Fintype.card F := by rw [sum_mul, sum_mul]
        _ ≤ ∑ _u : F, Q * b * Fintype.card (T → F) := sum_le_sum fun u _ => hrest u
        _ = Q * b * Fintype.card (T → F) * Fintype.card F := by
            rw [sum_const, card_univ, smul_eq_mul, mul_comm]
    calc #{O : T → F | (OracleComp.query t k).Escapes esc (applyUpdates σ O)} * Fintype.card F
        ≤ (#{O : T → F | O t ∈ esc t (applyUpdates σ O)} +
            ∑ u : F, #{O : T → F | O t = u ∧
              (k u).Escapes esc (applyUpdates ((t, u) :: σ) O)}) * Fintype.card F :=
          Nat.mul_le_mul_right _ hsub
      _ ≤ b * Fintype.card (T → F) + Q * b * Fintype.card (T → F) := by
          rw [add_mul]
          exact Nat.add_le_add hfirst hsum
      _ = (Q + 1) * b * Fintype.card (T → F) := by ring

open Classical in
/-- **The escape bound** (adapted from Ironwood's `escapesDuringC_measure_le'`). If every escape
set is blind at its point and has at most `b` of the `|F|` answers, a computation making at most
`Q` queries escapes on at most a `Q b/|F|` fraction of the oracle tables:
`#{O | A escapes on O} · |F| ≤ Q · b · |F|^{|T|}`. -/
theorem card_escapes_le (esc : T → (T → F) → Finset F)
    (hblind : ∀ t O v, esc t (Function.update O t v) = esc t O) {b : ℕ}
    (hb : ∀ t O, (esc t O).card ≤ b) {A : OracleComp T F α} {Q : ℕ} (hQ : A.QueryBound Q) :
    #{O : T → F | A.Escapes esc O} * Fintype.card F ≤ Q * b * Fintype.card (T → F) := by
  have hsub : #{O : T → F | A.Escapes esc O} ≤
      #{O : T → F | (OracleComp.dedup [] A).Escapes esc (applyUpdates [] O)} :=
    card_le_card fun O hO => by
      simp only [mem_filter, mem_univ, true_and] at hO ⊢
      exact OracleComp.escapes_dedup esc (by simp) (by simp) hO
  exact (Nat.mul_le_mul_right _ hsub).trans (card_escapes_le_of_avoids esc hblind hb
    (OracleComp.dedup_queryBound hQ []) (OracleComp.dedup_avoidsCache [] A))

end Escape

end ProtogaLattice.RoK
