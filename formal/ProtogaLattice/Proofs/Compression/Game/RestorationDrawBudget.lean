import ProtogaLattice.Spec.Compression.Game.Restoration
import Mathlib.Logic.Relation
import Mathlib.Order.WellFounded

/-! # Minimum oracle queries for an accepted restoration path

SuperNeo's state-restoration game logs a draw as a parent/child edge.
The edges along one path are distinct because the child relation is well-founded.
-/

namespace ProtogaLattice.Compression.Game

variable {α β : Type}

def MinDraws : Game α → ℕ → (α → Prop) → Prop
  | .pure a, n, P => P a → n = 0
  | @Game.draw _ C _ _ _ next, n, P => ∀ c : C, MinDraws (next c) (n-1) P
  | @Game.recv _ M _ next, n, P => ∀ m : M, MinDraws (next m) n P

theorem MinDraws.zero (g : Game α) (P : α → Prop) : MinDraws g 0 P := by
  induction g with
  | pure => exact fun _ => rfl
  | draw _ _ _ ih => exact ih
  | recv _ _ ih => exact ih

theorem MinDraws.mono {g : Game α} {n m : ℕ} {P : α → Prop} (h : MinDraws g n P)
    (le : m ≤ n) : MinDraws g m P := by
  induction g generalizing n m with
  | pure a => exact fun yes => Nat.le_zero.mp ((h yes) ▸ le)
  | draw C bad next ih => exact fun c => ih c (h c) (Nat.sub_le_sub_right le 1)
  | recv M next ih => exact fun v => ih v (h v) le

theorem MinDraws.of_imp {g : Game α} {n : ℕ} {P Q : α → Prop} (h : MinDraws g n P)
    (imp : ∀ a, Q a → P a) : MinDraws g n Q := by
  induction g generalizing n with
  | pure a => exact fun yes => h (imp a yes)
  | draw C bad next ih => exact fun c => ih c (h c)
  | recv M next ih => exact fun v => ih v (h v)

theorem MinDraws.of_ends {g : Game α} {P : α → Prop} (none : g.Ends (fun a => ¬P a))
    (n : ℕ) : MinDraws g n P := by
  induction g generalizing n with
  | pure a => exact fun yes => False.elim (none yes)
  | draw C bad next ih => exact fun c => ih c (none c) _
  | recv M next ih => exact fun v => ih v (none v) _

theorem MinDraws.bind {g : Game α} {f : α → Game β} {n m : ℕ} {P : α → Prop} {Q : β → Prop}
    (first : MinDraws g n P) (reject : g.Ends (fun a => ¬P a → (f a).Ends (fun b => ¬Q b)))
    (rest : ∀ a, P a → MinDraws (f a) m Q) : MinDraws (g.bind f) (n+m) Q := by
  induction g generalizing n with
  | pure a =>
    by_cases yes : P a
    · simpa only [Game.bind,first yes,Nat.zero_add] using rest a yes
    · exact of_ends (reject yes) _
  | draw C bad next ih => exact fun c => (ih c (first c) (reject c)).mono (by omega)
  | recv M next ih => exact fun v => ih v (first v) (reject v)

namespace RestorationPath

inductive Child : Game α → Game α → Prop
  | draw {C : Type} [Fintype C] [Nonempty C] (bad : Finset C) (next : C → Game α) (c : C) :
    Child (next c) (.draw C bad next)
  | recv {M : Type} [Nonempty M] (next : M → Game α) (v : M) :
    Child (next v) (.recv M next)

theorem child_wf : WellFounded (Child (α := α)) := by
  constructor
  intro g
  induction g with
  | pure a => exact Acc.intro _ fun _ h => nomatch h
  | draw C bad next ih =>
    constructor
    intro _ h
    cases h with | draw _ _ c => exact ih c
  | recv M next ih =>
    constructor
    intro _ h
    cases h with | recv _ v => exact ih v

def edges : (g : Game α) → Pos g → Log α
  | .pure _, _ => []
  | @Game.draw _ _ _ _ _ _, none => []
  | g@(@Game.draw _ _ _ _ _ next), some ⟨c,p⟩ => (g,next c) :: edges (next c) p
  | @Game.recv _ _ _ _, none => []
  | @Game.recv _ _ _ next, some ⟨m,p⟩ => edges (next m) p

theorem descendant (g : Game α) (p : Pos g) {e : Game α × Game α} (member : e ∈ edges g p) :
    Relation.ReflTransGen Child e.1 g := by
  induction g with
  | pure a => cases member
  | draw C bad next ih =>
    match p with
    | none => cases member
    | some ⟨c,rest⟩ =>
      rcases List.mem_cons.mp member with rfl | old
      · exact .refl
      · exact (ih c rest old).tail (.draw bad next c)
  | recv M next ih =>
    match p with
    | none => cases member
    | some ⟨v,rest⟩ => exact (ih v rest member).tail (.recv next v)

theorem nodup (g : Game α) (p : Pos g) : (edges g p).Nodup := by
  induction g with
  | pure => exact .nil
  | draw C bad next ih =>
    match p with
    | none => exact .nil
    | some ⟨c,rest⟩ =>
      apply List.nodup_cons.mpr
      refine ⟨fun member => ?_, ih c rest⟩
      have cycle := Relation.TransGen.tail' (descendant (next c) rest member) (.draw bad next c)
      exact child_wf.transGen.irrefl.irrefl _ cycle
  | recv M next ih =>
    match p with
    | none => exact .nil
    | some ⟨v,rest⟩ => exact ih v rest

theorem logged (g : Game α) (p : Pos g) (log : Log α) {a : α} (walked : walk log g p = some a)
    {P : α → Prop} {n : ℕ} (minimum : MinDraws g n P) (yes : P a) :
    n ≤ (edges g p).length ∧ edges g p ⊆ log := by
  induction g generalizing n with
  | pure b =>
    have equal : b = a := Option.some.inj walked
    exact ⟨(minimum (equal ▸ yes)) ▸ Nat.le_refl _,List.nil_subset _⟩
  | draw C bad next ih =>
    match p with
    | none => cases walked
    | some ⟨c,rest⟩ =>
      simp only [walk] at walked
      split_ifs at walked with member
      obtain ⟨many,sub⟩ := ih c rest walked (minimum c)
      refine ⟨?_,List.cons_subset.mpr ⟨member,sub⟩⟩
      simp only [edges,List.length_cons]
      omega
  | recv M next ih =>
    match p with
    | none => cases walked
    | some ⟨v,rest⟩ => exact ih v rest walked (minimum v)

end RestorationPath

/-- **A counted path ends where the game ends.** If every end of the game has `P`, so does the
result of any path that the log counts. -/
theorem walk_ends {P : α → Prop} {log : Log α} (g : Game α) :
    ∀ (p : Pos g) (a : α), g.Ends P → walk log g p = some a → P a := by
  induction g with
  | pure b =>
      intro p a ends equal
      simp only [walk, Option.some.injEq] at equal
      exact equal ▸ ends
  | draw C bad next ih =>
      intro p a ends equal
      match p with
      | none => simp [walk] at equal
      | some ⟨c, p⟩ =>
          simp only [walk] at equal
          split_ifs at equal with logged
          exact ih c p a (ends c) equal
  | recv M next ih =>
      intro p a ends equal
      match p with
      | none => simp [walk] at equal
      | some ⟨m, p⟩ => exact ih m p a (ends m) equal

theorem MinDraws.walk_le {g : Game α} {n : ℕ} {P : α → Prop} (minimum : MinDraws g n P)
    (log : Log α) (p : Pos g) {a : α} (walked : walk log g p = some a) (yes : P a) : n ≤ log.length := by
  obtain ⟨many,sub⟩ := RestorationPath.logged g p log walked minimum yes
  exact many.trans ((RestorationPath.nodup g p).length_le_of_subset sub)

theorem restore_ends_of_lt (g : Game α) (event : α → Prop) (n queries : ℕ) (minimum : MinDraws g n event)
    (log : Log α) (short : queries+log.length<n) :
    (restore g queries log).Ends (fun r => ¬∃ x, r=some x ∧ event x) := by
  induction queries generalizing log with
  | zero =>
    intro p witness
    obtain ⟨a,walked,yes⟩ := witness
    have bound := minimum.walk_le log p walked yes
    omega
  | succ q ih =>
    intro p
    change (answer (restore g q) log (Pos.node g p)).Ends _
    generalize Pos.node g p = node
    cases node with
    | pure => exact ih log (by omega)
    | recv => exact ih log (by omega)
    | draw C bad next => exact fun c => ih _ (by simp only [List.length_cons]; omega)

theorem Ends.prob_zero {g : Game α} {P : α → Prop} (h : g.Ends (fun a => ¬ P a)) (s : Strategy α) :
    prob s g P = 0 := by
  induction g with
  | pure a => simp only [prob,ite_eq_right h]
  | draw C bad next ih => simp only [prob,fun c => ih c (h c),Fintype.expect_const]
  | recv M next ih => exact ih _ (h _)

theorem restore_zero_of_lt (g : Game α) (s : Strategy (Option α)) (event : α → Prop) (n queries : ℕ)
    (minimum : MinDraws g n event) (short : queries < n) :
    prob s (restore g queries []) (fun r => ∃ x, r=some x ∧ event x) = 0 :=
  (restore_ends_of_lt g event n queries minimum [] (by simpa using short)).prob_zero s

end ProtogaLattice.Compression.Game
