import ProtogaLattice.Proofs.Transcript.Duplex.PermutationVisits

/-!
# Replaying a two-way permutation run to the first query of a selected input
-/

namespace ProtogaLattice.RoK.SelectedCheckpoint

open Equiv PermQuery PermutationCheckpoint

variable {S α : Type*} [DecidableEq S]
abbrev Program (S α : Type*) := OracleComp (PermQuery S) S α

structure Site (S α : Type*) where
  before : History S
  next : S → Program S α

inductive Result (S α : Type*)
  | found (site : Site S α)
  | previous
  | inverse
  | absent

def locate (x : S) : Program S α → History S → Program S (Result S α)
  | .pure _,_ => .pure .absent
  | .query (.inl y) next,h =>
      if y=x then .pure (.found ⟨h,next⟩)
      else .query (.inl y) fun u => locate x (next u) ((y,u)::h)
  | .query (.inr y) next,h =>
      .query (.inr y) fun u => if u=x then .pure .inverse else locate x (next u) ((u,y)::h)

def inspect (x : S) (a : Program S α) (h : History S) :=
  if x ∈ h.map Prod.fst then OracleComp.pure Result.previous else locate x a h

def replay (select : α → Option S) (a : Program S α) (h : History S) :=
  a.bind fun file => match select file with
    | some x => (inspect x a h).bind fun result => .pure (file,some (x,result))
    | none => .pure (file,none)

theorem locate_budget (x : S) (a : Program S α) (h : History S) (Q : ℕ) (bound : a.QueryBound Q) :
    (locate x a h).QueryBound Q := by
  induction bound generalizing h with
  | pure => exact .pure _ _
  | @query t next Q bound ih =>
    cases t with
    | inl y =>
      simp only [locate]
      split
      · exact .pure _ _
      · exact .query fun u => ih u _
    | inr y =>
      refine .query fun u => ?_
      split
      · exact .pure _ _
      · exact ih u _

theorem replay_budget (select : α → Option S) (a : Program S α) (h : History S) (Q : ℕ) (bound : a.QueryBound Q) :
    (replay select a h).QueryBound (Q+Q) := by
  unfold replay
  apply bound.bind (OracleComp.Ensures.of_forall (fun _ => trivial) a)
  intro file _
  cases key : select file with
  | none => exact .pure _ _
  | some x =>
    have inner : (inspect x a h).QueryBound Q := by unfold inspect; split; exact .pure _ _; exact locate_budget x a h Q bound
    change ((inspect x a h).bind _).QueryBound (Q+0)
    apply inner.bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro v _
    exact .pure _ 0

def BoundedSite (Q : ℕ) (x : S) : Result S α → Prop
  | .found site => (OracleComp.query (Sum.inl x : PermQuery S) site.next).QueryBound Q
  | _ => True

theorem locate_sites (x : S) (a : Program S α) (h : History S) (Q : ℕ) (bound : a.QueryBound Q) :
    (locate x a h).Ensures (BoundedSite Q x) := by
  induction bound generalizing h with
  | pure => exact .pure trivial
  | @query t next Q bound ih =>
    have later (u : S) (hist : History S) := (ih u hist).mono (R := BoundedSite (Q+1) x) (fun result ok => by
      cases result with
      | found site => exact OracleComp.QueryBound.mono ok (Nat.le_succ _)
      | _ => trivial)
    cases t with
    | inl y =>
      simp only [locate]
      split
      · rename_i same
        subst y
        exact .pure (.query bound)
      · exact .query fun u => later u _
    | inr y =>
      refine .query fun u => ?_
      split
      · exact .pure trivial
      · exact later u _

def BoundedSelection (Q : ℕ) : Option (S × Result S α) → Prop
  | some (x,site) => BoundedSite Q x site
  | none => True

theorem replay_sites (select : α → Option S) (a : Program S α) (h : History S) (Q : ℕ) (bound : a.QueryBound Q) :
    (replay select a h).Ensures (fun out => BoundedSelection Q out.2) := by
  unfold replay
  apply (OracleComp.Ensures.of_forall (fun _ => trivial) a).bind
  intro file _
  cases selected : select file with
  | none => exact .pure trivial
  | some x =>
    have safe : (inspect x a h).Ensures (BoundedSite Q x) := by
      unfold inspect
      split
      · exact .pure trivial
      · exact locate_sites x a h Q bound
    exact safe.bind fun result good => .pure good

theorem located (x : S) (a : Program S α) (h : History S) (p : Perm S) (agrees : Agrees p h)
    (fresh : x ∉ h.map Prod.fst) (s : Site S α) (found : (locate x a h).run (answer p) = .found s) :
    Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      ∀ q : Perm S, Agrees q s.before → a.run (answer q) = (s.next (q x)).run (answer q) ∧ Agrees q h := by
  induction a generalizing h with
  | pure => contradiction
  | query t next ih =>
    cases t with
    | inl y =>
      by_cases eqn : y=x
      · subst y
        simp [locate] at found
        subst s
        exact ⟨agrees,fresh,fun q old => ⟨rfl,old⟩⟩
      · simp only [locate,ite_eq_right eqn,OracleComp.run,answer] at found
        have old := (agrees_reveal_cons (t := Sum.inl y) (u := p y)).mpr ⟨agrees,rfl⟩
        obtain ⟨hp,free,same⟩ := ih (p y) _ old (by simp [Ne.symm eqn,fresh,reveal]) found
        refine ⟨hp,free,fun q ok => ?_⟩
        obtain ⟨res,prior⟩ := same q ok
        obtain ⟨hq,ans⟩ := (agrees_reveal_cons (t := Sum.inl y)).mp prior
        change (next (q y)).run (answer q) = _ ∧ Agrees q h
        exact ⟨(show q y = p y from ans) ▸ res,hq⟩
    | inr y =>
      simp only [locate,OracleComp.run,answer] at found
      by_cases neq : p.symm y=x
      · simp [neq] at found
      · simp [neq] at found
        have old := (agrees_reveal_cons (t := Sum.inr y) (u := p.symm y)).mpr ⟨agrees,rfl⟩
        obtain ⟨hp,free,same⟩ := ih (p.symm y) _ old (by simp [Ne.symm neq,fresh,reveal]) found
        refine ⟨hp,free,fun q ok => ?_⟩
        obtain ⟨res,prior⟩ := same q ok
        obtain ⟨hq,ans⟩ := (agrees_reveal_cons (t := Sum.inr y)).mp prior
        change (next (q.symm y)).run (answer q) = _ ∧ Agrees q h
        exact ⟨(show q.symm y = p.symm y from ans) ▸ res,hq⟩

theorem inspected {x : S} {a : Program S α} {h : History S} {p : Perm S} {s : Site S α}
    (agrees : Agrees p h) (found : (inspect x a h).run (answer p) = .found s) :
    Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      ∀ q : Perm S, Agrees q s.before → a.run (answer q) = (s.next (q x)).run (answer q) ∧ Agrees q h := by
  unfold inspect at found
  split at found
  · cases found
  next fresh => exact located x a h p agrees fresh s found

def First (x : S) : Program S α → Perm S → Option Bool
  | .pure _,_ => none
  | .query (.inl y) next,p => if y=x then some true else First x (next (p y)) p
  | .query (.inr y) next,p => if p.symm y=x then some false else First x (next (p.symm y)) p

def direction : Result S α → Option Bool
  | .found _ => some true
  | .inverse => some false
  | _ => none

theorem first_query (x : S) (a : Program S α) (h : History S) (p : Perm S) :
    direction ((locate x a h).run (answer p)) = First x a p := by
  induction a generalizing h with
  | pure => rfl
  | query t next ih =>
    cases t with
    | inl y => by_cases eqn : y=x <;> simp [locate,First,eqn,OracleComp.run,answer,ih]; rfl
    | inr y => by_cases eqn : p.symm y=x <;> simp [locate,First,eqn,OracleComp.run,answer,ih]; rfl

theorem replay_result (select : α → Option S) (a : Program S α) (h : History S) (p : Perm S) :
    (replay select a h).run (answer p) = let file := a.run (answer p)
      (file,(select file).map fun x => (x,(inspect x a h).run (answer p))) := by
  rw [replay,OracleComp.run_bind]
  cases eqn : select (a.run (answer p)) <;> simp [OracleComp.run_bind,OracleComp.run,eqn]

theorem found_visit {U : Type*} (event : PermutationVisits.Test S α U) (x : S) (a : Program S α)
    (h : History S) (p : Perm S) (u : U) (s : Site S α)
    (found : (locate x a h).run (answer p) = .found s) (bad : event (.inl x) s.next s.before p u) :
    PermutationVisits.visits event a h p u := by
  induction a generalizing h with
  | pure => contradiction
  | query t next ih =>
    cases t with
    | inl y =>
      by_cases eqn : y=x
      · subst y
        simp [locate] at found
        subst s
        exact Or.inl bad
      · simp only [locate,ite_eq_right eqn,OracleComp.run,answer] at found
        exact Or.inr (ih _ _ found)
    | inr y =>
      by_cases eqn : p.symm y = x
      · simp [locate,OracleComp.run,answer,eqn] at found
      · simp [locate,OracleComp.run,answer,eqn] at found
        exact Or.inr (ih _ _ found)

theorem first_bind {β : Type*} (x : S) (a : Program S α) (k : α → Program S β) (p : Perm S) :
    First x (a.bind k) p = (First x a p).or (First x (k (a.run (answer p))) p) := by
  induction a with
  | pure => rfl
  | query t next ih =>
    cases t with
    | inl y => by_cases eqn : y=x <;> simp [OracleComp.bind,OracleComp.run,First,eqn,answer,ih]
    | inr y => by_cases eqn : p.symm y=x <;> simp [OracleComp.bind,OracleComp.run,First,eqn,answer,ih]

theorem first_found (x : S) (a : Program S α) (h : History S) (p : Perm S)
    (free : x ∉ h.map Prod.fst) (first : First x a p = some true) :
    ∃ s, (inspect x a h).run (answer p) = .found s := by
  simp only [inspect,ite_eq_right free]
  have dir := (first_query x a h p).trans first
  cases value : (locate x a h).run (answer p) with
  | found s => exact ⟨s,rfl⟩
  | previous | inverse | absent => simp [value,direction] at dir

def inverseTargets (targets : Finset S) (_ : History S) : PermQuery S → Finset S
  | .inl _ => ∅
  | .inr _ => targets

theorem inverse_hit (targets : Finset S) (x : S) (a : Program S α) (h : History S) (p : Perm S)
    (old : Agrees p h) (fresh : x ∉ h.map Prod.fst) (tag : x ∈ targets) (first : First x a p = some false) :
    PermEscapes (inverseTargets targets) a h p := by
  induction a generalizing h with
  | pure => contradiction
  | query t next ih =>
    cases t with
    | inl y =>
      by_cases eqn : y=x
      · simp [First,eqn] at first
      · simp only [First,ite_eq_right eqn] at first
        exact Or.inr (ih _ _ ((agrees_reveal_cons (t := .inl y)).mpr ⟨old,rfl⟩)
          (by simp [reveal,fresh,Ne.symm eqn]) first)
    | inr y =>
      by_cases eqn : p.symm y=x
      · refine Or.inl ⟨?_,by change p.symm y ∈ targets; rwa [eqn]⟩
        intro seen
        obtain ⟨v,hv,value⟩ := List.mem_map.mp seen
        have src := p.symm_apply_eq.mpr ((old v hv).trans value).symm
        exact fresh (List.mem_map.mpr ⟨v,hv,src.symm.trans eqn⟩)
      · simp only [First,ite_eq_right eqn] at first
        exact Or.inr (ih _ _ ((agrees_reveal_cons (t := .inr y)).mpr ⟨old,rfl⟩)
          (by simp [reveal,answer,fresh,Ne.symm eqn]) first)

end ProtogaLattice.RoK.SelectedCheckpoint
