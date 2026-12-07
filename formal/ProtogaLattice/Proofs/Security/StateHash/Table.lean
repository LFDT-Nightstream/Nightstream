import ProtogaLattice.Spec.Security.StateHash.Ideal
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening

/-! # The full random table experiment for DR-018 A2

A table assigns independent uniform digests to all tagged state and accumulator messages.
The prover and the two checks of its output use the same table.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StateHashTable

open RoK StateHashIdeal Compression.Game Finset
open scoped BigOperators

section Tables

variable {I D α β : Type} [DecidableEq I]

def consult (h : I → D) (x : I) (c : Cache I D) : D × Cache I D :=
  match c.lookup x with
  | some y => (y,c)
  | none => (h x,(x,h x)::c)

def execute (h : I → D) : OracleComp I D α → Cache I D → α × Cache I D
  | .pure a, c => (a,c)
  | .query x k, c => let (d,next) := consult h x c; execute h (k d) next

theorem execute_bind (h : I → D) (A : OracleComp I D α) (k : α → OracleComp I D β) (c : Cache I D) :
    execute h (A.bind k) c = execute h (k (execute h A c).1) (execute h A c).2 := by
  induction A generalizing c with
  | pure => rfl
  | query x cont ih => exact ih (consult h x c).1 (consult h x c).2

theorem cached_invariant (A : OracleComp I D α) (c : Cache I D) (x : I) (d : D) (cached : (x,d) ∈ c)
    (h g : I → D) (agree : ∀ i, i ≠ x → h i = g i) : execute h A c = execute g A c := by
  induction A generalizing c with
  | pure => rfl
  | query i k ih =>
    cases found : c.lookup i with
    | some y => simpa only [execute,consult,found] using ih y c cached
    | none =>
      have diff : i ≠ x := by simpa using (List.lookup_eq_none_iff.mp found) (x,d) cached
      simpa only [execute,consult,found,agree i diff] using
        ih (g i) ((i,g i)::c) (List.mem_cons_of_mem _ cached)

variable [Fintype I] [Fintype D] [Nonempty D]

omit [Nonempty D] in
theorem split_expect (x : I) (f : (I → D) → ℝ) :
    (𝔼 h, f h) = 𝔼 y : D, 𝔼 rest : {i // i ≠ x} → D, f ((Equiv.funSplitAt x D).symm (y,rest)) := by
  let e := Equiv.funSplitAt x D
  rw [Fintype.expect_equiv e f (fun p => f (e.symm p)) (fun h => by rw [e.symm_apply_apply]),
    ← univ_product_univ, expect_product]

theorem fresh_expect (x : I) (f : D → (I → D) → ℝ)
    (blind : ∀ y h g, (∀ i, i ≠ x → h i = g i) → f y h = f y g) :
    (𝔼 h, f (h x) h) = 𝔼 y, 𝔼 h, f y h := by
  rw [split_expect x]
  apply expect_congr rfl
  intro y _
  rw [split_expect x (f y)]
  let e := Equiv.funSplitAt x D
  have self (rest : {i // i ≠ x} → D) : e.symm (y,rest) x = y := by simp [e,Equiv.funSplitAt_symm_apply]
  have same (z : D) (rest : {i // i ≠ x} → D) : f y (e.symm (z,rest)) = f y (e.symm (y,rest)) := by
    apply blind
    intro i ne
    simp [e,Equiv.funSplitAt_symm_apply,ne]
  change (𝔼 r, f (e.symm (y,r) x) (e.symm (y,r))) = 𝔼 z, 𝔼 r, f y (e.symm (z,r))
  simp only [self,same,Fintype.expect_const]

variable [DecidableEq D]

open Classical in
theorem play_table (A : OracleComp I D α) (c : Cache I D) (result : α → Cache I D → β)
    (s : Strategy β) (event : β → Prop) :
    prob s (play result A c) event = 𝔼 h : I → D,
      let out := execute h A c
      if event (result out.1 out.2) then 1 else 0 := by
  induction A generalizing c with
  | pure a =>
    by_cases yes : event (result a c) <;> simp [play,prob,execute,yes]
  | query x k ih =>
    cases found : c.lookup x with
    | some y => simpa only [play,found,execute,consult] using ih y c
    | none =>
      let f (y : D) (h : I → D) : ℝ :=
        let out := execute h (k y) ((x,y)::c)
        if event (result out.1 out.2) then 1 else 0
      have fresh := fresh_expect x f fun y h g agree => by
        dsimp only [f]
        rw [cached_invariant (k y) _ x y List.mem_cons_self h g agree]
      simp only [play,found,prob,ih,execute,consult]
      exact fresh.symm

end Tables

section Recording

variable {I D α : Type} [DecidableEq I]

def Consistent (h : I → D) (c : Cache I D) := ∀ p ∈ c, h p.1 = p.2

theorem consult_facts (h : I → D) (x : I) (c : Cache I D) (valid : Consistent h c) :
    let out := consult h x c
    out.1 = h x ∧ Consistent h out.2 ∧ (x,h x) ∈ out.2 ∧ c ⊆ out.2 := by
  cases found : c.lookup x with
  | some y =>
    obtain ⟨l₁,l₂,eq,_⟩ := List.lookup_eq_some_iff.mp found
    have mem : (x,y) ∈ c := by rw [eq]; simp
    have same := valid (x,y) mem
    simpa only [consult,found] using
      And.intro same.symm ⟨valid, same.symm ▸ mem, List.Subset.refl c⟩
  | none =>
    simp only [consult,found,true_and]
    refine ⟨?_, List.mem_cons_self, fun _ hp => List.mem_cons_of_mem _ hp⟩
    intro p mem
    rcases List.mem_cons.mp mem with rfl | old
    · rfl
    · exact valid p old

theorem execute_facts (h : I → D) (A : OracleComp I D α) (c : Cache I D) (valid : Consistent h c) :
    (execute h A c).1 = A.run h ∧ Consistent h (execute h A c).2 := by
  induction A generalizing c with
  | pure a => exact ⟨rfl,valid⟩
  | query x k ih =>
    obtain ⟨eq, next, _, _⟩ := consult_facts h x c valid
    change (execute h (k _) _).1 = (k (h x)).run h ∧ _
    exact (ih _ _ next).imp_left (fun same => same.trans (congrArg (fun y => (k y).run h) eq))

end Recording

def Wins (A : OracleComp Message Digest (Option Pair)) (h : Message → Digest) : Prop :=
  ∃ p, A.run h = some p ∧ left p ≠ right p ∧ h (left p) = h (right p)

theorem checked_matches (h : Message → Digest) (p : Option Pair) (c : Cache Message Digest)
    (valid : Consistent h c) :
    let out := execute h (checkQueries p) c
    Matches out.1 out.2 ↔ ∃ pair, p = some pair ∧ left pair ≠ right pair ∧ h (left pair) = h (right pair) := by
  cases p with
  | none => simp [checkQueries,execute,Matches]
  | some p =>
    let a := consult h (left p) c
    let b := consult h (right p) a.2
    obtain ⟨_, va, ha, _⟩ := consult_facts h (left p) c valid
    obtain ⟨_, vb, hb, kept⟩ := consult_facts h (right p) a.2 va
    change Matches (some p) b.2 ↔ _
    simp only [Matches, Option.some.injEq, exists_eq_left']
    constructor
    · rintro ⟨pair,y,rfl,ne,l,r⟩
      exact ⟨ne, (vb (_,y) l).trans (vb (_,y) r).symm⟩
    · rintro ⟨ne,eq⟩
      exact ⟨p,_,rfl,ne,kept ha,eq ▸ hb⟩

theorem checked_law (A : OracleComp Message Digest (Option Pair)) (s : Strategy Bool) :
    chance (Wins A) = prob s (checked A) (· = true) := by
  classical
  unfold checked
  rw [play_table]
  unfold chance
  apply expect_congr rfl
  intro h _
  obtain ⟨actual,valid⟩ := execute_facts h A [] (by simp [Consistent])
  have eq := checked_matches h (execute h A []).1 _ valid
  simp only [execute_bind,decide_eq_true_eq]
  exact if_congr (by simpa only [actual,Wins] using eq.symm) rfl rfl

theorem table_checked_bound (A : OracleComp Message Digest (Option Pair)) (Q : ℕ) (bounded : A.QueryBound Q) :
    chance (Wins A) ≤ ((Q : ℝ)+2)*(Q+1)/(2*(Params.v1Modulus : ℝ)^4) := by
  let s : Strategy Bool := fun _ _ _ => Classical.choice inferInstance
  rw [checked_law A s]
  exact checked_bound A Q bounded s

theorem private_table_checked_bound {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (A : Tape → OracleComp Message Digest (Option Pair)) (Q : ℕ) (bounded : ∀ t, (A t).QueryBound Q) :
    chance (fun sample : Tape × (Message → Digest) => Wins (A sample.1) sample.2) ≤
      ((Q : ℝ)+2)*(Q+1)/(2*(Params.v1Modulus : ℝ)^4) := by
  unfold chance
  rw [← univ_product_univ,expect_product]
  exact expect_le univ_nonempty (fun t _ => table_checked_bound (A t) Q (bounded t))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StateHashTable
