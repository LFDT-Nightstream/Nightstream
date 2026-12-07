import ProtogaLattice.Proofs.History.Checkpoint.Replay.Targets.Trace

/-! # Four-word output collisions along adaptive forward permutation queries -/

namespace ProtogaLattice.Exec.IVC.CheckpointTargetBirthday

open CheckpointPermutation CheckpointTargetTrace RoK Finset
open scoped Classical
local notation "q" => Params.v1Modulus
local notation "F" => Fin q

private def splitRate : (Fin 12 → F) ≃ (Fin 4 → F) × (Fin 8 → F) :=
  ((finSumFinEquiv (m := 4) (n := 8)).symm.arrowCongr (Equiv.refl F)).trans
    (Equiv.sumArrowEquivProdArrow _ _ _)

private def extend (x : Block) (rest : (Fin 8 → F) × (Fin 4 → F)) : Block :=
  (splitRate.symm ((splitRate x.1).1,rest.1),rest.2)

private theorem recover {x y : Block} (same : fourWords x = fourWords y) :
    y = extend x ((splitRate y.1).2,y.2) := by
  have h : (splitRate x.1).1 = (splitRate y.1).1 := by
    simp only [fourWords,List.cons.injEq] at same
    funext i
    fin_cases i
    · exact same.1
    · exact same.2.1
    · exact same.2.2.1
    · exact same.2.2.2.1
  simp [extend,h]

attribute [local irreducible] Params.v1Modulus fourWords in
theorem target_words_card (targets : Finset Block) :
    (univ.filter fun b : Block => ∃ a ∈ targets, fourWords b = fourWords a).card ≤ targets.card * q^12 := by
  apply le_trans _ (b := (targets.biUnion fun a => univ.image (extend a)).card) ?_
  · apply card_le_card
    intro b hb
    obtain ⟨a,ha,eq⟩ := (mem_filter.mp hb).2
    exact mem_biUnion.mpr ⟨a,ha,mem_image.mpr ⟨_,mem_univ _,(recover eq.symm).symm⟩⟩
  · apply card_biUnion_le.trans
    apply le_trans (sum_le_sum fun i _ => card_image_le)
    simp [← pow_add]

private noncomputable def outputs (h : List (Block × Block)) : Finset Block :=
  (dom h).biUnion fun x => univ.image (extend (lookup h x))

private theorem outputs_card (h : List (Block × Block)) :
    (outputs h).card ≤ (dom h).card * q^12 := by
  apply card_biUnion_le.trans
  apply le_trans (sum_le_sum fun i _ => card_image_le)
  simp [← pow_add]

private noncomputable def escape (h : List (Block × Block)) (_ : PermQuery Block) := outputs h

theorem fresh_match_bound {α : Type} (A : RoK.OracleComp (PermQuery Block) Block α)
    (N : ℕ) (budget : A.QueryBound N) :
    ((univ.filter fun p : Equiv.Perm Block => PermEscapes escape A [] p).card : ℚ) /
      (Fintype.card Block).factorial ≤ permEscapeSum (fun k => k*q^12) (Fintype.card Block) 0 N := by
  apply (div_le_iff₀ (by positivity)).mpr
  exact card_permEscapes_le escape _ (fun h _ _ => outputs_card h) budget

open OracleComp OracleSpec CheckpointBlockExposure

private def uniqueOutside (p : Equiv.Perm Block) (preset inputs : Finset Block) : Prop :=
  ∀ ⦃x⦄, x ∈ inputs → ∀ ⦃y⦄, y ∈ inputs → fourWords (p x) = fourWords (p y) →
    x = y ∨ (x ∈ preset ∧ y ∈ preset)

attribute [local irreducible] Params.v1Modulus fourWords

private theorem clean_step (preset : Finset Block) (p : Equiv.Perm Block) (x : Block) (h : List (Block × Block))
    (agree : Agrees p h) (old : uniqueOutside p preset (dom h))
    (safe : ¬ (¬ PermQuery.Known h (.inl x) ∧ p x ∈ outputs h)) :
    uniqueOutside p preset (insert x (dom h)) := by
  classical
  by_cases known : x ∈ dom h
  · rwa [insert_eq_of_mem known]
  have fresh : ¬ PermQuery.Known h (.inl x) := by simpa [PermQuery.Known,dom] using known
  have different (y : Block) (hy : y ∈ dom h) : fourWords (p y) ≠ fourWords (p x) := by
    intro eq
    apply safe
    change ¬ PermQuery.Known h (.inl x) ∧ p x ∈ (dom h).biUnion _
    refine ⟨fresh,mem_biUnion.mpr ⟨y,hy,mem_image.mpr ⟨((splitRate (p x).1).2,(p x).2),mem_univ _,?_⟩⟩⟩
    rw [← (agrees_iff_eqOn agree p).mp agree y hy]
    exact (recover eq).symm
  intro a ha b hb eq
  change a ∈ insert x (dom h) at ha
  change b ∈ insert x (dom h) at hb
  by_cases ax : a = x
  · subst a
    left
    by_contra ne
    exact different b ((mem_insert.mp hb).resolve_left (Ne.symm ne)) eq.symm
  · have ha' := (mem_insert.mp ha).resolve_left ax
    by_cases bx : b = x
    · subst b
      exact False.elim (different a ha' eq)
    · exact old ha' ((mem_insert.mp hb).resolve_left bx) eq

private def inputs {α : Type} (p : Equiv.Perm Block) (A : OracleComp PermSpec α) : Finset Block :=
  ((runLog (answers p) A).map fun e => e.1).toFinset

private theorem clean_log (preset : Finset Block) {α : Type} (p : Equiv.Perm Block) (A : OracleComp PermSpec α) (h : List (Block × Block))
    (agree : Agrees p h) (old : uniqueOutside p preset (dom h)) (safe : ¬ PermEscapes escape (forward A) h p) :
    uniqueOutside p preset (inputs p A ∪ dom h) := by
  induction A using OracleComp.inductionOn generalizing h with
  | pure a => simpa [inputs,runLog_pure] using old
  | query_bind x next ih =>
    change ¬ ((¬ PermQuery.Known h (.inl x) ∧ p x ∈ outputs h) ∨ _) at safe
    have ext : Agrees p ((x,p x)::h) := by
      intro e he
      rcases List.mem_cons.mp he with rfl | he
      · rfl
      · exact agree _ he
    have nextClean := clean_step preset p x h agree old (fun bad => safe (.inl bad))
    have nextOld : uniqueOutside p preset (dom ((x,p x)::h)) := by simpa [dom] using nextClean
    have result := ih (p x) ((x,p x)::h) ext nextOld (fun bad => safe (.inr bad))
    simpa [inputs,runLog_query_bind,dom,answers] using result

def Matched {α : Type} (p : Equiv.Perm Block) (A : OracleComp PermSpec α) : Prop :=
  ∃ x ∈ inputs p A, ∃ y ∈ inputs p A, x ≠ y ∧ fourWords (p x) = fourWords (p y)

theorem matched_of_reads {α : Type} (p : Equiv.Perm Block) (A : OracleComp PermSpec α) (x y : Block)
    (left : ⟨x,p x⟩ ∈ runLog (answers p) A) (right : ⟨y,p y⟩ ∈ runLog (answers p) A)
    (different : p x ≠ p y) (eq : fourWords (p x) = fourWords (p y)) : Matched p A := by
  exact ⟨x,List.mem_toFinset.mpr (List.mem_map.mpr ⟨_,left,rfl⟩),
    y,List.mem_toFinset.mpr (List.mem_map.mpr ⟨_,right,rfl⟩),fun h => different (congrArg p h),eq⟩

theorem log_match_bound {α : Type} (A : OracleComp PermSpec α) (N : ℕ) (budget : (forward A).QueryBound N) :
    ((univ.filter fun p : Equiv.Perm Block => Matched p A).card : ℚ) /
      (Fintype.card Block).factorial ≤ permEscapeSum (fun k => k*q^12) (Fintype.card Block) 0 N := by
  apply le_trans _ (fresh_match_bound (forward A) N budget)
  apply div_le_div_of_nonneg_right _ (by positivity)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p mem
  have hit := (mem_filter.mp mem).2
  apply mem_filter.mpr
  refine ⟨mem_univ _,?_⟩
  by_contra clean
  have start : uniqueOutside p ∅ (dom []) := by simp [uniqueOutside,dom]
  have unique := clean_log ∅ p A [] (by simp [Agrees]) start clean
  obtain ⟨x,hx,y,hy,ne,eq⟩ := hit
  simpa [ne] using unique (mem_union_left _ hx) (mem_union_left _ hy) eq

def NewMatch {α : Type} (p : Equiv.Perm Block) (A : OracleComp PermSpec α) (preset : List (Block × Block)) : Prop :=
  let observed := inputs p A ∪ dom preset
  ∃ x ∈ observed, ∃ y ∈ observed, x ≠ y ∧ x ∉ dom preset ∧ fourWords (p x) = fourWords (p y)

theorem preset_match_bound {α : Type} (preset : List (Block × Block)) (ref : Equiv.Perm Block)
    (consistent : Agrees ref preset) (A : OracleComp PermSpec α) (N : ℕ) (budget : (forward A).QueryBound N) :
    ((univ.filter fun p : Equiv.Perm Block => Agrees p preset ∧ NewMatch p A preset).card : ℚ) /
      (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card ≤
      permEscapeSum (fun k => k*q^12) (Fintype.card Block) (dom preset).card N := by
  classical
  have positive : 0 < (univ.filter fun p : Equiv.Perm Block => Agrees p preset).card :=
    card_pos.mpr ⟨ref,mem_filter.mpr ⟨mem_univ _,consistent⟩⟩
  apply (div_le_iff₀ (by exact_mod_cast positive)).mpr
  apply le_trans _ (card_permEscapes_le_of_agrees escape _ (fun h _ _ => outputs_card h) budget preset)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨agree,x,hx,y,hy,ne,fresh,eq⟩ := (mem_filter.mp hp).2
  refine mem_filter.mpr ⟨mem_univ _,agree,?_⟩
  by_contra clean
  have start : uniqueOutside p (dom preset) (dom preset) := fun _ hx _ hy _ => .inr ⟨hx,hy⟩
  exact (clean_log (dom preset) p A preset agree start clean hx hy eq).elim ne (fun h => fresh h.1)

end ProtogaLattice.Exec.IVC.CheckpointTargetBirthday
