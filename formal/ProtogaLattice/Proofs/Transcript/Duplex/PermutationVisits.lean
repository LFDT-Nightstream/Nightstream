import ProtogaLattice.Proofs.Transcript.Duplex.PermutationCheckpoint

/-!
# Accumulated event mass over the queries of an adaptive permutation run
-/

namespace ProtogaLattice.RoK.PermutationVisits

open PermutationCheckpoint PermQuery Finset Equiv

variable {S α U : Type*}

abbrev Program (S α : Type*) := OracleComp (PermQuery S) S α

abbrev Test (S α U : Type*) := PermQuery S → (S → Program S α) → History S → Perm S → U → Prop

def visits (event : Test S α U) : Program S α → History S → Perm S → U → Prop
  | .pure _,_,_,_ => False
  | .query t k,h,p,u => event t k h p u ∨ visits event (k (answer p t)) (reveal t (answer p t)::h) p u

noncomputable def mass [Fintype S] [Fintype U] (h : History S) (event : Perm S → U → Prop) : ℚ :=
  ∑ u, worlds h fun p => event p u

theorem mass_count [Fintype S] [Fintype U] (h : History S) (event : Perm S → U → Prop) :
    mass h event = (Nat.card {z : Perm S × U // Agrees z.1 h ∧ event z.1 z.2} : ℚ) := by
  classical
  let iso : {z : Perm S × U // Agrees z.1 h ∧ event z.1 z.2} ≃ Σ u, {p : Perm S // Agrees p h ∧ event p u} :=
    ⟨fun z => ⟨z.val.2,z.val.1,z.property⟩,fun z => ⟨(z.2.val,z.1),z.2.property⟩,fun _ => rfl,fun _ => rfl⟩
  simp only [mass,worlds,Nat.card_congr iso,Nat.card_eq_fintype_card,Fintype.card_sigma,Nat.cast_sum]

theorem mono [Fintype S] [Fintype U] (h : History S) (a b : Perm S → U → Prop)
    (inc : ∀ p, Agrees p h → ∀ u, a p u → b p u) : mass h a ≤ mass h b := by
  classical
  rw [mass_count,mass_count]
  exact_mod_cast Nat.card_le_card_of_injective
    (fun z : {z : Perm S × U // Agrees z.1 h ∧ a z.1 z.2} =>
      (⟨z.val,z.property.1,inc _ z.property.1 _ z.property.2⟩ :
        {z : Perm S × U // Agrees z.1 h ∧ b z.1 z.2}))
    (fun _ _ eqn => Subtype.ext (congrArg (fun z : {z : Perm S × U // Agrees z.1 h ∧ b z.1 z.2} => z.val) eqn))

theorem split [Fintype S] [Fintype U] [DecidableEq S] (t : PermQuery S) (h : History S)
    (event : S → Perm S → U → Prop) :
    mass h (fun p u => event (answer p t) p u) = ∑ v,mass (reveal t v::h) (event v) := by
  unfold mass
  calc
    _ = ∑ u : U, ∑ v, worlds (reveal t v::h) fun p => event v p u :=
      sum_congr rfl fun u _ => partition t h (fun v p => event v p u)
    _ = _ := sum_comm

theorem subadd [Fintype S] [Fintype U] (h : History S) (a b : Perm S → U → Prop) :
    mass h (fun p u => a p u ∨ b p u) ≤ mass h a + mass h b := by
  classical
  simp only [mass_count,Nat.card_eq_fintype_card,Fintype.card_subtype,← Nat.cast_add,Nat.cast_le]
  apply (card_le_card (t := (univ.filter (fun z : Perm S × U => Agrees z.1 h ∧ a z.1 z.2)) ∪
    (univ.filter (fun z : Perm S × U => Agrees z.1 h ∧ b z.1 z.2))) _).trans (card_union_le _ _)
  intro z hz
  obtain ⟨old,aa | bb⟩ := (mem_filter.mp hz).2
  · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _,old,aa⟩)
  · exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _,old,bb⟩)

theorem total [Fintype S] [Fintype U] [DecidableEq S] (event : Test S α U) (rate : ℚ) (nonneg : 0 ≤ rate)
    (d : ℕ) (atNode : ∀ t k h m, (OracleComp.query t k).QueryBound (m+1) → (dom h).card ≤ d →
      mass h (event t k h) ≤ rate * mass h (fun _ (_ : U) => True))
    (a : Program S α) (h : History S) (Q : ℕ) (bounded : a.QueryBound Q) (room : (dom h).card+Q ≤ d) :
    mass h (visits event a h) ≤ Q * rate * mass h (fun _ (_ : U) => True) := by
  induction bounded generalizing h with
  | pure v Q =>
    simp only [visits,mass,worlds,and_false,Nat.card_eq_fintype_card,Fintype.card_subtype,filter_false,
      card_empty,Nat.cast_zero,sum_const_zero]
    exact mul_nonneg (mul_nonneg (Nat.cast_nonneg _) nonneg) (sum_nonneg fun _ _ => Nat.cast_nonneg _)
  | @query t k Q bound ih =>
    let later := fun v => visits event (k v) (reveal t v::h)
    have next : mass h (fun p u => later (answer p t) p u) ≤ Q*rate*mass h (fun _ (_ : U) => True) := by
      rw [split t h later,split t h (fun _ _ (_ : U) => True),mul_sum]
      apply sum_le_sum
      intro v _
      have grow : (dom (reveal t v::h)).card ≤ (dom h).card+1 := by
        simp only [dom,List.map_cons,List.toFinset_cons]
        exact card_insert_le _ _
      exact ih v _ (by omega)
    apply (subadd h (event t k h) (fun p u => later (answer p t) p u)).trans
    apply (add_le_add (atNode t k h Q (.query bound) (by omega)) next).trans_eq
    push_cast
    ring

end ProtogaLattice.RoK.PermutationVisits
