import tests.Whiteout.BindingPCS

/-! # Equal preimage counts for the six-word PCS sampler -/

namespace Whiteout.BoundSampler

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Finset
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

private abbrev Word64 := Fin (2^64)

private def bytes {n : ℕ} (w : Fin n → Word64) :=
  List.ofFn fun i => wordBytes 8 (w i).val

private def canonical (a : Fin Q) : Word64 := ⟨a.val, a.isLt.trans_le (by decide)⟩

private def read (x : Word64) := decodeCoeff Q (wordBytes 8 x.val)

private theorem read_iff (x : Word64) (a : Fin Q) : read x = some a ↔ x = canonical a := by
  rw [read,decodeCoeff_eq_some (by decide)]
  constructor
  · intro eq
    have h := congrArg wordValue eq
    rw [wordValue_wordBytes,wordValue_wordBytes,show (256:ℕ)^8 = 2^64 by decide,
      Nat.mod_eq_of_lt (show a.val < 2^64 from (canonical a).isLt),
      Nat.mod_eq_of_lt x.isLt] at h
    exact Fin.ext h.symm
  · rintro rfl
    rfl

private theorem accepted_cons {n : ℕ} (x : Word64) (w : Fin n → Word64) :
    Transcript.accepted (bytes (Fin.cons (α := fun _ => Word64) x w)) =
      match read x with
      | none => Transcript.accepted (bytes w)
      | some a => a :: Transcript.accepted (bytes w) := by
  delta Transcript.accepted
  simp only [bytes,List.ofFn_succ,Fin.cons_zero,Fin.cons_succ,
    List.filterMap_cons,read]
  cases decodeCoeff Q (wordBytes 8 x.val) <;> rfl

private theorem change_prefix (n : ℕ) (u v : List (Fin Q)) (len : u.length = v.length) :
    ∃ e : Equiv.Perm (Fin n → Word64), ∀ w,
      u <+: Transcript.accepted (bytes w) → v <+: Transcript.accepted (bytes (e w)) := by
  induction n generalizing u v with
  | zero =>
    refine ⟨Equiv.refl _,fun w h => ?_⟩
    change u <+: [] at h
    change v <+: []
    simp only [List.prefix_nil] at h ⊢
    simpa [h] using len.symm
  | succ n ih =>
    cases u with
    | nil =>
      have empty : v = [] := by simpa using len.symm
      exact ⟨Equiv.refl _,fun _ _ => empty.symm ▸ List.nil_prefix⟩
    | cons a u =>
      cases v with
      | nil => simp at len
      | cons b v =>
        obtain ⟨keep,hk⟩ := ih (a::u) (b::v) len
        obtain ⟨step,hs⟩ := ih u v (by simpa using len)
        let split := Fin.consEquiv (n := n) (fun _ => Word64)
        let shift := (Equiv.swap (canonical a) (canonical b)).prodShear
          (fun x => if read x = none then keep else step)
        refine ⟨split.symm.trans (shift.trans split),fun t => ?_⟩
        obtain ⟨⟨x,w⟩,rfl⟩ := split.surjective t
        rw [Equiv.trans_apply,Equiv.symm_apply_apply,Equiv.trans_apply]
        simp only [shift,split,Equiv.prodShear_apply,Fin.consEquiv_apply,accepted_cons]
        rcases (read x).eq_none_or_eq_some with h|⟨c,h⟩
        · have ne (z : Fin Q) : x ≠ canonical z := by
            intro eq
            have eq' := (read_iff x z).mpr eq
            rw [h] at eq'
            contradiction
          rw [Equiv.swap_apply_of_ne_of_ne (ne a) (ne b),h,ite_eq_left rfl]
          exact hk w
        · simp only [h,List.cons_prefix_cons,reduceCtorEq,ite_false]
          rintro ⟨rfl,hp⟩
          rw [(read_iff _ _).mp h,Equiv.swap_apply_left,(read_iff _ _).mpr rfl]
          exact List.cons_prefix_cons.mpr ⟨rfl,hs w hp⟩

private def coords (g : Chunk 2) : List (Fin Q) :=
  [(g 0).re,(g 0).im,(g 1).re,(g 1).im]

private theorem sample_prefix (xs : List (List UInt8)) (g : Chunk 2) :
    Transcript.sample 2 xs = some g ↔ coords g <+: Transcript.accepted xs := by
  rw [Transcript.sample_iff,Fin.forall_fin_two]
  constructor
  · rintro ⟨_,⟨h₀,h₁⟩,h₂,h₃⟩
    rw [List.prefix_iff_getElem?]
    intro i hi
    change i < 4 at hi
    interval_cases i
    · exact h₀
    · exact h₁
    · exact h₂
    · exact h₃
  · intro hp
    have h := List.prefix_iff_getElem?.mp hp
    exact ⟨hp.length_le,⟨h 0 (by simp [coords]),h 1 (by simp [coords])⟩,
      h 2 (by simp [coords]),h 3 (by simp [coords])⟩

private theorem uniform_partial {X Y : Type} [Fintype X] [Fintype Y] [Nonempty X] [Nonempty Y]
    (f : X → Option Y)
    (move : ∀ g h : Y, ∃ e : Equiv.Perm X, ∀ w, f w = some g → f (e w) = some h)
    (p : Y → Prop) [DecidablePred p] [DecidablePred (fun w => ∃ g, f w = some g ∧ p g)] :
    density (univ.filter fun w => ∃ g, f w = some g ∧ p g) ≤ density (univ.filter p) := by
  classical
  let fiber (g : Y) := univ.filter fun w => f w = some g
  have le (g h : Y) : (fiber g).card ≤ (fiber h).card := by
    obtain ⟨e,he⟩ := move g h
    apply card_le_card_of_injOn e _ e.injective.injOn
    intro w hw
    exact mem_filter.mpr ⟨mem_univ _,he w (mem_filter.mp hw).2⟩
  obtain ⟨y⟩ := ‹Nonempty Y›
  have mass (s : Finset Y) : (s.biUnion fiber).card = s.card * (fiber y).card := by
    have disjoint : (↑s : Set Y).PairwiseDisjoint fiber := by
      intro g _ h _ ne
      apply disjoint_left.mpr
      intro w hw h'w
      exact ne (Option.some.inj ((mem_filter.mp hw).2.symm.trans (mem_filter.mp h'w).2))
    rw [card_biUnion disjoint]
    calc
      _ = ∑ _g ∈ s, (fiber y).card :=
        sum_congr rfl fun g _ => le_antisymm (le g y) (le y g)
      _ = _ := by simp
  have full := card_le_univ (univ.biUnion fiber)
  rw [mass,card_univ] at full
  apply le_trans (b := density ((univ.filter p).biUnion fiber))
  · apply density_mono
    intro w hw
    obtain ⟨g,h,m⟩ := (mem_filter.mp hw).2
    exact mem_biUnion.mpr ⟨g,mem_filter.mpr ⟨mem_univ _,m⟩,mem_filter.mpr ⟨mem_univ _,h⟩⟩
  · rw [density,density,mass,div_le_div_iff₀ (by positivity) (by positivity)]
    norm_cast
    rw [mul_assoc,mul_comm (fiber y).card]
    exact Nat.mul_le_mul_left _ full

open scoped Classical in
private def badset (a : Chunk 2) :=
  univ.filter fun w : Fin 6 → Fin (2^64) =>
    ∃ g : Chunk 2, Transcript.sample 2 (List.ofFn fun i => wordBytes 8 (w i).val) = some g ∧
      Completion.LinearMiss 0 a g

open scoped Classical in
private theorem sampler_bound (a : Chunk 2) :
    density (badset a) ≤ 1 / Fintype.card E := by
  delta badset
  refine (uniform_partial (fun w : Fin 6 → Word64 => Transcript.sample 2 (bytes w))
    ?_ (Completion.LinearMiss 0 a)).trans (Completion.linear_miss_bound 0 a)
  intro g h
  obtain ⟨e,he⟩ := change_prefix 6 (coords g) (coords h) rfl
  exact ⟨e,fun w hw => (sample_prefix _ _).mpr (he w ((sample_prefix _ _).mp hw))⟩

end
end Whiteout.BoundSampler
