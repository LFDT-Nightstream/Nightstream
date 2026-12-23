import ProtogaLattice.Proofs.Transcript.Duplex.MultiBlock
import ProtogaLattice.Spec.Transcript.Duplex.Model

/-!
# The sponge's squeeze is a walk of its permutation

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, the permutation
step. `Proofs.Transcript.Duplex.MultiBlock` counts the rates of the states after `x` on the walk
of a permutation. This module shows that DR-008's sponge (`Spec.Transcript.Duplex.Model`) squeezes
exactly those rates, and restates the count for the sponge's own `Duplex.squeeze`.

* `squeeze_run_add`, `length_squeeze_run`: a squeeze of `a + b` elements is a squeeze of `a` and
  then of `b`, and a squeeze of `n` returns `n` elements.
* `squeeze_run_block`: from a full squeeze position, a squeeze of one rate calls the permutation
  once on the state's block and returns the answer's rate.
* `flatRates w`: the elements of the rates `w`, in order. `squeeze_run_eq_flatRates`: from a full
  squeeze position at the block `x`, a squeeze of `m` rates on `O` returns
  `flatRates (walkRates O x m)`. `squeeze_run_eq_take`: a squeeze of `n ≤ m r` elements returns
  the first `n` of them.
* `squeezed O x n`: the `n` elements squeezed from the block `x` at a full squeeze position.
* `card_flatRates_take_mem_le`: the tuples of `m` rates whose first `n` elements are in `B`
  number at most `#B · |F|^(m r − n)`.
* `squeezeEvent`, `card_squeezeEvent_le`: an adaptive computation of at most `Q` forward and
  backward queries makes a forward query, which the earlier pairs do not answer, at a state from
  which the sponge squeezes `n ≤ m r` elements in a bad set of at most `β` lists, on at most a
  `Q · walkRate` share of the permutations, with `β · |F|^(m r − n)` for the bad rates. A
  challenge of several blocks is one draw.
-/

namespace ProtogaLattice.RoK

namespace PermutationVisits

variable {S α U : Type*}

/-- A computation that visits an event visits every event it implies. -/
theorem visits_mono {e e' : Test S α U} (imp : ∀ t k h p u, e t k h p u → e' t k h p u) :
    ∀ (A : Program S α) (h : PermutationCheckpoint.History S) (p : Equiv.Perm S) (u : U),
      visits e A h p u → visits e' A h p u
  | .pure _, _, _, _ => id
  | .query t k, h, p, u =>
    Or.imp (imp t k h p u) (visits_mono imp (k (PermQuery.answer p t)) _ p u)

end PermutationVisits

namespace Duplex

open Finset PermutationWalk MultiBlock

variable {F : Type*} [Zero F] {r c : ℕ}

theorem squeezeOne_run (st : DState F r c) (O : Block F r c → Block F r c) :
    (squeezeOne st).run O =
      if st.squeezePos = Fin.last r then readAt ⟨O st.block, 0, 0⟩ else readAt st := by
  unfold squeezeOne
  split <;> rfl

theorem squeeze_run_succ (st : DState F r c) (n : ℕ) (O : Block F r c → Block F r c) :
    (squeeze st (n + 1)).run O =
      (((squeezeOne st).run O).1 :: ((squeeze ((squeezeOne st).run O).2 n).run O).1,
        ((squeeze ((squeezeOne st).run O).2 n).run O).2) := by
  simp [squeeze]

/-- A squeeze of `a + b` elements is a squeeze of `a` followed by a squeeze of `b`. -/
theorem squeeze_run_add (O : Block F r c → Block F r c) :
    ∀ (a b : ℕ) (st : DState F r c),
      (squeeze st (a + b)).run O =
        (((squeeze st a).run O).1 ++ ((squeeze ((squeeze st a).run O).2 b).run O).1,
          ((squeeze ((squeeze st a).run O).2 b).run O).2)
  | 0, b, st => by rw [Nat.zero_add]; rfl
  | a + 1, b, st => by
    rw [Nat.add_right_comm, squeeze_run_succ, squeeze_run_succ, squeeze_run_add O a b]
    rfl

/-- A squeeze of `n` elements returns `n` elements. -/
theorem length_squeeze_run (O : Block F r c → Block F r c) :
    ∀ (n : ℕ) (st : DState F r c), ((squeeze st n).run O).1.length = n
  | 0, _ => rfl
  | n + 1, st => by rw [squeeze_run_succ]; simp [length_squeeze_run O n]

/-- A squeeze that stays within the rate makes no call and reads the rate from the squeeze
position on. -/
theorem squeeze_run_within (O : Block F r c → Block F r c) :
    ∀ (j : ℕ) (st : DState F r c) (hj : st.squeezePos.val + j ≤ r),
      (squeeze st j).run O =
        (List.ofFn fun i : Fin j => st.block.1 ⟨st.squeezePos.val + i, by omega⟩,
          { st with squeezePos := ⟨st.squeezePos.val + j, by omega⟩ })
  | 0, st, _ => by rw [List.ofFn_zero]; rfl
  | j + 1, st, hj => by
    have hlt : st.squeezePos.val < r := by omega
    have hne : st.squeezePos ≠ Fin.last r := fun h => by
      rw [h, Fin.val_last] at hlt
      exact lt_irrefl _ hlt
    have hread : readAt st =
        (st.block.1 ⟨st.squeezePos, hlt⟩,
          { st with squeezePos := ⟨st.squeezePos.val + 1, by omega⟩ }) := by
      simp [readAt, hlt]
    rw [squeeze_run_succ, squeezeOne_run, ite_eq_right hne, hread,
      squeeze_run_within O j _ (by simp only; omega)]
    simp only [List.ofFn_succ, Fin.val_zero, Nat.add_zero, Fin.val_succ]
    refine congrArg₂ Prod.mk (congrArg₂ List.cons rfl (congrArg List.ofFn
      (funext fun i => congrArg _ (Fin.mk_eq_mk.mpr (by omega))))) ?_
    exact congrArg (DState.mk st.block st.absorbPos) (Fin.mk_eq_mk.mpr (by omega))

/-- **One rate.** From a full squeeze position, a squeeze of `r` elements calls the permutation
once, on the state's block, and returns the answer's rate. It leaves the answer as the block and
the squeeze position full. -/
theorem squeeze_run_block (O : Block F r c → Block F r c) (st : DState F r c)
    (hfull : st.squeezePos = Fin.last r) (hr : 0 < r) :
    (squeeze st r).run O = (List.ofFn (O st.block).1, ⟨O st.block, 0, Fin.last r⟩) := by
  obtain ⟨r, rfl⟩ : ∃ r', r = r' + 1 := ⟨r - 1, by omega⟩
  have hread : readAt (⟨O st.block, 0, 0⟩ : DState F (r + 1) c) =
      ((O st.block).1 0, ⟨O st.block, 0, ⟨0 + 1, by omega⟩⟩) := by
    simp [readAt]
  rw [squeeze_run_succ, squeezeOne_run, ite_eq_left hfull, hread,
    squeeze_run_within O r _ (by simp only; omega)]
  simp only [List.ofFn_succ]
  refine congrArg₂ Prod.mk (congrArg₂ List.cons rfl (congrArg List.ofFn
    (funext fun i => congrArg _ (Fin.ext (by simp only [Fin.val_succ]; omega))))) ?_
  exact congrArg (DState.mk (O st.block) 0) (Fin.ext (by simp only [Fin.val_last]; omega))

/-- From a full squeeze position, a squeeze of `m` rates returns the rates of the `m` states
after the state's block on the walk of `O`. -/
theorem squeeze_run_blocks (O : Block F r c → Block F r c) (hr : 0 < r) :
    ∀ (m : ℕ) (st : DState F r c), st.squeezePos = Fin.last r →
      ((squeeze st (m * r)).run O).1 =
        ((walk O st.block m).map fun s => List.ofFn s.1).flatten
  | 0, st, _ => by rw [Nat.zero_mul]; rfl
  | m + 1, st, hfull => by
    rw [Nat.succ_mul, Nat.add_comm, squeeze_run_add, squeeze_run_block O st hfull hr]
    simp [walk, squeeze_run_blocks O hr m ⟨O st.block, 0, Fin.last r⟩ rfl]

/-- The elements of the rates `w`, in order. -/
def flatRates {m : ℕ} (w : Fin m → Fin r → F) : List F :=
  (List.ofFn fun i => List.ofFn (w i)).flatten

omit [Zero F] in
theorem length_flatRates {m : ℕ} (w : Fin m → Fin r → F) : (flatRates w).length = m * r := by
  simp [flatRates, List.length_flatten, Function.comp_def, List.ofFn_const]

omit [Zero F] in
theorem flatten_injOn_length :
    ∀ L₁ L₂ : List (List F), (∀ l ∈ L₁, l.length = r) → (∀ l ∈ L₂, l.length = r) →
      L₁.length = L₂.length → L₁.flatten = L₂.flatten → L₁ = L₂
  | [], [], _, _, _, _ => rfl
  | [], _ :: _, _, _, hlen, _ => by simp at hlen
  | _ :: _, [], _, _, hlen, _ => by simp at hlen
  | a :: L₁, b :: L₂, h₁, h₂, hlen, heq => by
    have hab : a.length = b.length := by
      rw [h₁ a (by simp), h₂ b (by simp)]
    obtain ⟨rfl, htail⟩ := List.append_inj (by simpa using heq) hab
    rw [flatten_injOn_length L₁ L₂ (fun l hl => h₁ l (by simp [hl]))
      (fun l hl => h₂ l (by simp [hl])) (by simpa using hlen) htail]

omit [Zero F] in
theorem flatRates_injective {m : ℕ} :
    Function.Injective (flatRates : (Fin m → Fin r → F) → List F) := by
  intro w₁ w₂ h
  have hL := flatten_injOn_length (r := r) _ _
    (fun l hl => by obtain ⟨i, rfl⟩ := (List.mem_ofFn' _ _).mp hl; simp)
    (fun l hl => by obtain ⟨i, rfl⟩ := (List.mem_ofFn' _ _).mp hl; simp) (by simp) h
  funext i
  exact List.ofFn_injective (congrFun (List.ofFn_injective hL) i)

/-- **The squeeze link.** From a full squeeze position at the block `x`, a squeeze of `m` rates
on `O` returns the elements of `walkRates O x m`, in order. -/
theorem squeeze_run_eq_flatRates (O : Block F r c → Block F r c) (m : ℕ) (st : DState F r c)
    (hfull : st.squeezePos = Fin.last r) :
    ((squeeze st (m * r)).run O).1 = flatRates (walkRates O st.block m) := by
  rcases Nat.eq_zero_or_pos r with rfl | hr
  · have hnil : flatRates (walkRates O st.block m) = [] :=
      List.eq_nil_of_length_eq_zero (by rw [length_flatRates, Nat.mul_zero])
    rw [hnil]
    rfl
  · rw [squeeze_run_blocks O hr m st hfull, flatRates]
    refine congrArg List.flatten (List.ext_getElem (by simp [walk_length]) fun i h₁ h₂ => ?_)
    have hi : i < (walk O st.block m).length := by simpa using h₁
    simp [walkRates, List.getElem?_eq_getElem hi]

/-- From a full squeeze position at the block `x`, a squeeze of `n ≤ m r` elements on `O`
returns the first `n` elements of `walkRates O x m`. -/
theorem squeeze_run_eq_take (O : Block F r c → Block F r c) {m n : ℕ} (hn : n ≤ m * r)
    (st : DState F r c) (hfull : st.squeezePos = Fin.last r) :
    ((squeeze st n).run O).1 = (flatRates (walkRates O st.block m)).take n := by
  rw [← squeeze_run_eq_flatRates O m st hfull]
  obtain ⟨k, hk⟩ := Nat.exists_eq_add_of_le hn
  rw [hk, squeeze_run_add, List.take_left' (length_squeeze_run O n st)]

/-- The `n` elements the sponge squeezes on `O` from the block `x` at a full squeeze position. -/
def squeezed (O : Block F r c → Block F r c) (x : Block F r c) (n : ℕ) : List F :=
  ((squeeze (⟨x, 0, Fin.last r⟩ : DState F r c) n).run O).1

/-- A squeeze from a full squeeze position depends on the state through its block alone. -/
theorem squeeze_run_eq_squeezed (O : Block F r c → Block F r c) {m n : ℕ} (hn : n ≤ m * r)
    (st : DState F r c) (hfull : st.squeezePos = Fin.last r) :
    ((squeeze st n).run O).1 = squeezed O st.block n := by
  rw [squeezed, squeeze_run_eq_take O hn st hfull, squeeze_run_eq_take O hn _ rfl]

omit [Zero F] in
theorem drop_eq_ofFn_getD (d : F) {L : ℕ} (l : List F) (hl : l.length = L) (n : ℕ) :
    l.drop n = List.ofFn fun j : Fin (L - n) => l.getD (n + j) d := by
  refine List.ext_getElem (by simp [hl]) fun i h₁ h₂ => ?_
  have hi : n + i < l.length := by
    rw [List.length_drop] at h₁
    omega
  simp [List.getElem?_eq_getElem hi]

variable [Fintype F] [DecidableEq F]

/-- **Rates by their first elements.** The tuples of `m` rates whose first `n` elements, in
order, are in `B` number at most `#B · |F|^(m r − n)`. -/
theorem card_flatRates_take_mem_le (m n : ℕ) (B : Finset (List F)) :
    #{w : Fin m → Fin r → F | (flatRates w).take n ∈ B} ≤
      #B * Fintype.card F ^ (m * r - n) := by
  have hcard : #(B ×ˢ (univ : Finset (Fin (m * r - n) → F))) =
      #B * Fintype.card F ^ (m * r - n) := by
    rw [card_product, card_univ, Fintype.card_fun, Fintype.card_fin]
  rw [← hcard]
  refine card_le_card_of_injOn
    (fun w => ((flatRates w).take n, fun j : Fin (m * r - n) => (flatRates w).getD (n + j) 0))
    (fun w hw => mem_coe.mpr (mem_product.mpr ⟨(mem_filter.mp (mem_coe.mp hw)).2, mem_univ _⟩))
    (fun w₁ _ w₂ _ heq => flatRates_injective ?_)
  simp only [Prod.mk.injEq] at heq
  rw [← List.take_append_drop n (flatRates w₁), ← List.take_append_drop n (flatRates w₂),
    drop_eq_ofFn_getD 0 _ (length_flatRates w₁), drop_eq_ofFn_getD 0 _ (length_flatRates w₂),
    heq.1, heq.2]

variable {α : Type*}

/-- The event of a squeezed challenge at a query: a forward query at a state the known pairs do
not answer, from which the sponge squeezes `n` elements in the bad set that the known pairs and
the state name. -/
def squeezeEvent (n : ℕ)
    (bad : List (Block F r c × Block F r c) → Block F r c → Finset (List F)) :
    PermutationVisits.Test (Block F r c) α Unit :=
  fun t _ h p _ => ∃ x, t = .inl x ∧ x ∉ h.map Prod.fst ∧ squeezed p x n ∈ bad h x

open Classical in
/-- **A squeezed challenge of several blocks is one draw.** A computation of at most `Q` forward
and backward queries, with `Q + m` at most the number of states, makes a forward query, which the
earlier pairs do not answer, at a state from which the sponge squeezes `n ≤ m r` elements in a
bad set of at most `β` lists, on at most a `Q · walkRate` share of the permutations, with
`β · |F|^(m r − n)` bad tuples of rates. -/
theorem card_squeezeEvent_le (m n β : ℕ) (hn : n ≤ m * r)
    (bad : List (Block F r c × Block F r c) → Block F r c → Finset (List F))
    (hβ : ∀ h x, #(bad h x) ≤ β)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) α} {Q : ℕ} (hA : A.QueryBound Q)
    (hroom : Q + m ≤ Fintype.card (Block F r c)) :
    (#{σ : Equiv.Perm (Block F r c) |
        PermutationVisits.visits (squeezeEvent n bad) A [] σ ()} : ℚ) ≤
      Q * walkRate (Fintype.card (Block F r c)) (Fintype.card (Fin r → F))
          (Fintype.card (Fin c → F)) Q m (β * Fintype.card F ^ (m * r - n)) *
        (Fintype.card (Block F r c)).factorial := by
  set bad' : List (Block F r c × Block F r c) → Block F r c → Finset (Fin m → Fin r → F) :=
    fun h x => univ.filter fun w => (flatRates w).take n ∈ bad h x with hbad'
  have hβ' : ∀ h x, #(bad' h x) ≤ β * Fintype.card F ^ (m * r - n) := fun h x =>
    (card_flatRates_take_mem_le m n (bad h x)).trans (Nat.mul_le_mul_right _ (hβ h x))
  refine le_trans ?_ (card_walkEvent_le m _ bad' hβ' hA hroom)
  refine Nat.cast_le.mpr (card_le_card fun σ hσ => ?_)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  refine PermutationVisits.visits_mono (fun t k h p u => ?_) A [] σ () hσ
  rintro ⟨x, hx, unseen, hmem⟩
  refine ⟨x, hx, unseen, ?_⟩
  simp only [hbad', mem_filter, mem_univ, true_and]
  rwa [squeezed, squeeze_run_eq_take p hn _ rfl] at hmem

end Duplex

end ProtogaLattice.RoK
