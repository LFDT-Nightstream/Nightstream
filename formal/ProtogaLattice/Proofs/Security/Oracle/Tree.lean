import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Piecewise
import Mathlib.Algebra.BigOperators.Group.Finset.Sigma
import Mathlib.Algebra.Group.Action.Defs
import Mathlib.Algebra.BigOperators.Group.List.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Finset.Prod
import Mathlib.Data.Rat.Cast.Order
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# Trees of transcripts and the knowledge error of special-sound protocols

[AFK22]: T. Attema, S. Fehr, M. Klooß, "Fiat–Shamir transformation of multi-round interactive
proofs (extended version)", Journal of Cryptology 36(4), article 36, 2023; conference version in
TCC 2022, LNCS 13747, pp. 113–142, which the paper cites (line 816). [ACK21]: T. Attema,
R. Cramer, L. Kohl, "A compressed Σ-protocol theory for lattices", CRYPTO 2021, ePrint 2021/307,
Version 3 (October 14, 2021). Their theorems take special soundness on trees to knowledge
soundness; this project proves the premise for v1's step (`Protocols.stack_step_tree_extract`) and
cites the theorems.

A round `(k, N)` is a challenge drawn uniformly from a set of size `N`, below which a tree of
transcripts (AFK22 Definition 6) has `k` children with pairwise distinct challenges.

* `knowledgeError rounds` is `Er(k; N) = 1 − ∏_i (1 − (k_i − 1)/N_i)`, AFK22's Equation (1) and
  ACK21's Theorem 1 with Remark 1.
* `treeSize rounds` is `K = ∏_i k_i`. ACK21 Lemma 5 finds a tree with an expected number of at
  most `K` prover calls; AFK22 Proposition 2 makes at most `K + Q (K − 1)` queries for the
  Fiat–Shamir transform against `Q`-query provers.
* `knowledgeError_le_sum`: `Er(k; N) ≤ ∑_i (k_i − 1)/N_i`, ACK21's inequality (2).
* `exists_tree3` and `exists_tree1`: if fewer than `∏_i (N + 1 − k_i)` challenge tuples reject,
  that is, if the accepted fraction exceeds `Er`, then a tree of accepting transcripts with these
  arities exists (`knowledgeError_lt_iff3`). This is the counting part of ACK21 Lemma 5, for a
  deterministic prover. The efficient search for the tree is not formalized.
-/

namespace ProtogaLattice.RoK

open Finset

/-- AFK22's knowledge error `Er(k; N) = 1 − ∏_i (1 − (k_i − 1)/N_i)` (Equation (1)) for the
rounds `(k_i, N_i)`. -/
def knowledgeError (rounds : List (ℕ × ℕ)) : ℚ :=
  1 - (rounds.map fun r => 1 - ((r.1 : ℚ) - 1) / r.2).prod

/-- The number of transcripts `K = ∏_i k_i` of a tree with the arities of `rounds`. -/
def treeSize (rounds : List (ℕ × ℕ)) : ℕ :=
  (rounds.map Prod.fst).prod

theorem knowledgeError_nil : knowledgeError [] = 0 := by
  simp [knowledgeError]

theorem knowledgeError_cons (r : ℕ × ℕ) (rounds : List (ℕ × ℕ)) :
    knowledgeError (r :: rounds) =
      1 - (1 - ((r.1 : ℚ) - 1) / r.2) * (1 - knowledgeError rounds) := by
  simp [knowledgeError]

/-- `Er(k; N) ≤ 1` when `1 ≤ k_i ≤ N_i`. -/
theorem knowledgeError_le_one :
    ∀ rounds : List (ℕ × ℕ), (∀ r ∈ rounds, 1 ≤ r.1 ∧ r.1 ≤ r.2) → knowledgeError rounds ≤ 1
  | [], _ => by simp [knowledgeError_nil]
  | r :: rounds, h => by
    have hrest := knowledgeError_le_one rounds fun x hx => h x (List.mem_cons_of_mem r hx)
    obtain ⟨hk, hkN⟩ := h r List.mem_cons_self
    have hN : (0 : ℚ) < r.2 := by exact_mod_cast (show 0 < r.2 by omega)
    have ha1 : ((r.1 : ℚ) - 1) / r.2 ≤ 1 := by
      rw [div_le_one hN]
      have : (r.1 : ℚ) ≤ r.2 := by exact_mod_cast hkN
      linarith
    rw [knowledgeError_cons]
    nlinarith

/-- ACK21's inequality (2): `0 ≤ Er(k; N) ≤ ∑_i (k_i − 1)/N_i` when `1 ≤ k_i ≤ N_i`. -/
theorem knowledgeError_le_sum :
    ∀ rounds : List (ℕ × ℕ), (∀ r ∈ rounds, 1 ≤ r.1 ∧ r.1 ≤ r.2) →
      0 ≤ knowledgeError rounds ∧
        knowledgeError rounds ≤ (rounds.map fun r => ((r.1 : ℚ) - 1) / r.2).sum
  | [], _ => by simp [knowledgeError_nil]
  | r :: rounds, h => by
    have hrest : ∀ x ∈ rounds, 1 ≤ x.1 ∧ x.1 ≤ x.2 := fun x hx => h x (List.mem_cons_of_mem r hx)
    obtain ⟨h0, h1⟩ := knowledgeError_le_sum rounds hrest
    have hE1 := knowledgeError_le_one rounds hrest
    obtain ⟨hk, hkN⟩ := h r List.mem_cons_self
    have hN : (0 : ℚ) < r.2 := by exact_mod_cast (show 0 < r.2 by omega)
    have ha0 : 0 ≤ ((r.1 : ℚ) - 1) / r.2 :=
      div_nonneg (by rw [sub_nonneg]; exact_mod_cast hk) hN.le
    have ha1 : ((r.1 : ℚ) - 1) / r.2 ≤ 1 := by
      rw [div_le_one hN]
      have : (r.1 : ℚ) ≤ r.2 := by exact_mod_cast hkN
      linarith
    rw [knowledgeError_cons, List.map_cons, List.sum_cons]
    constructor <;> nlinarith

/-! ## Trees exist above the knowledge error -/

/-- One level of a tree. If the `rej c` sum to less than `(|C| + 1 − k) P`, at least `k`
elements of `C` have `rej c < P`. -/
theorem le_card_filter_lt_of_sum_lt {ι : Type*} (C : Finset ι) (rej : ι → ℕ) (k P : ℕ)
    (h : ∑ c ∈ C, rej c < (C.card + 1 - k) * P) : k ≤ (C.filter fun c => rej c < P).card := by
  by_contra hlt
  have hsplit := card_filter_add_card_filter_not (s := C) fun c => rej c < P
  have hbad : (C.card + 1 - k) * P ≤ ∑ c ∈ C, rej c :=
    calc (C.card + 1 - k) * P ≤ (C.filter fun c => ¬ rej c < P).card * P :=
          Nat.mul_le_mul_right _ (by omega)
      _ = ∑ _c ∈ C.filter (fun c => ¬ rej c < P), P := by rw [sum_const, smul_eq_mul]
      _ ≤ ∑ c ∈ C.filter (fun c => ¬ rej c < P), rej c :=
          sum_le_sum fun c hc => by rw [mem_filter] at hc; omega
      _ ≤ ∑ c ∈ C, rej c := sum_le_sum_of_subset (filter_subset _ _)
  omega

/-- A one-round tree: if fewer than `|C| + 1 − k` challenges reject, at least `k` accept. -/
theorem exists_tree1 {ι : Type*} (C : Finset ι) (acc : ι → Prop) [DecidablePred acc] (k : ℕ)
    (h : (C.filter fun c => ¬ acc c).card < C.card + 1 - k) :
    k ≤ (C.filter acc).card := by
  have := card_filter_add_card_filter_not (s := C) acc
  omega

theorem card_filter_product_three {ι : Type*} (C : Finset ι) (p : ι → ι → ι → Prop)
    [∀ a b c, Decidable (p a b c)] :
    ((C ×ˢ C ×ˢ C).filter fun x => p x.1 x.2.1 x.2.2).card =
      ∑ a ∈ C, ∑ b ∈ C, (C.filter fun c => p a b c).card := by
  simp only [card_filter, sum_product]

/-- A three-round tree (ACK21 Lemma 5's counting, for a deterministic prover). If fewer than
`(N + 1 − k_1)(N + 1 − k_2)(N + 1 − k_3)` of the `N^3` challenge triples of `C` reject, with
`N = |C|`, then there are `k_1` first challenges, under each `k_2` second challenges, and under
each of those `k_3` third challenges, all in `C`, whose transcripts accept. -/
theorem exists_tree3 {ι : Type*} (C : Finset ι) (acc : ι → ι → ι → Prop)
    [∀ a b c, Decidable (acc a b c)] (k₁ k₂ k₃ : ℕ)
    (h : ((C ×ˢ C ×ˢ C).filter fun x => ¬ acc x.1 x.2.1 x.2.2).card <
      (C.card + 1 - k₁) * (C.card + 1 - k₂) * (C.card + 1 - k₃)) :
    ∃ (S₁ : Finset ι) (S₂ : ι → Finset ι) (S₃ : ι → ι → Finset ι),
      S₁ ⊆ C ∧ k₁ ≤ S₁.card ∧ (∀ a ∈ S₁, S₂ a ⊆ C ∧ k₂ ≤ (S₂ a).card) ∧
      (∀ a ∈ S₁, ∀ b ∈ S₂ a, S₃ a b ⊆ C ∧ k₃ ≤ (S₃ a b).card) ∧
      ∀ a ∈ S₁, ∀ b ∈ S₂ a, ∀ c ∈ S₃ a b, acc a b c := by
  set rej₃ : ι → ι → ℕ := fun a b => (C.filter fun c => ¬ acc a b c).card
  set rej₂ : ι → ℕ := fun a => ∑ b ∈ C, rej₃ a b
  set P₃ := C.card + 1 - k₃
  set P₂ := (C.card + 1 - k₂) * P₃
  refine ⟨C.filter fun a => rej₂ a < P₂, fun a => C.filter fun b => rej₃ a b < P₃,
    fun a b => C.filter fun c => acc a b c, filter_subset _ _, ?_, fun a ha => ⟨filter_subset _ _,
      le_card_filter_lt_of_sum_lt C (rej₃ a) k₂ P₃ (mem_filter.mp ha).2⟩,
    fun a _ b hb => ⟨filter_subset _ _, exists_tree1 C (acc a b) k₃ (mem_filter.mp hb).2⟩,
    fun a _ b _ c hc => (mem_filter.mp hc).2⟩
  refine le_card_filter_lt_of_sum_lt C rej₂ k₁ P₂ ?_
  rw [card_filter_product_three C fun a b c => ¬ acc a b c] at h
  calc ∑ a ∈ C, rej₂ a = ∑ a ∈ C, ∑ b ∈ C, (C.filter fun c => ¬ acc a b c).card := rfl
    _ < (C.card + 1 - k₁) * (C.card + 1 - k₂) * (C.card + 1 - k₃) := h
    _ = (C.card + 1 - k₁) * P₂ := by rw [mul_assoc]

/-- The accepted fraction of the `N^3` triples exceeds `Er((k_1, k_2, k_3); N)` exactly when
fewer than `(N + 1 − k_1)(N + 1 − k_2)(N + 1 − k_3)` triples reject, for `1 ≤ N` and
`k_i ≤ N + 1`. -/
theorem knowledgeError_lt_iff3 {N k₁ k₂ k₃ acc rej : ℕ} (hN : 1 ≤ N) (h₁ : k₁ ≤ N + 1)
    (h₂ : k₂ ≤ N + 1) (h₃ : k₃ ≤ N + 1) (hsum : acc + rej = N ^ 3) :
    knowledgeError [(k₁, N), (k₂, N), (k₃, N)] < (acc : ℚ) / N ^ 3 ↔
      rej < (N + 1 - k₁) * (N + 1 - k₂) * (N + 1 - k₃) := by
  have hN' : (0 : ℚ) < N := by exact_mod_cast (show 0 < N by omega)
  have hfac : ∀ k : ℕ, k ≤ N + 1 → (1 - ((k : ℚ) - 1) / N) = ((N + 1 - k : ℕ) : ℚ) / N :=
    fun k hk => by
      rw [Nat.cast_sub hk]
      push_cast
      field_simp
      ring
  have hacc : (acc : ℚ) = (N : ℚ) ^ 3 - rej := by
    have : ((acc + rej : ℕ) : ℚ) = ((N ^ 3 : ℕ) : ℚ) := by rw [hsum]
    push_cast at this
    linarith
  simp only [knowledgeError, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, mul_one,
    hfac k₁ h₁, hfac k₂ h₂, hfac k₃ h₃]
  rw [hacc]
  constructor
  · intro hlt
    have hlt' : ((rej : ℕ) : ℚ) < ((N + 1 - k₁ : ℕ) : ℚ) * ((N + 1 - k₂ : ℕ) : ℚ) *
        ((N + 1 - k₃ : ℕ) : ℚ) := by
      have h3 : (0 : ℚ) < (N : ℚ) ^ 3 := pow_pos hN' 3
      rw [lt_div_iff₀ h3] at hlt
      field_simp at hlt
      nlinarith
    exact_mod_cast hlt'
  · intro hlt
    have hlt' : ((rej : ℕ) : ℚ) < ((N + 1 - k₁ : ℕ) : ℚ) * ((N + 1 - k₂ : ℕ) : ℚ) *
        ((N + 1 - k₃ : ℕ) : ℚ) := by exact_mod_cast hlt
    have h3 : (0 : ℚ) < (N : ℚ) ^ 3 := pow_pos hN' 3
    rw [lt_div_iff₀ h3]
    field_simp
    nlinarith

end ProtogaLattice.RoK
