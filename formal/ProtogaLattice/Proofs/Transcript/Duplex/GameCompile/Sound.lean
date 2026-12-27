import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Simulate
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Lazy
import ProtogaLattice.Proofs.Transcript.Duplex.CompileTarget

/-!
# The compiled game is as sound as its state-restoration experiment

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

Chiesa and Orrù, "A Fiat-Shamir Transformation From Duplex Sponges" (ePrint 2025/536),
Theorem 6.1: the soundness error of the compiled argument against an adversary of `Q`
permutation queries is at most the state-restoration soundness error of the interactive argument
and a term for the collisions of the sponge. This module proves that statement for a
`Compression.Game` compiled as in `Spec.Transcript.Duplex.GameCompile`, as a count of
permutations.

* `Game.compiled_le_restoreValue`: for a game whose draws each read an element and come at most
  `D` in a row, the share of the permutations on which a `Q`-query adversary makes the compiled
  verifier accept with a result in `E` is at most `permSlack` times the value of the
  state-restoration experiment with `D` restorations for each of the `Q` queries and the
  verifier's calls, and the capacity collisions of that many queries.
  `Game.compiled_le_restore`: one strategy attains that value.
* `Game.compiled_le_density`: with `Game.restore_sound`, for a game whose paths off the bad sets
  end in `P` and whose bad sets have density at most `ε`, the share with a result outside `P` is
  at most `permSlack · D · N · ε` and the collisions. `Game.compiled_le_density_closed` replaces
  the slack by `1/(1 − N²/|F|^(r + c))` (`permSlack_mul_le`).

The proof counts in two parts. On the permutations with a capacity collision the existing bound
`capCollision_le` applies. On the others, `card_win_le_potential` compares the permutation with
independent uniform answers, for the simulator of `GameCompile.Simulate` and the potential
`pendValue`.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α : Type} {F : Type}

theorem Codec.finiteRecv [Finite F] : ∀ (g : Game α), Codec F g → FiniteRecv g
  | pure _, _ => trivial
  | draw _C _bad next, ⟨_, _, cods⟩ => fun c => finiteRecv (next c) (cods c)
  | recv _M next, ⟨_, enc, cods⟩ =>
    ⟨Codec.finite_recv enc, fun m => finiteRecv (next m) (cods m)⟩

theorem permSlack_eq_slackFrom (S N : ℕ) : permSlack S N = slackFrom S 0 N := by
  simp [permSlack, slackFrom]

theorem permSlack_nonneg (S N : ℕ) : 0 ≤ permSlack S N :=
  prod_nonneg fun _ _ => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)

theorem permSlack_pos {S N : ℕ} (hN : N ≤ S) : 0 < permSlack S N := by
  refine prod_pos fun k hk => ?_
  have lt : k < S := (mem_range.mp hk).trans_le hN
  have top : (0 : ℝ) < S := by exact_mod_cast (by omega : 0 < S)
  have bottom : (0 : ℝ) < ((S - k : ℕ) : ℝ) := by exact_mod_cast (by omega : 0 < S - k)
  exact div_pos top bottom

/-- **A closed form of the slack.** For `N ≤ S`, the slack times `1 − N²/S` is at most one. -/
theorem permSlack_mul_le (S N : ℕ) (hN : N ≤ S) (hS : 0 < S) :
    permSlack S N * (1 - (N : ℝ) ^ 2 / S) ≤ 1 := by
  induction N with
  | zero => simp [permSlack]
  | succ n ih =>
    have le := ih (by omega)
    have pos := permSlack_pos (show n ≤ S by omega)
    have hSr : (0 : ℝ) < S := by exact_mod_cast hS
    have step : permSlack S (n + 1) = permSlack S n * ((S : ℝ) / ((S - n : ℕ) : ℝ)) := by
      unfold permSlack
      rw [prod_range_succ]
    have cast : ((S - n : ℕ) : ℝ) = (S : ℝ) - n := by rw [Nat.cast_sub (by omega)]
    have hSn : (0 : ℝ) < (S : ℝ) - n := by
      rw [← cast]
      exact_mod_cast (by omega : 0 < S - n)
    have hnS : (n : ℝ) + 1 ≤ S := by exact_mod_cast hN
    have one : (S : ℝ) / (S - n) * (1 - ((n + 1 : ℕ) : ℝ) ^ 2 / S) ≤ 1 - (n : ℝ) ^ 2 / S := by
      rw [div_mul_eq_mul_div, div_le_iff₀ hSn]
      push_cast
      field_simp
      nlinarith [sq_nonneg (n : ℝ),
        mul_nonneg (Nat.cast_nonneg (α := ℝ) n) (Nat.cast_nonneg (α := ℝ) n)]
    rw [step, cast]
    calc permSlack S n * (S / (S - n)) * (1 - ((n + 1 : ℕ) : ℝ) ^ 2 / S)
        = permSlack S n * (S / (S - n) * (1 - ((n + 1 : ℕ) : ℝ) ^ 2 / S)) := by ring
      _ ≤ permSlack S n * (1 - (n : ℝ) ^ 2 / S) := mul_le_mul_of_nonneg_left one pos.le
      _ ≤ 1 := le

/-- For `N² < S`, the slack is at most `1/(1 − N²/S)`. -/
theorem permSlack_le_inv {S N : ℕ} (hsq : N ^ 2 < S) :
    permSlack S N ≤ 1 / (1 - (N : ℝ) ^ 2 / S) := by
  have hS : 0 < S := by omega
  have hN : N ≤ S := (Nat.le_self_pow two_ne_zero N).trans hsq.le
  have room : (0 : ℝ) < 1 - (N : ℝ) ^ 2 / S := by
    have top : (0 : ℝ) < S := by exact_mod_cast hS
    rw [sub_pos, div_lt_one top]
    exact_mod_cast hsq
  rw [le_div_iff₀ room]
  exact permSlack_mul_le S N hN hS

section Sound

variable [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ} {g : Game α} {cod : Codec F g}
  {tag : Fin c → F} {roots : Finset (Fin c → F)}

/-- A transcript plays on `σ` to the result of the run, which is in `E`, with calls among the
pairs. -/
def Wins (g : Game α) (cod : Codec F g) (tag : Fin c → F) (E : α → Prop) (res : Option α)
    (h : List (Block F r c × Block F r c)) (σ : Perm (Block F r c)) : Prop :=
  ∃ a, res = some a ∧ E a ∧ ∃ (tr : List (Item F)) (st : DState F r c)
    (T : List (Block F r c × Block F r c)),
    play g cod tag σ tr = some (⟨Game.pure a, ()⟩, st, T) ∧ ∀ e ∈ T, e ∈ h

omit [Fintype F] [DecidableEq F] in
/-- Where the compiled verifier accepts the adversary's proof with a result in `E`, a transcript
plays to that result with calls among the pairs that the run revealed. -/
theorem wins_of_compiledFails {E : α → Prop}
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {σ : Perm (Block F r c)}
    (fails : CompiledFails g tag cod E A σ) :
    Wins g cod tag E ((A.bind fun proof => compiledVerify g tag cod proof).run (PermQuery.answer σ))
      (known [] ((A.bind fun proof => compiledVerify g tag cod proof).trace (PermQuery.answer σ))) σ := by
  obtain ⟨a, hrun, inE⟩ := fails
  have accepted : (compiledRun g cod (Duplex.init tag) (A.run (PermQuery.answer σ))).run σ = some a := by
    rw [compiledVerify, OracleComp.run_mapQuery] at hrun
    exact hrun
  obtain ⟨tr, st, hplay⟩ := replay g cod (Duplex.init tag) (A.run (PermQuery.answer σ)) [] [] a
    (play_nil g cod tag σ) accepted
  refine ⟨a, by rw [OracleComp.run_bind]; exact hrun, inE, tr, st, _, hplay, fun e he => ?_⟩
  rw [mem_known]
  refine Or.inr ⟨(Sum.inl e.1, e.2), ?_, rfl⟩
  rw [OracleComp.trace_bind, compiledVerify, OracleComp.trace_mapQuery]
  exact List.mem_append_right _ (List.mem_map.mpr ⟨e, he, rfl⟩)

/-- **The simulator's step at a fresh query.** For each answer whose capacity is not known it
keeps the invariant, and the value after it, averaged over a uniform answer, is at most the value
with `D` more restorations, for runs of at most `D` draws. -/
theorem simulate_fresh {D : ℕ} (htag : tag ∈ roots) (positive : Codec.Positive g cod)
    (runs : RunsLe D g 0) (hr : 0 < r)
    (V : Value g) (h : List (Block F r c × Block F r c)) (x : Log α × List (PendingDraw α F r c))
    (t : PermQuery (Block F r c)) (n : ℕ) (inv : Inv g cod tag roots h x)
    (unknown : ¬ Known h t) :
    ∃ upd : Block F r c → Log α × List (PendingDraw α F r c),
      (∀ u, u ∉ capEsc roots h t → (∃ σ : Perm (Block F r c), Agrees σ (reveal t u :: h)) →
        Inv g cod tag roots (reveal t u :: h) (upd u)) ∧
      𝔼 u, (if u ∈ capEsc roots h t then 0 else pendValue V (D * n) (upd u).2 (upd u).1) ≤
        pendValue V (D * (n + 1)) x.2 x.1 := by
  refine ⟨simulate g cod tag h x t, fun u hu consistent => ?_, ?_⟩
  · have hc : u.2 ∉ knownCaps roots h t := fun mem => hu (by simp [capEsc, mem])
    cases t with
    | inl y => exact inv.forward htag positive hr unknown hc consistent
    | inr y => exact inv.backward htag hc consistent
  · have dropped : 𝔼 u, (if u ∈ capEsc roots h t then 0
          else pendValue V (D * n) (simulate g cod tag h x t u).2
            (simulate g cod tag h x t u).1) ≤
        𝔼 u, pendValue V (D * n) (simulate g cod tag h x t u).2
          (simulate g cod tag h x t u).1 :=
      expect_le_expect fun u _ => by
        split
        · exact pendValue_nonneg V (D * n) _ _
        · exact le_rfl
    refine dropped.trans ?_
    rw [Nat.mul_succ]
    cases t with
    | inl y => exact expect_simulate_le htag positive runs hr V (D * n) inv unknown
    | inr y =>
      simp only [simulate]
      rw [Fintype.expect_const]
      exact pendValue_le_add V (D * n) D x.2 x.1

open Classical in
/-- **The compile theorem** (Chiesa and Orrù, ePrint 2025/536, Theorem 6.1, for a
`Compression.Game`). Let `cod` be a codec of `g` whose draws each read an element, let no more
than `D` draws of `g` follow one another with no message between, let the rate be positive and
`tag` be among the roots. For an adversary of at most `Q` permutation queries, with
`N = Q + calls g cod r` at most `|F|^r` and `2 ≤ |F|^c`, the share of the permutations on which
the compiled verifier accepts the adversary's proof with a result in `E` is at most `permSlack`
times the value of the state-restoration experiment of `g` with `D · N` restorations, the supremum
over its strategies of the probability of ending on a counted path with a result in `E`, plus the
capacity collisions `(N² + #roots · N)/(|F|^c − 1)`. -/
theorem compiled_le_restoreValue (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0)
    (hr : 0 < r) (htag : tag ∈ roots) (E : α → Prop)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q : ℕ}
    (hA : A.QueryBound Q) (hN : Q + calls g cod r ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) :
    (#{σ : Perm (Block F r c) | CompiledFails g tag cod E A σ} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) (Q + calls g cod r) *
          restoreValue g E (D * (Q + calls g cod r)) [] +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
          (Q + calls g cod r) : ℚ) : ℝ) := by
  generalize hNdef : Q + calls g cod r = N at hN ⊢
  have hB : (A.bind fun proof => compiledVerify g tag cod proof).QueryBound N := by
    rw [← hNdef]
    exact hA.bind (OracleComp.Ensures.of_forall (fun _ => trivial) A) fun proof (_ : True) =>
      compiledVerify_queryBound g tag cod proof
  have cardR : Fintype.card (Fin r → F) = Fintype.card F ^ r := by simp
  have cardC : Fintype.card (Fin c → F) = Fintype.card F ^ c := by simp
  have cardS : Fintype.card (Block F r c) = Fintype.card F ^ r * Fintype.card F ^ c := by
    rw [Fintype.card_prod, cardR, cardC]
  have room : #(dom ([] : List (Block F r c × Block F r c))) + N ≤
      Fintype.card (Block F r c) := by
    rw [cardS]
    simp only [dom, List.map_nil, List.toFinset_nil, card_empty, Nat.zero_add]
    exact hN.trans (Nat.le_mul_of_pos_right _ (by omega))
  have won := card_win_le_potential (capEsc roots) (Inv g cod tag roots)
    (fun n x => pendValue (Value.ofEvent g E) (D * n) x.2 x.1) (Wins g cod tag E)
    (fun n x => pendValue_nonneg (Value.ofEvent g E) (D * n) x.2 x.1)
    (fun n x => pendValue_mono (Value.ofEvent g E) (D * n) (Nat.mul_le_mul_left D n.le_succ)
      x.2 x.1)
    (fun h x p inv known => inv.again known)
    (fun h x t n inv unknown _ =>
      simulate_fresh htag positive runs hr (Value.ofEvent g E) h x t n inv unknown)
    (fun h x n b σ inv hσ wins => by
      obtain ⟨a, -, inE, tr, st, T, hplay, sub⟩ := wins
      exact one_le_of_play (Value.ofEvent g E) (D * n) inv hσ hplay sub fun log p walked =>
        one_le_restoreValue g E (D * n) walked inE)
    hB [] ([], []) (Inv.nil positive hr) room
  have escaped := capCollision_le roots hB (by rw [cardR]; exact hN) (by rw [cardC]; exact hC)
  have cover : #{σ : Perm (Block F r c) | CompiledFails g tag cod E A σ} ≤
      #{σ : Perm (Block F r c) |
          PermEscapes (capEsc roots) (A.bind fun proof => compiledVerify g tag cod proof) [] σ} +
        #{σ : Perm (Block F r c) | Agrees σ [] ∧
          ¬ PermEscapes (capEsc roots) (A.bind fun proof => compiledVerify g tag cod proof) [] σ ∧
          Wins g cod tag E ((A.bind fun proof => compiledVerify g tag cod proof).run (PermQuery.answer σ))
            (known [] ((A.bind fun proof => compiledVerify g tag cod proof).trace (PermQuery.answer σ)))
            σ} := by
    refine (card_le_card fun σ hσ => ?_).trans (card_union_le _ _)
    simp only [mem_filter, mem_univ, true_and, mem_union] at hσ ⊢
    by_cases esc :
        PermEscapes (capEsc roots) (A.bind fun proof => compiledVerify g tag cod proof) [] σ
    · exact Or.inl esc
    · exact Or.inr ⟨by simp [Agrees], esc, wins_of_compiledFails hσ⟩
  have positive : (0 : ℝ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have all : (#{σ : Perm (Block F r c) | Agrees σ []} : ℝ) =
      (Fintype.card (Block F r c)).factorial := by
    rw [filter_true_of_mem fun σ _ => by simp [Agrees], card_univ, Fintype.card_perm]
  have collisions : (#{σ : Perm (Block F r c) |
        PermEscapes (capEsc roots) (A.bind fun proof => compiledVerify g tag cod proof) [] σ} :
        ℝ) ≤
      ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c) N : ℚ) : ℝ) *
        (Fintype.card (Block F r c)).factorial := by
    rw [← div_le_iff₀ positive]
    have bound : (#{σ : Perm (Block F r c) | PermEscapes (capEsc roots)
          (A.bind fun proof => compiledVerify g tag cod proof) [] σ} : ℚ) /
          (Fintype.card (Block F r c)).factorial ≤
        Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c) N := by
      refine escaped.trans (le_of_eq ?_)
      simp [Duplex.spongeError, cardC]
    have cast := (Rat.cast_le (K := ℝ)).mpr bound
    rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast] at cast
    exact cast
  rw [div_le_iff₀ positive, add_mul, permSlack_eq_slackFrom]
  rw [all] at won
  simp only [dom, List.map_nil, List.toFinset_nil, card_empty] at won
  calc (#{σ : Perm (Block F r c) | CompiledFails g tag cod E A σ} : ℝ)
      ≤ ((#{σ : Perm (Block F r c) | PermEscapes (capEsc roots)
            (A.bind fun proof => compiledVerify g tag cod proof) [] σ} +
          #{σ : Perm (Block F r c) | Agrees σ [] ∧ ¬ PermEscapes (capEsc roots)
              (A.bind fun proof => compiledVerify g tag cod proof) [] σ ∧
            Wins g cod tag E
              ((A.bind fun proof => compiledVerify g tag cod proof).run (PermQuery.answer σ))
              (known [] ((A.bind fun proof => compiledVerify g tag cod proof).trace (PermQuery.answer σ)))
              σ} : ℕ) : ℝ) := by exact_mod_cast cover
    _ ≤ _ := by
      rw [Nat.cast_add, add_comm]
      exact add_le_add won collisions

open Classical in
/-- **One strategy attains the bound.** Under the hypotheses of `compiled_le_restoreValue`, some
strategy of the state-restoration experiment wins with the probability that bounds the share. -/
theorem compiled_le_restore (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0)
    (hr : 0 < r) (htag : tag ∈ roots) (E : α → Prop)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q : ℕ}
    (hA : A.QueryBound Q) (hN : Q + calls g cod r ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) :
    ∃ st : Strategy (Option α),
      (#{σ : Perm (Block F r c) | CompiledFails g tag cod E A σ} : ℝ) /
          (Fintype.card (Block F r c)).factorial ≤
        permSlack (Fintype.card (Block F r c)) (Q + calls g cod r) *
            prob st (restore g (D * (Q + calls g cod r)) [])
              (fun res => ∃ a, res = some a ∧ E a) +
          ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
            (Q + calls g cod r) : ℚ) : ℝ) := by
  refine ⟨greedy fun res => ∃ a, res = some a ∧ E a, ?_⟩
  rw [prob_greedy_restore (Codec.finiteRecv g cod) E]
  exact compiled_le_restoreValue g cod positive runs hr htag E hA hN hC

open Classical in
/-- **The counting form** (with `Game.restore_sound`). For a game whose paths off the bad sets end
in `P` and whose bad sets have density at most `ε`, under the hypotheses of
`compiled_le_restoreValue`, the share of the permutations on which the compiled verifier accepts
the adversary's proof with a result outside `P` is at most `permSlack · D · N · ε` plus the
capacity collisions, with `N = Q + calls g cod r`. -/
theorem compiled_le_density (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0)
    (hr : 0 < r) (htag : tag ∈ roots) (P : α → Prop) (avoids : g.Avoids P) {ε : ℝ}
    (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q : ℕ}
    (hA : A.QueryBound Q) (hN : Q + calls g cod r ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c) :
    (#{σ : Perm (Block F r c) | CompiledFails g tag cod (fun a => ¬ P a) A σ} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) (Q + calls g cod r) *
          (((D * (Q + calls g cod r) : ℕ) : ℝ) * ε) +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
          (Q + calls g cod r) : ℚ) : ℝ) := by
  obtain ⟨st, bound⟩ := compiled_le_restore g cod positive runs hr htag (fun a => ¬ P a) hA hN hC
  refine bound.trans (add_le_add (mul_le_mul_of_nonneg_left ?_ (permSlack_nonneg _ _)) le_rfl)
  have same : (fun res : Option α => ∃ a, res = some a ∧ ¬ P a) =
      fun res => ¬ ∀ a, res = some a → P a := funext fun res => propext (by simp)
  rw [same]
  exact restore_sound g st P ε avoids density nonneg (D * (Q + calls g cod r))

open Classical in
/-- **The counting form without the product.** Under the hypotheses of `compiled_le_density`,
with `N = Q + calls g cod r` and `N² < |F|^(r + c)`, the share is at most
`D · N · ε / (1 − N²/|F|^(r + c))` plus the capacity collisions. -/
theorem compiled_le_density_closed (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0)
    (hr : 0 < r) (htag : tag ∈ roots) (P : α → Prop) (avoids : g.Avoids P) {ε : ℝ}
    (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q : ℕ}
    (hA : A.QueryBound Q) (hN : Q + calls g cod r ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c)
    (hsq : (Q + calls g cod r) ^ 2 < Fintype.card (Block F r c)) :
    (#{σ : Perm (Block F r c) | CompiledFails g tag cod (fun a => ¬ P a) A σ} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      ((D * (Q + calls g cod r) : ℕ) : ℝ) * ε /
          (1 - ((Q + calls g cod r : ℕ) : ℝ) ^ 2 / Fintype.card (Block F r c)) +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
          (Q + calls g cod r) : ℚ) : ℝ) := by
  refine (compiled_le_density g cod positive runs hr htag P avoids density nonneg hA hN hC).trans
    (add_le_add ?_ le_rfl)
  rw [div_eq_mul_one_div, mul_comm]
  exact mul_le_mul_of_nonneg_left (permSlack_le_inv hsq) (mul_nonneg (Nat.cast_nonneg _) nonneg)

end Sound

end ProtogaLattice.Compression.Game
