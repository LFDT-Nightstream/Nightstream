import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Composed
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.JointValue

/-!
# The compiled game against provers that query the same permutation

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Game.compiled_le_restoreValue` (`Proofs.Transcript.Duplex.GameCompile.Sound`) bounds the compiled
verifier by the state-restoration experiment of the game, whose strategies ask no oracle: its
event reads the game's result and nothing of the permutation. Here the event reads the pairs
that the computation's queries revealed, and the bound is the value of the provers with
positions that query the same permutation (`jointValue`,
`Proofs.Transcript.Duplex.GameCompile.JointValue`). The sponge and whatever else the event
reads, such as a hash tree, share one permutation.

The simulator of `GameCompile.Simulate` answers a forward query at the block of a site with the
draws of the game. Every other fresh query is a query of the prover with positions to its own
permutation, and it stays a pair that its permutation answers. The prover's output is the
computation's result with all the pairs, those of the sites among them.

* `Site.chain`: the block of a site has a backtracking chain from the sponge's tag.
* `Simulated`: **the event of the prover with positions.** The game's result on its path is the
  verdict in its output; its output has `Fails` with the pairs it claims; the pairs that its
  queries revealed are among them; chains are unique among them; and each of them that its
  queries did not reveal is at a state with a backtracking chain from the sponge's tag. So a
  pair at a state whose chain starts from another root is a pair of the prover's permutation.
* `JointInv.fresh`: the invariant of the public state and the prover's pairs after a fresh
  answer, which `joint_fresh` and the simulator's bound
  (`Proofs.Transcript.Duplex.GameCompile.SimBound`) both use.
* `card_fails_le_of_wins`, `card_fails_le_jointValue`: from the count of the lazy game's wins
  to the share of the permutations, and **the bound** for a computation whose verdict is the
  result of a play of the compiled verifier with calls among its queries.
* `compiledThen`, `compiledThen_plays`, `compiledThen_queryBound`: the adversary's proof, the
  compiled verifier, and a computation after them that may query the permutation, such as the
  checks that an event reads.
* `compiled_le_jointValue`, `compiled_le_restorers`: the bound for that computation, and from a
  bound for every prover with positions.
* `Restorer.share_le_add`, `compiled_joint_composed`: with the game's own error taken out, as in
  `Game.compiled_composed`: `permSlack · (D · N · ε + δ)` plus the capacity collisions, where `δ`
  bounds the provers with positions whose path ends off the bad sets.

Scope. The event `Fails` reads the computation's result and the revealed pairs, and not the
permutation elsewhere. A check on the permutation enters as queries of the computation after
the verifier. The bound is `permSlack` times the value at `N` queries and `D · N` restorations,
plus the capacity collisions of `N` queries, for a computation of at most `N` queries.

What the prover with positions is given. In `Simulated` it chooses the pairs it claims at the
states with a chain from the sponge's tag: the simulator draws them, and the event does not say
that they were drawn. So the bound is of use for an event that reads the verifier's result and
the pairs on the chains of other roots, and for an event that reads the sponge's own pairs it
can be the trivial bound.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α β : Type} {F : Type}

section Chain

variable [AddCommGroup F] {r c : ℕ} {g : Game α} {cod : Codec F g} {tag : Fin c → F}
  {h : List (Block F r c × Block F r c)} {O : Block F r c → Block F r c}

/-- **The block of a site has a backtracking chain from the tag** among the pairs: the calls of
the play and of the draw's rates. -/
theorem Site.chain {roots : Finset (Fin c → F)} (htag : tag ∈ roots) {tr : List (Item F)}
    {K : Node α F} {st : DState F r c} {j : ℕ} {x : Block F r c}
    (site : Site g cod tag h O tr K st j x) :
    ∃ ch, BTChain roots h x ch ∧ chainRoot x ch = tag := by
  obtain ⟨T, len, hplay, -, -, sub, rfl⟩ := site
  obtain ⟨hst, hT⟩ := play_run hplay
  have follows := Duplex.follows_run O tag
    (tr.map Item.op ++ [.squeeze ((Duplex.rest st).length + j * r)])
  have calls : ∀ p ∈ (Duplex.run tag
      (tr.map Item.op ++ [.squeeze ((Duplex.rest st).length + j * r)])).trace O, p ∈ h := by
    have split := Duplex.callsOf_concat_squeeze tag O (tr.map Item.op)
      ((Duplex.rest st).length + j * r)
    rw [← hst, ← hT] at split
    intro p hp
    exact sub p (split ▸ hp)
  have ends : ((Duplex.run tag
      (tr.map Item.op ++ [.squeeze ((Duplex.rest st).length + j * r)])).run O).1 =
      ((Duplex.squeeze st ((Duplex.rest st).length + j * r)).run O).2 := by
    have := Duplex.endState_concat_squeeze tag O (tr.map Item.op)
      ((Duplex.rest st).length + j * r)
    rw [← hst] at this
    exact this
  rw [ends] at follows
  exact ⟨_, Duplex.btChain_follows follows calls (show BTChain roots h (0, tag) [] from htag),
    Duplex.chainRoot_follows (ch₀ := []) follows fun _ hx => hx⟩

end Chain

section Joint

variable [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ} {g : Game α} {cod : Codec F g}
  {tag : Fin c → F} {roots : Finset (Fin c → F)}

/-- **The event of the prover with positions that simulates a computation.** `real` are the pairs
that its queries revealed, its output is a result of the computation with the pairs it claims,
and `res` is the game's result on its path. -/
def Simulated (roots : Finset (Fin c → F)) (tag : Fin c → F) (verdict : β → Option α)
    (Fails : β → List (Block F r c × Block F r c) → Prop)
    (real : List (Block F r c × Block F r c)) (out : β × List (Block F r c × Block F r c))
    (res : Option α) : Prop :=
  (∃ a, res = some a ∧ verdict out.1 = some a) ∧ Fails out.1 out.2 ∧ (∀ p ∈ real, p ∈ out.2) ∧
    ChainsUnique roots out.2 ∧
    ∀ p ∈ out.2, p ∈ real ∨ ∃ ch, BTChain roots out.2 p.1 ch ∧ chainRoot p.1 ch = tag

variable (verdict : β → Option α) (Fails : β → List (Block F r c × Block F r c) → Prop)

/-- The value of the provers with positions of at most `nq` queries from the pairs `real`, as a
value of the experiment in the restorations left. -/
noncomputable def jointAt [Nonempty β] (g : Game α) (roots : Finset (Fin c → F))
    (tag : Fin c → F) (nq : ℕ) (real : List (Block F r c × Block F r c)) : Value g where
  val nr log := jointValue g (Simulated roots tag verdict Fails) nq nr real log
  nonneg nr log := jointValue_nonneg _ nq nr real log
  congr nr _ _ same := jointValue_congr _ nq nr real same
  le_succ nr log := jointValue_mono _ le_rfl (Nat.le_succ nr) real log
  expect_le nr log _ _ _ _ _ _ node := expect_jointValue_draw_le _ nq nr real log node

/-- **The invariant with the prover's pairs.** The simulator's invariant; the prover's pairs are
among the pairs; and each pair that is not the prover's is at a state with a backtracking chain
from the tag. -/
structure JointInv (g : Game α) (cod : Codec F g) (tag : Fin c → F)
    (roots : Finset (Fin c → F)) (h : List (Block F r c × Block F r c))
    (x : (Log α × List (PendingDraw α F r c)) × List (Block F r c × Block F r c)) : Prop where
  sim : Inv g cod tag roots h x.1
  real : ∀ p ∈ x.2, p ∈ h
  fake : ∀ p ∈ h, p ∈ x.2 ∨ ∃ ch, BTChain roots h p.1 ch ∧ chainRoot p.1 ch = tag

omit [Fintype F] [DecidableEq F] in
theorem JointInv.again {h : List (Block F r c × Block F r c)}
    {x : (Log α × List (PendingDraw α F r c)) × List (Block F r c × Block F r c)}
    (inv : JointInv g cod tag roots h x) {p : Block F r c × Block F r c} (known : p ∈ h) :
    JointInv g cod tag roots (p :: h) x := by
  refine ⟨inv.sim.again known, fun q hq => List.mem_cons_of_mem _ (inv.real q hq), ?_⟩
  intro q hq
  have old : q ∈ h := by
    rcases List.mem_cons.mp hq with rfl | hq
    · exact known
    · exact hq
  rcases inv.fake q old with mine | ⟨ch, chain, root⟩
  · exact Or.inl mine
  · exact Or.inr ⟨ch, btChain_mono (fun e he => List.mem_cons_of_mem _ he) chain, root⟩

open Classical in
/-- The prover's pairs after the fresh query `t` is answered `u`: the pair, unless the query is
forward at the block of a site. -/
noncomputable def realAfter (g : Game α) (cod : Codec F g) (tag : Fin c → F)
    (h real : List (Block F r c × Block F r c)) :
    PermQuery (Block F r c) → Block F r c → List (Block F r c × Block F r c)
  | .inr y, u => (u, y) :: real
  | .inl y, u => if ∃ w, SiteAt g cod tag h y w then real else (y, u) :: real

/-- **A fresh answer keeps the invariant.** For an answer whose capacity is not known and that
some permutation gives, the invariant holds of the simulator's state and the prover's pairs
after it. -/
theorem JointInv.fresh (htag : tag ∈ roots) (positive : Codec.Positive g cod) (hr : 0 < r)
    {h : List (Block F r c × Block F r c)}
    {x : (Log α × List (PendingDraw α F r c)) × List (Block F r c × Block F r c)}
    {t : PermQuery (Block F r c)} (inv : JointInv g cod tag roots h x) (unknown : ¬ Known h t)
    {u : Block F r c} (hu : u ∉ capEsc roots h t)
    (consistent : ∃ σ : Perm (Block F r c), Agrees σ (reveal t u :: h)) :
    JointInv g cod tag roots (reveal t u :: h)
      (simulate g cod tag h x.1 t u, realAfter g cod tag h x.2 t u) := by
  have hc : u.2 ∉ knownCaps roots h t := fun mem => hu (by simp [capEsc, mem])
  have older : ∀ q ∈ h, (q ∈ realAfter g cod tag h x.2 t u ∨
      ∃ ch, BTChain roots (reveal t u :: h) q.1 ch ∧ chainRoot q.1 ch = tag) := by
    intro q hq
    rcases inv.fake q hq with mine | ⟨ch, chain, root⟩
    · refine Or.inl ?_
      cases t with
      | inl y =>
        simp only [realAfter]
        split
        · exact mine
        · exact List.mem_cons_of_mem _ mine
      | inr y => exact List.mem_cons_of_mem _ mine
    · exact Or.inr ⟨ch, btChain_mono (fun e he => List.mem_cons_of_mem _ he) chain, root⟩
  cases t with
  | inl y =>
    refine ⟨inv.sim.forward htag positive hr unknown hc consistent, ?_, ?_⟩
    · intro p hp
      simp only [realAfter] at hp
      split at hp
      · exact List.mem_cons_of_mem _ (inv.real p hp)
      · rcases List.mem_cons.mp hp with rfl | hp
        · exact List.mem_cons_self ..
        · exact List.mem_cons_of_mem _ (inv.real p hp)
    · intro q hq
      rcases List.mem_cons.mp hq with rfl | hq
      · by_cases found : ∃ w, SiteAt g cod tag h y w
        · obtain ⟨⟨σ, tr, K, st, j⟩, -, site⟩ := found
          obtain ⟨ch, chain, root⟩ := site.chain htag
          exact Or.inr ⟨ch, btChain_mono (fun e he => List.mem_cons_of_mem _ he) chain, root⟩
        · refine Or.inl ?_
          simp only [realAfter, reveal, found, ↓reduceIte]
          exact List.mem_cons_self ..
      · exact older q hq
  | inr y =>
    refine ⟨inv.sim.backward htag hc consistent,
      fun p hp => ?_, fun q hq => ?_⟩
    · rcases List.mem_cons.mp hp with rfl | hp
      · exact List.mem_cons_self ..
      · exact List.mem_cons_of_mem _ (inv.real p hp)
    · rcases List.mem_cons.mp hq with rfl | hq
      · exact Or.inl (List.mem_cons_self ..)
      · exact older q hq

variable [Nonempty β]

/-- **The step at a fresh query.** For each answer whose capacity is not known the invariant is
kept, and the value after it, averaged over a uniform answer, is at most the value with one more
query and `D` more restorations. -/
theorem joint_fresh {D : ℕ} (htag : tag ∈ roots) (positive : Codec.Positive g cod)
    (runs : RunsLe D g 0) (hr : 0 < r) (h : List (Block F r c × Block F r c))
    (x : (Log α × List (PendingDraw α F r c)) × List (Block F r c × Block F r c))
    (t : PermQuery (Block F r c)) (n : ℕ) (inv : JointInv g cod tag roots h x)
    (unknown : ¬ Known h t) :
    ∃ upd : Block F r c →
        (Log α × List (PendingDraw α F r c)) × List (Block F r c × Block F r c),
      (∀ u, u ∉ capEsc roots h t → (∃ σ : Perm (Block F r c), Agrees σ (reveal t u :: h)) →
        JointInv g cod tag roots (reveal t u :: h) (upd u)) ∧
      𝔼 u, (if u ∈ capEsc roots h t then 0
          else pendValue (jointAt verdict Fails g roots tag n (upd u).2) (D * n) (upd u).1.2
            (upd u).1.1) ≤
        pendValue (jointAt verdict Fails g roots tag (n + 1) x.2) (D * (n + 1)) x.1.2 x.1.1 := by
  have wider : ∀ real : List (Block F r c × Block F r c), ∀ m : ℕ, m ≤ D * (n + 1) →
      ∀ (ps : List (PendingDraw α F r c)) (log : Log α),
        pendValue (jointAt verdict Fails g roots tag (n + 1) real) m ps log ≤
        pendValue (jointAt verdict Fails g roots tag (n + 1) real) (D * (n + 1)) ps log :=
    fun real m le ps log => pendValue_mono _ m le ps log
  have fresh' : ¬ Known x.2 t := fun known => unknown (by
    cases t with
    | inl y =>
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp known
      exact List.mem_map.mpr ⟨p, inv.real p hp, rfl⟩
    | inr y =>
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp known
      exact List.mem_map.mpr ⟨p, inv.real p hp, rfl⟩)
  have asked : ∀ log, 𝔼 u, (jointAt verdict Fails g roots tag n (reveal t u :: x.2)).val (D * n)
        log ≤ (jointAt verdict Fails g roots tag (n + 1) x.2).val (D * n) log :=
    fun log => expect_jointValue_query_le _ n (D * n) log fresh'
  refine ⟨fun u => (simulate g cod tag h x.1 t u, realAfter g cod tag h x.2 t u),
    fun u hu consistent => ?_, ?_⟩
  · exact inv.fresh htag positive hr unknown hu consistent
  · refine (expect_le_expect fun u _ => ?_ :
      𝔼 u, (if u ∈ capEsc roots h t then 0
          else pendValue (jointAt verdict Fails g roots tag n (realAfter g cod tag h x.2 t u))
            (D * n) (simulate g cod tag h x.1 t u).2 (simulate g cod tag h x.1 t u).1) ≤
        𝔼 u, pendValue (jointAt verdict Fails g roots tag n (realAfter g cod tag h x.2 t u))
          (D * n) (simulate g cod tag h x.1 t u).2 (simulate g cod tag h x.1 t u).1).trans ?_
    · split
      · exact pendValue_nonneg _ (D * n) _ _
      · exact le_rfl
    cases t with
    | inr y =>
      simp only [simulate, realAfter]
      exact (expect_pendValue_le_of_expect (D * n)
        (fun u => jointAt verdict Fails g roots tag n ((u, y) :: x.2)) asked x.1.2 x.1.1).trans
        (wider x.2 (D * n) (Nat.mul_le_mul_left D n.le_succ) x.1.2 x.1.1)
    | inl y =>
      by_cases found : ∃ w, SiteAt g cod tag h y w
      · simp only [realAfter, found, ↓reduceIte]
        refine (expect_simulate_le htag positive runs hr
          (jointAt verdict Fails g roots tag n x.2) (D * n) inv.sim unknown).trans ?_
        exact pendValue_le_of_le _ (D * n + D)
          (fun log => jointValue_mono _ n.le_succ (by rw [Nat.mul_succ]) x.2 log) x.1.2 x.1.1
      · simp only [simulate, realAfter, found, ↓reduceDIte, ↓reduceIte]
        exact (expect_pendValue_le_of_expect (D * n)
          (fun u => jointAt verdict Fails g roots tag n ((y, u) :: x.2)) asked x.1.2 x.1.1).trans
          (wider x.2 (D * n) (Nat.mul_le_mul_left D n.le_succ) x.1.2 x.1.1)

/-- The computation's verdict is the result of a play with calls among the pairs, and its result
has `Fails` with the pairs. -/
def JointWins (g : Game α) (cod : Codec F g) (tag : Fin c → F) (b : β)
    (h : List (Block F r c × Block F r c)) (σ : Perm (Block F r c)) : Prop :=
  ∃ a, verdict b = some a ∧ Fails b h ∧ ∃ (tr : List (Item F)) (st : DState F r c)
    (T : List (Block F r c × Block F r c)),
    play g cod tag σ tr = some (⟨Game.pure a, ()⟩, st, T) ∧ ∀ e ∈ T, e ∈ h

omit [Nonempty β] in
open Classical in
/-- **From the winning share to the bound.** Let `B` be a computation of at most `N` queries
whose verdict is the result of a play of the compiled verifier with calls among its queries, and
let the share of the permutations on which it wins with no capacity collision be at most
`slackFrom |S| 0 N · v`. Then the share on which `B` has a verdict and `Fails` holds is at most
`permSlack · v` plus the capacity collisions of `N` queries. -/
theorem card_fails_le_of_wins
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ} (hB : B.QueryBound N)
    (hN : N ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (plays : ∀ (σ : Perm (Block F r c)) (a : α),
      verdict (B.run (PermQuery.answer σ)) = some a →
        ∃ (tr : List (Item F)) (st : DState F r c) (T : List (Block F r c × Block F r c)),
          play g cod tag σ tr = some (⟨Game.pure a, ()⟩, st, T) ∧
            ∀ e ∈ T, e ∈ known [] (B.trace (PermQuery.answer σ))) {v : ℝ}
    (won : (#{σ : Perm (Block F r c) | Agrees σ [] ∧ ¬ PermEscapes (capEsc roots) B [] σ ∧
          JointWins verdict Fails g cod tag (B.run (PermQuery.answer σ))
            (known [] (B.trace (PermQuery.answer σ))) σ} : ℝ) ≤
        slackFrom (Fintype.card (Block F r c)) 0 N * v *
          (Fintype.card (Block F r c)).factorial) :
    (#{σ : Perm (Block F r c) | (verdict (B.run (PermQuery.answer σ))).isSome ∧
          Fails (B.run (PermQuery.answer σ)) (known [] (B.trace (PermQuery.answer σ)))} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) N * v +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c) N : ℚ) : ℝ) := by
  have cardR : Fintype.card (Fin r → F) = Fintype.card F ^ r := by simp
  have cardC : Fintype.card (Fin c → F) = Fintype.card F ^ c := by simp
  have escaped := capCollision_le roots hB (by rw [cardR]; exact hN) (by rw [cardC]; exact hC)
  have cover : #{σ : Perm (Block F r c) | (verdict (B.run (PermQuery.answer σ))).isSome ∧
        Fails (B.run (PermQuery.answer σ)) (known [] (B.trace (PermQuery.answer σ)))} ≤
      #{σ : Perm (Block F r c) | PermEscapes (capEsc roots) B [] σ} +
        #{σ : Perm (Block F r c) | Agrees σ [] ∧ ¬ PermEscapes (capEsc roots) B [] σ ∧
          JointWins verdict Fails g cod tag (B.run (PermQuery.answer σ))
            (known [] (B.trace (PermQuery.answer σ))) σ} := by
    refine (card_le_card fun σ hσ => ?_).trans (card_union_le _ _)
    simp only [mem_filter, mem_univ, true_and, mem_union] at hσ ⊢
    by_cases esc : PermEscapes (capEsc roots) B [] σ
    · exact Or.inl esc
    · obtain ⟨a, hv⟩ := Option.isSome_iff_exists.mp hσ.1
      exact Or.inr ⟨by simp [Agrees], esc, a, hv, hσ.2, plays σ a hv⟩
  have total : (0 : ℝ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have collisions : (#{σ : Perm (Block F r c) | PermEscapes (capEsc roots) B [] σ} : ℝ) ≤
      ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c) N : ℚ) : ℝ) *
        (Fintype.card (Block F r c)).factorial := by
    rw [← div_le_iff₀ total]
    have bound : (#{σ : Perm (Block F r c) | PermEscapes (capEsc roots) B [] σ} : ℚ) /
          (Fintype.card (Block F r c)).factorial ≤
        Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c) N := by
      refine escaped.trans (le_of_eq ?_)
      simp [Duplex.spongeError, cardC]
    have cast := (Rat.cast_le (K := ℝ)).mpr bound
    rw [Rat.cast_div, Rat.cast_natCast, Rat.cast_natCast] at cast
    exact cast
  rw [div_le_iff₀ total, add_mul, permSlack_eq_slackFrom]
  calc (#{σ : Perm (Block F r c) | (verdict (B.run (PermQuery.answer σ))).isSome ∧
          Fails (B.run (PermQuery.answer σ)) (known [] (B.trace (PermQuery.answer σ)))} : ℝ)
      ≤ ((#{σ : Perm (Block F r c) | PermEscapes (capEsc roots) B [] σ} +
          #{σ : Perm (Block F r c) | Agrees σ [] ∧ ¬ PermEscapes (capEsc roots) B [] σ ∧
            JointWins verdict Fails g cod tag (B.run (PermQuery.answer σ))
              (known [] (B.trace (PermQuery.answer σ))) σ} : ℕ) : ℝ) := by exact_mod_cast cover
    _ ≤ _ := by
      rw [Nat.cast_add, add_comm]
      exact add_le_add won collisions


open Classical in
/-- **The compiled game against provers that query the same permutation.** Let `cod` be a codec
of `g` whose draws each read an element, let no more than `D` draws of `g` follow one another,
let the rate be positive and `tag` be among the roots. Let `B` be a computation of at most `N`
permutation queries, `N ≤ |F|^r` and `2 ≤ |F|^c`, whose verdict, when it has one, is the result
of a play of the compiled verifier with calls among its queries. Then the share of the
permutations on which `B` has a verdict and `Fails` holds of its result and the pairs that its
queries revealed is at most `permSlack` times the value, at `N` queries and `D · N`
restorations, of the provers with positions for the event `Simulated`, plus the capacity
collisions of `N` queries. -/
theorem card_fails_le_jointValue {D : ℕ} (positive : Codec.Positive g cod) (runs : RunsLe D g 0)
    (hr : 0 < r) (htag : tag ∈ roots)
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ} (hB : B.QueryBound N)
    (hN : N ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (plays : ∀ (σ : Perm (Block F r c)) (a : α),
      verdict (B.run (PermQuery.answer σ)) = some a →
        ∃ (tr : List (Item F)) (st : DState F r c) (T : List (Block F r c × Block F r c)),
          play g cod tag σ tr = some (⟨Game.pure a, ()⟩, st, T) ∧
            ∀ e ∈ T, e ∈ known [] (B.trace (PermQuery.answer σ))) :
    (#{σ : Perm (Block F r c) | (verdict (B.run (PermQuery.answer σ))).isSome ∧
          Fails (B.run (PermQuery.answer σ)) (known [] (B.trace (PermQuery.answer σ)))} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) N *
          jointValue g (Simulated roots tag verdict Fails) N (D * N) [] [] +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c) N : ℚ) : ℝ) := by
  have cardR : Fintype.card (Fin r → F) = Fintype.card F ^ r := by simp
  have cardC : Fintype.card (Fin c → F) = Fintype.card F ^ c := by simp
  have cardS : Fintype.card (Block F r c) = Fintype.card F ^ r * Fintype.card F ^ c := by
    rw [Fintype.card_prod, cardR, cardC]
  have room : #(dom ([] : List (Block F r c × Block F r c))) + N ≤
      Fintype.card (Block F r c) := by
    rw [cardS]
    simp only [dom, List.map_nil, List.toFinset_nil, card_empty, Nat.zero_add]
    exact hN.trans (Nat.le_mul_of_pos_right _ (by omega))
  have won := card_win_le_potential (capEsc roots) (JointInv g cod tag roots)
    (fun n x => pendValue (jointAt verdict Fails g roots tag n x.2) (D * n) x.1.2 x.1.1)
    (JointWins verdict Fails g cod tag)
    (fun n x => pendValue_nonneg _ (D * n) x.1.2 x.1.1)
    (fun n x => (pendValue_le_of_le _ (D * n)
      (fun log => jointValue_mono _ n.le_succ le_rfl x.2 log) x.1.2 x.1.1).trans
        (pendValue_mono _ (D * n) (Nat.mul_le_mul_left D n.le_succ) x.1.2 x.1.1))
    (fun h x p inv known => inv.again known)
    (fun h x t n inv unknown _ =>
      joint_fresh verdict Fails htag positive runs hr h x t n inv unknown)
    (fun h x n b σ inv hσ wins => by
      obtain ⟨a, hv, fails, tr, st, T, hplay, sub⟩ := wins
      refine one_le_of_play _ (D * n) inv.sim hσ hplay sub fun log p walked => ?_
      exact one_le_jointValue _ n (D * n) ⟨σ, fun q hq => hσ q (inv.real q hq)⟩
        (out := (b, h)) (p := p)
        ⟨⟨a, walked, hv⟩, fails, inv.real, inv.sim.unique, inv.fake⟩)
    hB [] (([], []), [])
    ⟨Inv.nil positive hr, fun _ hp => absurd hp List.not_mem_nil,
      fun _ hp => absurd hp List.not_mem_nil⟩ room
  have all : (#{σ : Perm (Block F r c) | Agrees σ []} : ℝ) =
      (Fintype.card (Block F r c)).factorial := by
    rw [filter_true_of_mem fun σ _ => by simp [Agrees], card_univ, Fintype.card_perm]
  rw [all] at won
  simp only [dom, List.map_nil, List.toFinset_nil, card_empty] at won
  exact card_fails_le_of_wins verdict Fails hB hN hC plays won

end Joint

section Then

variable [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ} {tag : Fin c → F}
  {roots : Finset (Fin c → F)} {γ : Type}

/-- **The adversary's proof, the compiled verifier, and a computation after them** that reads the
proof and the verifier's result and may query the permutation. Its result is the proof, the
verifier's result and the last computation's. -/
noncomputable def compiledThen (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F))
    (post : List F × Option α → OracleComp (PermQuery (Block F r c)) (Block F r c) γ) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) ((List F × Option α) × γ) :=
  (compiledExperiment g tag cod A).bind fun pr => (post pr).bind fun z => .pure (pr, z)

omit [Fintype F] [DecidableEq F] in
theorem run_compiledThen (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F))
    (post : List F × Option α → OracleComp (PermQuery (Block F r c)) (Block F r c) γ)
    (O : PermQuery (Block F r c) → Block F r c) :
    (compiledThen g tag cod A post).run O =
      ((compiledExperiment g tag cod A).run O,
        (post ((compiledExperiment g tag cod A).run O)).run O) := by
  simp [compiledThen]

omit [Fintype F] [DecidableEq F] in
theorem trace_compiledThen (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F))
    (post : List F × Option α → OracleComp (PermQuery (Block F r c)) (Block F r c) γ)
    (O : PermQuery (Block F r c) → Block F r c) :
    (compiledThen g tag cod A post).trace O =
      (compiledExperiment g tag cod A).trace O ++
        (post ((compiledExperiment g tag cod A).run O)).trace O := by
  rw [compiledThen, OracleComp.trace_bind, OracleComp.trace_bind]
  simp [OracleComp.trace]

omit [DecidableEq F] in
theorem compiledThen_queryBound (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q P : ℕ}
    (hA : A.QueryBound Q)
    {post : List F × Option α → OracleComp (PermQuery (Block F r c)) (Block F r c) γ}
    (hpost : ∀ pr, (post pr).QueryBound P) :
    (compiledThen g tag cod A post).QueryBound (Q + calls g cod r + P) :=
  (compiledExperiment_queryBound g tag cod hA).bind
    (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun pr (_ : True) => by
      have bound := (hpost pr).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
        (f := fun z => OracleComp.pure (pr, z)) (Q' := 0) fun z (_ : True) => .pure (pr, z) 0
      exact bound

omit [Fintype F] [DecidableEq F] in
/-- The verifier's result in the computation is the result of a play with calls among its
queries. -/
theorem compiledThen_plays (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F))
    (post : List F × Option α → OracleComp (PermQuery (Block F r c)) (Block F r c) γ)
    (σ : Perm (Block F r c)) (a : α)
    (accepted : ((compiledThen g tag cod A post).run (PermQuery.answer σ)).1.2 = some a) :
    ∃ (tr : List (Item F)) (st : DState F r c) (T : List (Block F r c × Block F r c)),
      play g cod tag σ tr = some (⟨Game.pure a, ()⟩, st, T) ∧
        ∀ e ∈ T, e ∈ known [] ((compiledThen g tag cod A post).trace (PermQuery.answer σ)) := by
  rw [run_compiledThen, run_compiledExperiment] at accepted
  have run : (compiledRun g cod (Duplex.init tag) (A.run (PermQuery.answer σ))).run σ =
      some a := by
    rw [compiledVerify, OracleComp.run_mapQuery] at accepted
    exact accepted
  obtain ⟨tr, st, hplay⟩ := replay g cod (Duplex.init tag) (A.run (PermQuery.answer σ)) [] [] a
    (play_nil g cod tag σ) run
  refine ⟨tr, st, _, hplay, fun e he => ?_⟩
  rw [mem_known]
  refine Or.inr ⟨(Sum.inl e.1, e.2), ?_, rfl⟩
  rw [trace_compiledThen, trace_compiledExperiment, compiledVerify, OracleComp.trace_mapQuery]
  exact List.mem_append_left _ (List.mem_append_right _ (List.mem_map.mpr ⟨e, he, rfl⟩))

open Classical in
/-- **The compiled verifier against provers that query the same permutation.** For an adversary
of at most `Q` queries and a computation of at most `P` queries after the verifier, with
`N = Q + calls g cod r + P`, the share of the permutations on which the verifier accepts and
`Fails` holds of the proof, the verifier's result, the last computation's result and the
revealed pairs is at most `permSlack` times the value of the provers with positions at `N`
queries and `D · N` restorations, plus the capacity collisions of `N` queries. -/
theorem compiled_le_jointValue (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0) (hr : 0 < r) (htag : tag ∈ roots)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q P : ℕ}
    (hA : A.QueryBound Q)
    {post : List F × Option α → OracleComp (PermQuery (Block F r c)) (Block F r c) γ}
    (hpost : ∀ pr, (post pr).QueryBound P)
    (hN : Q + calls g cod r + P ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (Fails : (List F × Option α) × γ → List (Block F r c × Block F r c) → Prop) :
    (#{σ : Perm (Block F r c) |
          ((compiledThen g tag cod A post).run (PermQuery.answer σ)).1.2.isSome ∧
          Fails ((compiledThen g tag cod A post).run (PermQuery.answer σ))
            (known [] ((compiledThen g tag cod A post).trace (PermQuery.answer σ)))} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) (Q + calls g cod r + P) *
          jointValue g (Simulated roots tag (fun b : (List F × Option α) × γ => b.1.2) Fails)
            (Q + calls g cod r + P) (D * (Q + calls g cod r + P)) [] [] +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
          (Q + calls g cod r + P) : ℚ) : ℝ) := by
  have : Nonempty ((List F × Option α) × γ) :=
    ⟨(compiledThen g tag cod A post).run (PermQuery.answer 1)⟩
  exact card_fails_le_jointValue (fun b : (List F × Option α) × γ => b.1.2) Fails positive runs hr
    htag (compiledThen_queryBound g tag cod hA hpost) hN hC
    fun σ a accepted => compiledThen_plays g tag cod A post σ a accepted

open Classical in
/-- **From a bound for every prover with positions.** Under the hypotheses of
`compiled_le_jointValue`, let `δ` bound, for every prover with positions of the game that asks at
most `N` queries of a uniform permutation and restores at most `D · N` times, the probability of
`Simulated` for the pairs that its queries revealed, its output and the game's result on its
path. Then the share is at most `permSlack · δ` plus the capacity collisions. -/
theorem compiled_le_restorers (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0) (hr : 0 < r) (htag : tag ∈ roots)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q P : ℕ}
    (hA : A.QueryBound Q)
    {post : List F × Option α → OracleComp (PermQuery (Block F r c)) (Block F r c) γ}
    (hpost : ∀ pr, (post pr).QueryBound P)
    (hN : Q + calls g cod r + P ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (Fails : (List F × Option α) × γ → List (Block F r c × Block F r c) → Prop) {δ : ℝ}
    (nonneg : 0 ≤ δ)
    (each : ∀ X : Restorer (PermQuery (Block F r c)) (Block F r c) g
        (((List F × Option α) × γ) × List (Block F r c × Block F r c)),
      X.AtMost (D * (Q + calls g cod r + P)) → X.Asks (Q + calls g cod r + P) →
        Interaction.share (fun σ : Perm (Block F r c) => PermQuery.answer σ) (X.erase [])
          (fun _ tr y => Simulated roots tag (fun b : (List F × Option α) × γ => b.1.2) Fails
            (known [] tr) y.1 y.2) ≤ δ) :
    (#{σ : Perm (Block F r c) |
          ((compiledThen g tag cod A post).run (PermQuery.answer σ)).1.2.isSome ∧
          Fails ((compiledThen g tag cod A post).run (PermQuery.answer σ))
            (known [] ((compiledThen g tag cod A post).trace (PermQuery.answer σ)))} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) (Q + calls g cod r + P) * δ +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
          (Q + calls g cod r + P) : ℚ) : ℝ) := by
  refine (compiled_le_jointValue g cod positive runs hr htag hA hpost hN hC Fails).trans
    (add_le_add (mul_le_mul_of_nonneg_left ?_ (permSlack_nonneg _ _)) le_rfl)
  refine jointValue_le_of_forall _ nonneg fun X atMost asks => le_of_eq_of_le ?_ (each X atMost asks)
  have all : agreeing ([] : List (Block F r c × Block F r c)) = univ :=
    filter_true_of_mem fun σ _ => by simp [Agrees]
  rw [restorerScore, all, Interaction.share, Fintype.expect_eq_sum_div_card]

omit [AddCommGroup F] [Fintype F] [DecidableEq F] in
/-- **The game's bound for a prover with positions and an oracle.** If each path of `g` off the
bad sets ends in `P` and the bad sets have density at most `ε`, a prover of at most `n`
restorations has any event of its queries, its output and the game's result with probability at
most `n · ε` more than the event with a result in `P`, over any family of oracles. -/
theorem Restorer.share_le_add {T U Out Ω : Type} [Fintype Ω] [Nonempty Ω] {g : Game α}
    (ans : Ω → T → U) {X : Restorer T U g Out} {n : ℕ} (atMost : X.AtMost n) (P : α → Prop)
    (avoids : g.Avoids P) {ε : ℝ} (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    (W : Ω → List (T × U) → Out × Option α → Prop) :
    Interaction.share ans (X.erase []) W ≤
      n * ε + Interaction.share ans (X.erase [])
        fun ω tr y => (∀ a, y.2 = some a → P a) ∧ W ω tr y := by
  refine Interaction.share_le_add ans _ _ _ fun ω => ?_
  rw [← Restorer.erase_padTo X n []]
  refine ((Restorer.restores (Restorer.rounds_padTo atMost) [] []
    (Restorer.legalOn_true (ans ω) _ [])).prob_le_add P (fun _ _ => True) avoids density nonneg
    (fun _ _ _ _ _ _ => trivial) (W ω)).trans (add_le_add_right
      (Interaction.prob_mono _ _ fun tr y both => ⟨fun a ha => (both.1 a ha).1, both.2⟩) _)

open Classical in
/-- **The compiled verifier composed with a bound on the accepted runs, on one permutation for
the sponge and the event.** Under the hypotheses of `compiled_le_jointValue`, let each path of
`g` off the bad sets end in `P`, let the bad sets have density at most `ε`, and let `δ` bound,
for every prover with positions of at most `N` queries of a uniform permutation and `D · N`
restorations, the probability of `Simulated` with a result in `P`. Then the share of the
permutations on which the verifier accepts and `Fails` holds is at most
`permSlack · (D · N · ε + δ)` plus the capacity collisions. -/
theorem compiled_joint_composed (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0) (hr : 0 < r) (htag : tag ∈ roots)
    (P : α → Prop) (avoids : g.Avoids P) {ε δ : ℝ} (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q Pq : ℕ}
    (hA : A.QueryBound Q)
    {post : List F × Option α → OracleComp (PermQuery (Block F r c)) (Block F r c) γ}
    (hpost : ∀ pr, (post pr).QueryBound Pq)
    (hN : Q + calls g cod r + Pq ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (Fails : (List F × Option α) × γ → List (Block F r c × Block F r c) → Prop)
    (hδ : 0 ≤ δ)
    (each : ∀ X : Restorer (PermQuery (Block F r c)) (Block F r c) g
        (((List F × Option α) × γ) × List (Block F r c × Block F r c)),
      X.AtMost (D * (Q + calls g cod r + Pq)) → X.Asks (Q + calls g cod r + Pq) →
        Interaction.share (fun σ : Perm (Block F r c) => PermQuery.answer σ) (X.erase [])
          (fun _ tr y => (∀ a, y.2 = some a → P a) ∧
            Simulated roots tag (fun b : (List F × Option α) × γ => b.1.2) Fails
              (known [] tr) y.1 y.2) ≤ δ) :
    (#{σ : Perm (Block F r c) |
          ((compiledThen g tag cod A post).run (PermQuery.answer σ)).1.2.isSome ∧
          Fails ((compiledThen g tag cod A post).run (PermQuery.answer σ))
            (known [] ((compiledThen g tag cod A post).trace (PermQuery.answer σ)))} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) (Q + calls g cod r + Pq) *
          (((D * (Q + calls g cod r + Pq) : ℕ) : ℝ) * ε + δ) +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
          (Q + calls g cod r + Pq) : ℚ) : ℝ) :=
  compiled_le_restorers g cod positive runs hr htag hA hpost hN hC Fails
    (add_nonneg (mul_nonneg (Nat.cast_nonneg _) nonneg) hδ) fun X atMost asks =>
      (Restorer.share_le_add _ atMost P avoids density nonneg _).trans
        (add_le_add_right (each X atMost asks) _)

end Then

end ProtogaLattice.Compression.Game
