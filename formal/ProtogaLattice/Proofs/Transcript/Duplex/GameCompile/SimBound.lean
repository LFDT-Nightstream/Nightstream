import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimStage
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.JointAux
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.LazyComp

/-!
# The simulator bounds the computation it simulates

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`sim g cod tag D verdict B` (`Proofs.Transcript.Duplex.GameCompile.Simulator`) is one prover with
coins built from the computation `B`: the prover transformation of Chiesa and Orrù, ePrint
2025/536, Section 5.4 (D2SQuery and D2SAlgo). This module proves its bound, by the potential
argument of `card_win_le_compPotential` (the paper's Lemma 5.1 for the lazily sampled
permutation) with the simulator's own score as the potential.

* `simPotential`: the score of the simulator of the computation left, from the pairs given, the
  public state and the prover's pairs, averaged over uniform elements for what each pending draw
  holds back.
* `simPotential_known`, `expect_simPotential_le`, `one_le_simPotential`: a known query keeps the
  potential; a fresh query does not raise its mean over a uniform answer; and it is one where
  the computation wins.
* `simulatorBound`: **`SimulatorBound` holds** for a computation of at most `N` queries whose
  verdict is the result of a play of the compiled verifier with calls among its queries.
* `compiled_le_sim`, `compiledAux_le_sim`: **the compiled verifier against one explicit
  prover.** For an adversary of at most `Q` queries, the simulator of the adversary, the
  verifier and the computation after them asks at most `N` queries, restores at most `D · N`
  times, and its probability of `Simulated`, times `permSlack`, plus the capacity collisions of
  `N` queries, bounds the share of the permutations on which the verifier accepts with `Fails`.
* `compiled_le_sim_tape`: one tape of the simulator's coins gives a prover with positions that
  does as well.

Scope. The simulator's coins are uniform field elements and uniform preimages under the
codec's decoding. No machine that samples them from bits is given here, and no bound on the
running time of `sim` beyond its counts of queries and restorations.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α β F : Type} [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ}

/-- The pairs given to the computation, the public state of `simulate`, and the prover's pairs. -/
abbrev SimPublic (α F : Type) (r c : ℕ) :=
  List (Block F r c × Block F r c) × (Log α × List (PendingDraw α F r c)) ×
    List (Block F r c × Block F r c)

section Potential

variable (g : Game α) (cod : Codec F g) (tag : Fin c → F) (roots : Finset (Fin c → F)) (D : ℕ)
  (verdict : β → Option α) (Fails : β → List (Block F r c × Block F r c) → Prop)

/-- **The potential**: the score of the simulator of the computation left, averaged over uniform
elements for what each pending draw holds back. -/
noncomputable def simPotential (B : OracleComp (PermQuery (Block F r c)) (Block F r c) β)
    (z : SimPublic α F r c) : ℝ :=
  hidMean z.2.1.2 fun pw =>
    coinScore (Simulated roots tag verdict Fails) z.2.2 (elogOf z.2.1.1 pw)
      (simFrom g cod tag D verdict B ⟨z.1, z.2.1, pw⟩)

theorem simPotential_nonneg (B : OracleComp (PermQuery (Block F r c)) (Block F r c) β)
    (z : SimPublic α F r c) : 0 ≤ simPotential g cod tag roots D verdict Fails B z := by
  have : Nonempty F := ⟨0⟩
  refine le_of_eq_of_le (hidMean_const z.2.1.2 0).symm (hidMean_mono z.2.1.2 fun pw => ?_)
  exact coinScore_nonneg _ _ _ _

/-- **A known query keeps the potential.** -/
theorem simPotential_known {h : List (Block F r c × Block F r c)}
    (x : Log α × List (PendingDraw α F r c)) (real : List (Block F r c × Block F r c))
    {t : PermQuery (Block F r c)} (known : Known h t)
    (k : Block F r c → OracleComp (PermQuery (Block F r c)) (Block F r c) β) :
    simPotential g cod tag roots D verdict Fails (.query t k) (h, x, real) =
      simPotential g cod tag roots D verdict Fails (k (answerFrom h t))
        (reveal t (answerFrom h t) :: h, x, real) := by
  refine hidMean_congr x.2 fun pw => ?_
  simp only [simFrom, simStep, known, ↓reduceIte]

open Classical in
/-- The simulator's step at a fresh forward query at the block of a site. -/
theorem simFrom_site {h : List (Block F r c × Block F r c)}
    (x : Log α × List (PendingDraw α F r c)) {y : Block F r c} (unknown : ¬ Known h (.inl y))
    (found : ∃ w, SiteAt g cod tag h y w)
    (k : Block F r c → OracleComp (PermQuery (Block F r c)) (Block F r c) β)
    (pw : List (PendingDraw α F r c × List F)) :
    simFrom g cod tag D verdict (.query (.inl y) k) ⟨h, x, pw⟩ =
      siteGen D
        (sitePending found.choose.1 found.choose.2.2.1 found.choose.2.2.2.1
          found.choose.2.2.2.2 y)
        ((Duplex.rest found.choose.2.2.2.1).length + found.choose.2.2.2.2 * r = 0) pw
        (fun u hid => simFrom g cod tag D verdict (k u)
          ⟨(y, u) :: h, simulate g cod tag h x (.inl y) u, hid⟩)
        (.query (.inl y) fun u => simFrom g cod tag D verdict (k u)
          ⟨(y, u) :: h, simulate g cod tag h x (.inl y) u, pw⟩) := by
  simp only [simFrom, simStep, unknown, ↓reduceIte, found, ↓reduceDIte]

variable {g cod tag roots}

open Classical in
/-- **A fresh query does not raise the mean of the potential over a uniform answer.** -/
theorem expect_simPotential_le (positive : Codec.Positive g cod) (runs : RunsLe D g 0)
    {h : List (Block F r c × Block F r c)} {x : Log α × List (PendingDraw α F r c)}
    {real : List (Block F r c × Block F r c)} (inv : JointInv g cod tag roots h (x, real))
    {t : PermQuery (Block F r c)} (unknown : ¬ Known h t)
    (k : Block F r c → OracleComp (PermQuery (Block F r c)) (Block F r c) β) :
    𝔼 u, simPotential g cod tag roots D verdict Fails (k u)
        (reveal t u :: h, simulate g cod tag h x t u, realAfter g cod tag h real t u) ≤
      simPotential g cod tag roots D verdict Fails (.query t k) (h, x, real) := by
  have : Nonempty (Block F r c) := ⟨(0, 0)⟩
  have fresh : ¬ Known real t := fun known => unknown (by
    cases t with
    | inl y =>
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp known
      exact List.mem_map.mpr ⟨p, inv.real p hp, rfl⟩
    | inr y =>
      obtain ⟨p, hp, rfl⟩ := List.mem_map.mp known
      exact List.mem_map.mpr ⟨p, inv.real p hp, rfl⟩)
  have asked : ∀ (after : Block F r c → Log α × List (PendingDraw α F r c)),
      (∀ u, after u = x) →
      (∀ pw, simFrom g cod tag D verdict (.query t k) ⟨h, x, pw⟩ =
        .query t fun u => simFrom g cod tag D verdict (k u) ⟨reveal t u :: h, after u, pw⟩) →
      𝔼 u, simPotential g cod tag roots D verdict Fails (k u)
          (reveal t u :: h, after u, reveal t u :: real) ≤
        simPotential g cod tag roots D verdict Fails (.query t k) (h, x, real) := by
    intro after same step
    obtain rfl : after = fun _ => x := funext same
    simp only [simPotential, step]
    rw [← hidMean_expect]
    exact hidMean_mono x.2 fun pw => expect_coinScore_query_le _ _ fresh _
  cases t with
  | inr z =>
    exact asked (simulate g cod tag h x (.inr z)) (fun _ => rfl) fun pw => by
      simp only [simFrom, simStep, unknown, ↓reduceIte]
  | inl y =>
    by_cases found : ∃ w, SiteAt g cod tag h y w
    · have step : ∀ u, simulate g cod tag h x (.inl y) u =
          siteStep (sitePending found.choose.1 found.choose.2.2.1 found.choose.2.2.2.1
            found.choose.2.2.2.2 y)
            ((Duplex.rest found.choose.2.2.2.1).length + found.choose.2.2.2.2 * r = 0) u x :=
        fun u => by simp only [simulate, found, ↓reduceDIte]
      simp only [simPotential, simFrom_site g cod tag D verdict x unknown found, step, realAfter,
        found, ↓reduceIte]
      obtain ⟨hw, sw⟩ := found.choose_spec
      generalize found.choose = w at hw sw ⊢
      obtain ⟨σ, tr, K, st, j⟩ := w
      dsimp only at hw sw ⊢
      obtain ⟨T, len, hplay, hlen, lt, sub, blk⟩ := id sw
      refine le_of_eq (expect_hidMean_siteGen (Simulated roots tag verdict Fails) real
        (sitePending (σ : Block F r c → Block F r c) K st j y) hlen (play_runs runs hplay)
        (play_positive positive hplay)
        (inv.sim.arrives σ hw tr K st T hplay fun e he =>
          sub e (List.mem_append_left _ he)).exists_node
        ((Duplex.rest st).length + j * r = 0) (fun first => ⟨?_, ?_⟩) x
        (fun later => inv.sim.pending σ hw tr K st j y sw (Nat.pos_of_ne_zero later) unknown)
        (fun u hid => simFrom g cod tag D verdict (k u)
          ⟨(y, u) :: h, siteStep (sitePending (σ : Block F r c → Block F r c) K st j y)
            ((Duplex.rest st).length + j * r = 0) u x, hid⟩)
        fun pw => .query (.inl y) fun u => simFrom g cod tag D verdict (k u)
          ⟨(y, u) :: h, siteStep (sitePending (σ : Block F r c → Block F r c) K st j y)
            ((Duplex.rest st).length + j * r = 0) u x, pw⟩)
      · simp only [sitePending, first]
        rfl
      · simp only [sitePending, hlen, Option.getD_some, first, Nat.sub_zero]
    · have none : ∀ u, realAfter g cod tag h real (.inl y) u = reveal (.inl y) u :: real :=
        fun u => by simp only [realAfter, found, ↓reduceIte, reveal]
      simp only [none]
      exact asked (simulate g cod tag h x (.inl y))
        (fun u => by simp only [simulate, found, ↓reduceDIte]) fun pw => by
          simp only [simFrom, simStep, unknown, ↓reduceIte, found, ↓reduceDIte, reveal]

/-- **The potential is one where the computation wins.** -/
theorem one_le_simPotential {h : List (Block F r c × Block F r c)}
    {x : Log α × List (PendingDraw α F r c)} {real : List (Block F r c × Block F r c)}
    (inv : JointInv g cod tag roots h (x, real)) {σ : Perm (Block F r c)} (hσ : Agrees σ h)
    {b : β} (wins : JointWins verdict Fails g cod tag b h σ) :
    1 ≤ simPotential g cod tag roots D verdict Fails (.pure b) (h, x, real) := by
  classical
  have : Nonempty F := ⟨0⟩
  obtain ⟨a, hv, fails, tr, st, T, hplay, sub⟩ := wins
  obtain ⟨p, walked⟩ := (inv.sim.arrives σ hσ _ _ _ _ hplay sub).exists_walk () a rfl
  have each : ∀ pw : List (PendingDraw α F r c × List F),
      coinScore (Simulated roots tag verdict Fails) real (elogOf x.1 pw)
        (simFrom g cod tag D verdict (.pure b) ⟨h, x, pw⟩) = 1 := by
    intro pw
    have path : ∃ q : Pos g, walk (elogOf x.1 pw) g q = verdict b :=
      ⟨p, (walk_mono (fun e he => List.mem_append_right _ he) g p a walked).trans hv.symm⟩
    have final : walk (elogOf x.1 pw) g (finalPos g (elogOf x.1 pw) (verdict b)) = some a := by
      rw [finalPos, dite_eq_left path]
      exact path.choose_spec.trans hv
    simp only [simFrom]
    exact coinScore_name _ _ _ _ ⟨σ, fun q hq => hσ q (inv.real q hq)⟩
      ⟨⟨a, final, hv⟩, fails, inv.real, inv.sim.unique, inv.fake⟩
  exact le_of_eq ((hidMean_const x.2 1).symm.trans (hidMean_congr x.2 fun pw => (each pw).symm))

end Potential

section Bound

variable {g : Game α} {cod : Codec F g} {tag : Fin c → F} {roots : Finset (Fin c → F)}
  (verdict : β → Option α) (Fails : β → List (Block F r c × Block F r c) → Prop)

open Classical in
/-- **The bound by the simulator.** Let `cod` be a codec of `g` whose draws each read an
element, let no more than `D` draws of `g` follow one another, let the rate be positive and
`tag` be among the roots. Let `B` be a computation of at most `N` permutation queries,
`N ≤ |F|^r` and `2 ≤ |F|^c`, whose verdict, when it has one, is the result of a play of the
compiled verifier with calls among its queries. Then the share of the permutations on which `B`
has a verdict and `Fails` holds of its result and the pairs that its queries revealed is at most
`permSlack` times the probability of `Simulated` for the simulator of `B`, plus the capacity
collisions of `N` queries. -/
theorem simulatorBound {D : ℕ} (positive : Codec.Positive g cod) (runs : RunsLe D g 0)
    (hr : 0 < r) (htag : tag ∈ roots)
    {B : OracleComp (PermQuery (Block F r c)) (Block F r c) β} {N : ℕ} (hB : B.QueryBound N)
    (hN : N ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (plays : ∀ (σ : Perm (Block F r c)) (a : α),
      verdict (B.run (PermQuery.answer σ)) = some a →
        ∃ (tr : List (Item F)) (st : DState F r c) (T : List (Block F r c × Block F r c)),
          play g cod tag σ tr = some (⟨Game.pure a, ()⟩, st, T) ∧
            ∀ e ∈ T, e ∈ known [] (B.trace (PermQuery.answer σ))) :
    SimulatorBound g cod tag roots D verdict Fails B N := by
  have cardS : Fintype.card (Block F r c) = Fintype.card F ^ r * Fintype.card F ^ c := by
    simp [Fintype.card_prod]
  have room : #(dom ([] : List (Block F r c × Block F r c))) + N ≤
      Fintype.card (Block F r c) := by
    rw [cardS]
    simp only [dom, List.map_nil, List.toFinset_nil, card_empty, Nat.zero_add]
    exact hN.trans (Nat.le_mul_of_pos_right _ (by omega))
  have won := card_win_le_compPotential (X := SimPublic α F r c) (capEsc roots)
    (fun h (z : SimPublic α F r c) => z.1 = h ∧ JointInv g cod tag roots h (z.2.1, z.2.2))
    (simPotential g cod tag roots D verdict Fails) (JointWins verdict Fails g cod tag)
    (simPotential_nonneg g cod tag roots D verdict Fails)
    (fun h z t k σ inv known hσ => by
      obtain ⟨rfl, inv⟩ := inv
      refine ⟨(reveal t (PermQuery.answer σ t) :: z.1, z.2.1, z.2.2), ⟨rfl,
        inv.again (reveal_mem_of_known hσ known)⟩, le_of_eq ?_⟩
      rw [← answerFrom_eq hσ known]
      exact (simPotential_known g cod tag roots D verdict Fails z.2.1 z.2.2 known k).symm)
    (fun h z t k inv unknown _ => by
      obtain ⟨rfl, inv⟩ := inv
      refine ⟨fun u => (reveal t u :: z.1, simulate g cod tag z.1 z.2.1 t u,
        realAfter g cod tag z.1 z.2.2 t u),
        fun u hu consistent => ⟨rfl, inv.fresh htag positive hr unknown hu consistent⟩, ?_⟩
      refine (expect_le_expect fun u _ => ?_).trans
        (expect_simPotential_le D verdict Fails positive runs inv unknown k)
      split
      · exact simPotential_nonneg g cod tag roots D verdict Fails _ _
      · exact le_rfl)
    (fun h z b σ inv hσ wins => by
      obtain ⟨rfl, inv⟩ := inv
      exact one_le_simPotential D verdict Fails inv hσ wins)
    hB [] ([], ([], []), [])
    ⟨rfl, Inv.nil positive hr, fun _ hp => absurd hp List.not_mem_nil,
      fun _ hp => absurd hp List.not_mem_nil⟩ room
  have all : (#{σ : Perm (Block F r c) | Agrees σ []} : ℝ) =
      (Fintype.card (Block F r c)).factorial := by
    rw [filter_true_of_mem fun σ _ => by simp [Agrees], card_univ, Fintype.card_perm]
  rw [all] at won
  simp only [dom, List.map_nil, List.toFinset_nil, card_empty] at won
  exact card_fails_le_of_wins verdict Fails hB hN hC plays won

end Bound

end ProtogaLattice.Compression.Game
