import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Simulator

/-!
# The simulator's restoration at a draw gives uniform elements

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

At the first answer of a draw the simulator restores at the draw's node, receives the game's
coin and flips a uniform preimage of it under the codec's decoding (Chiesa and Orrù, ePrint
2025/536, Section 5.4, D2SAlgo item 3(e)). Because the decoding is regular, the preimage is a
uniform vector of elements, and the draw that the game logged is the draw that the vector
decodes to.

* `expect_fiber_of_regular`: a uniform value of a regular map and then a uniform preimage of it
  is a uniform element.
* `coinScore_fiberDraw`: the score of `fiberDraw`, at a draw that is the node of some position,
  is the mean over uniform vectors `v` of the score of the continuation at `v` with the draw to
  `dec v` logged.

Scope. This is the first step of the analysis of `sim`. The statements for `genChain`
(`Proofs.Transcript.Duplex.GameCompile.SimChain`), for `stage` and `siteGen`
(`Proofs.Transcript.Duplex.GameCompile.SimStage`), and the bound `SimulatorBound`
(`Proofs.Transcript.Duplex.GameCompile.SimBound`) are in the modules named.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α F : Type}

open Classical in
theorem nonempty_fiber_of_regular {X C : Type} [Finite X] [Nonempty X] {dec : X → C}
    (regular : Regular dec) (c : C) : Nonempty {x // dec x = c} := by
  have some : Nonempty {x // dec x = dec (Classical.arbitrary X)} := ⟨⟨_, rfl⟩⟩
  have pos : 0 < Nat.card {x // dec x = c} := by
    rw [regular c (dec (Classical.arbitrary X))]
    exact Nat.card_pos
  exact (Nat.card_pos_iff.mp pos).1

open Classical in
/-- **A uniform value of a regular map and then a uniform preimage of it is a uniform
element.** -/
theorem expect_fiber_of_regular {X C : Type} [Fintype X] [Fintype C] [Nonempty X] {dec : X → C}
    (regular : Regular dec) (f : X → ℝ) :
    𝔼 c, 𝔼 v : {x // dec x = c}, f v.1 = 𝔼 x, f x := by
  have fiber : ∀ c, Fintype.card {x // dec x = c} =
      #{x | dec x = dec (Classical.arbitrary X)} := by
    intro c
    have := regular c (dec (Classical.arbitrary X))
    rwa [Nat.card_eq_fintype_card, Nat.card_eq_fintype_card,
      Fintype.card_subtype (fun x => dec x = dec (Classical.arbitrary X))] at this
  have positive : 0 < #{x | dec x = dec (Classical.arbitrary X)} :=
    card_pos.mpr ⟨Classical.arbitrary X, by simp⟩
  generalize #{x | dec x = dec (Classical.arbitrary X)} = k at fiber positive
  have inner : ∀ c, 𝔼 v : {x // dec x = c}, f v.1 = (∑ x ∈ univ.filter (dec · = c), f x) / k := by
    intro c
    rw [Fintype.expect_eq_sum_div_card, fiber c]
    congr 1
    exact (Finset.sum_subtype (univ.filter (dec · = c)) (fun x => by simp) f).symm
  have card : (Fintype.card X : ℝ) = k * Fintype.card C := by
    have split : Fintype.card X = ∑ c : C, #{x | dec x = c} := by
      rw [← card_univ]
      exact card_eq_sum_card_fiberwise fun x _ => mem_univ _
    have each : ∀ c : C, #{x | dec x = c} = k := fun c => by
      rw [← fiber c, Fintype.card_subtype]
    rw [split, sum_congr rfl fun c _ => each c, sum_const, card_univ, smul_eq_mul]
    push_cast
    ring
  have : Nonempty C := ⟨dec (Classical.arbitrary X)⟩
  have kne : (k : ℝ) ≠ 0 := by exact_mod_cast positive.ne'
  have cne : (Fintype.card C : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [Fintype.expect_eq_sum_div_card, Fintype.expect_eq_sum_div_card, card,
    sum_congr rfl fun c _ => inner c, ← Finset.sum_div, Finset.sum_fiberwise univ dec f]
  field_simp

section Score

variable [Fintype F] {S Out : Type} [Fintype S] [DecidableEq S] {g : Game α}
  (E : List (S × S) → Out → Option α → Prop)

open Classical in
/-- **The restoration at a draw gives a uniform vector**, and logs the draw to its decoding. -/
theorem coinScore_fiberDraw [Nonempty F] (hr : List (S × S)) (log : Log α) {C : Type}
    [Fintype C] [Nonempty C] {bad : Finset C} {next : C → Game α} {len : ℕ}
    {dec : (Fin len → F) → C} (regular : Regular dec)
    (here : ∃ p : Pos g, Pos.node g p = draw C bad next)
    (k : (Fin len → F) → CoinRestorer (PermQuery S) S g Out)
    (other : CoinRestorer (PermQuery S) S g Out) :
    coinScore E hr log (fiberDraw C bad next dec k other) =
      𝔼 v : Fin len → F, coinScore E hr ((draw C bad next, next (dec v)) :: log) (k v) := by
  unfold fiberDraw
  rw [dite_eq_left here, coinScore_restoreAs,
    ← expect_fiber_of_regular regular fun v =>
      coinScore E hr ((draw C bad next, next (dec v)) :: log) (k v)]
  refine expect_congr rfl fun coin _ => ?_
  rw [dite_eq_left (nonempty_fiber_of_regular regular coin)]
  have := nonempty_fiber_of_regular regular coin
  rw [coinScore_flip]
  exact expect_congr rfl fun v _ => by rw [v.2]

end Score

end ProtogaLattice.Compression.Game
