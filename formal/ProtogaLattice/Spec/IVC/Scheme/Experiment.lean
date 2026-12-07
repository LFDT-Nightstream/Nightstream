import ProtogaLattice.Spec.Compression.Game.Restoration
import ProtogaLattice.Spec.IVC.Scheme.Construction2
import Mathlib.SetTheory.Cardinal.Finite
import Mathlib.Tactic.FieldSimp

/-!
# A game's draws as an adversary's uniform tape

Decision record: `paper/decisions/DR-028-akita-compression.md`, unit C4. Lemma 17 (`Lemma17.lean`)
counts the tapes of an adversary, uniform over a finite type. The compression argument's soundness
bounds `prob s g E`, the probability of `E` over a game's draws against one strategy `s`
(`Compression.Game`). This module puts the two on one space.

* `Draws s g`: a tape for the game `g` against `s`. At a draw it holds one value of the draw and a
  tape for each branch, and at a message the tape after the strategy's message. `play` plays the
  game on a tape. Each type is finite and nonempty.
* `natCard_play`, `card_filter_play`: the share of tapes whose outcome is in `E` is `prob s g E`.
  Uniform over a product is uniform on each factor, so the branch a draw takes is uniform and its
  tape is uniform.
* `play_ends`, `walk_ends`, `restore_ends`: an outcome on any tape is one of the game's leaves, and
  a result of the state-restoration experiment is one of the game's or none.
* `Adversary.ofGame`: the IVC adversary whose tape is the game's draws and whose claim is read from
  the outcome. `deciderSoundSplit_ofGame`: a split decider whose bad event lies in `E` is sound for
  it with error `prob s g E`.

SuperNeo builds the same adversary over probability mass functions, with the experiment's law
as its tape (`Export/BoundedDepth/FinalHistory.lean`, `adversary`, at commit `b4e170d`). Here the
tape stays uniform and finite, as Lemma 17 counts it.
-/

namespace ProtogaLattice.Protocols.IVC

open Finset ProtogaLattice.Compression ProtogaLattice.Compression.Game
open scoped BigOperators

variable {α : Type}

/-- A tape for the game `g` against the strategy `s`: at a draw, one value of the draw and a tape
for each branch; at a message, the tape after the strategy's message. -/
def Draws (s : Strategy α) : Game α → Type
  | Game.pure _ => Unit
  | Game.draw C _ next => C × ((c : C) → Draws s (next c))
  | Game.recv M next => Draws s (next (s M next))

/-- The outcome of the game against `s` on a tape. -/
def play (s : Strategy α) : (g : Game α) → Draws s g → α
  | Game.pure a, _ => a
  | Game.draw _ _ next, t => play s (next t.1) (t.2 t.1)
  | Game.recv M next, t => play s (next (s M next)) t

theorem Draws.finite (s : Strategy α) (g : Game α) : Finite (Draws s g) := by
  induction g with
  | pure a => exact inferInstanceAs (Finite Unit)
  | draw C bad next ih =>
    have := ih
    exact inferInstanceAs (Finite (C × ((c : C) → Draws s (next c))))
  | recv M next ih => exact ih _

theorem Draws.nonempty (s : Strategy α) (g : Game α) : Nonempty (Draws s g) := by
  induction g with
  | pure a => exact inferInstanceAs (Nonempty Unit)
  | draw C bad next ih =>
    exact ⟨(Classical.arbitrary C, fun c => Classical.choice (ih c))⟩
  | recv M next ih => exact ih _

instance (s : Strategy α) (g : Game α) : Finite (Draws s g) := Draws.finite s g

noncomputable instance (s : Strategy α) (g : Game α) : Fintype (Draws s g) := Fintype.ofFinite _

instance (s : Strategy α) (g : Game α) : Nonempty (Draws s g) := Draws.nonempty s g

/-- On a product of finite nonempty types, the tapes whose factor `c` meets `p` are a share of the
product equal to the share of `p` in the factor. -/
theorem natCard_pi_eval {C : Type} [Fintype C] [DecidableEq C] {D : C → Type} [∀ c, Finite (D c)]
    (c : C) (p : D c → Prop) :
    Nat.card {f : (c : C) → D c // p (f c)} * Nat.card (D c) =
      Nat.card {x : D c // p x} * Nat.card ((c : C) → D c) := by
  have split : {f : (c : C) → D c // p (f c)} ≃
      {x : D c // p x} × ((j : {j // j ≠ c}) → D j) :=
    ((Equiv.piSplitAt c D).subtypeEquiv (p := fun f => p (f c)) (q := fun y => p y.1)
      fun f => Iff.rfl).trans Equiv.prodSubtypeFstEquivSubtypeProd
  rw [Nat.card_congr split, Nat.card_congr (Equiv.piSplitAt c D), Nat.card_prod, Nat.card_prod]
  ring

/-- The share of tapes whose outcome is in `E` is `prob s g E`. -/
theorem natCard_play (s : Strategy α) (g : Game α) (E : α → Prop) :
    (Nat.card {t : Draws s g // E (play s g t)} : ℝ) = prob s g E * Nat.card (Draws s g) := by
  classical
  induction g with
  | pure a =>
    show (Nat.card {t : Unit // E a} : ℝ) = prob s (.pure a) E * Nat.card Unit
    simp only [prob, Nat.card_unique, Nat.cast_one, mul_one]
    by_cases h : E a
    · rw [ite_eq_left h, Nat.card_congr (Equiv.subtypeUnivEquiv fun _ => h), Nat.card_unique,
        Nat.cast_one]
    · have : IsEmpty {t : Unit // E a} := ⟨fun t => h t.2⟩
      rw [ite_eq_right h, Nat.card_of_isEmpty, Nat.cast_zero]
  | draw C bad next ih =>
    show (Nat.card {t : C × ((c : C) → Draws s (next c)) // E (play s (next t.1) (t.2 t.1))} : ℝ) =
      prob s (.draw C bad next) E * Nat.card (C × ((c : C) → Draws s (next c)))
    have each : ∀ c, (Nat.card {f : (c : C) → Draws s (next c) // E (play s (next c) (f c))} : ℝ) =
        prob s (next c) E * Nat.card ((c : C) → Draws s (next c)) := fun c => by
      have key := natCard_pi_eval (D := fun c => Draws s (next c)) c fun t => E (play s (next c) t)
      have pos : (0 : ℝ) < Nat.card (Draws s (next c)) := by
        exact_mod_cast Nat.card_pos (α := Draws s (next c))
      have key' : (Nat.card {f : (c : C) → Draws s (next c) // E (play s (next c) (f c))} : ℝ) *
          Nat.card (Draws s (next c)) = Nat.card {x : Draws s (next c) // E (play s (next c) x)} *
            Nat.card ((c : C) → Draws s (next c)) := by exact_mod_cast key
      rw [ih c] at key'
      have : (Nat.card {f : (c : C) → Draws s (next c) // E (play s (next c) (f c))} : ℝ) *
          Nat.card (Draws s (next c)) = prob s (next c) E * Nat.card ((c : C) → Draws s (next c)) *
            Nat.card (Draws s (next c)) := by rw [key']; ring
      exact mul_right_cancel₀ pos.ne' this
    rw [Nat.card_congr (Equiv.subtypeProdEquivSigmaSubtype
        fun (c : C) (f : (c : C) → Draws s (next c)) => E (play s (next c) (f c))),
      Nat.card_sigma, Nat.cast_sum, Fintype.sum_congr _ _ each, ← Finset.sum_mul, Nat.card_prod,
      Nat.cast_mul, Nat.card_eq_fintype_card (α := C)]
    have hC : (Fintype.card C : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
    change _ = (𝔼 c, prob s (next c) E) * _
    rw [Finset.expect_eq_sum_div_card, Finset.card_univ]
    field_simp
  | recv M next ih => exact ih _

open Classical in
/-- `natCard_play` as a count of the tapes. -/
theorem card_filter_play (s : Strategy α) (g : Game α) (E : α → Prop) :
    ((univ.filter fun t : Draws s g => E (play s g t)).card : ℝ) =
      prob s g E * Fintype.card (Draws s g) := by
  rw [← Fintype.card_subtype, Fintype.card_eq_nat_card, Fintype.card_eq_nat_card]
  exact natCard_play s g E

/-- The outcome on every tape is one of the game's leaves. -/
theorem play_ends (s : Strategy α) {Q : α → Prop} : ∀ (g : Game α), g.Ends Q → ∀ t, Q (play s g t)
  | Game.pure _, h, _ => h
  | Game.draw _ _ next, h, t => play_ends s (next t.1) (h t.1) (t.2 t.1)
  | Game.recv M next, h, t => play_ends s (next (s M next)) (h _) t

/-- A path that the oracle answered ends at one of the game's leaves. -/
theorem walk_ends {Q : α → Prop} (log : Log α) :
    ∀ (g : Game α), g.Ends Q → ∀ (p : Pos g) (a : α), walk log g p = some a → Q a
  | Game.pure b, h, _, a, equal => by
      simp only [walk, Option.some.injEq] at equal
      exact equal ▸ h
  | Game.draw _ _ next, h, p, a, equal => by
      match p with
      | none => simp [walk] at equal
      | some ⟨c, p⟩ =>
          simp only [walk] at equal
          split_ifs at equal
          exact walk_ends log (next c) (h c) p a equal
  | Game.recv _ next, h, p, a, equal => by
      match p with
      | none => simp [walk] at equal
      | some ⟨m, p⟩ => exact walk_ends log (next m) (h m) p a equal

/-- A result of the state-restoration experiment is none or one of the game's leaves. -/
theorem restore_ends (g : Game α) {Q : α → Prop} (h : g.Ends Q) :
    ∀ (q : ℕ) (log : Log α), (restore g q log).Ends fun r => ∀ a, r = some a → Q a := by
  intro q
  induction q with
  | zero => exact fun log p a equal => walk_ends log g h p a equal
  | succ q ih =>
      intro log p
      show (answer (fun log' => restore g q log') log (Pos.node g p)).Ends _
      generalize Pos.node g p = n
      cases n with
      | draw C bad next => exact fun c => ih _
      | pure b => exact ih log
      | recv M next => exact ih log

variable {T : Types} {P : Type}

/-- The IVC adversary whose tape is the draws of the game `g` against `s` and whose claim is read
from the game's outcome. -/
noncomputable def Adversary.ofGame (s : Strategy α) (g : Game α) (claim : α → Claim T P) :
    Adversary T P where
  Tape := Draws s g
  claim t := claim (play s g t)

/-- A split decider whose bad event on each outcome lies in `E` is sound for the game's adversary
with error `prob s g E`. -/
theorem deciderSoundSplit_ofGame {S : Scheme T} {R : Relations T}
    {decide : ℕ → T.Running → T.Fresh → P → Prop}
    {ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness} (s : Strategy α)
    (g : Game α) (claim : α → Claim T P) (E : α → Prop)
    (cover : ∀ a, S.AcceptsSplit decide (claim a) →
      ¬ S.AcceptsSplit (fun n U u p => R.running (n - 1) U (ext n U u p).1 ∧
        R.fresh u (ext n U u p).2) (claim a) → E a) :
    DeciderSoundSplit S R decide ext (Adversary.ofGame s g claim) (prob s g E) := by
  classical
  unfold DeciderSoundSplit
  refine le_trans (Nat.cast_le.mpr (card_le_card fun t ht => ?_)) (card_filter_play s g E).le
  obtain ⟨-, hacc, hno⟩ := mem_filter.mp ht
  exact mem_filter.mpr ⟨mem_univ _, cover _ hacc hno⟩

end ProtogaLattice.Protocols.IVC
