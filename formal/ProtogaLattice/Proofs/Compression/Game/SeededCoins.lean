import ProtogaLattice.Proofs.Compression.Game.CoinRestorer
import ProtogaLattice.Proofs.Compression.Game.RestorerMachine

/-!
# A seeded bound for a class of families of provers with coins

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The simulator of a compiled verifier is a state-restoration prover with coins of its own
(`CoinRestorer`), and its coins are uniform field elements and uniform preimages, which no
machine on a tape of bits samples exactly. An assumption that is to be applied to it speaks of
a family of such provers, one for each seed, and of the mean over the seed of the probability
of an event in the seed's experiment.

* `SeededCoinBound g ans Class W ε`: **the form of the assumption.** For every family in
  `Class`, the mean over the seed of the probability of `W` is at most `ε`. The oracle's
  answers `ans seed ω` may be a fixed function of the seed, with `Ω` a point, or a uniform
  permutation.
* `SeededCoinBound.mono`, `seededCoinBound_one`: it passes to a larger error and holds at the
  error 1.
* `seededCoinBound_of_all_but`: **a class whose families win on few seeds does not refute
  it.**
* `SeededCoinBound.false_of_family`: what refutes it.
* `expect_share_fix`, `SeededCoinBound.tapes`: the probability of a prover with coins is the
  mean over its tapes, so the bound holds of the mean over the seed and the tape of the
  provers with positions `(X seed).fix ρ`.

Scope. `Class` and `W` are parameters. With the class of all families the proposition is false
for an event that some prover has on every seed, and with an event that no output has it holds
at the error 0 and says nothing, so a statement names both. No class is defined here from a
machine model: the tree's machines read a tape of bits and have no oracle
(`Restorer.Computes`), and the simulator's coins are not bits. The event of a collision of the
instance's sponge for the lift of a prover is not instantiated here.
-/

namespace ProtogaLattice.Compression.Game

open Finset
open scoped BigOperators

variable {T F α Ω : Type} [Fintype Ω] {β : (Fin 32 → UInt8) → Type}
  {g : ∀ seed, Game (β seed)}

/-- **A seeded bound for a class of families of provers with coins.** -/
def SeededCoinBound (g : ∀ seed : Fin 32 → UInt8, Game (β seed))
    (ans : (Fin 32 → UInt8) → Ω → T → F)
    (Class : (∀ seed, CoinRestorer T F (g seed) α) → Prop)
    (W : ∀ seed, Ω → List (T × F) → α × Option (β seed) → Prop) (ε : ℝ) : Prop :=
  ∀ X : ∀ seed, CoinRestorer T F (g seed) α, Class X →
    𝔼 seed, Interaction.share (ans seed) ((X seed).erase []) (W seed) ≤ ε

variable {ans : (Fin 32 → UInt8) → Ω → T → F}
  {Class : (∀ seed, CoinRestorer T F (g seed) α) → Prop}
  {W : ∀ seed, Ω → List (T × F) → α × Option (β seed) → Prop}

theorem SeededCoinBound.mono {ε ε' : ℝ} (holds : SeededCoinBound g ans Class W ε)
    (le : ε ≤ ε') : SeededCoinBound g ans Class W ε' :=
  fun X mem => (holds X mem).trans le

theorem share_le_one_of_nonempty [Nonempty Ω] {γ : Type} (answers : Ω → T → F)
    (I : Interaction T F γ) (E : Ω → List (T × F) → γ → Prop) :
    Interaction.share answers I E ≤ 1 := by
  unfold Interaction.share
  rw [← Fintype.expect_eq_sum_div_card]
  exact expect_le univ_nonempty fun ω _ => Interaction.prob_le_one _ _ _

/-- **It holds at the error 1.** -/
theorem seededCoinBound_one [Nonempty Ω] : SeededCoinBound g ans Class W 1 :=
  fun _ _ => expect_le univ_nonempty fun _ _ => share_le_one_of_nonempty _ _ _

/-- **A class whose families win on few seeds does not refute it**: if each family of the class
has the event with probability at most `δ` off a set of seeds of its own with at most `b`
seeds, the bound holds at `δ + b / 2^256`. -/
theorem seededCoinBound_of_all_but [Nonempty Ω] {δ : ℝ} (hδ : 0 ≤ δ) {b : ℕ}
    (few : ∀ X, Class X → ∃ bad : Finset (Fin 32 → UInt8), bad.card ≤ b ∧
      ∀ seed, seed ∉ bad → Interaction.share (ans seed) ((X seed).erase []) (W seed) ≤ δ) :
    SeededCoinBound g ans Class W (δ + (b : ℝ) / Fintype.card (Fin 32 → UInt8)) := by
  intro X mem
  obtain ⟨bad, small, off⟩ := few X mem
  have bound := expect_le_of_all_but bad hδ off fun seed => share_le_one_of_nonempty _ _ _
  rw [one_mul] at bound
  exact bound.trans (add_le_add_right
    (div_le_div_of_nonneg_right (Nat.cast_le.mpr small) (Nat.cast_nonneg _)) δ)

/-- **What refutes it**: a family of the class whose mean exceeds the error. -/
theorem SeededCoinBound.false_of_family {ε : ℝ} (X : ∀ seed, CoinRestorer T F (g seed) α)
    (mem : Class X)
    (wins : ¬ 𝔼 seed, Interaction.share (ans seed) ((X seed).erase []) (W seed) ≤ ε) :
    ¬ SeededCoinBound g ans Class W ε :=
  fun holds => wins (holds X mem)

/-- **The probability of a prover with coins is the mean over its tapes.** -/
theorem expect_share_fix [Fintype F] {γ : Type} {h : Game γ} (answers : Ω → T → F)
    (X : CoinRestorer T F h α) (log : Log γ) (E : Ω → List (T × F) → α × Option γ → Prop) :
    𝔼 ρ : X.Coins, Interaction.share answers ((X.fix ρ).erase log) E =
      Interaction.share answers (X.erase log) E := by
  unfold Interaction.share
  rw [← Finset.expect_div, Finset.expect_sum_comm]
  congr 1
  exact sum_congr rfl fun ω _ => CoinRestorer.expect_prob_fix (answers ω) X log (E ω)

/-- Under the bound, the mean over the seed and the tape of the provers with positions of a
family of the class is at most the error. -/
theorem SeededCoinBound.tapes [Fintype F] {ε : ℝ} (holds : SeededCoinBound g ans Class W ε)
    (X : ∀ seed, CoinRestorer T F (g seed) α) (mem : Class X) :
    𝔼 seed, 𝔼 ρ : (X seed).Coins,
        Interaction.share (ans seed) (((X seed).fix ρ).erase []) (W seed) ≤ ε := by
  simp only [expect_share_fix]
  exact holds X mem

end ProtogaLattice.Compression.Game
