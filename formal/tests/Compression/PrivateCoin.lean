import ProtogaLattice.Proofs.Compression.Game.NamedRestoration
import tests.Meta.AxiomAudit

/-!
# A run with a coin of the experiment's own is the run of no prover without coins

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Interaction.Restores` lets the experiment flip a coin that is no draw of the game
(`Restores.coin`), and such a run is a run of `restore` with those coins
(`Interaction.PlaysCoins`). `Interaction.Plays` has no such constructor, because
`Interaction.Plays.exists_restorer` reads a prover with positions (`Restorer`) off a run, with
the same probability of every event, and a `Restorer` flips no coin.

* `flip_restores`, `flip_playsCoins`: the experiment that flips one coin and returns it is a run
  of the game with one result, with no restoration and legal positions.
* `prob_flip`: it returns `true` with probability one half.
* `prob_erase_zero_or_one`: every prover with positions returns `true` with probability zero or
  one.
* `flip_no_restorer`: so no prover with positions has every event with the probability that the
  experiment has it: the conclusion of `Interaction.Plays.exists_restorer` is false for it.
-/

namespace ProtogaLattice.Tests.PrivateCoin

open ProtogaLattice.Compression ProtogaLattice.Compression.Game

/-- The game with one result and no move. -/
def still : Game Unit := .pure ()

/-- The experiment that flips one coin and returns it. -/
def flip : Interaction Unit Unit Bool := .draw Bool fun b => .done b

theorem flip_restores (O : Unit → Unit) :
    Interaction.Restores O (fun _ => some ()) still (fun _ _ => True) [] 0 [] flip :=
  .coin fun _ => .name () trivial rfl

theorem flip_playsCoins (O : Unit → Unit) :
    Interaction.PlaysCoins O (fun _ => some ()) flip (restore still 0 []) :=
  (flip_restores O).plays

theorem prob_flip (O : Unit → Unit) :
    Interaction.prob O flip (fun _ b => b = true) = 1 / 2 := by
  simp [flip, Interaction.prob, Finset.expect, Finset.sum]

theorem prob_erase_zero_or_one (O : Unit → Unit) (X : Restorer Unit Unit still Bool)
    (log : Log Unit) :
    Interaction.prob O (X.erase log) (fun _ y => y.1 = true) = 0 ∨
      Interaction.prob O (X.erase log) (fun _ y => y.1 = true) = 1 := by
  induction X generalizing log with
  | query t k ih => exact ih (O t) log
  | restore p next ih => exact ih () log
  | name p a =>
      simp only [Restorer.erase, Interaction.prob]
      split <;> simp

/-- **No prover with positions has the experiment's probabilities.** -/
theorem flip_no_restorer (O : Unit → Unit) :
    ¬ ∃ X : Restorer Unit Unit still Bool,
      ∀ E : List (Unit × Unit) → Bool → Option Unit → Prop,
        Interaction.prob O flip (fun tr a => E tr a (some ())) =
          Interaction.prob O (X.erase []) fun tr y => E tr y.1 y.2 := by
  rintro ⟨X, same⟩
  have half := (same fun _ a _ => a = true).symm.trans (prob_flip O)
  rcases prob_erase_zero_or_one O X [] with zero | one
  · rw [zero] at half
    norm_num at half
  · rw [one] at half
    norm_num at half

#audit_axioms ProtogaLattice.Compression.Game.Interaction.PlaysCoins.prob_not_le
#audit_axioms ProtogaLattice.Compression.Game.Interaction.Plays.playsCoins
#audit_axioms ProtogaLattice.Compression.Game.Restorer.plays_into
#audit_axioms ProtogaLattice.Tests.PrivateCoin.flip_restores
#audit_axioms ProtogaLattice.Tests.PrivateCoin.flip_playsCoins
#audit_axioms ProtogaLattice.Tests.PrivateCoin.prob_flip
#audit_axioms ProtogaLattice.Tests.PrivateCoin.prob_erase_zero_or_one
#audit_axioms ProtogaLattice.Tests.PrivateCoin.flip_no_restorer

end ProtogaLattice.Tests.PrivateCoin
