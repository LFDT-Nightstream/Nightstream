import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Composed
import tests.Compression.GameCompileRate8

/-!
# The composed bound of the compiled verifier at two rounds

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.
`Game.compiled_composed` (`Proofs.Transcript.Duplex.GameCompile.Composed`) at the game
`twoRounds` of `tests.Compression.GameCompileRate8`, rate 8 and capacity 4, with an event that
reads the queries: the verifier accepts with a zero challenge and the experiment asked at most
`Q + 2` queries. No computation has the event with both challenges nonzero, so the bound for the
computations holds with `δ = 0`.

* `twoRounds_composed`: the share of the permutations with the event is at most
  `permSlack |F|^12 (Q + 2) · (Q + 2)/|F|` plus the capacity collisions.
-/

namespace ProtogaLattice.Tests.GameCompileComposed

open Finset Equiv ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game
open ProtogaLattice.Tests.GameCompileRate8

variable (F : Type) [Field F] [Fintype F]

/-- The verifier accepts with a zero challenge, and the experiment asked at most `n` queries. -/
def ZeroWithin (n : ℕ) (tr : List (PermQuery (Block F 8 4) × Block F 8 4))
    (y : List F × Option (Result F)) : Prop :=
  tr.length ≤ n ∧ ∃ a, y.2 = some a ∧ (a.2.1 = 0 ∨ a.2.2.2 = 0)

open Classical in
/-- **The composed bound at two rounds.** For every adversary of at most `Q` permutation queries,
the share of the permutations on which the experiment asks at most `Q + 2` queries and the
compiled verifier accepts with a zero challenge is at most
`permSlack |F|^12 (Q + 2) · (Q + 2)/|F|` plus the capacity collisions of `Q + 2` queries. -/
theorem twoRounds_composed [DecidableEq F] (tag : Fin 4 → F)
    (A : OracleComp (PermQuery (Block F 8 4)) (Block F 8 4) (List F)) (Q : ℕ)
    (hA : A.QueryBound Q) (hQ : Q + 2 ≤ Fintype.card F ^ 8) (hC : 2 ≤ Fintype.card F ^ 4) :
    (#{σ : Perm (Block F 8 4) | ZeroWithin F (Q + 2)
        ((compiledExperiment (twoRounds F) tag (twoRoundsCodec F) A).trace (PermQuery.answer σ))
        ((compiledExperiment (twoRounds F) tag (twoRoundsCodec F) A).run (PermQuery.answer σ))} :
        ℝ) / (Fintype.card F ^ 12).factorial ≤
      permSlack (Fintype.card F ^ 12) (Q + 2) * (((Q + 2 : ℕ) : ℝ) * (1 / Fintype.card F)) +
        ((Duplex.spongeError 1 0 (Fintype.card F ^ 8) (Fintype.card F ^ 4) (Q + 2) : ℚ) : ℝ) := by
  have bound := compiled_composed (twoRounds F) (twoRoundsCodec F)
    (twoRounds_positive F) (twoRounds_runs F)
    (by decide : 0 < 8) (mem_singleton_self tag) (fun a => a.2.1 ≠ 0 ∧ a.2.2.2 ≠ 0)
    (twoRounds_avoids F) (twoRounds_density F) (by positivity) (δ := 0) hA
    (by rw [calls_twoRounds]; exact hQ) hC (fun _ tr y => ZeroWithin F (Q + 2) tr y)
    (fun B _ => by
      refine le_of_eq ?_
      rw [zero_mul, Nat.cast_eq_zero, card_eq_zero]
      refine eq_empty_of_forall_notMem fun σ hσ => ?_
      simp only [mem_filter, mem_univ, true_and] at hσ
      obtain ⟨inside, -, a, result, zero⟩ := hσ
      obtain ⟨first, last⟩ := inside a result
      exact zero.elim first last)
  rw [calls_twoRounds, card_block] at bound
  simpa using bound

end ProtogaLattice.Tests.GameCompileComposed

#audit_axioms ProtogaLattice.Tests.GameCompileComposed.twoRounds_composed
