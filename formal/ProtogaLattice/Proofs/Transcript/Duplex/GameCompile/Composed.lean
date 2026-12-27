import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Sound

/-!
# The compiled game composed with a bound on its accepted runs

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Interaction.composed_restore` (`Proofs.Compression.Game.OracleExperiment`) bounds an event of
the queries, the permutation and the result of an interactive run by the game's error and a bound
for the computations whose result is a path off the bad sets. This module is the same
composition for the compiled verifier of `Spec.Transcript.Duplex.GameCompile`: the adversary's
proof and the verifier's run are one computation, the game's error is that of
`Game.compiled_le_density`, and the event reads the queries of the adversary followed by the
verifier's, the permutation, the proof and the verifier's result.

* `compiledExperiment`: the adversary's proof, then the compiled verifier, with both results.
  `run_compiledExperiment`, `trace_compiledExperiment`, `compiledExperiment_queryBound`.
* `compiled_composed`: the composed bound.

Scope. The game and the property `P` of its paths off the bad sets are fixed before the
permutation. The event `Fails` may read the permutation and the queries. The bound for the
computations is asked of every computation with the experiment's query bound and says nothing of
the positions at which the adversary's queries were asked: the run with legal positions of
`Interaction.Restores` is not built here.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α : Type} {F : Type}

section Composed

variable [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ} {tag : Fin c → F}
  {roots : Finset (Fin c → F)}

/-- The adversary's proof, then the compiled verifier on it: the non-interactive experiment as one
computation, whose result is the proof with the verifier's result. -/
noncomputable def compiledExperiment (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) (List F × Option α) :=
  A.bind fun proof => (compiledVerify g tag cod proof).bind fun res => .pure (proof, res)

omit [Fintype F] [DecidableEq F] in
theorem run_compiledExperiment (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F))
    (O : PermQuery (Block F r c) → Block F r c) :
    (compiledExperiment g tag cod A).run O =
      (A.run O, (compiledVerify g tag cod (A.run O)).run O) := by
  simp [compiledExperiment]

omit [Fintype F] [DecidableEq F] in
theorem trace_compiledExperiment (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F))
    (O : PermQuery (Block F r c) → Block F r c) :
    (compiledExperiment g tag cod A).trace O =
      A.trace O ++ (compiledVerify g tag cod (A.run O)).trace O := by
  rw [compiledExperiment, OracleComp.trace_bind, OracleComp.trace_bind]
  simp [OracleComp.trace]

omit [DecidableEq F] in
theorem compiledExperiment_queryBound (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q : ℕ}
    (hA : A.QueryBound Q) :
    (compiledExperiment g tag cod A).QueryBound (Q + calls g cod r) :=
  hA.bind (OracleComp.Ensures.of_forall (fun _ => trivial) A) fun proof (_ : True) => by
    have bound := (compiledVerify_queryBound (r := r) g tag cod proof).bind
      (OracleComp.Ensures.of_forall (fun _ => trivial) _)
      (f := fun res => OracleComp.pure (proof, res)) (Q' := 0)
      fun res (_ : True) => .pure (proof, res) 0
    exact bound

open Classical in
/-- **The composed bound for the compiled verifier.** Let `g`, `cod`, `D`, the rate and `tag` be
as in `compiled_le_density`: each path of `g` off the bad sets ends in `P` and the bad sets have
density at most `ε`. Let `δ` bound, for every computation of at most `N = Q + calls g cod r`
queries that returns a proof and a result, the share of the permutations on which its result,
if any, is in `P` and it has the property `Fails` of the permutation, its queries and what it
returns. Then for an adversary of at most `Q` queries, the experiment of its proof and the
compiled verifier has `Fails` on at most a share `permSlack · D · N · ε`, plus the capacity
collisions, plus `δ`. -/
theorem compiled_composed (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0)
    (hr : 0 < r) (htag : tag ∈ roots) (P : α → Prop) (avoids : g.Avoids P) {ε δ : ℝ}
    (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q : ℕ}
    (hA : A.QueryBound Q) (hN : Q + calls g cod r ≤ Fintype.card F ^ r)
    (hC : 2 ≤ Fintype.card F ^ c)
    (Fails : Perm (Block F r c) → List (PermQuery (Block F r c) × Block F r c) →
      List F × Option α → Prop)
    (clear : ∀ B : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F × Option α),
      B.QueryBound (Q + calls g cod r) →
        (#{σ : Perm (Block F r c) | (∀ a, (B.run (PermQuery.answer σ)).2 = some a → P a) ∧
            Fails σ (B.trace (PermQuery.answer σ)) (B.run (PermQuery.answer σ))} : ℝ) ≤
          δ * (Fintype.card (Block F r c)).factorial) :
    (#{σ : Perm (Block F r c) |
          Fails σ ((compiledExperiment g tag cod A).trace (PermQuery.answer σ))
            ((compiledExperiment g tag cod A).run (PermQuery.answer σ))} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) (Q + calls g cod r) *
          (((D * (Q + calls g cod r) : ℕ) : ℝ) * ε) +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
          (Q + calls g cod r) : ℚ) : ℝ) + δ := by
  have total : (0 : ℝ) < (Fintype.card (Block F r c)).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have game := compiled_le_density g cod positive runs hr htag P avoids density nonneg hA hN hC
  have rest := clear (compiledExperiment g tag cod A) (compiledExperiment_queryBound g tag cod hA)
  have cover : #{σ : Perm (Block F r c) |
        Fails σ ((compiledExperiment g tag cod A).trace (PermQuery.answer σ))
          ((compiledExperiment g tag cod A).run (PermQuery.answer σ))} ≤
      #{σ : Perm (Block F r c) | CompiledFails g tag cod (fun a => ¬ P a) A σ} +
        #{σ : Perm (Block F r c) |
          (∀ a, ((compiledExperiment g tag cod A).run (PermQuery.answer σ)).2 = some a → P a) ∧
            Fails σ ((compiledExperiment g tag cod A).trace (PermQuery.answer σ))
              ((compiledExperiment g tag cod A).run (PermQuery.answer σ))} := by
    refine (card_le_card fun σ hσ => ?_).trans (card_union_le _ _)
    simp only [mem_filter, mem_univ, true_and, mem_union] at hσ ⊢
    by_cases inside : ∀ a, ((compiledExperiment g tag cod A).run (PermQuery.answer σ)).2 = some a → P a
    · exact Or.inr ⟨inside, hσ⟩
    · push Not at inside
      obtain ⟨a, result, outside⟩ := inside
      rw [run_compiledExperiment] at result
      exact Or.inl ⟨a, result, outside⟩
  rw [div_le_iff₀ total] at game ⊢
  rw [add_mul]
  calc _ ≤ ((#{σ : Perm (Block F r c) | CompiledFails g tag cod (fun a => ¬ P a) A σ} +
          #{σ : Perm (Block F r c) |
            (∀ a, ((compiledExperiment g tag cod A).run (PermQuery.answer σ)).2 = some a → P a) ∧
              Fails σ ((compiledExperiment g tag cod A).trace (PermQuery.answer σ))
                ((compiledExperiment g tag cod A).run (PermQuery.answer σ))} : ℕ) : ℝ) := by
        exact_mod_cast cover
    _ ≤ _ := by
      rw [Nat.cast_add]
      exact add_le_add game rest

end Composed

end ProtogaLattice.Compression.Game
