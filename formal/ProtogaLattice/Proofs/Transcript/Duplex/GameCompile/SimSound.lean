import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimBound
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.JointAux

/-!
# The compiled verifier against one explicit interactive prover

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`simulatorBound` (`Proofs.Transcript.Duplex.GameCompile.SimBound`) bounds a computation by the
simulator built from it (Chiesa and Orrù, ePrint 2025/536, Section 5.4). Here the computation is
an adversary's proof, the compiled verifier and what runs after them, so the bound names one
state-restoration prover with coins for each adversary, with its counts.

* `coinScore_nil_eq_share`: the score from no pairs and an empty log is the share over all
  permutations.
* `compiled_le_sim`: **for an adversary of at most `Q` queries and a computation of at most `P`
  queries after the verifier**, with `N = Q + calls g cod r + P`, the simulator asks at most `N`
  queries and restores at most `D · N` times, and the share of the permutations on which the
  verifier accepts with `Fails` is at most `permSlack` times the simulator's probability of
  `Simulated`, plus the capacity collisions of `N` queries.
* `compiled_aux_checked_sim`: **the same for an adversary that returns a proof with data, and a
  check off the tag.** The simulator's event is that the game's result on its path is the
  verdict in its output, the output has `W`, and the check on the simulator's own permutation
  returns what the output holds.

Scope. The loss is `permSlack` as a factor and the capacity collisions as a term; neither
theorem takes out the game's own error. The simulator is a `CoinRestorer`, whose coins are
uniform field elements and uniform preimages under the codec's decoding. No machine that
samples them from bits is given, and nothing here bounds its running time beyond the counts.

Differences from the paper. These theorems are not Lemma 5.1 or Theorem 6.1 of ePrint 2025/536.

* One-sided, on an event. Lemma 5.1 bounds the statistical distance between the joint
  distributions of the decision, the instance, the proof and the translated traces. Here the
  probability of one event of the computation is bounded by `permSlack` times the probability
  of `Simulated`, plus the capacity collisions; nothing is proved in the other direction or
  about the distribution of the traces.
* The simulator keeps the permutation: its experiment is over a uniform permutation that it
  queries, where the paper's prover queries only the protocol's random oracles. So it is not a
  prover of the game of Definition 3.12, which has no oracle beside the challenges. The game's
  own error for a prover with an oracle is `Restorer.share_le_add`.
* The decoding is exactly regular, with no bias term; there is no salt; the simulator restores
  at most `D · N` times, `N` counting the forward and the inverse queries, where the paper's
  prover makes at most `t_p` queries, one for each forward query; and the simulator is defined
  with choice, with no running time. `Proofs.Transcript.Duplex.GameCompile.Simulator` lists
  these at the definition.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α γ Aux : Type} {F : Type}

/-- The score from no pairs and an empty log is the share over all permutations. -/
theorem coinScore_nil_eq_share {S Out : Type} [Fintype S] [DecidableEq S] {g : Game α}
    (E : List (S × S) → Out → Option α → Prop) (X : CoinRestorer (PermQuery S) S g Out) :
    coinScore E [] [] X =
      Interaction.share (fun σ : Perm S => PermQuery.answer σ) (X.erase [])
        fun _ tr y => E (known [] tr) y.1 y.2 := by
  have all : agreeing ([] : List (S × S)) = univ :=
    filter_true_of_mem fun σ _ => by simp [Agrees]
  rw [coinScore, all, Interaction.share, Fintype.expect_eq_sum_div_card]

variable [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ} {tag : Fin c → F}
  {roots : Finset (Fin c → F)}

open Classical in
/-- **The compiled verifier against the simulator of its adversary.** Under the hypotheses of
`compiled_le_jointValue`, with `N = Q + calls g cod r + P`: the simulator of the adversary, the
verifier and the computation after them asks at most `N` queries and restores at most `D · N`
times, and the share of the permutations on which the verifier accepts and `Fails` holds is at
most `permSlack` times the simulator's probability of `Simulated` over a uniform permutation
and its coins, plus the capacity collisions of `N` queries. -/
theorem compiled_le_sim (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0) (hr : 0 < r) (htag : tag ∈ roots)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F)} {Q P : ℕ}
    (hA : A.QueryBound Q)
    {post : List F × Option α → OracleComp (PermQuery (Block F r c)) (Block F r c) γ}
    (hpost : ∀ pr, (post pr).QueryBound P)
    (hN : Q + calls g cod r + P ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (Fails : (List F × Option α) × γ → List (Block F r c × Block F r c) → Prop) :
    (sim g cod tag D (fun b : (List F × Option α) × γ => b.1.2)
        (compiledThen g tag cod A post)).Asks (Q + calls g cod r + P) ∧
      (sim g cod tag D (fun b : (List F × Option α) × γ => b.1.2)
        (compiledThen g tag cod A post)).AtMost (D * (Q + calls g cod r + P)) ∧
      (#{σ : Perm (Block F r c) |
            ((compiledThen g tag cod A post).run (PermQuery.answer σ)).1.2.isSome ∧
            Fails ((compiledThen g tag cod A post).run (PermQuery.answer σ))
              (known [] ((compiledThen g tag cod A post).trace (PermQuery.answer σ)))} : ℝ) /
          (Fintype.card (Block F r c)).factorial ≤
        permSlack (Fintype.card (Block F r c)) (Q + calls g cod r + P) *
            Interaction.share (fun σ : Perm (Block F r c) => PermQuery.answer σ)
              ((sim g cod tag D (fun b : (List F × Option α) × γ => b.1.2)
                (compiledThen g tag cod A post)).erase [])
              (fun _ tr y => Simulated roots tag (fun b : (List F × Option α) × γ => b.1.2)
                Fails (known [] tr) y.1 y.2) +
          ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
            (Q + calls g cod r + P) : ℚ) : ℝ) := by
  have bound := compiledThen_queryBound g tag cod hA hpost
  refine ⟨sim_asks g cod tag D _ bound, sim_atMost g cod tag D _ bound, ?_⟩
  rw [← coinScore_nil_eq_share]
  exact simulatorBound (fun b : (List F × Option α) × γ => b.1.2) Fails positive runs hr htag
    bound hN hC fun σ a accepted => compiledThen_plays g tag cod A post σ a accepted

open Classical in
/-- **The compiled verifier and a check of the adversary's data against the simulator.** Under
the hypotheses of `compiled_aux_checked` on the codec, the runs, the check and the counts, with
`N = Q + calls g cod r + Pq`: the simulator of the adversary, the verifier and the check asks at
most `N` queries and restores at most `D · N` times, and the share of the permutations on which
the verifier accepts and the proof, the data, the verifier's result and the check's result have
`W` is at most `permSlack` times the probability, over a uniform permutation and the
simulator's coins, that the game's result on the simulator's path is the verdict in its output,
the output has `W`, and the check on the simulator's permutation returns what the output holds,
plus the capacity collisions of `N` queries. -/
theorem compiled_aux_checked_sim (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0) (hr : 0 < r) (htag : tag ∈ roots)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F × Aux)} {Q Pq : ℕ}
    (hA : A.QueryBound Q) {chk : (List F × Aux) × Option α → BlockComp F r c γ}
    (hchk : ∀ x, (chk x).QueryBound Pq) (off : ∀ x, OffTag roots tag (chk x))
    (hN : Q + calls g cod r + Pq ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (W : ((List F × Aux) × Option α) × γ → Prop) :
    (sim g cod tag D (fun b : ((List F × Aux) × Option α) × γ => b.1.2)
        (compiledAux g tag cod A chk)).Asks (Q + calls g cod r + Pq) ∧
      (sim g cod tag D (fun b : ((List F × Aux) × Option α) × γ => b.1.2)
        (compiledAux g tag cod A chk)).AtMost (D * (Q + calls g cod r + Pq)) ∧
      (#{σ : Perm (Block F r c) |
            ((compiledAux g tag cod A chk).run (PermQuery.answer σ)).1.2.isSome ∧
            W ((compiledAux g tag cod A chk).run (PermQuery.answer σ))} : ℝ) /
          (Fintype.card (Block F r c)).factorial ≤
        permSlack (Fintype.card (Block F r c)) (Q + calls g cod r + Pq) *
            Interaction.share (fun σ : Perm (Block F r c) => PermQuery.answer σ)
              ((sim g cod tag D (fun b : ((List F × Aux) × Option α) × γ => b.1.2)
                (compiledAux g tag cod A chk)).erase [])
              (fun σ _ y => (∃ a, y.2 = some a ∧ y.1.1.1.2 = some a) ∧ W y.1.1 ∧
                (chk y.1.1.1).run σ = y.1.1.2) +
          ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
            (Q + calls g cod r + Pq) : ℚ) : ℝ) := by
  have bound := compiledAux_queryBound g tag cod hA hchk
  refine ⟨sim_asks g cod tag D _ bound, sim_atMost g cod tag D _ bound, ?_⟩
  have simulated := simulatorBound (fun b : ((List F × Aux) × Option α) × γ => b.1.2)
    (CheckedOn chk W) positive runs hr htag bound hN hC
    fun σ a accepted => compiledAux_plays g tag cod A chk σ a accepted
  refine le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card ?_))
      (Nat.cast_nonneg _))
    (simulated.trans (add_le_add (mul_le_mul_of_nonneg_left ?_ (permSlack_nonneg _ _)) le_rfl))
  · intro σ hσ
    rw [mem_filter] at hσ ⊢
    refine ⟨hσ.1, hσ.2.1, hσ.2.2, fun x => σ x, fun p hp => ?_, ?_⟩
    · rw [mem_known]
      refine Or.inr ⟨(Sum.inl p.1, p.2), ?_, rfl⟩
      rw [trace_compiledAux, OracleComp.trace_mapQuery]
      rw [run_compiledAux] at hp
      exact List.mem_append_right _ (List.mem_append_right _ (List.mem_map.mpr ⟨p, hp, rfl⟩))
    · rw [run_compiledAux]
      rfl
  · rw [coinScore_nil_eq_share]
    refine Interaction.share_mono_answered _ _ fun σ tr y answered event => ?_
    obtain ⟨verdict, ⟨hW, O, among, result⟩, -, unique, sites⟩ := event
    refine ⟨verdict, hW, ?_⟩
    rw [← result]
    exact run_eq_of_offTag (off _)
      (agrees_known answered fun _ hp => absurd hp List.not_mem_nil) unique sites among

end ProtogaLattice.Compression.Game
