import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.JointChecked

/-!
# The compiled game followed by a check of the adversary's own data

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Game.compiled_joint_checked` (`Proofs.Transcript.Duplex.GameCompile.JointChecked`) runs a check
of the proof and the verifier's result. Here the adversary returns the proof with data of its
own, such as certificates that the proof does not hold, and the check reads them too.

* `compiledAux`: the adversary's proof and data, the compiled verifier on the proof, and the
  check of all three. `run_compiledAux`, `trace_compiledAux`, `compiledAux_queryBound`,
  `compiledAux_plays`: its result, its queries, their number, and the play that an accepted
  proof gives.
* `compiled_aux_checked`: **the bound**, as `Game.compiled_joint_checked`, for every adversary of
  at most `Q` queries that returns a proof and data.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α γ Aux : Type} {F : Type} [AddCommGroup F] [Fintype F] [DecidableEq F] {r c : ℕ}
  {tag : Fin c → F} {roots : Finset (Fin c → F)}

/-- **The adversary's proof and data, the compiled verifier, and a check of all three.** Its
result is the proof with the data, the verifier's result and the check's. -/
noncomputable def compiledAux (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F × Aux))
    (chk : (List F × Aux) × Option α → BlockComp F r c γ) :
    OracleComp (PermQuery (Block F r c)) (Block F r c) (((List F × Aux) × Option α) × γ) :=
  A.bind fun pa => (compiledVerify g tag cod pa.1).bind fun res =>
    ((chk (pa, res)).mapQuery Sum.inl).bind fun z => .pure ((pa, res), z)

omit [Fintype F] [DecidableEq F] in
theorem run_compiledAux (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F × Aux))
    (chk : (List F × Aux) × Option α → BlockComp F r c γ)
    (O : PermQuery (Block F r c) → Block F r c) :
    (compiledAux g tag cod A chk).run O =
      ((A.run O, (compiledVerify g tag cod (A.run O).1).run O),
        (chk (A.run O, (compiledVerify g tag cod (A.run O).1).run O)).run (O ∘ Sum.inl)) := by
  simp [compiledAux]

omit [Fintype F] [DecidableEq F] in
theorem trace_compiledAux (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F × Aux))
    (chk : (List F × Aux) × Option α → BlockComp F r c γ)
    (O : PermQuery (Block F r c) → Block F r c) :
    (compiledAux g tag cod A chk).trace O =
      A.trace O ++ ((compiledVerify g tag cod (A.run O).1).trace O ++
        ((chk (A.run O, (compiledVerify g tag cod (A.run O).1).run O)).mapQuery Sum.inl).trace
          O) := by
  rw [compiledAux, OracleComp.trace_bind, OracleComp.trace_bind, OracleComp.trace_bind]
  simp [OracleComp.trace]

omit [DecidableEq F] in
theorem compiledAux_queryBound (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F × Aux)} {Q Pq : ℕ}
    (hA : A.QueryBound Q) {chk : (List F × Aux) × Option α → BlockComp F r c γ}
    (hchk : ∀ x, (chk x).QueryBound Pq) :
    (compiledAux g tag cod A chk).QueryBound (Q + calls g cod r + Pq) := by
  have bound := hA.bind (OracleComp.Ensures.of_forall (fun _ => trivial) A)
    (f := fun pa => (compiledVerify g tag cod pa.1).bind fun res =>
      ((chk (pa, res)).mapQuery Sum.inl).bind fun z => OracleComp.pure ((pa, res), z))
    (Q' := calls g cod r + Pq) fun pa (_ : True) =>
      (compiledVerify_queryBound (r := r) g tag cod pa.1).bind
        (OracleComp.Ensures.of_forall (fun _ => trivial) _) fun res (_ : True) => by
          have inner := ((hchk (pa, res)).mapQuery
              (Sum.inl : Block F r c → PermQuery (Block F r c))).bind
            (OracleComp.Ensures.of_forall (fun _ => trivial) _)
            (f := fun z => OracleComp.pure ((pa, res), z)) (Q' := 0)
            fun z (_ : True) => .pure ((pa, res), z) 0
          exact inner
  exact bound.mono (by omega)

omit [Fintype F] [DecidableEq F] in
/-- The verifier's result in the computation is the result of a play with calls among its
queries. -/
theorem compiledAux_plays (g : Game α) (tag : Fin c → F) (cod : Codec F g)
    (A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F × Aux))
    (chk : (List F × Aux) × Option α → BlockComp F r c γ)
    (σ : Perm (Block F r c)) (a : α)
    (accepted : ((compiledAux g tag cod A chk).run (PermQuery.answer σ)).1.2 = some a) :
    ∃ (tr : List (Item F)) (st : DState F r c) (T : List (Block F r c × Block F r c)),
      play g cod tag σ tr = some (⟨Game.pure a, ()⟩, st, T) ∧
        ∀ e ∈ T, e ∈ known [] ((compiledAux g tag cod A chk).trace (PermQuery.answer σ)) := by
  rw [run_compiledAux] at accepted
  have run : (compiledRun g cod (Duplex.init tag) (A.run (PermQuery.answer σ)).1).run σ =
      some a := by
    rw [compiledVerify, OracleComp.run_mapQuery] at accepted
    exact accepted
  obtain ⟨tr, st, hplay⟩ := replay g cod (Duplex.init tag) (A.run (PermQuery.answer σ)).1 [] [] a
    (play_nil g cod tag σ) run
  refine ⟨tr, st, _, hplay, fun e he => ?_⟩
  rw [mem_known]
  refine Or.inr ⟨(Sum.inl e.1, e.2), ?_, rfl⟩
  rw [trace_compiledAux, compiledVerify, OracleComp.trace_mapQuery]
  exact List.mem_append_right _ (List.mem_append_left _ (List.mem_map.mpr ⟨e, he, rfl⟩))

open Classical in
/-- **The compiled verifier and a check of the adversary's data on the same permutation.** Let
each path of `g` off the bad sets end in `P`, with bad sets of density at most `ε` and runs of at
most `D` draws. Let `chk` be a check of the proof, the adversary's data and the verifier's
result, of at most `Pq` forward queries, each at a state with a chain from a root other than the
sponge's tag. Let `δ` bound, for every prover with positions of `g` that asks at most
`N = Q + calls g cod r + Pq` queries of a uniform permutation and restores at most `D · N`
times, the probability that the game's result on its path is in `P` and is the verdict in its
output, the output has `W`, and the check on its permutation returns what the output holds. Then
for every adversary of at most `Q` forward and inverse queries that returns a proof and data,
the share of the permutations on which the verifier accepts and the proof, the data, the
verifier's result and the check's result have `W` is at most `permSlack · (D · N · ε + δ)` plus
the capacity collisions of `N` queries. -/
theorem compiled_aux_checked (g : Game α) (cod : Codec F g) {D : ℕ}
    (positive : Codec.Positive g cod) (runs : RunsLe D g 0) (hr : 0 < r) (htag : tag ∈ roots)
    (P : α → Prop) (avoids : g.Avoids P) {ε δ : ℝ} (density : g.DensityLe ε) (nonneg : 0 ≤ ε)
    {A : OracleComp (PermQuery (Block F r c)) (Block F r c) (List F × Aux)} {Q Pq : ℕ}
    (hA : A.QueryBound Q) {chk : (List F × Aux) × Option α → BlockComp F r c γ}
    (hchk : ∀ x, (chk x).QueryBound Pq) (off : ∀ x, OffTag roots tag (chk x))
    (hN : Q + calls g cod r + Pq ≤ Fintype.card F ^ r) (hC : 2 ≤ Fintype.card F ^ c)
    (W : ((List F × Aux) × Option α) × γ → Prop) (hδ : 0 ≤ δ)
    (each : ∀ X : Restorer (PermQuery (Block F r c)) (Block F r c) g
        ((((List F × Aux) × Option α) × γ) × List (Block F r c × Block F r c)),
      X.AtMost (D * (Q + calls g cod r + Pq)) → X.Asks (Q + calls g cod r + Pq) →
        Interaction.share (fun σ : Perm (Block F r c) => PermQuery.answer σ) (X.erase [])
          (fun σ _ y => (∀ a, y.2 = some a → P a) ∧ (∃ a, y.2 = some a ∧ y.1.1.1.2 = some a) ∧
            W y.1.1 ∧ (chk y.1.1.1).run σ = y.1.1.2) ≤ δ) :
    (#{σ : Perm (Block F r c) |
          ((compiledAux g tag cod A chk).run (PermQuery.answer σ)).1.2.isSome ∧
          W ((compiledAux g tag cod A chk).run (PermQuery.answer σ))} : ℝ) /
        (Fintype.card (Block F r c)).factorial ≤
      permSlack (Fintype.card (Block F r c)) (Q + calls g cod r + Pq) *
          (((D * (Q + calls g cod r + Pq) : ℕ) : ℝ) * ε + δ) +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ r) (Fintype.card F ^ c)
          (Q + calls g cod r + Pq) : ℚ) : ℝ) := by
  have : Nonempty (((List F × Aux) × Option α) × γ) :=
    ⟨(compiledAux g tag cod A chk).run (PermQuery.answer 1)⟩
  have potential := card_fails_le_jointValue
    (fun b : ((List F × Aux) × Option α) × γ => b.1.2) (CheckedOn chk W) positive runs hr htag
    (compiledAux_queryBound g tag cod hA hchk) hN hC
    fun σ a accepted => compiledAux_plays g tag cod A chk σ a accepted
  refine le_trans (div_le_div_of_nonneg_right (Nat.cast_le.mpr (card_le_card ?_))
      (Nat.cast_nonneg _))
    (potential.trans (add_le_add (mul_le_mul_of_nonneg_left ?_ (permSlack_nonneg _ _)) le_rfl))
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
  · refine jointValue_le_of_forall _ (add_nonneg (mul_nonneg (Nat.cast_nonneg _) nonneg) hδ)
      fun X atMost asks => ?_
    have all : agreeing ([] : List (Block F r c × Block F r c)) = univ :=
      filter_true_of_mem fun σ _ => by simp [Agrees]
    rw [restorerScore, all]
    have step := Restorer.share_le_add (fun σ : Perm (Block F r c) => PermQuery.answer σ) atMost
      P avoids density nonneg (fun _ tr y => Simulated roots tag
        (fun b : ((List F × Aux) × Option α) × γ => b.1.2) (CheckedOn chk W) (known [] tr) y.1 y.2)
    refine le_trans (le_of_eq ?_) (step.trans (add_le_add_right
      ((Interaction.share_mono_answered _ _ fun σ tr y answered event => ?_).trans
        (each X atMost asks)) _))
    · rw [Interaction.share, Fintype.expect_eq_sum_div_card]
    · obtain ⟨inP, verdict, ⟨hW, O, among, result⟩, -, unique, sites⟩ := event
      refine ⟨inP, verdict, hW, ?_⟩
      rw [← result]
      exact run_eq_of_offTag (off _)
        (agrees_known answered fun _ hp => absurd hp List.not_mem_nil) unique sites among

end ProtogaLattice.Compression.Game
