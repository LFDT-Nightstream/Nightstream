import ProtogaLattice.Proofs.Transcript.Duplex.Trace
import tests.Meta.AxiomAudit
import tests.V1.Knowledge

/-!
# DR-013's permutation step: the sponge's trace, BackTrack, LookAhead and the bad event

Chiesa and Orrù (ePrint 2025/536) turn a prover against the duplex-sponge transform into one
against a random oracle by reading the query-answer trace (their section 5.1): BackTrack (5.2)
recovers what was absorbed before a permutation call, LookAhead (5.3) what was squeezed after it,
and the bad event `E` (5.6) is what makes both unambiguous (5.7). These targets state the three
for DR-008's sponge (`Spec.Transcript.Duplex.Model`), which adds into the rate where the paper overwrites it, and
starts from fixed capacities, v1's three tags, where the paper queries an oracle `h`
(`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1).

* `DuplexTrace`: on any answers to its calls, the sponge's calls are fixed by its root and the
  blocks it adds between calls (`RoK.Duplex.blocks`), which depend only on its operations.
* `BackTrackUnique`: on a trace of a permutation where no fresh answer has a known capacity,
  BackTrack never errs and keeps what it finds as the trace grows (the paper's Claim 5.19 with
  Lemma 5.14, and the stability it draws from Lemma 5.16), and LookAhead never errs on a
  permutation's pairs (Claim 5.20).
* `BackTrackHonest`: after any adversary, BackTrack at each of the sponge's own calls returns its
  root and the blocks added so far, unless the trace has a capacity collision.
* `V1BackTrack` bounds the bad trace by the v1 capacity collision term.
  `BackTrackHonestNonVacuous` exhibits a good permutation whenever that bound is below one.

The `#guard` computes a toy sponge's blocks: rate `2` over `F_7`, absorbing `1, 2, 3`, squeezing
three elements and absorbing `4`.
-/

namespace ProtogaLattice.Tests.SpongeTrace

open Finset ProtogaLattice.Tests.Knowledge

universe u

#guard (RoK.Duplex.blocks (r := 2) (fun _ : Fin 1 => (0 : Fin 7))
    [.absorb [1, 2, 3], .squeeze 3, .absorb [4]]).map List.ofFn ==
  [[1, 2], [3, 0], [0, 0], [4, 0]]

/-- Whatever answers its calls, DR-008's sponge calls its permutation at states fixed by its root
and the blocks it adds between calls, which depend only on its operations (Chiesa and Orrù's
section 5.1, in the adding mode). For any answers `O`, the run of `RoK.Duplex.run` from the capacity `root`
follows the blocks `RoK.Duplex.blocks root ops` (`RoK.Duplex.Follows`). The first query is the
first block with the capacity `root`, each next query is the previous answer with the next block
added to its rate, and the final state is the last answer with the last block added. -/
def DuplexTrace : Prop :=
  ∀ (F : Type u) [AddMonoid F] (r c : ℕ) (root : Fin c → F) (ops : List (RoK.SpongeOp F))
    (O : RoK.Block F r c → RoK.Block F r c),
    RoK.Duplex.Follows O (0, root) (RoK.Duplex.blocks root ops)
      ((RoK.Duplex.run root ops).trace O) ((RoK.Duplex.run root ops).run O).1.block

theorem duplexTrace : DuplexTrace.{u} :=
  fun _ _ _ _ root ops O => RoK.Duplex.follows_run O root ops

/-- On a trace of a permutation with no capacity collision, BackTrack never errs and keeps what it
finds, and on any trace of a permutation LookAhead never errs (Chiesa and Orrù's Claims 5.19 and
5.20 with Lemma 5.14, and the stability they draw from Lemma 5.16, for states `R × C` and root
capacities in place of their `h` oracle). Let `tr` be a list of queries to a permutation `σ` of
`R × C`, forwards or backwards, each with `σ`'s answer. If no entry that the pairs before it do not
answer gets an answer whose capacity is a root's, the query's, or one of those pairs'
(`RoK.capEsc`), then after every prefix of `tr` and at every state BackTrack never errs, and what
it finds it still finds after every longer prefix (`RoK.BackTrackStable`). LookAhead never errs
after any prefix. -/
def BackTrackUnique : Prop :=
  ∀ (R C : Type u) [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C] [Sub R]
    (roots : Finset C) (σ : Equiv.Perm (R × C)) (tr : List (RoK.PermQuery (R × C) × (R × C))),
    (∀ e ∈ tr, e.2 = RoK.PermQuery.answer σ e.1) →
    (¬ RoK.TraceEscapes (RoK.capEsc roots) [] tr → RoK.BackTrackStable roots tr) ∧
      ∀ (j L : ℕ) (s : R × C), RoK.lookAhead (RoK.known [] (tr.take j)) L s ≠ .err

theorem backTrackUnique : BackTrackUnique.{u} :=
  fun _ _ _ _ _ _ _ _ _ _ htr => ⟨RoK.backTrackStable_of_not_traceEscapes htr,
    fun _ L s => RoK.lookAhead_known_ne_err (fun e he => htr e (List.mem_of_mem_take he)) L s⟩

/-- After any adversary, BackTrack at each call of DR-008's sponge returns the sponge's root and the
blocks it added so far, unless the trace has a capacity collision (Chiesa and Orrù's section 5.2,
in the adding mode). Run any computation `A` against a permutation `σ` of the sponge's states,
then the sponge from the capacity `root ∈ roots`, its calls forward queries. If no fresh answer on
the whole trace has a known capacity (`RoK.capEsc`), then at each call `q` of the sponge
BackTrack, on the pairs known before `q`, returns `root` and the blocks the sponge added up to
`q`, newest first. -/
def BackTrackHonest : Prop :=
  ∀ (F : Type u) [AddCommGroup F] [Fintype F] [DecidableEq F] (r c : ℕ) (α : Type u)
    (roots : Finset (Fin c → F)) (root : Fin c → F) (σ : Equiv.Perm (RoK.Block F r c))
    (A : RoK.OracleComp (RoK.PermQuery (RoK.Block F r c)) (RoK.Block F r c) α)
    (ops : List (RoK.SpongeOp F)) (tr₁ tr₂ : List (RoK.Block F r c × RoK.Block F r c))
    (q o : RoK.Block F r c),
    root ∈ roots →
    ¬ RoK.TraceEscapes (RoK.capEsc roots) [] (A.trace (RoK.PermQuery.answer σ) ++
      ((RoK.Duplex.run root ops).trace σ).map fun e => (.inl e.1, e.2)) →
    (RoK.Duplex.run root ops).trace σ = tr₁ ++ (q, o) :: tr₂ →
    RoK.backTrack roots (RoK.known [] (A.trace (RoK.PermQuery.answer σ) ++
        tr₁.map fun e => (.inl e.1, e.2))) q =
      .found (root, ((RoK.Duplex.blocks root ops).take (tr₁.length + 1)).reverse)

theorem backTrackHonest : BackTrackHonest.{u} :=
  fun _ _ _ _ _ _ _ _ _ σ A ops _ _ _ _ hroot hE htr =>
    RoK.Duplex.backTrack_after hroot σ A ops hE htr

/-- For Q within the rate space, BackTrack is stable except on the set bounded by
`V1CapCollision` (Chiesa and Orrù, Lemmas 5.8 and 5.17). -/
def V1BackTrack : Prop :=
  ∀ (α : Type u) (roots : Finset (Fin 4 → Fin Params.v1Modulus)) (Q : ℕ)
    (A : RoK.OracleComp (RoK.PermQuery V1SpongeState) V1SpongeState α),
    A.QueryBound Q → Q ≤ Params.v1Modulus ^ 12 →
    ∃ B : Finset (Equiv.Perm V1SpongeState),
      (B.card : ℚ) / (Fintype.card V1SpongeState).factorial ≤ ((Q ^ 2 + roots.card * Q : ℕ) : ℚ) / (Params.v1Modulus ^ 4 - 1 : ℕ) ∧
        ∀ σ ∉ B, RoK.BackTrackStable roots (A.trace (RoK.PermQuery.answer σ))

theorem v1BackTrack : V1BackTrack.{u} := by
  intro α roots Q A hA hQ
  refine ⟨_, v1CapCollision α roots Q A hA hQ, fun σ hσ => ?_⟩
  simp only [mem_filter, mem_univ, true_and] at hσ
  exact not_not.mp fun h => hσ (RoK.permEscapes_of_not_backTrackStable h)

/-- Within the rate-space limit, a good permutation exists when the single-root capacity
collision bound is below one. -/
def BackTrackHonestNonVacuous : Prop :=
  ∀ (root : Fin 4 → Fin Params.v1Modulus)
    (ops : List (RoK.SpongeOp (Fin Params.v1Modulus))),
    let Q := RoK.Duplex.calls 12 ops
    Q ≤ Params.v1Modulus ^ 12 →
    ((Q ^ 2 + Q : ℕ) : ℚ) / (Params.v1Modulus ^ 4 - 1 : ℕ) < 1 →
    ∃ σ : Equiv.Perm V1SpongeState, ¬ RoK.TraceEscapes (RoK.capEsc {root}) []
      (((RoK.Duplex.run (r := 12) root ops).trace σ).map fun e => (.inl e.1, e.2))

theorem backTrackHonestNonVacuous : BackTrackHonestNonVacuous := by
  intro root ops Q hcalls room
  classical
  set A := (RoK.Duplex.run (r := 12) root ops).mapQuery
    (Sum.inl : V1SpongeState → RoK.PermQuery V1SpongeState)
  have hA : A.QueryBound (RoK.Duplex.calls 12 ops) :=
    (RoK.Duplex.queryBound_run root ops).mapQuery _
  have hshare := v1CapCollision _ {root} _ A hA hcalls
  simp only [Finset.card_singleton, one_mul] at hshare
  have hfact : (0 : ℚ) < (Fintype.card V1SpongeState).factorial := by
    exact_mod_cast Nat.factorial_pos _
  have hlt : #{σ : Equiv.Perm V1SpongeState | RoK.PermEscapes (RoK.capEsc {root}) A [] σ} <
      (Fintype.card V1SpongeState).factorial := by
    have h := (div_lt_one hfact).mp (hshare.trans_lt room)
    exact_mod_cast h
  obtain ⟨σ, hσ⟩ : ∃ σ : Equiv.Perm V1SpongeState,
      ¬ RoK.PermEscapes (RoK.capEsc {root}) A [] σ := by
    by_contra hall
    simp only [not_exists, not_not] at hall
    refine absurd hlt (not_lt.mpr (le_of_eq ?_))
    rw [filter_true_of_mem fun σ _ => hall σ, card_univ, Fintype.card_perm]
  refine ⟨σ, ?_⟩
  rw [RoK.permEscapes_iff_traceEscapes, RoK.OracleComp.trace_mapQuery] at hσ
  exact hσ

#audit_axioms ProtogaLattice.Tests.SpongeTrace.duplexTrace
#audit_axioms ProtogaLattice.Tests.SpongeTrace.backTrackUnique
#audit_axioms ProtogaLattice.Tests.SpongeTrace.backTrackHonest
#audit_axioms ProtogaLattice.Tests.SpongeTrace.v1BackTrack
#audit_axioms ProtogaLattice.Tests.SpongeTrace.backTrackHonestNonVacuous
#audit_axioms ProtogaLattice.RoK.OracleComp.trace_bind
#audit_axioms ProtogaLattice.RoK.OracleComp.trace_map
#audit_axioms ProtogaLattice.RoK.OracleComp.trace_ask
#audit_axioms ProtogaLattice.RoK.OracleComp.trace_pure
#audit_axioms ProtogaLattice.RoK.OracleComp.trace_mapQuery
#audit_axioms ProtogaLattice.RoK.OracleComp.QueryBound.mapQuery
#audit_axioms ProtogaLattice.RoK.OracleComp.eq_of_mem_trace
#audit_axioms ProtogaLattice.RoK.known_append
#audit_axioms ProtogaLattice.RoK.mem_known
#audit_axioms ProtogaLattice.RoK.mem_known_append
#audit_axioms ProtogaLattice.RoK.traceEscapes_append
#audit_axioms ProtogaLattice.RoK.permEscapes_iff_traceEscapes
#audit_axioms ProtogaLattice.RoK.agrees_known
#audit_axioms ProtogaLattice.RoK.reveal_mem_of_known
#audit_axioms ProtogaLattice.RoK.Search.map_ne_err
#audit_axioms ProtogaLattice.RoK.Search.eq_found_of_map
#audit_axioms ProtogaLattice.RoK.search_eq_found
#audit_axioms ProtogaLattice.RoK.search_ne_err
#audit_axioms ProtogaLattice.RoK.of_search_eq_found
#audit_axioms ProtogaLattice.RoK.btChain_cap
#audit_axioms ProtogaLattice.RoK.btChain_mono
#audit_axioms ProtogaLattice.RoK.chainsUnique_cons_of_mem
#audit_axioms ProtogaLattice.RoK.btChain_cons_newOut
#audit_axioms ProtogaLattice.RoK.btChain_cons_newIn
#audit_axioms ProtogaLattice.RoK.chainsUnique_cons_newOut
#audit_axioms ProtogaLattice.RoK.chainsUnique_cons_newIn
#audit_axioms ProtogaLattice.RoK.chainsUnique_nil
#audit_axioms ProtogaLattice.RoK.backTrack_eq_found
#audit_axioms ProtogaLattice.RoK.backTrack_ne_err
#audit_axioms ProtogaLattice.RoK.backTrack_mono
#audit_axioms ProtogaLattice.RoK.not_mem_knownCaps
#audit_axioms ProtogaLattice.RoK.chainsUnique_known
#audit_axioms ProtogaLattice.RoK.chainsUnique_known_take
#audit_axioms ProtogaLattice.RoK.backTrack_known_append
#audit_axioms ProtogaLattice.RoK.backTrackStable_of_not_traceEscapes
#audit_axioms ProtogaLattice.RoK.permEscapes_of_not_backTrackStable
#audit_axioms ProtogaLattice.RoK.functional_of_agrees
#audit_axioms ProtogaLattice.RoK.laMax_unique
#audit_axioms ProtogaLattice.RoK.lookAhead_ne_err
#audit_axioms ProtogaLattice.RoK.lookAhead_known_ne_err
#audit_axioms ProtogaLattice.RoK.Duplex.coupled_append
#audit_axioms ProtogaLattice.RoK.Duplex.shifted_addAt
#audit_axioms ProtogaLattice.RoK.Duplex.shifted_readAt
#audit_axioms ProtogaLattice.RoK.Duplex.shifted_call
#audit_axioms ProtogaLattice.RoK.Duplex.coupled_absorbOne
#audit_axioms ProtogaLattice.RoK.Duplex.coupled_foldlM_absorbOne
#audit_axioms ProtogaLattice.RoK.Duplex.coupled_absorb
#audit_axioms ProtogaLattice.RoK.Duplex.coupled_squeezeOne
#audit_axioms ProtogaLattice.RoK.Duplex.coupled_squeeze
#audit_axioms ProtogaLattice.RoK.Duplex.coupled_step
#audit_axioms ProtogaLattice.RoK.Duplex.coupled_foldlM_step
#audit_axioms ProtogaLattice.RoK.Duplex.follows_of_coupled
#audit_axioms ProtogaLattice.RoK.Duplex.follows_run
#audit_axioms ProtogaLattice.RoK.Duplex.follows_prefix
#audit_axioms ProtogaLattice.RoK.Duplex.btChain_follows
#audit_axioms ProtogaLattice.RoK.Duplex.chainRoot_follows
#audit_axioms ProtogaLattice.RoK.Duplex.chainBlocks_follows
#audit_axioms ProtogaLattice.RoK.Duplex.backTrack_follows
#audit_axioms ProtogaLattice.RoK.Duplex.backTrack_run
#audit_axioms ProtogaLattice.RoK.Duplex.backTrack_run_end
#audit_axioms ProtogaLattice.RoK.Duplex.backTrack_after

end ProtogaLattice.Tests.SpongeTrace
