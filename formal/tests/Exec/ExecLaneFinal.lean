import ProtogaLattice
import tests.Meta.AxiomAudit

/-!
# The compressed final verifier and IVC knowledge with compressed final proofs on the lane cube

Decision records: `paper/decisions/DR-028-akita-compression.md`, section 7,
`paper/decisions/DR-030-hybrid-encoding.md`, unit H4, and
`paper/decisions/DR-033-superneo-configuration.md`, item 6. A transaction's runs on the lane cube
share one argument in place of their witnesses (`Implementation.IVC.Verifier.Final`). Each run's compressed final
proof decides its `U_n` and its last fresh instance `u_n` separately, Construction 2's own verifier:
after `W`, Π_CCS runs on each `u_n` (`Implementation.Folding.Lane.Computation.Fresh`), and the argument proves each run's running
claim with a table and its fresh claim without one. Each run's IVC is knowledge sound with that
final proof, through Lemma 17 for the split verifier (`Proofs.IVC.Scheme.Lemma17`) and the argument's
experiment as the adversary's tape (`Spec.IVC.Scheme.Experiment`).

* `LaneFinalSound`: with ideal Akita openings, in the state-restoration experiment with `Q`
  queries, the verifier accepts an outcome with a run that the verifier in the clear rejects with the
  witnesses of its slices of `W` with probability at most `Q · ε`.
* `LaneFinalRealSound`: with Akita's openings, under `AkitaKnowledge` for an outcome with a run
  that no witnesses make pass, at most `Q · ε + εAkita`.
* `LaneFinalComplete`: for runs whose `U_n` and `u_n` have witnesses in their relations, each fresh
  sum-check's true sum is its claimed `0`, and the witnesses on their slices of `W` with the honest
  values satisfy `Relation` and every claim's check.
* `LaneFinalKnowledge`: Lemma 17 for each run with the split decider, from `F'`'s soundness, (A1)
  and `Closed`: error `(L − 1) ε + Q · ε`.
* `LaneFinalRealKnowledge`: with Akita's openings, under `AkitaKnowledge` for a false history, a
  false history has probability at most `(L − 1) ε + Q · ε + εAkita` plus the share of the
  extraction's collisions and Module-SIS solutions.
* `V1LaneFinalKnowledge`: at v1, `2^19` and `κ = 17`, up to `64` runs with v1's shapes have error
  at most `2^−120`, so each run's knowledge error is `63 ε + Q / 2^120`, and
  `63 ε + Q / 2^120 + εAkita` with Akita's openings.
-/

namespace ProtogaLattice.Tests.ExecLaneFinal

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Compression
  ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Compression.Lib ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane

/-- The compressed final verifier's soundness with ideal Akita openings: for runs that share the
Ajtai key and an argument and fresh sum-checks that fit with each draw's density at most `ε` at
every run's steps up to the cap, a prover with `Q` queries in the state-restoration experiment makes
the verifier accept an outcome with a run that the verifier in the clear rejects with the witnesses
of its slices of `W`, or with every witness, with probability at most `Q · ε`. -/
def LaneFinalSound : Prop :=
  ∀ (q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (S : Lane.CompressSetup X) (ε : ℝ),
    S.Premises ε → ∀ (st : Strategy (Option (Option (Lane.Outcome X)))) (Q : ℕ),
      prob st (restore S.game Q [])
          (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → S.Clear o) ≤ Q * ε ∧
        prob st (restore S.game Q []) Lane.Wins ≤ Q * ε

theorem laneFinalSound : LaneFinalSound := by
  intro _ _ _ _ _ _ _ _ _ _ _ _ _ X S ε prem st Q
  exact ⟨S.sound prem st Q, S.sound_wins prem st Q⟩

/-- The compressed final verifier's soundness with Akita's openings: under Akita's knowledge
soundness with error `εAkita` for outcomes with a run that no witnesses make pass
(`AkitaKnowledge`), every prover with Akita's openings makes such an outcome accepted with
probability at most `Q · ε + εAkita`. -/
def LaneFinalRealSound : Prop :=
  ∀ (q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (S : Lane.CompressSetup X) (ε : ℝ)
    (Real : Type) (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ),
    S.Premises ε → Lane.AkitaKnowledge winsOf S Lane.Wins Q εAkita → ∀ real, winsOf real ≤ Q * ε + εAkita

theorem laneFinalRealSound : LaneFinalRealSound := by
  intro _ _ _ _ _ _ _ _ _ _ _ _ _ X S ε Real winsOf Q εAkita prem akita real
  exact S.real_sound prem winsOf Q εAkita akita real

/-- The compressed final verifier's completeness at the level of the claims: for runs whose `U_n`
passes `laneDecide` at its running bound and whose `u_n` is in the fresh relation, each fresh
sum-check's true sum is its claimed `0`, and with a table `W` that holds each claim's witness on its
slice and fresh sum-checks that end at their true values, the honest values satisfy `Relation` and
every claim's check. -/
def LaneFinalComplete : Prop :=
  ∀ (q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (S : Lane.CompressSetup X)
    (runs : Lane.Runs X) (wr wf : (c : Fin k) → Fin (2 ^ ℓ₁) → RqC q (2 ^ ℓ₀)) (W : ℕ → ZMod q)
    (f : Fin k → FreshOut (Fq2 q r) (ℓ₀ + ℓ₁)),
    (∀ c, 1 ≤ (X c).b) →
    (∀ c, laneDecide (X c).lay (X c).idx (X c).bits (X c).dk.cs (X c).key
      (Lane.runBound X (Lane.stepsOf runs) c) (runs c).running (wr c) = true) →
    (∀ c, Lane.FreshOK (X c) (runs c).fresh (wf c)) →
    (∀ i, 2 ^ ℓ₀ * 2 ^ ℓ₁ ≤ 2 ^ ((S.layout (Lane.stepsOf runs)).witness i).vars) →
    (∀ i, ∀ y < 2 ^ ((S.layout (Lane.stepsOf runs)).witness i).vars,
      W (((S.layout (Lane.stepsOf runs)).witness i).offset + y) =
        witnessCell (Lane.CompressSetup.claimWit wr wf
          (Lane.claimAt (Lane.stepsOf runs) i)) y) →
    (∀ c, (f c).2.2.1.length = ℓ₀ + ℓ₁ ∧ (f c).2.2.2 = combTruth (ℓ₀ + ℓ₁)
      (Lane.CompressSetup.freshTablesOf runs c (fun j => RqC.toRq (wf c j)) (f c).1)
      (freshComb (X c).dk.cs.toSpec (X c).b (f c).2.1) (f c).2.2.1) →
    (∀ c α γ, combTruth (ℓ₀ + ℓ₁)
      (Lane.CompressSetup.freshTablesOf runs c (fun j => RqC.toRq (wf c j)) α)
      (freshComb (X c).dk.cs.toSpec (X c).b γ) [] = 0) ∧
    Relation (S.argParams (Lane.stepsOf runs)) (Lane.CompressSetup.honestClaims runs wr wf f) W ∧
      Lane.CompressSetup.Checks runs f (Lane.CompressSetup.honestClaims runs wr wf f)

theorem laneFinalComplete : LaneFinalComplete := by
  intro _ _ _ _ _ _ _ _ _ _ _ _ _ X S runs wr wf W f hb run fresh fits holds final
  exact S.complete runs wr wf W f hb run fresh fits holds final

/-- IVC knowledge soundness for each run with compressed final proofs and ideal Akita openings, in
Lemma 17's shape for Construction 2's own verifier: from `F'`'s soundness for its layout, bounds
`γ j ≥ j T (b − 1)` up to the cap and `βf ≥ b − 1`, (A1) and `Closed`, for every prover with `Q`
queries whose run-`c` adversary, with the experiment's draws as its tape, is admitted, `L − 1`
stages of efficient extractors leave at most an `(L − 1) ε + Q · ε'` share of the last stage's
tapes with a claim the verifier accepts and no valid extraction: the witnesses of a valid run, a
collision of the state hash or a Module-SIS solution. -/
def LaneFinalKnowledge : Prop :=
  ∀ (q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (S : Lane.CompressSetup X) (ε' : ℝ)
    (c : Fin k) (lay : (X c).Layout) (γ : ℕ → ℕ) (βf β : ℕ)
    (Admitted : NifsAdversary (X c).types → Prop) (StageAdmitted : Stage (X c).types (Lane.Result X) → Prop)
    (Efficient : (A : NifsAdversary (X c).types) → NifsExtractor A → Prop) (ε : ℝ),
    S.Premises ε' → (X c).FPrimeSound lay → (∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) →
    (X c).b - 1 ≤ βf →
    Assumption1 (X c).scheme ((X c).relations γ βf β lay) Admitted Efficient ε →
    Closed (X c).scheme ((X c).relations γ βf β lay) Admitted StageAdmitted Efficient →
    ∀ (st : Strategy (Lane.Result X)) (Q : ℕ),
      StageAdmitted ((S.adversary st Q c).stageSplit (X c).scheme ((X c).relations γ βf β lay)
        (S.extractOf c)) →
      ∃ ch : Chain (X c).scheme ((X c).relations γ βf β lay)
          ((S.adversary st Q c).stageSplit (X c).scheme ((X c).relations γ βf β lay)
            (S.extractOf c)) ((X c).L - 1),
        ch.Efficient Efficient ∧
          ((ch.last.failuresOf (X c).scheme ((X c).relations γ βf β lay)
            ((X c).scheme.AcceptsSplit (Lane.accepted c))).card : ℝ) ≤
            ((((X c).L - 1 : ℕ) : ℝ) * ε + Q * ε') * Fintype.card ch.last.Tape

theorem laneFinalKnowledge : LaneFinalKnowledge := by
  intro _ _ _ _ _ _ _ _ _ _ _ _ _ X S ε' c lay γ βf β _ _ _ ε prem hF hγ hβf hA hcl st Q hs
  exact S.knowledgeSound prem c lay hF γ hγ βf β hβf hA hcl st Q hs

open Classical in
/-- IVC knowledge soundness for each run with Akita's openings: under Akita's knowledge soundness
with error `εAkita` for false histories of run `c` (`AkitaKnowledge`), each prover with Akita's
openings has a prover with ideal openings and `Q` queries whose probability of a false history is
at most `εAkita` lower, and, when its run-`c` adversary is admitted, `L − 1` stages of efficient
extractors bound the probability of a false history of run `c`, an accepted run that no valid
witnesses reach, by `(L − 1) ε + Q · ε' + εAkita` plus the share of the last stage's tapes on
which the extraction ended in a collision of the state hash or a Module-SIS solution. -/
def LaneFinalRealKnowledge : Prop :=
  ∀ (q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ) [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
    (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) (S : Lane.CompressSetup X) (ε' : ℝ)
    (c : Fin k) (lay : (X c).Layout) (γ : ℕ → ℕ) (βf β : ℕ)
    (Admitted : NifsAdversary (X c).types → Prop) (StageAdmitted : Stage (X c).types (Lane.Result X) → Prop)
    (Efficient : (A : NifsAdversary (X c).types) → NifsExtractor A → Prop) (ε : ℝ)
    (Real : Type) (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ),
    S.Premises ε' → (X c).FPrimeSound lay → (∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) →
    (X c).b - 1 ≤ βf →
    Assumption1 (X c).scheme ((X c).relations γ βf β lay) Admitted Efficient ε →
    Closed (X c).scheme ((X c).relations γ βf β lay) Admitted StageAdmitted Efficient →
    Lane.AkitaKnowledge winsOf S (Lane.FalseHistory c) Q εAkita →
    ∀ real, ∃ st : Strategy (Lane.Result X),
      winsOf real ≤ prob st (restore S.game Q []) (Lane.FalseHistory c) + εAkita ∧
      (StageAdmitted ((S.adversary st Q c).stageSplit (X c).scheme ((X c).relations γ βf β lay)
        (S.extractOf c)) →
      ∃ ch : Chain (X c).scheme ((X c).relations γ βf β lay)
          ((S.adversary st Q c).stageSplit (X c).scheme ((X c).relations γ βf β lay)
            (S.extractOf c)) ((X c).L - 1),
        ch.Efficient Efficient ∧
          winsOf real ≤ (((X c).L - 1 : ℕ) : ℝ) * ε + Q * ε' + εAkita +
            ((univ.filter fun d : ch.last.Tape =>
              (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
                ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
              Fintype.card ch.last.Tape)

theorem laneFinalRealKnowledge : LaneFinalRealKnowledge := by
  intro _ _ _ _ _ _ _ _ _ _ _ _ _ X S ε' c lay γ βf β _ _ _ ε Real winsOf Q εAkita prem hF hγ hβf
    hA hcl akita real
  obtain ⟨st, h⟩ := akita real
  exact ⟨st, h, fun hs => S.knowledgeSound_real prem c lay hF γ hγ βf β hβf hA hcl st Q hs _
    εAkita h⟩

attribute [local instance] Circuit.fact_nonSquare_v1

open Classical in
/-- IVC knowledge soundness with compressed final proofs at v1 on the lane cube, `2^19` and
`κ = 17`: for up to `64` runs, each with a block that fits and `F'`'s decider key seeded by one
`seed`, whose argument has `L = 4` lookup challenges, the key's `17` rows in `5` row variables,
and, at every run's steps up to `64`, a well-formed layout, a column point of `2` variables, slices
of at most `2^25` cells below a span of `2^32` and within the key's blocks, the argument and the
fresh sum-checks fit with each draw's density at most `2^−120`. With (A1) and `Closed`, for every
prover with `Q` queries and ideal openings whose run-`c` adversary is admitted, `63` stages of
efficient extractors leave at most a `63 ε + Q / 2^120` share of the last stage's tapes with an
accepted claim and no valid extraction. Under `AkitaKnowledge` for false histories, every prover
with Akita's openings has one with ideal openings, at most `εAkita` apart on them, for which, when
admitted, a false history of run `c` has probability at most `63 ε + Q / 2^120 + εAkita` plus the
share of the extraction's collisions and Module-SIS solutions. -/
def V1LaneFinalKnowledge : Prop :=
  ∀ (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (k : ℕ) (seed : List UInt8)
    (B : Fin k → Circuit.Block Params.v1Modulus 4) (spans : Fin k → List Span)
    (S : Lane.CompressSetup (Lane.v1Runs h8 seed B spans)),
    (∀ c, Circuit.V1LaneFits h8 (B c) (spans c)) → k ≤ 64 → S.lookups = 4 → S.rowVars = 5 →
    (∀ steps : Fin k → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ 64) →
      WellFormed (S.argParams steps) ∧ (S.vf steps).columnVars = 2 ∧
        (∀ i, ((S.layout steps).witness i).vars ≤ 25) ∧ (S.layout steps).spanVars ≤ 32 ∧
        ∀ i, ((S.layout steps).witness i).vars - 6 ≤ (S.layout steps).keyBlockVars) →
    S.Premises (1 / 2 ^ 120) ∧
    ∀ (c : Fin k) (Admitted : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types → Prop)
      (StageAdmitted :
        Stage (v1LaneIVC h8 seed (B c) (spans c)).types (Lane.Result (Lane.v1Runs h8 seed B spans)) → Prop)
      (Efficient : (A : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types) → NifsExtractor A → Prop)
      (ε : ℝ),
      Assumption1 (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c)) Admitted
        Efficient ε →
      Closed (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c)) Admitted
        StageAdmitted Efficient →
      (∀ (st : Strategy (Lane.Result (Lane.v1Runs h8 seed B spans))) (Q : ℕ),
        StageAdmitted ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
          (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) →
        ∃ ch : Chain (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
            ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
              (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) 63,
          ch.Efficient Efficient ∧
            ((ch.last.failuresOf (v1LaneIVC h8 seed (B c) (spans c)).scheme
              (v1LaneRelations h8 seed (B c) (spans c))
              ((v1LaneIVC h8 seed (B c) (spans c)).scheme.AcceptsSplit
                (Lane.accepted (X := Lane.v1Runs h8 seed B spans) c))).card : ℝ) ≤
              (63 * ε + Q * (1 / 2 ^ 120)) * Fintype.card ch.last.Tape) ∧
      ∀ (Real : Type) (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ),
        Lane.AkitaKnowledge winsOf S (Lane.FalseHistory c) Q εAkita →
        ∀ real, ∃ st : Strategy (Lane.Result (Lane.v1Runs h8 seed B spans)),
          winsOf real ≤ prob st (restore S.game Q []) (Lane.FalseHistory c) + εAkita ∧
          (StageAdmitted ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
            (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) →
          ∃ ch : Chain (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
              ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
                (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) 63,
            ch.Efficient Efficient ∧
              winsOf real ≤ 63 * ε + Q * (1 / 2 ^ 120) + εAkita +
                ((univ.filter fun d : ch.last.Tape =>
                  (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
                    ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
                  Fintype.card ch.last.Tape)

theorem v1LaneFinalKnowledge : V1LaneFinalKnowledge := by
  intro ℓz h8 k seed B spans S hB hk hL hrow shape
  have prem := S.premises_v1 h8 hk hL hrow shape
  refine ⟨prem, fun c _ _ _ ε hA hcl => ⟨fun st Q hs => ?_, fun Real winsOf Q εAkita akita real => ?_⟩⟩
  · exact Lane.v1Lane_knowledgeSound_compressed h8 seed B spans hB S prem c hA hcl st Q hs
  · obtain ⟨st, h⟩ := akita real
    exact ⟨st, h, fun hs => Lane.v1Lane_knowledgeSound_compressed_real h8 seed B spans hB S prem c hA
      hcl st Q hs _ εAkita h⟩

/-! ## Axiom audit: the targets and every theorem of the modules they rest on -/

#audit_axioms ProtogaLattice.Tests.ExecLaneFinal.laneFinalSound
#audit_axioms ProtogaLattice.Tests.ExecLaneFinal.laneFinalRealSound
#audit_axioms ProtogaLattice.Tests.ExecLaneFinal.laneFinalComplete
#audit_axioms ProtogaLattice.Tests.ExecLaneFinal.laneFinalKnowledge
#audit_axioms ProtogaLattice.Tests.ExecLaneFinal.laneFinalRealKnowledge
#audit_axioms ProtogaLattice.Tests.ExecLaneFinal.v1LaneFinalKnowledge
-- Implementation.Folding.Lane.Computation.Fresh
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshGame_avoids
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshGame_densityLe
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshGame_ends
#audit_axioms ProtogaLattice.Exec.Compress.Lane.allOf_avoids
#audit_axioms ProtogaLattice.Exec.Compress.Lane.allOf_densityLe
#audit_axioms ProtogaLattice.Exec.Compress.Lane.allOf_ends
#audit_axioms ProtogaLattice.Exec.Compress.Lane.cells_eq_coeff
#audit_axioms ProtogaLattice.Exec.Compress.Lane.cells_one_zero
#audit_axioms ProtogaLattice.Exec.Compress.Lane.sum_cube_eq_mle
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshRow_binEquiv
#audit_axioms ProtogaLattice.Exec.Compress.Lane.eval_freshComb
#audit_axioms ProtogaLattice.Exec.Compress.Lane.totalDegree_list_sum_le
#audit_axioms ProtogaLattice.Exec.Compress.Lane.totalDegree_list_prod_le
#audit_axioms ProtogaLattice.Exec.Compress.Lane.totalDegree_freshComb_le
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTruth_start
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTruth
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshTruth_final
#audit_axioms ProtogaLattice.Exec.Compress.Lane.fresh_valid
#audit_axioms ProtogaLattice.Exec.Compress.Lane.fresh_zero
#audit_axioms ProtogaLattice.Exec.Compress.Lane.mle_witnessCell
#audit_axioms ProtogaLattice.Exec.Compress.Lane.mle_freshRow
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshCheck_truth
#audit_axioms ProtogaLattice.Exec.Compress.Lane.freshCheck_honest
-- Implementation.IVC.Verifier.Final
#audit_axioms ProtogaLattice.Exec.IVC.Lane.mem_fresh
#audit_axioms ProtogaLattice.Exec.IVC.Lane.mem_running
#audit_axioms ProtogaLattice.Exec.IVC.Lane.claimAt_claimIndex
#audit_axioms ProtogaLattice.Exec.IVC.Lane.ofFn_pointFn
#audit_axioms ProtogaLattice.Exec.IVC.Lane.freshOK_of
#audit_axioms ProtogaLattice.Exec.IVC.Lane.freshOK_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.witnessed_of_clear
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.steps_of_pre
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.clear_of_checks
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.game_avoids
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.game_ends
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.game_densityLe
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.sound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.sound_wins
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.real_sound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.complete
-- Proofs.IVC.Verifier.FinalKnowledge
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.adversary_steps
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.accepts_extract
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.deciderSound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.knowledgeSound
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.knowledgeSound_real
#audit_axioms ProtogaLattice.Exec.IVC.Lane.claimCount_le
#audit_axioms ProtogaLattice.Exec.IVC.Lane.freshDegree_v1
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressSetup.premises_v1
#audit_axioms ProtogaLattice.Exec.IVC.Lane.v1Lane_knowledgeSound_compressed
#audit_axioms ProtogaLattice.Exec.IVC.Lane.v1Lane_knowledgeSound_compressed_real

#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.statement_depends
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.inputDepends.mono
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.evalCompact_agree
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.prior_agree
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.selectedDigest_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.selectedDigest_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.foldFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.hashesFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.slotFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.foldFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.hashesFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.slotFC_pre
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.slotFC_complete
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.forms_length
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.compactDigest_sized
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.compactDigest_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.compactDigest_v1_sized
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.nativeWords_injective
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.eval_forms
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.digest_matches
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.compact_digest_collision
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.eval_liftForms
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.projectFC_sound
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.projectFC_noPre
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.projectFC_sized
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.projectFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.forms_depends
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.compactDigestFC_assumptions
#audit_axioms ProtogaLattice.Exec.Circuit.CompactLane.compactDigestFC_noPre
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.compactStateHash_binds
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.verify_accepts
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.circuitSound
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.knowledgeSound
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.directFresh_valid
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Compression.adversary_steps
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Compression.accepts_extract
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Compression.deciderSound
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Compression.knowledgeSound
#audit_axioms ProtogaLattice.Exec.IVC.CompactLane.Compression.knowledgeSound_real
#audit_axioms ProtogaLattice.Exec.CompactLane.project_lift
#audit_axioms ProtogaLattice.Exec.CompactLane.linear_lift_project
#audit_axioms ProtogaLattice.Exec.CompactLane.holds_lift_project
#audit_axioms ProtogaLattice.Exec.CompactLane.out_lift_project
#audit_axioms ProtogaLattice.Exec.CompactLane.lift_project_init
#audit_axioms ProtogaLattice.Exec.CompactLane.decide_lift_project
#audit_axioms ProtogaLattice.Exec.CompactLane.challenges_lift_project
#audit_axioms ProtogaLattice.Exec.CompactLane.fsCheck_lift_project
#audit_axioms ProtogaLattice.Exec.Circuit.laneTranscriptFC_sound_digest
#audit_axioms ProtogaLattice.Exec.Circuit.laneVerifierFC_sound_digest
#audit_axioms ProtogaLattice.Exec.Circuit.laneVerifierFC_pre_digest
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectProfile.freshOfAssignment

end ProtogaLattice.Tests.ExecLaneFinal
