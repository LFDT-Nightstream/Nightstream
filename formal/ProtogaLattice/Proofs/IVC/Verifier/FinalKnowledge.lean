import ProtogaLattice.Implementation.IVC.Verifier.Final
import ProtogaLattice.Spec.IVC.Scheme.Experiment

/-!
# IVC knowledge soundness with compressed final proofs on the lane cube

Decision records: `paper/decisions/DR-028-akita-compression.md`, section 7,
`paper/decisions/DR-030-hybrid-encoding.md`, unit H4, and
`paper/decisions/DR-033-superneo-configuration.md`, item 6. Each run of a transaction is an IVC
over the step on the lane cube (`LaneIVC`), and its compressed final proof decides `U_n` and `u_n`
separately (`Implementation.IVC.Verifier.Final`). Lemma 17 for Construction 2's own verifier
(`Scheme.knowledgeSoundSplit`) gives each run's knowledge soundness, its extraction starting from
the argument's witnesses of `U_n` and `u_n`, one stage below the fold of `u_n` into `U_n`.

* `Result`, `accepted`, `claimOf`, `extractOf`: a result of the compressed final verifier's
  state-restoration experiment is run `c`'s final proof's decider part. Run `c`'s claim is read from
  the outcome. The split decider accepts when the verifier accepted the outcome, and its extractor is
  the witnesses of run `c`'s running and fresh claims' slices of the `W` that the prover with ideal
  openings names.
* `CompressSetup.adversary`: the IVC adversary for run `c` of a prover `st` with `Q` queries. Its
  tape is the experiment's draws (`Adversary.ofGame`), so the argument's bound is a share of its
  tapes. `adversary_steps`: its claims take at most `L` steps.
* `CompressSetup.deciderSound`: the split decider is sound for it with error `Q · ε` (`sound`): off
  the argument's bad event every run is `Clear`, and `laneDecide` at the run's bound implies the
  running relation at any `γ j ≥ j T (b − 1)`, the fresh relation at any `βf ≥ b − 1`.
* `CompressSetup.knowledgeSound`: Lemma 17's conclusion for run `c` from `F'`'s soundness, (A1) and
  `Closed`: `L − 1` stages of efficient extractors after which at most an `(L − 1) ε + Q · ε` share of
  the last stage's tapes carry an accepted claim without a valid extraction.
* `FalseHistory`, `CompressSetup.knowledgeSound_real`: with Akita's openings. A false history of
  run `c` is an accepted outcome whose run `c` no valid witnesses reach. For a prover with Akita's
  openings whose probability of a false history is within `εAkita` of the prover `st` with ideal
  openings, as `AkitaKnowledge` gives it, that probability is at most
  `(L − 1) ε + Q · ε + εAkita` plus the share of the last stage's tapes on which the extraction
  ended in a collision of the state hash or a Module-SIS solution, as SuperNeo's
  `FinalHistory.real_soundness`.
* `CompressSetup.premises_v1`, `v1Lane_knowledgeSound_compressed`,
  `v1Lane_knowledgeSound_compressed_real`: at v1, `2^19` and `κ = 17`, up to `64` runs, at most
  `128` claims, whose argument has v1's shapes have error at most `2^−120` (`CompressLaneError`),
  and each fresh sum-check's draws at most `33 / q^2`, so run `c`'s knowledge error is at most
  `63 ε + Q / 2^120`, and `63 ε + Q / 2^120 + εAkita` with Akita's openings.
-/

namespace ProtogaLattice.Exec.IVC.Lane

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Verifier ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane

variable {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t k : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  {X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}

/-- A result of the compressed final verifier's state-restoration experiment. -/
abbrev Result (X : Fin k → LaneIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t) : Type :=
  Option (Option (Outcome X))

/-- The split decider of run `c`'s compressed final proof, whose decider part is the result: the
verifier accepted the outcome. -/
def accepted (c : Fin k) : ℕ → (X c).types.Running → (X c).types.Fresh → Result X → Prop :=
  fun _ _ _ res => ∃ o, res = some (some o)

/-- Run `c`'s claim in a result: the run's statement and final proof in an accepted outcome, with
the result as the decider part, and otherwise the claim of no steps. -/
def claimOf (c : Fin k) : Result X → Claim (X c).types (Result X)
  | some (some o) => (o.1 c).claim (some (some o))
  | _ => ⟨0, 0, 0, none⟩

/-- A false history of run `c`: an accepted outcome whose run `c` no witnesses `ω_0, …, ω_{n−1}`
valid along the application reach from `z_0` to `z_n` in its `n` steps. -/
def FalseHistory (c : Fin k) (res : Result X) : Prop :=
  ∃ o, res = some (some o) ∧ ¬ ∃ ws : List (X c).types.Witness, ws.length = (o.1 c).steps ∧
    (X c).scheme.ValidRun (o.1 c).z0 ws ∧ ws.foldl (X c).scheme.step (o.1 c).z0 = (o.1 c).zn

namespace CompressSetup

variable (S : CompressSetup X)

/-- The split decider's extractor for run `c`: the witnesses of the run's running and fresh
claims' slices of the `W` that the prover named. -/
noncomputable def extractOf (c : Fin k) : ℕ → (X c).types.Running → (X c).types.Fresh → Result X →
    (X c).types.RunningWitness × (X c).types.FreshWitness :=
  fun _ _ _ res => match res with
    | some (some o) => (S.runningWitness o c, S.freshWitness o c)
    | _ => (0, 0)

/-- The IVC adversary for run `c` of the prover `st` with `Q` queries: its tape is the
experiment's draws, and its claim is run `c`'s in the result. -/
noncomputable def adversary (st : Strategy (Result X)) (Q : ℕ) (c : Fin k) :
    Adversary (X c).types (Result X) :=
  Adversary.ofGame st (restore S.game Q []) (claimOf c)

/-- The adversary's claims take at most `L` steps: an accepted outcome's runs pass `Pre`. -/
theorem adversary_steps (st : Strategy (Result X)) (Q : ℕ) (c : Fin k) :
    ∀ t, ((S.adversary st Q c).claim t).steps ≤ ((X c).L - 1) + 1 := by
  intro t
  have hres := play_ends st _ (restore_ends S.game S.game_ends Q []) t
  change (claimOf c (play st (restore S.game Q []) t)).steps ≤ _
  generalize play st (restore S.game Q []) t = res at hres
  match res, hres with
  | some (some o), hres =>
    obtain ⟨pre, -, -⟩ := hres (some o) rfl o rfl
    have := (pre c).2.1
    change (o.1 c).steps ≤ _
    omega
  | some none, _ => exact Nat.zero_le _
  | none, _ => exact Nat.zero_le _

variable {S}

/-- A run of a `Clear` outcome is accepted with the extractor's witnesses in the running relation
at any `γ j ≥ j T (b − 1)` and the fresh relation at any `βf ≥ b − 1`. -/
theorem accepts_extract {c : Fin k} (lay : (X c).Layout) (γ : ℕ → ℕ)
    (hγ : ∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) (βf β : ℕ) (hβf : (X c).b - 1 ≤ βf)
    {o : Outcome X} (h : S.Clear o) :
    (X c).scheme.AcceptsSplit (fun n U u p => ((X c).relations γ βf β lay).running (n - 1) U
        (S.extractOf c n U u p).1 ∧ ((X c).relations γ βf β lay).fresh u (S.extractOf c n U u p).2)
      (claimOf c (some (some o))) := by
  obtain ⟨pre, hd, commit, norm, sat⟩ := h c
  refine ⟨pre.1, pre.2.2.1, ?_, commit, fun j => (norm j).trans hβf, sat⟩
  exact laneDecide_mono _ _ _ _ _ (hγ _ (by have := pre.2.1; change (o.1 c).steps - 1 ≤ _; omega))
    hd

variable (S)

/-- The split decider is sound for run `c`'s adversary of every prover with `Q` queries, with
error `Q · ε`: off the argument's bad event every run is `Clear`, and its extracted witnesses are
in the running and fresh relations. -/
theorem deciderSound {ε' : ℝ} (prem : S.Premises ε') (c : Fin k) (lay : (X c).Layout)
    (γ : ℕ → ℕ) (hγ : ∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) (βf β : ℕ)
    (hβf : (X c).b - 1 ≤ βf) (st : Strategy (Result X)) (Q : ℕ) :
    DeciderSoundSplit (X c).scheme ((X c).relations γ βf β lay) (accepted c) (S.extractOf c)
      (S.adversary st Q c) (Q * ε') := by
  refine (deciderSoundSplit_ofGame st (restore S.game Q []) (claimOf c)
    (fun res => ¬ ∀ a, res = some a → ∀ o, a = some o → S.Clear o) fun res hacc hno => ?_).mono
    (S.sound prem st Q)
  intro hall
  match res, hacc, hno with
  | some (some o), _, hno => exact hno (accepts_extract lay γ hγ βf β hβf (hall _ rfl o rfl))
  | some none, _, hno => exact hno ⟨rfl, rfl⟩
  | none, _, hno => exact hno ⟨rfl, rfl⟩

/-- IVC knowledge soundness for run `c` with compressed final proofs and ideal Akita openings, in
Lemma 17's shape for Construction 2's own verifier, from `F'`'s soundness for its layout, bounds
`γ j ≥ j T (b − 1)` up to the cap and `βf ≥ b − 1`, (A1) and `Closed`: for every prover `st` with
`Q` queries whose run-`c` adversary is admitted, `L − 1` stages of efficient extractors leave at
most an `(L − 1) ε + Q · ε'` share of the last stage's tapes with an accepted claim and no valid
extraction. -/
theorem knowledgeSound {ε' : ℝ} (prem : S.Premises ε') (c : Fin k) (lay : (X c).Layout)
    (hF : (X c).FPrimeSound lay) (γ : ℕ → ℕ)
    (hγ : ∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) (βf β : ℕ) (hβf : (X c).b - 1 ≤ βf)
    {Admitted : NifsAdversary (X c).types → Prop} {StageAdmitted : Stage (X c).types (Result X) → Prop}
    {Efficient : (A : NifsAdversary (X c).types) → NifsExtractor A → Prop} {ε : ℝ}
    (hA : Assumption1 (X c).scheme ((X c).relations γ βf β lay) Admitted Efficient ε)
    (hcl : Closed (X c).scheme ((X c).relations γ βf β lay) Admitted StageAdmitted Efficient)
    (st : Strategy (Result X)) (Q : ℕ)
    (hs : StageAdmitted ((S.adversary st Q c).stageSplit (X c).scheme ((X c).relations γ βf β lay)
      (S.extractOf c))) :
    ∃ ch : Chain (X c).scheme ((X c).relations γ βf β lay)
        ((S.adversary st Q c).stageSplit (X c).scheme ((X c).relations γ βf β lay) (S.extractOf c))
        ((X c).L - 1),
      ch.Efficient Efficient ∧
        ((ch.last.failuresOf (X c).scheme ((X c).relations γ βf β lay)
          ((X c).scheme.AcceptsSplit (accepted c))).card : ℝ) ≤
          ((((X c).L - 1 : ℕ) : ℝ) * ε + Q * ε') * Fintype.card ch.last.Tape :=
  Scheme.knowledgeSoundSplit _ _ hA ((X c).circuitSound lay γ βf β hF) hcl _ _
    (S.deciderSound prem c lay γ hγ βf β hβf st Q) hs (S.adversary_steps st Q c)

open Classical in
/-- IVC knowledge soundness for run `c` with Akita's openings, as SuperNeo's
`FinalHistory.real_soundness`: when a prover with Akita's openings makes a false history of run
`c` with probability `history`, at most `εAkita` above the prover `st` with ideal openings, the
chain of `knowledgeSound` for `st` bounds `history` by `(L − 1) ε + Q · ε' + εAkita` plus the share
of its last stage's tapes on which the extraction ended in a collision of the state hash or a
Module-SIS solution. -/
theorem knowledgeSound_real {ε' : ℝ} (prem : S.Premises ε') (c : Fin k) (lay : (X c).Layout)
    (hF : (X c).FPrimeSound lay) (γ : ℕ → ℕ)
    (hγ : ∀ j ≤ (X c).L, j * (X c).T * ((X c).b - 1) ≤ γ j) (βf β : ℕ) (hβf : (X c).b - 1 ≤ βf)
    {Admitted : NifsAdversary (X c).types → Prop} {StageAdmitted : Stage (X c).types (Result X) → Prop}
    {Efficient : (A : NifsAdversary (X c).types) → NifsExtractor A → Prop} {ε : ℝ}
    (hA : Assumption1 (X c).scheme ((X c).relations γ βf β lay) Admitted Efficient ε)
    (hcl : Closed (X c).scheme ((X c).relations γ βf β lay) Admitted StageAdmitted Efficient)
    (st : Strategy (Result X)) (Q : ℕ)
    (hs : StageAdmitted ((S.adversary st Q c).stageSplit (X c).scheme ((X c).relations γ βf β lay)
      (S.extractOf c)))
    (history εAkita : ℝ)
    (akita : history ≤ prob st (restore S.game Q []) (FalseHistory c) + εAkita) :
    ∃ ch : Chain (X c).scheme ((X c).relations γ βf β lay)
        ((S.adversary st Q c).stageSplit (X c).scheme ((X c).relations γ βf β lay) (S.extractOf c))
        ((X c).L - 1),
      ch.Efficient Efficient ∧
        history ≤ (((X c).L - 1 : ℕ) : ℝ) * ε + Q * ε' + εAkita +
          ((univ.filter fun d : ch.last.Tape =>
            (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
              ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
            Fintype.card ch.last.Tape := by
  classical
  obtain ⟨ch, hch, hfail⟩ := S.knowledgeSound prem c lay hF γ hγ βf β hβf hA hcl st Q hs
  refine ⟨ch, hch, ?_⟩
  obtain ⟨p, hp⟩ : ∃ p : Claim (X c).types (Result X) → Prop, p = fun cl =>
      (X c).scheme.AcceptsSplit (accepted c) cl ∧
        ¬ ∃ ws, (Extraction.history ws).Valid (X c).scheme ((X c).relations γ βf β lay) cl :=
    ⟨_, rfl⟩
  have hends := play_ends st _ (restore_ends S.game S.game_ends Q [])
  have hc : (univ.filter fun t : Draws st (restore S.game Q []) =>
      FalseHistory c (play st (restore S.game Q []) t)) ⊆
      univ.filter fun t : (S.adversary st Q c).Tape => p ((S.adversary st Q c).claim t) :=
    fun t ht => by
      obtain ⟨-, o, ho, hno⟩ := mem_filter.mp ht
      refine mem_filter.mpr ⟨mem_univ _, ?_⟩
      change p (claimOf c (play st (restore S.game Q []) t))
      have hchk := hends t
      rw [ho] at hchk ⊢
      obtain ⟨pre, -, -⟩ := hchk (some o) rfl o rfl
      rw [hp]
      exact ⟨⟨(pre c).1, (pre c).2.2.1, o, rfl⟩, fun ⟨ws, hws⟩ => hno ⟨ws, hws⟩⟩
  have hprob : prob st (restore S.game Q []) (FalseHistory c) *
      Fintype.card (S.adversary st Q c).Tape ≤
      ((univ.filter fun t => p ((S.adversary st Q c).claim t)).card : ℝ) :=
    calc _ = _ := (card_filter_play st (restore S.game Q []) (FalseHistory c)).symm
      _ ≤ _ := by exact_mod_cast card_le_card hc
  have hlast : ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) *
      Fintype.card (S.adversary st Q c).Tape =
      ((univ.filter fun t => p ((S.adversary st Q c).claim t)).card : ℝ) *
        Fintype.card ch.last.Tape :=
    ch.card_claim p
  have hun : ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) ≤
      ((ch.last.failuresOf (X c).scheme ((X c).relations γ βf β lay)
        ((X c).scheme.AcceptsSplit (accepted c))).card : ℝ) +
        ((univ.filter fun d : ch.last.Tape =>
          (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
            ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) := by
    exact_mod_cast card_unreached_le (S := (X c).scheme) (R := (X c).relations γ βf β lay)
      (acc := (X c).scheme.AcceptsSplit (accepted c)) ch.last p fun cl h => by rw [hp] at h; exact h
  have hA0 : (0 : ℝ) < Fintype.card (S.adversary st Q c).Tape := by
    exact_mod_cast Fintype.card_pos
  have hL0 : (0 : ℝ) < Fintype.card ch.last.Tape := by exact_mod_cast Fintype.card_pos
  have key : prob st (restore S.game Q []) (FalseHistory c) * Fintype.card ch.last.Tape ≤
      ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) := by
    refine le_of_mul_le_mul_right ?_ hA0
    calc prob st (restore S.game Q []) (FalseHistory c) * Fintype.card ch.last.Tape *
          Fintype.card (S.adversary st Q c).Tape
        = prob st (restore S.game Q []) (FalseHistory c) *
            Fintype.card (S.adversary st Q c).Tape * Fintype.card ch.last.Tape := by ring
      _ ≤ ((univ.filter fun t => p ((S.adversary st Q c).claim t)).card : ℝ) *
            Fintype.card ch.last.Tape :=
          mul_le_mul_of_nonneg_right hprob (Nat.cast_nonneg _)
      _ = _ := hlast.symm
  have hdiv : prob st (restore S.game Q []) (FalseHistory c) ≤
      (((X c).L - 1 : ℕ) : ℝ) * ε + Q * ε' +
      ((univ.filter fun d : ch.last.Tape =>
        (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
          ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
        Fintype.card ch.last.Tape := by
    rw [← sub_le_iff_le_add', le_div_iff₀ hL0]
    nlinarith
  linarith

end CompressSetup

/-! ## At v1 -/

section V1

open Circuit

attribute [local instance] fact_nonSquare_v1

local notation "Qm" => Params.v1Modulus

variable {ℓz k : ℕ} (h8 : 4 + 4 < 2 ^ ℓz)

/-- The runs of a transaction at v1 on the lane cube, `2^19` and `κ = 17`: run `c` is the IVC with
the block `B c` on its spans `spans c`, every run with `F'`'s decider key seeded by `seed`. -/
noncomputable def v1Runs (seed : List UInt8) (B : Fin k → Block Qm 4) (spans : Fin k → List Span) :
    Fin k → LaneIVC Qm 2 (2 ^ 6) (2 ^ 6) 17 6 19 ℓz 4 3 1 :=
  fun c => v1LaneIVC h8 seed (B c) (spans c)

/-- A run's argument has at most two claims, so `k` runs at most `2 k`. -/
theorem claimCount_le (steps : Fin k → ℕ) : claimCount steps ≤ 2 * k := by
  have := List.length_filter_le (fun c => decide (2 ≤ steps c)) (List.finRange k)
  simp only [claimCount, claimList, List.length_append, List.length_map, List.length_finRange]
    at this ⊢
  omega

/-- A fresh sum-check at v1 has degree `max(2b, deg + 1) = 8`, the lane step's. -/
theorem freshDegree_v1 (seed : List UInt8) (B : Fin k → Block Qm 4) (spans : Fin k → List Span)
    (c : Fin k) : freshDegree (v1Runs h8 seed B spans c) = 8 := by
  rw [freshDegree, FqCCS.degree_toSpec]
  rfl

/-- At v1 on the lane cube, up to `64` runs whose argument has v1's shapes, `L = 4` lookup
challenges, a column point of `2` variables, slices of at most `2^25` cells below a span of
`2^32` and the key's `17` rows in `5` row variables, fit with error at most `2^−120` at every
run's steps up to `64` (`CompressLaneError`), and each fresh sum-check's draws have density at most
`33 / q^2`, below it. -/
theorem CompressSetup.premises_v1 {seed : List UInt8} {B : Fin k → Block Qm 4}
    {spans : Fin k → List Span} (S : CompressSetup (v1Runs h8 seed B spans)) (hk : k ≤ 64)
    (hL : S.lookups = 4) (hrow : S.rowVars = 5)
    (shape : ∀ steps : Fin k → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ 64) →
      WellFormed (S.argParams steps) ∧ (S.vf steps).columnVars = 2 ∧
        (∀ i, ((S.layout steps).witness i).vars ≤ 25) ∧ (S.layout steps).spanVars ≤ 32 ∧
        ∀ i, ((S.layout steps).witness i).vars - 6 ≤ (S.layout steps).keyBlockVars) :
    S.Premises (1 / 2 ^ 120) := by
  refine ⟨by positivity, fun steps hb => ?_⟩
  have hb' : ∀ c, 0 < steps c ∧ steps c ≤ 64 := fun c => by
    have := hb c
    exact this
  obtain ⟨wf, columns, cells, span, key_fits⟩ := shape steps hb'
  have bounds : ∀ i, runBound (v1Runs h8 seed B spans) steps (claimAt steps i).1 ≤ 8192 :=
    fun i => by
      have := (hb' (claimAt steps i).1).2
      change (steps (claimAt steps i).1 - 1) * 128 * (2 - 1) ≤ 8192
      omega
  refine ⟨wf, fun i => ?_, by rw [columns, hL]; norm_num, by rw [hrow]; norm_num, key_fits, ?_,
    fun c => ?_⟩
  · exact lt_of_le_of_lt (Nat.pow_le_pow_right two_pos (cells i)) (by norm_num [Params.v1Modulus])
  · exact (error_le_v1 _ _ _ _ _ _ _ _ (S.vf steps) rfl (Fq2.card _ _) rfl rfl rfl hL columns cells
      bounds (le_trans (claimCount_le steps) (by omega : 2 * k ≤ 128)) span).trans v1_error_128
  · rw [freshDegree_v1 h8 seed B spans c, Fq2.card]
    norm_num [Params.v1Modulus]

/-- IVC knowledge soundness with compressed final proofs at v1 on the lane cube, for every run of
up to `64` whose blocks fit on their spans and whose argument has v1's shapes, from (A1) and
`Closed`: for every prover with `Q` queries and ideal openings whose run-`c` adversary is admitted,
`63` stages of efficient extractors leave at most a `63 ε + Q / 2^120` share of the last stage's
tapes with an accepted claim and no valid extraction. -/
theorem v1Lane_knowledgeSound_compressed (seed : List UInt8) (B : Fin k → Block Qm 4)
    (spans : Fin k → List Span) (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (S : CompressSetup (v1Runs h8 seed B spans))
    (prem : S.Premises (1 / 2 ^ 120)) (c : Fin k)
    {Admitted : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types → Prop}
    {StageAdmitted :
      Stage (v1LaneIVC h8 seed (B c) (spans c)).types (Result (v1Runs h8 seed B spans)) → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types) → NifsExtractor A → Prop}
    {ε : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
      Admitted Efficient ε)
    (hcl : Closed (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c)) Admitted
      StageAdmitted Efficient)
    (st : Strategy (Result (v1Runs h8 seed B spans))) (Q : ℕ)
    (hs : StageAdmitted ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
      (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c))) :
    ∃ ch : Chain (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
        ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
          (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) 63,
      ch.Efficient Efficient ∧
        ((ch.last.failuresOf (v1LaneIVC h8 seed (B c) (spans c)).scheme
          (v1LaneRelations h8 seed (B c) (spans c))
          ((v1LaneIVC h8 seed (B c) (spans c)).scheme.AcceptsSplit
            (accepted (X := v1Runs h8 seed B spans) c))).card : ℝ) ≤
          (63 * ε + Q * (1 / 2 ^ 120)) * Fintype.card ch.last.Tape := by
  obtain ⟨ch, hch, hf⟩ := S.knowledgeSound prem c (v1LaneLayout h8 seed (B c) (spans c))
    (laneFprime_v1_sound h8 seed (B c) (spans c) (hB c)) v1LaneGamma
    (v1LaneGamma_ge h8 seed (B c) (spans c)) 1 Params.v1.chainMSIS le_rfl hA hcl st Q hs
  exact ⟨ch, hch, hf⟩

open Classical in
/-- IVC knowledge soundness with compressed final proofs and Akita's openings at v1 on the lane
cube: under the hypotheses of `v1Lane_knowledgeSound_compressed`, a prover with Akita's openings
whose probability of a false history of run `c` is at most `εAkita` above the prover `st` with
ideal openings makes one with probability at most `63 ε + Q / 2^120 + εAkita` plus the share of
the last stage's tapes on which the extraction ended in a collision or a Module-SIS solution. -/
theorem v1Lane_knowledgeSound_compressed_real (seed : List UInt8) (B : Fin k → Block Qm 4)
    (spans : Fin k → List Span) (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (S : CompressSetup (v1Runs h8 seed B spans))
    (prem : S.Premises (1 / 2 ^ 120)) (c : Fin k)
    {Admitted : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types → Prop}
    {StageAdmitted :
      Stage (v1LaneIVC h8 seed (B c) (spans c)).types (Result (v1Runs h8 seed B spans)) → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types) → NifsExtractor A → Prop}
    {ε : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
      Admitted Efficient ε)
    (hcl : Closed (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c)) Admitted
      StageAdmitted Efficient)
    (st : Strategy (Result (v1Runs h8 seed B spans))) (Q : ℕ)
    (hs : StageAdmitted ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
      (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)))
    (history εAkita : ℝ)
    (akita : history ≤ prob st (restore S.game Q []) (FalseHistory c) + εAkita) :
    ∃ ch : Chain (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
        ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
          (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) 63,
      ch.Efficient Efficient ∧
        history ≤ 63 * ε + Q * (1 / 2 ^ 120) + εAkita +
          ((univ.filter fun d : ch.last.Tape =>
            (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
              ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
            Fintype.card ch.last.Tape := by
  obtain ⟨ch, hch, hf⟩ := S.knowledgeSound_real prem c (v1LaneLayout h8 seed (B c) (spans c))
    (laneFprime_v1_sound h8 seed (B c) (spans c) (hB c)) v1LaneGamma
    (v1LaneGamma_ge h8 seed (B c) (spans c)) 1 Params.v1.chainMSIS le_rfl hA hcl st Q hs history
    εAkita akita
  exact ⟨ch, hch, hf⟩

end V1

end ProtogaLattice.Exec.IVC.Lane
