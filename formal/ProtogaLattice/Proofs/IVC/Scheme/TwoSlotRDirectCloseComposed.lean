import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression
import ProtogaLattice.Proofs.Compression.Game.OracleExperiment

/-!
# The direct close's game and its ideal extractor in one experiment

Decision records: `paper/decisions/DR-044-direct-close.md`,
`paper/decisions/DR-045-direct-close-compression.md`.

`DirectCloseCompression.sound` bounds a strategy on one permutation. A strategy reads the game,
which is a function of the permutation, and counts no query.
`directClose_knowledgeSound_trace` bounds a computation that flips no coin over the
permutations. Here they are one experiment, `Compression.Game.Interaction`: a tree of counted
queries to the permutation and of the verifier's draws, and the probability is over the
permutation and the coins (`Interaction.share`).

What the hypotheses enforce. `Interaction.QueryBound` counts the `query` nodes of the
experiment. `Interaction.Plays` relates the experiment to the game on each permutation: a draw
of the experiment is a draw of the game, a query of the experiment is no move of the game, and
at a prover's move some message continues. So the counted queries are the experiment's, which
are the prover's. The game's verifier asks none: its game is a function of the permutation,
and in this game its opened positions are the sponge's over the whole message at no counted
query. The ideal final verifier's calls are added in the bound (`directCalls`).

Scope of the event. `ExtractionFails` requires that the prover's output carries certificates
that verify. The bound is one on provers whose output carries valid certificates and from
which no run is extracted. It is not a bound on the probability that the game accepts a false
statement.

The register is idealised. The theorems take a setup `S σ` for every permutation `σ`, and the
setup's field `binds` on a uniform `σ` asks for a register whose lanes check Merkle openings
on `σ`, which needs gates that query the oracle. The deployed register is on the fixed
permutation Poseidon2, where no such theorem applies and the statement is the open
proposition `OpenSecurity.two_slot_direct_close_transfer`.

Use `composed_knowledge` for the bound with every hypothesis of the ideal theorem,
`DirectCloseCompression.composed_extraction` for the game of a setup with the ideal bound as a
number, and `extraction_share_le` for any family of games whose accepted transcripts the clear
final verifier accepts.

* `ExtractionFails`: **the event.** The experiment ends with an accepted transcript, the
  prover's ideal claim is the transcript's clear claim with exported certificates that are
  within the bound, verify on the permutation and open the export digests, and the extractor of
  `directExtractionOf`, on the experiment's queries followed by the ideal verifier's calls,
  returns neither a valid run nor a collision of a fixed sponge.
* `extraction_share_le`: the event has probability at most `queries · ε + δ`, where `δ` is the
  ideal direct close's bound at the experiment's query count.
* `DirectCloseCompression.composed_extraction`: the same for the games of a family of setups.
* `composed_knowledge`: the same with `δ` the `directError` of
  `directClose_knowledgeSound_trace` at the experiment's queries plus the ideal verifier's.
* `composed_knowledge_real`: with Akita's openings, under `OracleOpeningKnowledge`.

The certificates are in the event because the ideal final verifier reads them and the clear
one does not (`directCloseIdealAccepts_iff`): the game binds the clear claim alone.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E Y : Type}

/-- **The game accepts and the ideal extractor fails**, on the permutation `σ`, the
experiment's queries `tr` and the prover's output `y`. `res y` is the result of the game's
experiment and `claimOf y` is the ideal claim that the prover hands the extractor.

The result is an accepted transcript `T`. The ideal claim's first half is the clear claim of
`T`'s two tables. Its exported certificates number at most `bound kind`, the compiled verifier
accepts each on `σ`, and their statements open the export digests of the last running instance.
The extractor, on `tr` followed by the ideal final verifier's calls on the claim, returns
neither the witnesses of a valid run from `z_0` to `z_n` nor a collision of a fixed sponge. -/
def ExtractionFails (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CloseTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)) (y : Y) : Prop :=
  ∃ T, res y = some (some T) ∧ (claimOf y).1 = T.claim ∧
    (∀ p, T.claim.proof = some p →
      (∀ kind, ((claimOf y).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf y).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf y).2 kind).map R.stmt) =
        p.running.2.exp.get kind) ∧
    ¬ R.IdealValid (claimOf y).1.statement (R.directExtractionOf Ds lay C₀ ec
      (tr ++ ((directCheckM bound (claimOf y)).mapQuery Sum.inl).trace (answer σ)) (claimOf y))

variable {R}

open Classical in
/-- **The composed bound for any family of games.** Let `G σ` be a game on each permutation
whose paths that avoid the bad sets end in a transcript that the clear final verifier accepts
on `σ`, with draws of density at most `ε`. Let `δ` bound, for every computation of at most `n`
permutation queries, the share of the permutations on which the ideal direct close accepts and
its extractor fails. Then an experiment of at most `n` queries that is a run of the
state-restoration experiment of `G σ` with `queries` restorations has `ExtractionFails`, over
the permutation and the coins, with probability at most `queries · ε + δ`. -/
theorem extraction_share_le {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {n : ℕ} {ε δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseIdealClaim Ds), A.QueryBound n →
      (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (directCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (G : Perm (Block (ZMod q) rt cp) → Game (Option (R.CloseTranscript Ds E)))
    (avoids : ∀ σ, (G σ).Avoids fun res => ∀ T, res = some T →
      R.DirectCloseAccepts Ds σ T.claim)
    (density : ∀ σ, (G σ).DensityLe ε) (nonneg : 0 ≤ ε)
    (res : Y → Option (Option (R.CloseTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) (queries : ℕ)
    (plays : ∀ σ, Plays (answer σ) res I (restore (G σ) queries [])) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.ExtractionFails lay C₀ ec bound res claimOf) ≤ queries * ε + δ := by
  refine share_composed_restore (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) res I hI G
    (fun σ b => ∀ T, b = some T → R.DirectCloseAccepts Ds σ T.claim) queries plays avoids
    density nonneg _ fun A hA => ?_
  rw [Fintype.card_perm]
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_)) (ideal (claimOf <$> A) hA.map)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  obtain ⟨accepts, T, hres, hclaim, certs, fails⟩ := hσ
  have split : claimOf (A.run (answer σ)) = (T.claim, (claimOf (A.run (answer σ))).2) :=
    Prod.ext hclaim rfl
  refine ⟨?_, ?_⟩
  · rw [OracleComp.run_map, split, R.directCloseIdealAccepts_iff]
    exact ⟨accepts _ hres T rfl, certs⟩
  · rw [OracleComp.run_map, logGame, OracleComp.trace_bind, OracleComp.trace_map,
      OracleComp.run_map]
    exact fails

namespace DirectCloseCompression

variable [Field E] [Fintype E] [DecidableEq E] [Algebra E K]

open Classical in
/-- **The composed bound for the compression game of the direct close.** For a setup `S σ` on
each permutation whose draws fit `ε`: an experiment of at most `n` permutation queries that
is a run of the state-restoration experiment of `(S σ).game` has `ExtractionFails`, over the
permutation and the coins, with probability at most `queries · ε + δ`, where `δ` is the ideal
direct close's bound at `n` queries. The `n` queries are the experiment's: `Plays` counts no
query as a move of the game, and the game's verifier asks none. -/
theorem composed_extraction {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {n : ℕ} {ε δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseIdealClaim Ds), A.QueryBound n →
      (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (directCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (S : ∀ σ : Perm (Block (ZMod q) rt cp), R.DirectCloseCompression Ds σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (res : Y → Option (Option (R.CloseTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) (queries : ℕ)
    (plays : ∀ σ, Plays (answer σ) res I (restore (S σ).game queries [])) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.ExtractionFails lay C₀ ec bound res claimOf) ≤ queries * ε + δ :=
  extraction_share_le bound ideal (fun σ => (S σ).game) (fun σ => (S σ).game_avoids)
    (fun σ => (S σ).game_densityLe (fits σ)) (fits (Equiv.refl _)).nonneg res claimOf I hI queries
    plays

end DirectCloseCompression

section Knowledge

variable [Field E] [Fintype E] [DecidableEq E] [Algebra E K]
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- **Knowledge soundness of the direct close's compression game composed with the ideal
direct close, over the permutation and the coins.**

The experiment `I` is the prover and the game's verifier together: at most `n` forward and
backward queries to the permutation, the verifier's coins, and a result. On each permutation
`σ` it is a run of the state-restoration experiment of `(S σ).game` with `queries`
restorations. The probability that it ends with an accepted transcript, the prover's exported
certificates for the transcript's clear claim are within `bound`, verify on `σ` and open the
export digests, and the extractor of `directExtractionOf` on the experiment's queries and the
ideal verifier's calls returns neither a valid run from `z_0` to `z_n` nor a collision of a
fixed sponge, is at most `queries · ε` plus `directError` at `n + directCalls rt bound`
queries.

The hypotheses on the scheme are those of `directClose_knowledgeSound_trace`, discharged as
there. `fits` is `DirectCloseCompression.Fits` of each setup. `plays` is the hypothesis on the
experiment: it has no path that is not a path of the game. The openings are ideal: the
transcript holds both tables. -/
theorem composed_knowledge {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (htag : ∀ kind, (Ds kind).tag ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hn : ∀ kind, 0 < (Ds kind).queries)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {n : ℕ} {ε : ℝ}
    (S : ∀ σ : Perm (Block (ZMod q) rt cp), R.DirectCloseCompression Ds σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (res : Y → Option (Option (R.CloseTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) (queries : ℕ)
    (plays : ∀ σ, Plays (answer σ) res I (restore (S σ).game queries [])) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.ExtractionFails lay C₀ ec bound res claimOf) ≤
      queries * ε +
        directError R.steps Ds rt roots err bound (n + directCalls R.steps Ds rt bound) :=
  DirectCloseCompression.composed_extraction bound
    (fun _ hA => R.directClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han htag hfr had har haa hr hw hmid hn hval hlt hA bound)
    S fits res claimOf I hI queries plays

/-- **The same with Akita's openings.** Under `OracleOpeningKnowledge` for the games
`(S σ).game` and the event `ExtractionFails`, with the error `εAkita`, each prover with Akita's
openings has the event with probability at most `queries · ε`, plus `directError` at
`n + directCalls rt bound` queries, plus `εAkita`. The three terms stay apart: the game's, the
ideal direct close's and the opening's. `akita` is a hypothesis on Akita, not proved here. -/
theorem composed_knowledge_real {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (htag : ∀ kind, (Ds kind).tag ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hn : ∀ kind, 0 < (Ds kind).queries)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {n : ℕ} {ε : ℝ}
    (S : ∀ σ : Perm (Block (ZMod q) rt cp), R.DirectCloseCompression Ds σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (res : Y → Option (Option (R.CloseTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (queries : ℕ)
    {Real : Type} (winsOf : Real → ℝ) (εAkita : ℝ)
    (akita : OracleOpeningKnowledge (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) res
      (fun σ => (S σ).game) winsOf (R.ExtractionFails lay C₀ ec bound res claimOf) n queries
      εAkita)
    (real : Real) :
    winsOf real ≤ queries * ε +
      directError R.steps Ds rt roots err bound (n + directCalls R.steps Ds rt bound) + εAkita := by
  obtain ⟨I, hI, plays, simulated⟩ := akita real
  exact simulated.trans (add_le_add_left
    (composed_knowledge sound ranged hsys hcap hq hstep hfl hfn hal han htag hfr had har haa hr
      hw hmid hn hval hlt bound S fits res claimOf I hI queries plays) _)

end Knowledge

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
