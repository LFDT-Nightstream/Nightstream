import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseComposed
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRSlotCompressionRun

/-! # Two-slot IVC, variant R: the compression games as runs, with the oracle sampled -/

namespace ProtogaLattice.Claims.TwoAccumulator

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Exec ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
  ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.RoK.PermQuery

section Direct

variable {E : Type} [Field E] [Fintype E] [DecidableEq E] {groups k eqs w : ℕ}

/-- DR-034 and DR-045, limitation 3: completeness of the direct game as a run. When every
batch's residuals vanish on the packed table (`Cleared`), the batches have their degrees and
each batch's lanes are its own, the strategy `ensuring` makes the verifier of
`DirectFresh.jointGame` accept with probability 1: the prover's true round polynomials and true
named values pass every check at every challenge. It is the converse of `jointGame_avoids`, and
it has no error. -/
theorem direct_game_complete (B : Fin groups → DirectBatch E k eqs) (owner : Fin k → Fin groups)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : ℕ → E) (degrees : ∀ g, (B g).Degree)
    (routing : ∀ g j, owner ((B g).run j) = g) (cleared : Cleared B A W w) :
    prob (ensuring fun accept => accept = true) (jointGame B owner A W w)
      (fun accept => accept = true) = 1 :=
  jointGame_complete_prob B owner A W degrees routing cleared

end Direct

section Close

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

/-- DR-045, limitation 3: the compression game of the direct close accepts the honest prover.
For a clear claim with a proof that the clear final verifier `DirectCloseAccepts` accepts on
`O`, coefficients of which each accumulator's message is the systematic message, and a setup
whose register is complete, the strategy `ensuring` makes the verifier of `S.game` accept a
transcript whose clear claim is the claim with probability 1.

`RegisterComplete` is the converse of the setup's field `binds`: tables that pass the lanes'
checks, the path checks and the joint check, with true named values, clear every batch. It is
a hypothesis on the register's layout, and no setup is constructed for the deployed layout. -/
theorem direct_close_game_complete {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCompression Ds O E) (complete : S.RegisterComplete)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind)) :
    prob (ensuring fun res => ∃ T, res = some T ∧ T.claim = ⟨steps, z0, zn, some p⟩) S.game
      (fun res => ∃ T, res = some T ∧ T.claim = ⟨steps, z0, zn, some p⟩) = 1 :=
  S.game_complete_prob complete accepts systematic

variable {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)} {Y : Type}

/-- DR-045, section 5 and limitation 2: the game and the ideal direct close in one experiment,
over the permutation and the coins. The experiment `I` is a tree of the verifier's coins and
of forward and backward queries to the permutation, at most `n` on a path. The queries are the
experiment's: `Interaction.Plays` counts no query as a move of the game, and the game's
verifier asks none. The setup on every `σ` is an idealised register, and the event covers
provers whose output carries certificates that verify; it is not the event that the game
accepts a false statement. On every permutation `σ` it is a run of the state-restoration
experiment of `(S σ).game` with `queries` restorations (`Interaction.Plays`). The probability,
over a uniform `σ` and the coins, of `ExtractionFails` is at most `queries · ε` plus
`directError` at `n + directCalls rt bound` queries: the experiment ends with an accepted
transcript, the prover's exported certificates for the transcript's clear claim are within
`bound`, verify on `σ` and open the export digests, and the extractor `directExtractionOf`, on
the experiment's queries followed by the ideal final verifier's calls, returns neither a valid
run from `z_0` to `z_n` nor a collision of a fixed sponge.

The prover is not a `Game.Strategy`: a strategy reads the rest of the game, which is a function
of the permutation, at no counted query, so no bound in the number of queries holds for it. The
certificates are in the event because the ideal final verifier reads them and the game binds
the clear claim alone. The hypotheses on the scheme are those of
`direct_close_ideal_knowledge_sound`, and the step circuits they are met by are the ideal ones. -/
theorem direct_close_composed_extraction {lay : ∀ kind, R.Layout kind}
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
    (plays : ∀ σ, Interaction.Plays (answer σ) res I (restore (S σ).game queries [])) :
    Interaction.share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.ExtractionFails lay C₀ ec bound res claimOf) ≤
      queries * ε +
        directError R.steps Ds rt roots err bound (n + directCalls R.steps Ds rt bound) :=
  composed_knowledge sound ranged hsys hcap hq hstep hfl hfn hal han htag hfr had har haa hr hw
    hmid hn hval hlt bound S fits res claimOf I hI queries plays

end Close

section Experiment

variable {T F α : Type}

open Classical in
/-- DR-045, limitation 2: the coins of an experiment with an oracle can be fixed. For oracles
`ans ω` and an event `Wins ω` of the queries and the result, an experiment of at most `n`
queries wins, summed over the oracles with the coins' probability, on at most as many oracles
as some computation that flips no coin and asks at most `n` queries. So each bound of the
library that is a share of the oracles for such a computation bounds the experiment with
coins. -/
theorem oracle_experiment_fixes_coins [Fintype F] {Ω : Type} [Fintype Ω] (ans : Ω → T → F)
    (I : Interaction T F α) {n : ℕ} (hI : I.QueryBound n)
    (Wins : Ω → List (T × F) → α → Prop) :
    ∃ A : OracleComp T F α, A.QueryBound n ∧
      ∑ ω, Interaction.prob (ans ω) I (Wins ω) ≤
        ((univ.filter fun ω => Wins ω (A.trace (ans ω)) (A.run (ans ω))).card : ℝ) :=
  Interaction.exists_computation ans I hI Wins

end Experiment

section Slot

variable {q r κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)]
  {X : LaneTwoSlotIVC q r (2 ^ ℓ₀) (2 ^ ℓ₀) κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K]
  [Algebra (ZMod q) K] {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  [Nonempty R.ClearClaim] {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}

/-- DR-043, section 5: knowledge of the compressed final verifier that runs the slot argument,
with ideal openings. The verifier's game is `VariantR.finalGame`: the prover names the clear
parts of the final proof, the slot argument's verifier runs against the prover, and the
verifier accepts when the other checks of `RAccepts` pass and the argument accepted the
running instance that the last fold returns. In the state-restoration experiment with `Q`
queries, the verifier accepts a claim that the deployed final verifier `RAccepts` rejects on
`O`, with the slot witnesses read from the argument's table, with probability at most `Q · ε`.

Use this in place of `slot_compression_accepts_witnessed`: `CompressedAccepts` reads the
argument's result from the claim, where the prover wrote it, and here it is the run's. -/
theorem slot_compression_run_knowledge_ideal (S : X.SlotCompression) {ε : ℝ}
    (prem : S.Premises ε) (st : Strategy (Option R.RunResult)) (Q : ℕ) :
    prob st (restore (R.finalGame S O) Q [])
        (fun out => ¬ ∀ a, out = some a → ∀ claim res, a = some (claim, res) →
          R.RAccepts O (R.withSlots (extracted S res) claim)) ≤ Q * ε :=
  run_sound S prem st Q

/-- DR-043, section 5: the same with Akita's openings. Under DR-028's opening knowledge for the
verifier's game and the event `RunForged`, with the error `εAkita`, each prover with Akita's
openings makes the running verifier accept a claim that no slot witnesses make `RAccepts`
accept on `O` with probability at most `Q · ε + εAkita`. `εAkita` has no number in Lean. -/
theorem slot_compression_run_knowledge (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε)
    {Real : Type} (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge (R.finalGame S O) winsOf (R.RunForged O) Q εAkita) (real : Real) :
    winsOf real ≤ Q * ε + εAkita :=
  run_real_sound S prem winsOf Q εAkita akita real

/-- DR-043, section 5: completeness of the running verifier. For a clear claim with a proof
that `RAccepts` accepts on `O` with the slot witnesses `Ws`, the running instance `U` that its
last fold returns, and a table `W` that holds each witness on its claim's slice and the honest
counts, some prover is accepted with the honest result with probability at least one less
`Verifier.completenessError`: the density of the lookup challenges that meet a table value
plus that of the challenges with no row point. The error is not zero: at such a challenge the
honest prover has no inverse to send. -/
theorem slot_compression_run_complete (S : X.SlotCompression) {ε : ℝ} (prem : S.Premises ε)
    {claim : R.ClearClaim} {Ws : Slots X.shape.AccWitness}
    {p : FinalProof R.types (Unit × R.Final)} {U : R.types.Running} (W : ℕ → ZMod q)
    (accepts : R.RAccepts O (R.withSlots Ws claim)) (proof : claim.proof = some p)
    (returned : R.scheme.verify R.scheme.key (claim.steps - 1) p.running p.fresh p.proof =
      some U)
    (cells : ∀ c, (S.layout.witness c).vars ≤ ℓ₀ + ℓ₁)
    (small : ∀ c, 2 * X.slotBound U.1.schedule.depths c + 1 ≤ q)
    (holds : ∀ c, ∀ y < 2 ^ (S.layout.witness c).vars,
      W ((S.layout.witness c).offset + y) =
        witnessCell (fun j => RqC.toRq (Ws.get (slotAt c) j)) y)
    (counts : HonestCounts (S.argParams U.1.schedule.depths) W) :
    ∃ strategy : Strategy R.RunResult,
      1 - completenessError (S.argParams U.1.schedule.depths) ≤
        prob strategy (R.finalGame S O)
          fun out => out = some (claim, some (U.1, S.honestClaims U.1 Ws, W)) :=
  finalGame_complete_prob S prem W accepts proof returned cells small holds counts

end Slot

end ProtogaLattice.Claims.TwoAccumulator
