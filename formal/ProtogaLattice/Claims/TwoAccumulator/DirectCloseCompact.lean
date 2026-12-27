import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompact
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompactOutput
import ProtogaLattice.Proofs.Accumulation.Hash.BundleRounds
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompactComposed

/-! # Two-slot IVC, variant R: the compact compression game of the direct close -/

namespace ProtogaLattice.Claims.TwoAccumulator

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Fact (NonSquare q r)] [NeZero N] [Field E] [Algebra E K] [Fintype E] [DecidableEq E]
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {Shown : Type}

/-- DR-045, section 9: knowledge of the compact compression game of the direct close with ideal
openings. The game is `DirectCloseCompact.game` on the permutation `O`: the prover names a
first message, the verifier draws the consistency point, the prover names a main message, the
verifier draws the batching challenge and a mixing challenge, and then one sum-check for every
lane and both kinds' bundled claims and the scalar main sum-check run on the packed table. The
two tables of the clear claim are read off the two messages. For a setup whose draws fit with
error at most `ε`, a prover with `Q` queries in the state-restoration experiment makes the
verifier accept two tables whose clear claim the clear final verifier `DirectCloseAccepts`
rejects on `O` with probability at most `Q · ε`. The extractor reads the two tables and does
not rewind.

The reduction to the clear verifier is `direct_close_compression_reduction`, unchanged: the
game shows the same five parts of the same two tables. The setup's fields are hypotheses: the
register's binding to the two tables (`binds`), the batch, and the form of each bundled sum at
the sum-check's point (`bundle_end`). No setup is constructed for the deployed layout. -/
theorem direct_close_compact_knowledge_ideal (S : R.DirectCloseCompact Ds Shown O E) {ε : ℝ}
    (fits : S.Fits ε) (st : Strategy (Option (Option (R.CloseTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseAccepts Ds O T.claim) ≤ Q * ε :=
  S.sound fits st Q

/-- DR-045, section 9: knowledge of the compact game with Akita's openings. Under DR-028's
opening knowledge for this game and the event `CloseForged`, with the error `εAkita`, each
prover with Akita's openings makes the verifier accept a statement with no clear claim accepted
on `O` with probability at most `Q · ε + εAkita`. `εAkita` has no number in Lean and is a term
of its own, as in `direct_close_compression_knowledge`. -/
theorem direct_close_compact_knowledge (S : R.DirectCloseCompact Ds Shown O E) {ε : ℝ}
    (fits : S.Fits ε) {Real : Type} (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf (CloseForged O) Q εAkita) (real : Real) :
    winsOf real ≤ Q * ε + εAkita :=
  S.real_sound fits winsOf Q εAkita akita real

/-- DR-045, section 9: composition of the compact game with a bound for the clear verifier,
with ideal openings. For every property `Fails` of a clear claim, the verifier accepts two
tables whose clear claim fails with probability at most `Q · ε` more than the probability that
the clear final verifier accepts that claim on `O` and it fails. -/
theorem direct_close_compact_composed (S : R.DirectCloseCompact Ds Shown O E) {ε : ℝ}
    (fits : S.Fits ε) (Fails : R.DirectCloseClaim Ds → Prop)
    (st : Strategy (Option (Option (R.CloseTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q []) (DirectCloseCompression.AcceptsFailing Fails) ≤
      Q * ε + prob st (restore S.game Q [])
        (DirectCloseCompression.ClearAcceptsFailing O Fails) :=
  S.composed fits Fails st Q

/-- DR-045, section 9: composition with Akita's openings, in three terms,
`Q · ε + δ + εAkita`. `δ` is a hypothesis, as in `direct_close_compression_composed_real`. -/
theorem direct_close_compact_composed_real (S : R.DirectCloseCompact Ds Shown O E)
    {ε δ : ℝ} (fits : S.Fits ε) (Fails : R.DirectCloseClaim Ds → Prop) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf (DirectCloseCompression.AcceptsFailing Fails) Q
      εAkita)
    (clear : ∀ st, prob st (restore S.game Q [])
      (DirectCloseCompression.ClearAcceptsFailing O Fails) ≤ δ)
    (real : Real) : winsOf real ≤ Q * ε + δ + εAkita :=
  S.composed_real fits Fails winsOf Q εAkita akita clear real

/-- DR-045, section 9: completeness of the compact game at the level of the claims. For a clear
claim with a proof that the clear final verifier accepts on `O`, coefficients of which each
accumulator's message is the systematic message, and messages of the setup that hold the honest
two tables: the transcript at every consistency point and batching challenge holds that claim
and has the five parts that the argument shows, and neither of those challenges nor the mixing
challenge has a bad value.

It is not a statement that the game accepts the honest prover: no completeness theorem is
proved for the one sum-check or the scalar main sum-check. -/
theorem direct_close_compact_complete {Paths : R.CloseTranscript Ds E → Prop}
    (S : R.DirectCloseCompact Ds Shown O E Paths)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind))
    {f : S.First} {m : S.Main} (first : S.opening f = honestOpening p coeffs steps z0 zn)
    (main : S.body f m = honestBody O p) (point : Fin ℓz → E) (batch : E) :
    (S.transcript f point m batch).claim = ⟨steps, z0, zn, some p⟩ ∧
      (LaneChecked (S.transcript f point m batch) ∧ PathsOpen O (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) ∧
        JointClaimed S.generator O (S.transcript f point m batch) ∧
        JointAccepted S.generator O (S.transcript f point m batch)) ∧
      pointExceptions (E := E) S.generator (S.opening f) = ∅ ∧
      batchExceptions S.generator O (S.opening f) point (S.body f m) = ∅ ∧
      S.mixBad (S.transcript f point m batch) = ∅ :=
  S.honest_complete accepts systematic first main point batch

/-- DR-045, section 9: a run with no hash accumulator, which every run of at most 65 steps is.
No challenge before the sum-check has a bad value, and the side claim of the one sum-check is
the zero sum from the claim zero, so the argument is the lanes' sum-check and the scalar main
sum-check on one table. -/
theorem direct_close_compact_no_accumulator {Paths : R.CloseTranscript Ds E → Prop}
    (S : R.DirectCloseCompact Ds Shown O E Paths)
    (f : S.First) (absent : ∀ kind, (S.opening f).first kind = none)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) (ζ : E) :
    pointExceptions (E := E) S.generator (S.opening f) = ∅ ∧
      batchExceptions S.generator O (S.opening f) point (S.body f m) = ∅ ∧
      S.mixBad (S.transcript f point m batch) = ∅ ∧
      (S.side (S.transcript f point m batch) ζ).claim = 0 ∧
      ∀ at', (S.side (S.transcript f point m batch) ζ).truth at' = 0 :=
  S.bad_of_no_accumulator f absent point m batch ζ

open Classical ProtogaLattice.Compression.Game.Interaction ProtogaLattice.RoK.PermQuery
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep in
/-- DR-045, section 9: the compact game and the ideal direct close in one experiment, over a
uniform permutation and the verifier's coins. For a setup of the compact game on each
permutation whose draws fit `ε`, and a bound `δ` on the share of the permutations on which the
ideal direct close accepts a computation of at most `n` queries and its extractor fails: an
experiment of at most `n` permutation queries that is a run of the state-restoration experiment
of the game has `ExtractionFails` with probability at most `queries · ε + δ`. The event names
the exported certificates, which the game does not bind. -/
theorem direct_close_compact_composed_extraction [DecidableEq K] {Y : Type}
    {lay : ∀ kind, R.Layout kind} {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {n : ℕ} {ε δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseIdealClaim Ds), A.QueryBound n →
      (#{σ : Equiv.Perm (Block (ZMod q) rt cp) |
        R.DirectCloseIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (directCheckM bound)).trace (answer σ)) (A.run (answer σ)))} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (S : ∀ σ : Equiv.Perm (Block (ZMod q) rt cp), R.DirectCloseCompact Ds Shown σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (res : Y → Option (Option (R.CloseTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) (queries : ℕ)
    (plays : ∀ σ, Plays (answer σ) res I (restore (S σ).game queries [])) :
    share (fun σ : Equiv.Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.ExtractionFails lay C₀ ec bound res claimOf) ≤ queries * ε + δ :=
  DirectCloseCompact.composed_extraction bound ideal S fits res claimOf I hI queries plays

omit [NeZero q] in
/-- DR-045, section 9: the bundled sum of a CCS has true rounds, with no hypothesis. For a CCS
on `2^m` rows read as a system of equations, a bundling point, a public input and a witness
over an extension `K`, there are a sum and round polynomials over `K` that are its true rounds
for `m` rounds, of degree at most one more than the CCS's longest term. Before any challenge
the sum is Definition 5.5's bundled sum, and after the last it is the extension of `eq(τ, ·)`
at the point times the CCS's combination of the matrices' extensions there. These are the
fields `bundle_rounds` and `bundle_start` of the compact game's setup for a kind whose system
is a CCS, which each kind's is at the deployed instance. -/
theorem direct_close_compact_bundle_rounds {s m M : ℕ} (C : FqCCS q (2 ^ m) M s)
    (τ : Fin m → K) (x : Fin (C.w + C.w) → K) (w : Fin M → K) :
    ∃ (truth : List K → K) (round : List K → Polynomial K),
      Lib.RoundTruth (C.longest + 1) m truth round ∧
      truth [] = C.toSystem.bundle τ x w ∧
      ∀ point : List K, point.length = m → truth point =
        Lib.mle point (onIndex fun i => eqVal (cube i) τ) *
          MvPolynomial.eval (fun l => Lib.mle point
            (onIndex fun i => MvPolynomial.aeval (Sum.elim x w) (C.linPoly l (binEquiv m i))))
            (C.termComb (K := K)) :=
  C.bundle_roundTruth τ x w

/-- DR-045, section 9: the count of the compact game's final output outside the commitments
and the opening. With an opening field of `|Z|^2` elements, the values of `CompactOutside` at a
shape number `|Z|` to the power `CompactShape.elements`. A round of the one sum-check counts
the elements of its encoded message and a round of the main sum-check two. The bytes of the
commitments and of the opening are not counted: they are measurements. -/
theorem direct_close_compact_output_count {Z F : Type} [Fintype Z] [Fintype F]
    (shape : CompactShape) (hF : Fintype.card F = Fintype.card Z ^ 2) :
    Fintype.card (CompactOutside Z F shape) = Fintype.card Z ^ shape.elements :=
  CompactOutside.card shape hF

/-- DR-045, section 9: the three cases of the compact game at variant R's sizes, in elements of
`ℤ_q`. A run of one step: 479 and one commitment. A run before its first refresh with a shared
lane of `2^index` slots and `2^main` cells: `391 + 14 index + 4 main` and one commitment,
whatever the number of uncertified steps: 601 at `2^7` slots and `2^28` cells and 605 at `2^29`
cells. A run past its first refresh with `a` accumulators: `679 + 224 a` and two commitments,
903 with one accumulator and 1,127 with both. At 8 bytes an element: 3,832, 4,808, 4,840, 7,224
and 9,016 bytes. The shapes' sizes are a layout of the decision record; no setup of the game is
constructed with them. -/
theorem direct_close_compact_output_cases (index main a : ℕ) :
    (compactOneStep.elements = 479 ∧ compactOneStep.commitments = 1) ∧
      ((compactBeforeRefresh index main).elements = 391 + 14 * index + 4 * main ∧
        (compactBeforeRefresh index main).commitments = 1 ∧
        (compactBeforeRefresh 7 28).elements = 601 ∧
        (compactBeforeRefresh 7 29).elements = 605) ∧
      ((compactPastRefresh a).elements = 679 + 224 * a ∧
        (0 < a → (compactPastRefresh a).commitments = 2) ∧
        (compactPastRefresh 1).elements = 903 ∧ (compactPastRefresh 2).elements = 1127) ∧
      (compactOneStep.elements * 8 = 3832 ∧ (compactBeforeRefresh 7 28).elements * 8 = 4808 ∧
        (compactBeforeRefresh 7 29).elements * 8 = 4840 ∧
        (compactPastRefresh 1).elements * 8 = 7224 ∧
        (compactPastRefresh 2).elements * 8 = 9016) :=
  compactOutput_cases index main a

/-- DR-045, section 9: the parts of the count past the first refresh with both accumulators, in
bytes: 72 for the statement, 16 for the two depths, 3,328 for the shown parts of two instances
(`α`, `τ` and `η` of each), 4,224 for the one sum-check of 33 rounds, 448 for the named values
and 928 for the main sum-check, 9,016 together. -/
theorem direct_close_compact_output_breakdown :
    (1 + 2 * 4) * 8 = 72 ∧ 2 * 8 = 16 ∧ 2 * 208 * 8 = 3328 ∧ 2 * (33 * 8) * 8 = 4224 ∧
      2 * (12 + 8 * 2) * 8 = 448 ∧ 2 * (29 * 2) * 8 = 928 ∧
      72 + 16 + 3328 + 4224 + 448 + 928 = (compactPastRefresh 2).elements * 8 :=
  compactOutput_breakdown

end ProtogaLattice.Claims.TwoAccumulator
