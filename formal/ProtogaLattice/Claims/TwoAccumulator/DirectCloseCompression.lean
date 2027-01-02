import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCompression
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseOutput

/-! # Two-slot IVC, variant R: the compression game of the direct close -/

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
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K]

omit [DecidableEq K] in
/-- DR-045, section 3: the reduction of the game to the clear final verifier, check by check.
For a transcript of the game on the permutation `O`, five facts about its two tables give
`DirectCloseAccepts` on `O` for the clear claim that the tables hold.

* `LaneChecked`: `1 ≤ n < q`, the last public input's output half, the depth caps, the openings
  of the pending and accumulator digests, every uncertified step's circuit, and at most `cap`
  pending steps a kind. The closing lane checks none of the step circuits, the output half, the
  step count or the caps: the lanes of the uncertified steps and the public statement do.
* `PathsOpen`: each path has the tree's height, opens the opened symbol under the accumulator's
  root on `O`, and runs to its position. The positions are `spotPlaces`: the spot-check
  decider's own draw from the accumulator and its message on `O`, so no claim about the
  positions is left.
* `JointClaimed`: the message is the systematic message of the coefficients, its codeword has
  the claimed evaluation, and it has the opened symbols at the opened positions.
* `Bundled`: the accumulator's bundled-system claim holds of the message. -/
theorem direct_close_compression_reduction {g : K}
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {T : R.CloseTranscript Ds E}
    (lanes : LaneChecked T) (paths : PathsOpen O T) (bundled : Bundled T)
    (joint : JointClaimed g O T) : R.DirectCloseAccepts Ds O T.claim :=
  directCloseAccepts_of_checks lanes paths bundled joint

variable [Field E] [Algebra E K] [Fintype E] [DecidableEq E]
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}

/-- DR-045, section 4: knowledge of the compression game of the direct close with ideal
openings. The game is `DirectCloseCompression.game` on the permutation `O`: the prover names
the statement and the first table, the verifier draws the consistency point, the prover names
the main table, the verifier draws the batching challenge, and then each accumulator's bundled
sum-check and DR-034's direct game run on the two tables. For a setup whose draws fit with
error at most `ε`, a prover with `Q` queries in the state-restoration experiment makes the
verifier accept two tables whose clear claim the clear final verifier `DirectCloseAccepts`
rejects on `O` with probability at most `Q · ε`. The extractor reads the two tables and does
not rewind.

The opened positions are the spot-check decider's on `O`, so the bound of the spot check for
the clear verifier applies to the clear claim unchanged, and this theorem adds no term for
them. The setup's fields are hypotheses: the register's binding to the two tables (`binds`),
the bundled sum-check's true rounds, and the code's evaluation form. No setup is constructed
for the deployed layout. -/
theorem direct_close_compression_knowledge_ideal (S : R.DirectCloseCompression Ds O E) {ε : ℝ}
    (fits : S.Fits ε) (st : Strategy (Option (Option (R.CloseTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseAccepts Ds O T.claim) ≤ Q * ε :=
  S.sound fits st Q

/-- DR-045, section 4: knowledge of the compression game with Akita's openings. The hypothesis
`akita` is DR-028's opening knowledge (section 7) stated for this game: for every prover `real`
with Akita's openings, whose probability of the event is `winsOf real`, there is a prover of
the game with ideal openings and the same `Q` queries whose probability of the event is at most
`εAkita` lower. The event is `CloseForged`: the verifier accepts a statement that has no clear
claim accepted on `O`. Under it each prover wins with probability at most `Q · ε + εAkita`.

`εAkita` has no number in Lean. It is the error of Akita's knowledge soundness, whose extractor
rewinds the prover in the classical random-oracle model (ePrint 2026/1983, Theorem 3.10), so it
is a term of its own and not a share of the permutations that the bounds of variant R count.
The hypothesis also carries the step from the game's positions, drawn from the message, to the
deployed ones, drawn from the commitment of the first table. -/
theorem direct_close_compression_knowledge (S : R.DirectCloseCompression Ds O E) {ε : ℝ}
    (fits : S.Fits ε) {Real : Type} (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf (CloseForged O) Q εAkita) (real : Real) :
    winsOf real ≤ Q * ε + εAkita :=
  S.real_sound fits winsOf Q εAkita akita real

/-- DR-045, section 5: composition of the game with a bound for the clear verifier, with ideal
openings. `Fails` is any property of a clear claim, such as that an extractor returns no valid
run from it. The verifier of the game accepts two tables whose clear claim fails with
probability at most `Q · ε` more than the probability that the clear final verifier accepts
that claim on `O` and it fails. Both probabilities are of the game's experiment on the one
permutation `O`. -/
theorem direct_close_compression_composed (S : R.DirectCloseCompression Ds O E) {ε : ℝ}
    (fits : S.Fits ε) (Fails : R.DirectCloseClaim Ds → Prop)
    (st : Strategy (Option (Option (R.CloseTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q []) (DirectCloseCompression.AcceptsFailing Fails) ≤
      Q * ε + prob st (restore S.game Q [])
        (DirectCloseCompression.ClearAcceptsFailing O Fails) :=
  S.composed fits Fails st Q

/-- DR-045, section 5: composition with Akita's openings, in three terms. Under opening
knowledge for the game and the event `AcceptsFailing Fails` with the error `εAkita`, and a
bound `δ`, for every strategy, on the probability that the clear verifier accepts on `O` a
failing clear claim of the game's tables, each prover with Akita's openings makes the verifier
accept a failing claim with probability at most `Q · ε + δ + εAkita`.

`δ` is a hypothesis here. The theorem of the ideal direct close bounds a share of the
permutations for an adversary that queries the permutation, and no theorem turns it into this
`δ`: the game's experiment has the permutation fixed and no account of the prover's queries
to it. -/
theorem direct_close_compression_composed_real (S : R.DirectCloseCompression Ds O E)
    {ε δ : ℝ} (fits : S.Fits ε) (Fails : R.DirectCloseClaim Ds → Prop) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf (DirectCloseCompression.AcceptsFailing Fails) Q
      εAkita)
    (clear : ∀ st, prob st (restore S.game Q [])
      (DirectCloseCompression.ClearAcceptsFailing O Fails) ≤ δ)
    (real : Real) : winsOf real ≤ Q * ε + δ + εAkita :=
  S.composed_real fits Fails winsOf Q εAkita akita clear real

omit [DecidableEq K] in
/-- DR-045, section 4: completeness of the game at the level of the claims. For a clear claim
with a proof that the clear final verifier accepts on `O`, and coefficients of which each
accumulator's message is the systematic message, the honest transcript at every consistency
point and batching challenge holds that claim, has the five parts that the argument shows, and
neither challenge has a bad value.

It is not a statement that the game accepts the honest prover: DR-034's direct game has no
completeness theorem, and none is proved for the bundled sum-check. -/
theorem direct_close_compression_complete (S : R.DirectCloseCompression Ds O E)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    (accepts : R.DirectCloseAccepts Ds O ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind)) (point : Fin ℓz → E) (batch : E) :
    (honest O p coeffs steps z0 zn point batch).claim = ⟨steps, z0, zn, some p⟩ ∧
      (LaneChecked (honest O p coeffs steps z0 zn point batch) ∧
        PathsOpen O (honest O p coeffs steps z0 zn point batch) ∧
        Bundled (honest O p coeffs steps z0 zn point batch) ∧
        JointClaimed S.generator O (honest O p coeffs steps z0 zn point batch) ∧
        JointAccepted S.generator O (honest O p coeffs steps z0 zn point batch)) ∧
      S.pointBad (honestOpening p coeffs steps z0 zn) = ∅ ∧
      S.batchBad (honestOpening p coeffs steps z0 zn) point (honestBody O p) = ∅ :=
  S.honest_complete accepts systematic point batch

/-- DR-045, section 7: a run with no hash accumulator, which every run of at most 65 steps is.
The argument on its two tables is DR-034's direct game `DirectFresh.jointGame` on the register
and the packed table, with no sum-check before it, and neither the consistency point nor the
batching challenge has a bad value. So the game has the form of the live benchmark's game:
one table and the direct game. It is not that game: the register here is variant R's step lane
and closing lane, and the benchmark's is the six lanes of the single-lane scheme. -/
theorem direct_close_compression_no_accumulator (S : R.DirectCloseCompression Ds O E)
    (T : R.CloseTranscript Ds E) (absent : ∀ kind, T.opening.first kind = none) :
    S.argument T =
        jointGame (S.batches (T.view O) (DirectCloseCompression.bundles ([], 0) ([], 0)))
          S.owner (S.weights (T.view O) (DirectCloseCompression.bundles ([], 0) ([], 0)))
          (S.table T.opening T.body) S.wVars ∧
      S.pointBad T.opening = ∅ ∧ S.batchBad T.opening T.point T.body = ∅ :=
  S.no_accumulator T absent

/-- DR-045, section 6: the count of the final output outside the commitments and the opening.
The output is `CloseOutput`: the part `CloseOutside`, the tables' commitments and one Akita
opening. With an opening field of `|Z|^2` elements and an accumulator field of `|Z|^4`, the
values of `CloseOutside` at a shape number `|Z|` to the power `CloseShape.elements`. The count
is of the game as it sends its messages, every round polynomial with all its coefficients. The
bytes of the commitments and of the opening are not counted: they are measurements. -/
theorem direct_close_compression_output_count {Z F L : Type} [Fintype Z] [Fintype F]
    [Fintype L] (shape : CloseShape) (hF : Fintype.card F = Fintype.card Z ^ 2)
    (hL : Fintype.card L = Fintype.card Z ^ 4) :
    Fintype.card (CloseOutside Z F L shape) = Fintype.card Z ^ shape.elements :=
  CloseOutside.card shape hF hL

/-- DR-045, section 6: the three cases at variant R's sizes. A run of one step: 985 elements
and one commitment. A run before its first refresh with `m` uncertified steps:
`1013 + 8 m` elements and one commitment, 1,533 at 65. A run past its first refresh with `a`
accumulators and `m` uncertified steps: `1019 + 1224 a + 8 m` elements and two commitments,
4,499 with both accumulators and 129 steps. At 8 bytes an element: 7,880, 12,264 and 35,992
bytes. The shapes' sizes are stated in `oneStep`, `beforeRefresh` and `pastRefresh`; they are a
layout of this record and no setup of the game is constructed with them. -/
theorem direct_close_compression_output_cases (a m : ℕ) :
    (oneStep.elements = 985 ∧ oneStep.commitments = 1) ∧
      ((beforeRefresh m).elements = 1013 + 8 * m ∧ (beforeRefresh m).commitments = 1 ∧
        (beforeRefresh 65).elements = 1533) ∧
      ((pastRefresh a m).elements = 1019 + 1224 * a + 8 * m ∧
        (0 < a → (pastRefresh a m).commitments = 2) ∧ (pastRefresh 2 129).elements = 4499) ∧
      (oneStep.elements * 8 = 7880 ∧ (beforeRefresh 65).elements * 8 = 12264 ∧
        (pastRefresh 2 129).elements * 8 = 35992) :=
  closeOutput_cases a m

end ProtogaLattice.Claims.TwoAccumulator
