import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed

/-! # Two-slot IVC, variant R: the compact game of the direct close with drawn positions -/

namespace ProtogaLattice.Claims.TwoAccumulator

open Finset ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.RoK.PermQuery

section Count

variable {F K : Type} [Field F] [Field K] [Algebra F K] [Fintype F] [DecidableEq K]
  {c m κ k ν lam l₂ s t ρ : ℕ} {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ}
  {D : SpotDecider F c}

/-- DR-045, section 10: the spot check at drawn positions is a count for one word. For two
words farther apart than the step's radius, the draws of `queries` field elements at whose every
named position the two agree have density at most `spotShare`,
`((2^ν − e − 1)/2^ν)^queries (1 + 2^ν/|F|)^queries` at the radius `e`, among all draws. The
second factor is the bias of a position read off a field element. No permutation, no sponge and
no query is in the statement: the word is fixed before the draw. -/
theorem direct_close_coin_spot_count (hval : Function.Injective Z.val)
    (hlt : ∀ x, Z.val x < Fintype.card F) (u v : (Fin ν → Bool) → K) :
    (#(Z.coinBad D u v) : ℝ) / Fintype.card (Fin D.queries → F) ≤ Z.spotShare D :=
  coinBad_density_le hval hlt u v

end Count

section Near

variable {F K : Type} [Field F] [Field K] [Algebra F K] [DecidableEq F] [Fintype F]
  [DecidableEq K] {r c m κ k ν lam l₂ s t ρ : ℕ} {Z : CompiledStep F K c m κ k ν lam l₂ s t ρ}
  {D : SpotDecider F c} {σ : Equiv.Perm (Block F r c)} {roots : Finset (Fin c → F)}

/-- DR-045, section 10: an accepted opening at drawn positions that is spot-checked against the
word under a fixed root is near its accumulator. On a trace of the permutation that holds the
checks' calls and has no escape of the accumulators' tree, if the decider's checks hold at the
positions of a list and the opening is spot-checked against the word under a root that is fixed
on a prefix of the prover's trace (`SpotAnchored`), then the accumulator's claim holds of the
message's codeword, and that codeword is within the radius of the word read under the root from
the whole trace. This is `near_of_spotDecideM` with no sponge for the positions. -/
theorem direct_close_coin_near (hal : Z.acc.leafRoot ∈ roots) (han : Z.acc.nodeRoot ∈ roots)
    (had : 0 < Z.acc.digest) (har : Z.acc.digest ≤ r) (haa : Z.acc.arity * Z.acc.digest ≤ r)
    {tr tr' : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr ++ tr', e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (Z.coinEsc roots) [] (tr ++ tr'))
    {a : AccInstance Z.acc.Digest K m κ ν} {W : Z.SpotOpening D} {l : List F}
    (hrun : (Z.coinDecideM D a W l).run σ = true)
    (hin : ∀ p ∈ (Z.coinDecideM D a W l).trace σ,
      ((Sum.inl p.1, p.2) : PermQuery (Block F r c) × Block F r c) ∈ tr ++ tr')
    (anchored : Z.SpotAnchored D tr a W.msg l) :
    a.claim.Holds Z.step.code Z.step.system (Z.step.code.encode W.msg) ∧
      hammingDist (Z.readAcc (tr ++ tr') a.root) (Z.step.code.encode W.msg) ≤
        Z.step.radius :=
  near_of_coinDecideM hal han had har haa htr hE hrun hin anchored

end Near

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Fact (NonSquare q r)] [NeZero N] [Field E] [Algebra E K] [Fintype E] [DecidableEq E]
  [DecidableEq K] {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {Shown : Type}

omit [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [DecidableEq K] in
/-- DR-045, section 10: the reduction of the game with drawn positions, check by check. For two
tables on `O` and a list of field elements a kind, the lanes' checks, each accumulator's paths
at the positions that the lists name, each bundled claim and the claim on each accumulator's two
tables at those positions give the relaxed predicate `DirectCloseRelaxed` on `O` at the lists
for the clear claim of the two tables. The relaxed predicate is every check of the clear final
verifier that reads no sponge, with the decider's checks at the given positions. It is not
`DirectCloseAccepts`, whose decider takes its positions from a sponge over the accumulated
message, which a verifier that holds no cell of the first table cannot run. -/
theorem direct_close_coin_reduction {g : K} {l : CircuitKind → List (ZMod q)}
    {T : R.CloseTranscript Ds E} (lanes : LaneChecked T)
    (paths : PathsOpenAt O (R.placesAt Ds l) T) (bundled : Bundled T)
    (joint : JointClaimedAt g (R.placesAt Ds l) T) : R.DirectCloseRelaxed Ds O l T.claim :=
  directCloseRelaxed_of_checks lanes paths bundled joint

/-- DR-045, section 10: knowledge of the compact game with drawn positions, with ideal openings.
The game is `DirectCloseCoin.game` on `O`: the prover names a first message, which declares a
word under each accumulator's root; the verifier draws one field element a position and kind,
and the consistency point; the prover names a main message with the paths and the symbols at
the drawn positions; the verifier draws the batching and the mixing challenge; and the compact
game's argument runs at the drawn positions. The verifier's view holds no cell of a table. For
a setup whose draws fit with error at most `ε`, the positions' draw among them, and values that
are distinct and below `q`, a prover with `Q` queries in the state-restoration experiment makes
the verifier accept a transcript that lacks the relaxed predicate at its drawn elements, or
whose far message agrees with the declared word at every drawn position, with probability at
most `Q · ε`.

The setup's fields are hypotheses: the register's binding at every choice of positions
(`binds`), the declared word, the batch and the form of each bundled sum. A setup is
constructed for a run with no hash accumulator, on every function
(`Claims/TwoAccumulator/DirectCloseSetup.lean`), and for a run past its first refresh, on
Poseidon2 (`Claims/TwoAccumulator/DirectCloseAccSetup.lean`). In this game nothing ties the
declared word to the root: `direct_close_coin_restores_anchored` is the statement for the game
whose first message carries a list of queries from which the word is read. -/
theorem direct_close_coin_knowledge_ideal (S : R.DirectCloseCoin Ds Shown O E) {ε : ℝ}
    (fits : S.Fits ε) (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) ≤ Q * ε :=
  S.sound fits hval hlt st Q

/-- DR-045, section 10: knowledge of the game with drawn positions with Akita's openings. Under
DR-028's opening knowledge for this game and the event that an accepted transcript lacks what
the game shows, with the error `εAkita`, each prover with Akita's openings has that event with
probability at most `Q · ε + εAkita`. `εAkita` has no number in Lean. -/
theorem direct_close_coin_knowledge (S : R.DirectCloseCoin Ds Shown O E) {ε : ℝ}
    (fits : S.Fits ε) (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf
      (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
        R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  S.real_sound fits hval hlt winsOf Q εAkita akita real

/-- DR-045, section 10: completeness of the game with drawn positions at the level of the
claims. For a clear claim with the relaxed predicate at the drawn elements, coefficients of
which each accumulator's message is the systematic message, messages of the setup that hold the
honest two tables at the drawn positions, and a first message that declares each accumulator's
codeword: the transcript holds that claim and has the parts that the argument shows, and
neither the positions' draw, the consistency point, the batching challenge nor the mixing
challenge has a bad value.

It is not a statement that the game accepts the honest prover: no completeness theorem is
proved for the one sum-check or the scalar main sum-check. -/
theorem direct_close_coin_complete {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
    (S : R.DirectCloseCoin Ds Shown O E Paths)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    {coeffs : CircuitKind → Fin (2 ^ ℓz) → K} {steps : ℕ} {z0 zn : R.types.State}
    {x : SpotCoins Ds} (relaxed : R.DirectCloseRelaxed Ds O x.lists ⟨steps, z0, zn, some p⟩)
    (systematic : ∀ kind a W, p.close.acc kind = some (a, W) →
      W.msg = sysMessage S.generator (coeffs kind))
    {f : S.First} {m : S.Main} (first : S.opening f = honestOpening p coeffs steps z0 zn)
    (main : S.body f m = honestCoinBody p (R.placesAt Ds x.lists))
    (declared : ∀ kind a W, p.close.acc kind = some (a, W) →
      S.word f kind = (R.steps kind).step.code.encode W.msg)
    (point : Fin ℓz → E) (batch : E) :
    (S.transcript f point m batch).claim = ⟨steps, z0, zn, some p⟩ ∧
      (LaneChecked (S.transcript f point m batch) ∧
        PathsOpenAt O (R.placesAt Ds x.lists) (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) ∧
        JointClaimedAt S.generator (R.placesAt Ds x.lists) (S.transcript f point m batch) ∧
        JointAcceptedAt S.generator (R.placesAt Ds x.lists) (S.transcript f point m batch)) ∧
      S.spotExceptions f = ∅ ∧
      pointExceptions (E := E) S.generator (S.opening f) = ∅ ∧
      batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point (S.body f m) = ∅ ∧
      S.toCompact.mixBad (S.transcript f point m batch) = ∅ :=
  S.honest_complete relaxed systematic first main declared point batch

section Composed

variable {Y : Type} {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- DR-045, section 10: the game with drawn positions and the ideal direct close in one
experiment, over a uniform permutation and the verifier's coins. For a setup of the game on each
permutation whose draws fit `ε`, an experiment of at most `n` permutation queries that is a run
with legal positions of the state-restoration experiment of the game whose first message
carries a list of queries (`DirectCloseCoin.withLog`) has `CoinExtractionFails` with
probability at most `queries · ε` plus `coinError` at `n` queries and the ideal verifier's.

The terms: `ε` bounds each draw of the game, the positions' among them, so the count for one
word is paid once for each restoration; `coinError` is each kind's step error once and the
escapes of the trees, with no term of a squeeze.

The event: the experiment ends with an accepted transcript, the prover's exported certificates
for its clear claim are within the bound, verify on the permutation and open the export
digests, and the extractor returns neither a valid run nor a collision of a fixed sponge. The
event does not mention the declared word. It is not a bound on accepting a false statement.

What `runs` restricts: each first message that the experiment names carries a list of queries
that the experiment has asked, on which each accumulator's root is fixed (`RootFixed`), and
the declared word is the one read from that list (the committed oracle read from the query
table, ePrint 2016/116). An experiment that sends a root that none of its queries fixes is not
covered. The permutation is uniform (the ideal-permutation model, ePrint 2025/536), the setup
is one for every permutation, and no statement here is about the coins' Fiat-Shamir
compilation. -/
theorem direct_close_coin_composed_knowledge {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {n : ℕ} {ε : ℝ}
    (S : ∀ σ : Equiv.Perm (Block (ZMod q) rt cp), R.DirectCloseCoin Ds Shown σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) (queries : ℕ)
    (runs : ∀ σ, Restores (answer σ) res (S σ).withLog.game (S σ).LogLegal [] queries [] I) :
    share (fun σ : Equiv.Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.CoinExtractionFails lay C₀ ec bound res claimOf) ≤
      queries * ε +
        coinError R.steps rt roots err bound (n + coinCloseCalls R.steps Ds rt bound) :=
  coin_composed_knowledge sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr hw
    hmid hval hlt bound S fits res claimOf I hI queries runs

/-- DR-045, section 10: the same with Akita's openings, in three terms. Under
`OracleRestoreKnowledge` for the games with the list, the legality `LogLegal` and the event
`CoinExtractionFails`, with the error `εAkita`, each prover with Akita's openings has the event
with probability at most `queries · ε + coinError + εAkita`. The hypothesis on Akita is not
proved: it asks for an experiment with ideal openings whose every first message carries a list
of queries it has asked, on which each accumulator's root is fixed (`RootFixed`). Whoever
discharges it must supply such an experiment. -/
theorem direct_close_coin_composed_knowledge_real {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {n : ℕ} {ε : ℝ}
    (S : ∀ σ : Equiv.Perm (Block (ZMod q) rt cp), R.DirectCloseCoin Ds Shown σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (queries : ℕ)
    {Real : Type} (winsOf : Real → ℝ) (εAkita : ℝ)
    (akita : OracleRestoreKnowledge (fun σ : Equiv.Perm (Block (ZMod q) rt cp) => answer σ) res
      (fun σ => (S σ).withLog.game) (fun σ => (S σ).LogLegal) winsOf
      (R.CoinExtractionFails lay C₀ ec bound res claimOf) n queries εAkita)
    (real : Real) :
    winsOf real ≤ queries * ε +
      coinError R.steps rt roots err bound (n + coinCloseCalls R.steps Ds rt bound) + εAkita :=
  coin_composed_knowledge_real sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr
    hw hmid hval hlt bound S fits res claimOf queries winsOf εAkita akita real

/-- DR-045, section 10: on any one permutation, a run of the game with the list ends in a
transcript that is sound, spot-checked and anchored, but for `queries · ε`. Let the experiment
be a run, on the oracle `O'`, of the state-restoration experiment of the game whose first
message carries a list of queries, with `queries` restorations and with named positions that
are `LogLegal` at the queries asked before them. With probability at most `queries · ε` over
the coins, its result is an accepted transcript that lacks the relaxed predicate at its drawn
elements, or `SpotChecked`, or `WordAnchored` on the run's queries.

No permutation is sampled: `O'` is any function, the fixed Poseidon2 permutation with its
inverse among them. `LogLegal` restricts the experiment: each first message it names carries a
list of queries it has asked, on which each accumulator's root is fixed (`RootFixed`). -/
theorem direct_close_coin_restores_anchored (setup : R.DirectCloseCoin Ds Shown O E) {ε : ℝ}
    (fits : setup.Fits ε) (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res setup.withLog.game setup.LogLegal [] queries [] I) :
    Interaction.prob O' I (fun tr y => ¬ ∀ b, res y = some b →
        (∀ T, b = some T →
          R.DirectCloseRelaxed Ds O T.coins.lists T.close.claim ∧ SpotChecked T) ∧
        ∀ T, b = some T → WordAnchored tr T) ≤ queries * ε :=
  setup.restores_anchored fits hval hlt res run

omit [Field E] [Algebra E K] [Fintype E] [DecidableEq E] in
/-- DR-045, section 10: the extraction half, over a uniform permutation, with no setup and no
game. Every experiment of at most `n` permutation queries has `AnchoredExtractionFails` with
probability at most `coinError` at `n` queries and the ideal verifier's, over the permutation
and the coins.

`AnchoredExtractionFails` is `CoinExtractionFails` together with what a run shows: an accepted
transcript has the relaxed predicate on the permutation, is spot-checked against its declared
word, and its declared word is the word under each accumulator's root on the experiment's
queries. The experiment need not be a run of a game. The permutation is uniform and queried
forwards and backwards (the ideal-permutation model, ePrint 2025/536): the same statement on
one fixed permutation is not proved, and it does not hold for every experiment there. -/
theorem direct_close_coin_anchored_extraction {lay : ∀ kind, R.Layout kind}
    (sound : ∀ kind, R.StepSound kind (lay kind) fun _ _ => True)
    (ranged : ∀ kind, R.StepRanged kind (lay kind)) (hsys : X.Compiles R.steps)
    (hcap : X.cap < q) (hq : q ≤ 2 ^ 64) {err : CircuitKind → ℕ → ℝ}
    (hstep : ∀ kind, (R.steps kind).SoundWithin C₀ ec rt (err kind))
    (hfl : ∀ kind, (R.steps kind).fresh.leafRoot ∈ roots)
    (hfn : ∀ kind, (R.steps kind).fresh.nodeRoot ∈ roots)
    (hal : ∀ kind, (R.steps kind).acc.leafRoot ∈ roots)
    (han : ∀ kind, (R.steps kind).acc.nodeRoot ∈ roots)
    (hfr : ∀ kind, (R.steps kind).fresh.digest ≤ rt)
    (had : ∀ kind, 0 < (R.steps kind).acc.digest) (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (haa : ∀ kind, (R.steps kind).acc.arity * (R.steps kind).acc.digest ≤ rt) (hr : 0 < rt)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (bound : CircuitKind → ℕ) {n : ℕ}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) :
    share (fun σ : Equiv.Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.AnchoredExtractionFails lay C₀ ec bound res claimOf) ≤
      coinError R.steps rt roots err bound (n + coinCloseCalls R.steps Ds rt bound) :=
  anchored_extraction_knowledge sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa
    hr hw hmid bound res claimOf I hI

end Composed

end ProtogaLattice.Claims.TwoAccumulator
