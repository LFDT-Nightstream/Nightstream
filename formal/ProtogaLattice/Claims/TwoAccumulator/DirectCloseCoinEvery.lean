import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectClosePoseidonTermsSeeded
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHonestWithin
import ProtogaLattice.Proofs.Transcript.FiatShamir.PermutationBlocks

/-! # Two-slot IVC, variant R: the game of the direct close with drawn positions, for every prover -/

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

/-- DR-045, section 10: the v1 Poseidon2 is a permutation of the blocks of `ZMod q`.
`Poseidon2.Pinned.fieldPermutation` is a permutation of all blocks of twelve and four elements
of `ZMod q` at v1's `q`, and its forward map on every block is `Duplex.poseidonZ`, the
function that a circuit's rows and the direct close's setup are on. -/
theorem poseidon2_field_permutation (b : RoK.Block (ZMod Params.v1Modulus) 12 4) :
    Poseidon2.Pinned.fieldPermutation b = Duplex.poseidonZ Params.v1Modulus b :=
  Poseidon2.Pinned.fieldPermutation_apply b

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Fact (NonSquare q r)] [NeZero N] [Field E] [Algebra E K] [Fintype E] [DecidableEq E]
  [DecidableEq K] {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {Shown : Type}
  {Y α : Type} {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- DR-045, section 10: a prover with at most `n` restorations is one with exactly `n`. A
prover with its positions as data that restores at most `n` times on every path
(`Restorer.AtMost`) and asks at most `m` queries is, padded with restorations at a position
whose node is a result (`Restorer.padTo`), a prover with `n` restorations on every path and
at most `m` queries, and the two are one experiment: padding draws no coin and asks no
query. -/
theorem restorer_at_most_is_exact {T F β : Type} {g : Game β}
    {prover : Restorer T F g α} {m n : ℕ} (atMost : prover.AtMost n) (asks : prover.Asks m) :
    (prover.padTo n).Rounds n ∧ (prover.padTo n).Asks m ∧
      ∀ log, (prover.padTo n).erase log = prover.erase log :=
  Restorer.AtMost.padTo_exact atMost asks

/-- DR-045, section 10: every state-restoration prover of the game with drawn positions lifts
to a run with legal positions. Take any prover of `S.game`, the game whose first message
carries no list, with its positions as data (`Game.Restorer`), at most `m` queries and at most
`n` restorations. Nothing is asked of its positions. The lift of the prover padded to `n`
restorations, `S.lift (prover.padTo n)`, has `n` restorations and at most `m + 2 · (n + 1)`
queries; on every oracle it is a run of the game whose first message carries a list of queries
(`DirectCloseCoin.withLog`) with `LogLegal` positions; and on every oracle its result is an
accepted transcript with any property `W` of the prover's output, the two tables and the drawn
elements at least as often as the prover's.

The lift asks one forward query for each accumulator's root before it first names an opening
(`CompiledStep.touch`), which fixes the root, and records the queries asked so far for that
opening. What it does not keep: its queries are the prover's with the root queries inserted,
and its declared word is the one read from the list. -/
theorem direct_close_coin_lift (S : R.DirectCloseCoin Ds Shown O E)
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {m n : ℕ} (asks : prover.Asks m) (atMost : prover.AtMost n) :
    (S.lift (prover.padTo n)).Rounds n ∧ (S.lift (prover.padTo n)).Asks (m + 2 * (n + 1)) ∧
      ((S.lift (prover.padTo n)).erase []).QueryBound (m + 2 * (n + 1)) ∧
      ∀ O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp,
        Restores O' Prod.snd S.withLog.game S.LogLegal [] n []
            ((S.lift (prover.padTo n)).erase []) ∧
        ∀ W : α → R.CloseTranscript Ds E → SpotCoins Ds → Prop,
          Interaction.prob O' (prover.erase [])
              (fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins) ≤
            Interaction.prob O' ((S.lift (prover.padTo n)).erase [])
              fun _ y => ∃ T, y.2 = some (some T) ∧ W y.1 T.close T.coins :=
  S.lift_preserves_atMost har hary asks atMost

/-- DR-045, section 10: every state-restoration experiment is a prover with its positions as
data. An experiment that on the oracle `O'` is a run of the state-restoration experiment of a
game (`Interaction.Plays`) has a `Game.Restorer` with the same restorations, at most the same
queries, and the same probability on `O'` of every event of the queries, the output and the
game's result. -/
theorem state_restoration_run_has_positions {T F β : Type} {O' : T → F}
    {res : Y → Option β} {g : Game β} {I : Interaction T F Y}
    {st : Game (Option β)} (plays : Plays O' res I st) (n : ℕ) (log : Log β)
    (pending : Game.Pending g st n log) :
    ∃ prover : Restorer T F g Y, prover.Rounds n ∧
      (∀ m, I.QueryBound m → prover.Asks m) ∧
      ∀ Ev : List (T × F) → Y → Option β → Prop,
        Interaction.prob O' I (fun tr y => Ev tr y (res y)) =
          Interaction.prob O' (prover.erase log) fun tr y => Ev tr y.1 y.2 :=
  plays.exists_restorer n log pending

/-- DR-045, section 10: the game half on one permutation, for every prover. For a setup on the
permutation `σ` whose draws fit `ε`, and any state-restoration prover of the game without the
list with at most `n` restorations, the probability that the game accepts the prover with
valid certificates (`CoinCertified`) is at most `n · ε`, plus the probability of
`AnchoredExtractionFails` for its lift, plus the probability that the extractor succeeds on
the lift's queries (`CoinExtracted`). No permutation is sampled, and nothing bounds the middle
term here. The lift is of the prover padded to `n` restorations, and the extractor reads its
queries: the prover's with at most `2 · (n + 1)` root queries inserted. -/
theorem direct_close_coin_every_prover {lay : ∀ kind, R.Layout kind}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Equiv.Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (atMost : prover.AtMost n) :
    Interaction.prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε +
        Interaction.prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        Interaction.prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  DirectCloseCoin.every_prover_atMost bound S fits hval hlt har hary claimOf atMost

/-- DR-045, section 10: the prover's own event at a statement with no valid run of the
application, on one permutation. For a setup on the permutation `σ` whose draws fit `ε`, and
any state-restoration prover of the game without the list with at most `n` restorations, the
probability that the game accepts the prover with valid certificates for a claim of `k` steps
with no valid run of the application of `k − restCount X.cap base k` steps from `z_0` to `z_n`
(`CoinCertified` and `NoValidRun`, the negation of what `IsApplicationRun` supplies;
`paper/decisions/DR-046-application-free-refresh.md`) is at most `n · ε`, plus the probability of
`AnchoredExtractionFails` for its lift, plus the probability that the extractor returns a
collision of a fixed sponge on the lift's queries (`CoinCollisionExtracted`).

The event on the left is the prover's and reads no query. The two terms of the lift are not
bounded here: the first is the term of the extraction half, and the second is the probability
that an experiment of `m + 2 · (n + 1)` queries and the extractor produce a collision of a
fixed sponge, which no theorem bounds. -/
theorem direct_close_coin_every_prover_no_run {lay : ∀ kind, R.Layout kind}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Equiv.Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (atMost : prover.AtMost n) :
    Interaction.prob (answer σ) (prover.erase [])
        (fun _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε +
        Interaction.prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
        Interaction.prob (answer σ) ((S.lift (prover.padTo n)).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  DirectCloseCoin.every_prover_no_run_atMost bound S fits hval hlt har hary claimOf atMost

/-- DR-045, section 12: the prover's own event under the open proposition, over a sampled
seed and a bounded machine. For a family of instances that a seed keys, with each seed's setup
on the permutation `σ` and draws that fit `ε₀`, parameter words `base` and then the seed's
bytes, tree tags `certTags` and decider tags `spotTag` of those words, assume
`OpenSecurity.two_slot_direct_close_poseidon_terms_seeded` at the profile `attackCost` and at
`ε`. Then for every family of state-restoration provers that one machine within `attackCost`
computes from the seed and a tape (`Restorer.Computes`), with at most `n` restorations and `m`
queries, the mean over a uniform 32-byte seed and a uniform tape of the probability that the
seed's game accepts the prover with valid certificates for a claim of `k` steps with no valid
run of the application of `k − restCount X.cap base k` steps from `z_0` to `z_n` is at most
`n · ε₀ + ε n m`.

The bound is a mean over seeds, and not a bound at one seed. The proposition is an assumption
of the kind of collision resistance of the seeded Poseidon2 sponge with the heuristic step of
recursive composition, and no theorem proves it for an `ε` below 2. It holds at `ε = 2`
(`poseidon_terms_seeded_two`), where this bound says nothing. -/
theorem direct_close_coin_seeded_prover_open
    {X : List UInt8 → LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t}
    {R : ∀ seed, (X seed).VariantR K cp ν lam l₂ sp tq ρ}
    {Ds : List UInt8 → CircuitKind → SpotDecider (ZMod q) cp}
    {σ : Equiv.Perm (Block (ZMod q) rt cp)}
    {S : ∀ seed, (R seed).DirectCloseCoin (Ds seed) Shown σ E}
    {lay : ∀ seed kind, (R seed).Layout kind} {base : List ℕ}
    {certTags : List ℕ → CircuitKind → Fin 4 → Fin cp → ZMod q}
    {spotTag : List ℕ → CircuitKind → Fin cp → ZMod q} {bound : CircuitKind → ℕ}
    {wire : ∀ seed, Restorer.Wire (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (S seed).game α}
    {claimOf : ∀ seed, α → (R seed).DirectCloseIdealClaim (Ds seed)}
    {attackCost : MachineProfile} {ε₀ : ℝ} {ε : ℕ → ℕ → ℝ}
    (fits : ∀ seed, (S seed).Fits ε₀)
    (hval : ∀ seed kind, Function.Injective ((R seed).steps kind).val)
    (hlt : ∀ seed kind x, ((R seed).steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ seed kind, ((R seed).steps kind).acc.digest ≤ rt)
    (hary : ∀ seed kind, 0 < ((R seed).steps kind).acc.arity)
    (params : ∀ seed, (X seed).params = base ++ seed.map UInt8.toNat)
    (tags : ∀ seed kind,
      ((R seed).steps kind).fresh.leafRoot = certTags (X seed).params kind 0 ∧
      ((R seed).steps kind).fresh.nodeRoot = certTags (X seed).params kind 1 ∧
      ((R seed).steps kind).acc.leafRoot = certTags (X seed).params kind 2 ∧
      ((R seed).steps kind).acc.nodeRoot = certTags (X seed).params kind 3)
    (spot : ∀ seed kind, (Ds seed kind).tag = spotTag (X seed).params kind)
    (terms : two_slot_direct_close_poseidon_terms_seeded X R Ds S lay base certTags spotTag C₀
      ec bound wire claimOf attackCost ε)
    {tape : ℕ}
    {prover : ∀ seed, (Fin tape → Bool) →
      Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) (S seed).game α}
    {m n : ℕ} (computes : Restorer.Computes attackCost tape wire prover)
    (asks : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool), (prover (List.ofFn z) r).Asks m)
    (atMost : ∀ (z : Fin 32 → UInt8) (r : Fin tape → Bool),
      (prover (List.ofFn z) r).AtMost n) :
    seedMean tape (fun z r =>
        Interaction.prob (answer σ) ((prover (List.ofFn z) r).erase [])
          (fun _ y => (R (List.ofFn z)).CoinCertified (Ds (List.ofFn z)) bound Prod.snd
              (claimOf (List.ofFn z) ∘ Prod.fst) σ y ∧
            (R (List.ofFn z)).NoValidRun (claimOf (List.ofFn z) y.1).1.statement)) ≤
      n * ε₀ + ε n m :=
  DirectCloseCoin.seeded_no_run_of_terms fits hval hlt har hary params tags spot terms computes
    asks atMost

/-- DR-045, section 10: the same for every run of the state-restoration experiment. An
experiment of at most `m` queries that on `σ` is a run of the state-restoration experiment of
the game without the list (`Interaction.Plays` of `restore`) has an experiment `I'` of at most
`m + 2 · (n + 1)` queries that on `σ` is a run with `LogLegal` positions of the game with the
list, and the probability that the game accepts the first with valid certificates is at most
`n · ε` plus the probabilities of `AnchoredExtractionFails` and of `CoinExtracted` for `I'`. -/
theorem direct_close_coin_every_run {lay : ∀ kind, R.Layout kind}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Equiv.Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {m n : ℕ}
    (hI : I.QueryBound m) (plays : Plays (answer σ) res I (restore S.game n [])) :
    ∃ I' : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Y × Option (Option (R.CoinTranscript Ds E))),
      I'.QueryBound (m + 2 * (n + 1)) ∧
      Restores (answer σ) Prod.snd S.withLog.game S.LogLegal [] n [] I' ∧
      Interaction.prob (answer σ) I (fun _ y => R.CoinCertified Ds bound res claimOf σ y) ≤
        n * ε +
          Interaction.prob (answer σ) I'
            (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) +
          Interaction.prob (answer σ) I'
            (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  DirectCloseCoin.every_run_at bound S fits hval hlt har hary res claimOf hI plays

/-- DR-045, section 10: the composed bound over a uniform permutation, for the lift of any
prover. For one setup's data whose register binds on every permutation (`BindsOn`) and whose
draws fit `ε`, and any state-restoration prover of the game without the list with at most `m`
queries and at most `n` restorations, the lift of the prover padded to `n` restorations has
`CoinExtractionFails` with probability at most `n · ε` plus `coinError` at `m + 2 · (n + 1)`
queries and the ideal verifier's.

No hypothesis restricts the prover's positions. The event is the lift's: the extractor reads
the prover's queries with the root queries inserted. The register is idealised: no setup with
an accumulator is exhibited whose register binds on every permutation. -/
theorem direct_close_coin_composed_knowledge_every {lay : ∀ kind, R.Layout kind}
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
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε : ℝ}
    (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Equiv.Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Equiv.Perm (Block (ZMod q) rt cp) => answer σ)
        ((S.lift (prover.padTo n)).erase [])
        (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + coinError R.steps rt roots err bound
        (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) :=
  coin_composed_knowledge_atMost sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har
    haa hr hw hmid hary hval hlt bound S binds fits claimOf asks atMost

/-- DR-045, section 10: the same for the prover itself. The probability, over a uniform
permutation and the coins, that the game accepts the prover with valid certificates
(`CoinCertified`) is at most `n · ε`, plus `coinError` at `m + 2 · (n + 1)` queries and the
ideal verifier's, plus the probability that the extractor succeeds on the queries of the lift
(`CoinExtracted`). The parts of `CoinExtractionFails` that read no query pass from the prover
to its lift; the part that reads the queries does not, so the extractor is the lift's. -/
theorem direct_close_coin_certified_knowledge_every {lay : ∀ kind, R.Layout kind}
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
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε : ℝ}
    (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Equiv.Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Equiv.Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Equiv.Perm (Block (ZMod q) rt cp) => answer σ)
          ((S.lift (prover.padTo n)).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) :=
  coin_certified_knowledge_atMost sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har
    haa hr hw hmid hary hval hlt bound S binds fits claimOf asks atMost

/-- DR-045, section 10: the same with Akita's openings, in three terms. Under
`LiftedOpeningKnowledge` for the game without the list and the event `CoinExtractionFails`,
with the error `εAkita`, each prover with Akita's openings has the event with probability at
most `n · ε + coinError + εAkita`, with `coinError` at `m + 2 · (n + 1)` queries and the ideal
verifier's. The hypothesis on Akita is not proved. It asks for a state-restoration prover of
the game without the list, with no condition on its positions, and compares the real prover
with the event of that prover's lift. -/
theorem direct_close_coin_composed_knowledge_real_every {lay : ∀ kind, R.Layout kind}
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
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε : ℝ}
    (S : R.DirectCloseCoin Ds Shown O E)
    (binds : ∀ σ : Equiv.Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {Real : Type} (winsOf : Real → ℝ) (εAkita : ℝ)
    (akita : LiftedOpeningKnowledge S winsOf
      (R.CoinExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) m n εAkita)
    (real : Real) :
    winsOf real ≤ n * ε + coinError R.steps rt roots err bound
      (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) + εAkita :=
  coin_composed_knowledge_real_every sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har
    haa hr hw hmid hary hval hlt bound S binds fits claimOf winsOf εAkita akita real

/-- DR-045, section 10: the honest run with its restorations counted. For a setup whose
encodings lose nothing and whose shared sum-check has at most `rounds` rounds at every view, a
first message whose accumulators' roots are fixed on the queries `ts`, and a prover that at
each draw of the positions and each consistency point has a main message that clears the
batch with true bundled claims and a property `Good`: some experiment of `ts.length` queries
is a run with `LogLegal` positions of the game with the list, with `rounds + wVars + 10`
restorations, and with probability one its result is an accepted transcript with `Good`. The
count is the draws of the game on its longest path. -/
theorem direct_close_coin_honest_run_within {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
    (S : R.DirectCloseCoin Ds Shown O E Paths)
    (lossless : S.Lossless) {rounds : ℕ} (short : ∀ V, (S.batch V).n ≤ rounds)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp)
    (ts : List (PermQuery (Block (ZMod q) rt cp))) (f : S.First)
    (fixed : ∀ kind a, (S.opening f).first kind = some a →
      (R.steps kind).RootFixed (ts.map fun t => (t, O' t)) a.1.root)
    (Good : R.CoinTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      S.Clears (R.placesAt Ds x.lists) f point m batch ∧
        Bundled (S.transcript f point m batch) ∧
        Good ⟨S.transcript f point m batch, x,
          wordUnder (S.opening f) (ts.map fun t => (t, O' t))⟩) :
    ∃ I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Option (Option (R.CoinTranscript Ds E))),
      Restores O' id S.withLog.game S.LogLegal [] (rounds + S.wVars + 10) [] I ∧
        I.QueryBound ts.length ∧
        Interaction.prob O' I (fun _ res => ∃ b, res = some b ∧ ∃ T, b = some T ∧ Good T) = 1 :=
  S.honest_run_within lossless short O' ts f fixed Good honest

end ProtogaLattice.Claims.TwoAccumulator
