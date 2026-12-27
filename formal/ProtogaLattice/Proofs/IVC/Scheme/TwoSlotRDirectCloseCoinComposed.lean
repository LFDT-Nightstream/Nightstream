import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLogged
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseComposed
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseCoin

/-!
# The game with drawn positions and the ideal extractor in one experiment

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 10.

The game of `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin` ends in the relaxed predicate at the
drawn elements and in `SpotChecked` against the word that the first message declares. In the
game of `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLogged` the first message carries a list of
queries and the declared word is the one read from it, so a run with legal positions ends in
a transcript whose word is the word under each root. Here the ideal direct close at given
positions (`Proofs.IVC.Scheme.DirectCloseCoin`) extracts from such a transcript.

* `DirectCloseCoinIdealClaim`, `DirectCloseCoinIdealAccepts`,
  `directCloseCoinIdealAccepts_iff`: **the ideal final verifier at given positions**, which is
  the relaxed predicate with the exported certificates.
* `coinClose_knowledgeSound_trace`: its knowledge soundness at variant R.
* `coinsOf`, `coinClaimOf`, `CoinExtractionFails`: **the event.** It does not mention the
  declared word.
* `AnchoredExtractionFails`: the event together with what a run shows: the relaxed predicate,
  `SpotChecked` and `WordAnchored`.
* `anchored_extraction_share_le`: **the extraction half.** Over a uniform permutation, with no
  setup and no game, any experiment has `AnchoredExtractionFails` with probability at most
  `δ`.
* `anchored_extraction_knowledge`: the same with `δ` the `coinError` of
  `coinClose_knowledgeSound_trace`.
* `DirectCloseCoin.extraction_at`: **the game half, on one permutation.** A run with legal
  positions has `CoinExtractionFails` with probability at most `queries · ε` plus that of
  `AnchoredExtractionFails`.
* `DirectCloseCoin.composed_extraction`: the two together, `queries · ε + δ`.
* `coin_composed_knowledge`, `coin_composed_knowledge_real`: with `δ` the `coinError` of
  `coinClose_knowledgeSound_trace`, and under `OracleRestoreKnowledge`.

Scope of the event. As `ExtractionFails`, it covers an experiment whose output carries valid
certificates. It asks nothing of the declared word. The word is anchored by the run instead:
the theorems take a run with legal positions (`Interaction.Restores` with
`DirectCloseCoin.LogLegal`), in which each first message carries a list of queries that the
experiment has asked and on which each accumulator's root is fixed (`RootFixed`), and the
declared word is the one read from that list. An experiment that sends a root that none of
its queries fixes is not such a run. `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery` removes
the restriction: it takes any state-restoration prover of the game without the list, lifts it
to such a run (`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLift`), and states the bounds of this
file for the lift, at `2 · (restorations + 1)` more queries. The event is not a bound on
accepting a false statement.

The register is idealised. The composed theorems take a setup for every permutation, and a
setup's `binds` gives openings of a tree on that permutation. The extraction half is over a
uniform permutation (the ideal-permutation model, ePrint 2025/536). The game half samples
nothing: `DirectCloseCoin.restores_anchored` and `restores_le_add` are for a setup on any
function, the fixed Poseidon2 among them, and any oracle for the experiment's queries, and
`extraction_at` is their case at a permutation `σ`. Replacing the uniform permutation by
Poseidon2 in the extraction half is not proved, and for a fixed permutation it does not hold
for every experiment: an experiment can have a collision of that permutation built in.

The runs covered are not an empty class on one oracle: `DirectCloseCoin.honest_run`
(`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinLoggedComplete`) gives one for a prover whose table
clears the register and whose queries hold the top hash call of each accumulator's tree, and
`DirectCloseCoin.honest_run_within` counts its restorations. That experiment is built for its
oracle. The composed theorems here ask one experiment that is such a run on every permutation,
with a setup on each. The lift of any prover is such an experiment for one setup's data whose
register binds on every permutation (`DirectCloseCoin.composed_extraction_every`), and no
setup with an accumulator is exhibited whose register does.

The queries that `Restores` and `Interaction.QueryBound` count are those of the experiment
`I`. The game's verifier asks none: its draws are coins and its checks are the setup's fields.
The ideal verifier's calls are added in the bound, as `coinCloseCalls`.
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
  (Ds : CircuitKind → SpotDecider (ZMod q) cp) [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E Y : Type}

/-- A claim of the ideal direct close at given positions: a claim with each kind's exported
certificates and each kind's list of elements. -/
abbrev DirectCloseCoinIdealClaim : Type :=
  R.DirectCloseIdealClaim Ds × (CircuitKind → List (ZMod q))

/-- **The ideal final verifier of the direct close at given positions**, on the permutation
`O`: `Protocols.IVC.CoinIdealAccepts` at the state of variant R with the depths within the cap
and the limit `q` on the step count, and at most `cap` pending steps a kind. -/
def DirectCloseCoinIdealAccepts (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (bound : CircuitKind → ℕ) (claim : R.DirectCloseCoinIdealClaim Ds) : Prop :=
  Protocols.IVC.CoinIdealAccepts R.state (fun U => U.1.schedule.within X.cap) O bound q claim ∧
    ∀ p, claim.1.1.proof = some p → DirectClose.Short (R := R) (Ds := Ds) p.close

variable {Ds}

omit [DecidableEq K] in
/-- **A claim with certificates and elements is an accepted ideal claim exactly when** it has
the relaxed predicate at the elements and, for a claim with a proof, each kind has at most its
bound of certificates, the compiled verifier of its kind accepts each on `O`, and the statements
of each kind's certificates open its export digest in the last running instance. -/
theorem directCloseCoinIdealAccepts_iff (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (bound : CircuitKind → ℕ) (E : ∀ kind, List (R.Cert kind))
    (l : CircuitKind → List (ZMod q)) (claim : R.DirectCloseClaim Ds) :
    R.DirectCloseCoinIdealAccepts Ds O bound ((claim, E), l) ↔
      R.DirectCloseRelaxed Ds O l claim ∧ ∀ p, claim.proof = some p →
        (∀ kind, (E kind).length ≤ bound kind) ∧
          (∀ kind, ∀ C ∈ E kind, R.Verified O kind C) ∧
          ∀ kind, chainDigest (R.expHash kind) ((E kind).map R.stmt) =
            p.running.2.exp.get kind := by
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · simp [DirectCloseCoinIdealAccepts, Protocols.IVC.CoinIdealAccepts, DirectCloseRelaxed,
      coinCheckM, OracleComp.run_pure']
  · have hrun := run_coinCheckM (Zs := R.steps) (Ds := Ds) (PD := Fin 4 → Fin q)
      (AD := Fin 4 → Fin q) (ED := Fin 4 → Fin q) (hl := R.old) (T := R.types) (r := rt) O
      bound (claim := (((⟨n, z0, zn, some p⟩ : R.DirectCloseClaim Ds), E), l)) (p := p) rfl
    simp only [DirectCloseCoinIdealAccepts, Protocols.IVC.CoinIdealAccepts, DirectCloseRelaxed,
      hrun, run_coinKindCheckM, CompiledStep.run_coinDecideM, Option.some.injEq, forall_eq']
    constructor
    · rintro ⟨⟨hchecks, hexp, hlen, hall⟩, hshort⟩
      exact ⟨⟨hchecks, fun kind a W => (hall kind).2 a W, hshort⟩, hlen,
        fun kind C hC => ((R.steps kind).verify_run O _ _ _).mp ((hall kind).1 C hC), hexp⟩
    · rintro ⟨⟨hchecks, hspot, hshort⟩, hlen, hver, hexp⟩
      exact ⟨⟨hchecks, hexp, hlen, fun kind =>
        ⟨fun C hC => ((R.steps kind).verify_run O _ _ _).mpr (hver kind C hC),
          fun a W => hspot kind a W⟩⟩, hshort⟩

section Sound

variable {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}
  {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (R.DirectCloseCoinIdealClaim Ds)}

open Classical in
/-- **Knowledge soundness of the ideal direct close of variant R at given positions, with the
extractor of the trace alone.** Against an adversary of at most `Q` permutation queries, count
the permutations on which the ideal direct close accepts the adversary's claim at the positions
of its lists, each of the claim's spot openings is spot-checked against the word under a root
fixed on the adversary's trace, and the extractor, on the trace of the adversary followed by
the verifier's calls, returns neither the witnesses of a valid run from `z_0` to `z_n` nor a
collision of a fixed sponge. They number at most `coinError` at `Q + coinCloseCalls rt bound`
queries times the number of permutations.

The hypotheses are those of `directClose_knowledgeSound_trace` less `htag`, `hn`, `hval` and
`hlt`: no sponge draws a position. The anchoring is in the event, not derived. -/
theorem coinClose_knowledgeSound_trace {lay : ∀ kind, R.Layout kind}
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
    {Q : ℕ} (hA : A.QueryBound Q) (bound : CircuitKind → ℕ) :
    (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseCoinIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            (R.steps kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (coinCheckM bound)).trace (answer σ)) (A.run (answer σ)).1)} : ℝ) ≤
      coinError R.steps rt roots err bound (Q + coinCloseCalls R.steps Ds rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (Protocols.IVC.coinClose_knowledgeSound_trace (R.ideal lay) R.SpongeCollision
      (fun U => ∀ slot, U.1.schedule.depths.get slot < q)
      (top := fun U => U.1.schedule.within X.cap) (limit := q) (R.ideal_binds sound hsys)
      (fun kind x w _ => R.ideal_ranged ranged kind x w)
      (fun U h slot => lt_of_le_of_lt (h slot) hcap)
      (fun j z0 zi U kind x w _ hj hU h hne hh =>
        R.ideal_col sound ranged hsys hcap hq j z0 zi U kind x w hj hU h hne hh)
      hstep hfl hfn hal han hfr had har haa hr hw hmid hA bound)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  exact ⟨hσ.1.1, hσ.2.1, fun hv => hσ.2.2 (R.idealValid_of_valid hv)⟩

end Sound

/-! ## The event -/

variable {R} in
omit [NeZero q] [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- The drawn elements of a result of the game's experiment, and no element where no transcript
is accepted. -/
def coinsOf (res : Option (Option (R.CoinTranscript Ds E))) : CircuitKind → List (ZMod q) :=
  match res with
  | some (some T) => T.coins.lists
  | _ => fun _ => []

variable {R} in
/-- The claim that the ideal direct close at given positions reads off a prover's output: its
ideal claim with the drawn elements of its result. -/
def coinClaimOf (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (y : Y) : R.DirectCloseCoinIdealClaim Ds :=
  (claimOf y, coinsOf (res y))

/-- **The game with drawn positions accepts and the ideal extractor fails**, on the permutation
`σ`, the experiment's queries `tr` and the prover's output `y`.

The result is an accepted transcript `T`. The ideal claim's first half is the clear claim of
`T`'s two tables. Its exported certificates number at most `bound kind`, the compiled verifier
accepts each on `σ`, and their statements open the export digests of the last running instance.
The extractor, on `tr` followed by the ideal verifier's calls at the drawn positions, returns
neither the witnesses of a valid run from `z_0` to `z_n` nor a collision of a fixed sponge.

The event has no condition on the declared word. It is not the event that a false statement is
accepted: an output with no valid certificates is outside it. -/
def CoinExtractionFails (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)) (y : Y) : Prop :=
  ∃ T, res y = some (some T) ∧ (claimOf y).1 = T.close.claim ∧
    (∀ p, T.close.claim.proof = some p →
      (∀ kind, ((claimOf y).2 kind).length ≤ bound kind) ∧
      (∀ kind, ∀ C ∈ (claimOf y).2 kind, R.Verified σ kind C) ∧
      ∀ kind, chainDigest (R.expHash kind) (((claimOf y).2 kind).map R.stmt) =
        p.running.2.exp.get kind) ∧
    ¬ R.IdealValid (claimOf y).1.statement (R.directExtractionOf Ds lay C₀ ec
      (tr ++ ((coinCheckM bound (claimOf y, T.coins.lists)).mapQuery Sum.inl).trace (answer σ))
      (claimOf y))

/-- **The extractor fails on a transcript that the run has shown sound and anchored**, on the
permutation `σ`, the experiment's queries `tr` and the prover's output `y`: `CoinExtractionFails`,
and an accepted transcript has the relaxed predicate on `σ` at its drawn elements, is
spot-checked against its declared word (`SpotChecked`), and its declared word is the word
under each accumulator's root on `tr` (`WordAnchored`). The first half is what a run with
legal positions of the game with the list shows, but for the game's error. -/
def AnchoredExtractionFails (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)) (y : Y) : Prop :=
  (∀ T, res y = some (some T) →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T ∧
        WordAnchored tr T) ∧
    R.CoinExtractionFails lay C₀ ec bound res claimOf σ tr y

variable {R}

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] in
/-- **A spot-checked transcript whose declared word is anchored has anchored openings**: each
spot opening of its clear claim is spot-checked, at the drawn positions, against the word under
a root fixed on the queries. -/
theorem spotAnchored_of_wordAnchored
    {tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)}
    {T : R.CoinTranscript Ds E} (checked : SpotChecked T) (anchored : WordAnchored tr T)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    (hp : T.close.claim.proof = some p) (kind : CircuitKind)
    (a : R.shape.Acc kind) (W : SpotOpenings R.steps Ds kind) (hacc : p.close.acc kind = some (a, W)) :
    (R.steps kind).SpotAnchored (Ds kind) tr a W.msg (T.coins.lists kind) := by
  obtain rfl : _ = p := Option.some.inj hp
  change (T.close.opening.first kind).map (fun f => (f.1, (⟨f.2.1, T.close.body.paths kind⟩ :
    (R.steps kind).SpotOpening (Ds kind)))) = some (a, W) at hacc
  rcases hfirst : T.close.opening.first kind with _ | ⟨a', w, c⟩
  · rw [hfirst] at hacc
    cases hacc
  · rw [hfirst] at hacc
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj hacc)
    obtain ⟨tr₁, tr₂, split, fixed, word⟩ := anchored kind a' w c hfirst
    refine ⟨tr₁, tr₂, split, fixed, fun far => ?_⟩
    rw [← word] at far ⊢
    exact checked kind a' w c hfirst far

open Classical in
/-- **The extraction half: over a uniform permutation, with no setup and no game.** Let `δ`
bound, for every computation of at most `n` permutation queries, the share of the permutations
on which the ideal direct close accepts at the given positions, the spot openings are anchored
on the computation's queries, and the extractor fails. Then every experiment of at most `n`
queries has `AnchoredExtractionFails`, over the permutation and the coins, with probability at
most `δ`.

The experiment need not be a run of any game: the event itself says that the transcript has
the relaxed predicate, is spot-checked and declares the word under each root. The permutation
is uniform and queried forwards and backwards (the ideal-permutation model, ePrint
2025/536). -/
theorem anchored_extraction_share_le {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {n : ℕ} {δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseCoinIdealClaim Ds), A.QueryBound n →
      (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseCoinIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            (R.steps kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (coinCheckM bound)).trace (answer σ)) (A.run (answer σ)).1)} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.AnchoredExtractionFails lay C₀ ec bound res claimOf) ≤ δ := by
  refine share_le_of_computation (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I hI _
    fun A hA => ?_
  rw [Fintype.card_perm]
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (ideal (coinClaimOf res claimOf <$> A) hA.map)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  obtain ⟨shown, T, hres, hclaim, certs, fails⟩ := hσ
  obtain ⟨relaxed, checked, anchored⟩ := shown T hres
  have pick : coinClaimOf res claimOf (A.run (answer σ)) =
      (claimOf (A.run (answer σ)), T.coins.lists) := by
    simp only [coinClaimOf, coinsOf, hres]
  have split : claimOf (A.run (answer σ)) = (T.close.claim, (claimOf (A.run (answer σ))).2) :=
    Prod.ext hclaim rfl
  rw [logGame, OracleComp.trace_bind, OracleComp.trace_map, OracleComp.run_map, pick]
  refine ⟨?_, fun p hp kind a W hacc => ?_, fails⟩
  · rw [split, R.directCloseCoinIdealAccepts_iff]
    exact ⟨relaxed, certs⟩
  · exact spotAnchored_of_wordAnchored checked anchored (hclaim ▸ hp) kind a W hacc

namespace DirectCloseCoin

variable {Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]

/-- **The game half, on one permutation.** Let `S` be a setup on the permutation `σ` whose
draws fit `ε`, and let the experiment `I` be a run, on `σ` queried forwards and backwards, of
the state-restoration experiment of `S.withLog.game` with `queries` restorations, whose named
positions are `LogLegal` at the queries asked before them. Then `CoinExtractionFails` has
probability at most `queries · ε` plus the probability of `AnchoredExtractionFails`, over the
coins. No permutation is sampled, and nothing bounds the second term here.

`LogLegal` is a restriction on the experiment: each first message it names carries a list of
queries it has asked, on which each accumulator's root is fixed (`RootFixed`). -/
theorem extraction_at {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (S : R.DirectCloseCoin Ds Shown σ E) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y}
    {queries : ℕ} (run : Restores (answer σ) res S.withLog.game S.LogLegal [] queries [] I) :
    prob (answer σ) I (R.CoinExtractionFails lay C₀ ec bound res claimOf σ) ≤
      queries * ε + prob (answer σ) I (R.AnchoredExtractionFails lay C₀ ec bound res claimOf σ) :=
  (S.restores_le_add fits hval hlt res run
    (R.CoinExtractionFails lay C₀ ec bound res claimOf σ)).trans
    (add_le_add_right (prob_mono _ _ fun _ _ both =>
      ⟨fun T hres => ⟨((both.1 _ hres).1 T rfl).1, ((both.1 _ hres).1 T rfl).2,
        (both.1 _ hres).2 T rfl⟩, both.2⟩) _)

open Classical in
/-- **The composed bound for the game of the direct close with drawn positions, with the word
read from the queries.** For a setup `S σ` on each permutation whose draws fit `ε`: an
experiment of at most `n` permutation queries that on each permutation is a run with legal
positions of the state-restoration experiment of `(S σ).withLog.game` has
`CoinExtractionFails`, over the permutation and the coins, with probability at most
`queries · ε + δ`, where `δ` is the bound of the ideal direct close at given positions at `n`
queries. The positions' draw is among the `queries · ε`: one term for each restoration.

The event does not mention the declared word. `runs` does: each position that the experiment
names is `LogLegal`, so each first message carries a list of queries the experiment has asked,
on which each accumulator's root is fixed (`RootFixed`), and declares the word read from it.
An experiment that sends a root that none of its queries fixes is not covered. -/
theorem composed_extraction {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {n : ℕ} {ε δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseCoinIdealClaim Ds), A.QueryBound n →
      (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseCoinIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            (R.steps kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (coinCheckM bound)).trace (answer σ)) (A.run (answer σ)).1)} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (S : ∀ σ : Perm (Block (ZMod q) rt cp), R.DirectCloseCoin Ds Shown σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) (queries : ℕ)
    (runs : ∀ σ, Restores (answer σ) res (S σ).withLog.game (S σ).LogLegal [] queries [] I) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.CoinExtractionFails lay C₀ ec bound res claimOf) ≤ queries * ε + δ :=
  (share_le_add (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I _
    (R.AnchoredExtractionFails lay C₀ ec bound res claimOf)
    fun σ => extraction_at bound (S σ) (fits σ) hval hlt res claimOf (runs σ)).trans
    (add_le_add_right (anchored_extraction_share_le bound ideal res claimOf I hI) _)

end DirectCloseCoin

section AnchoredKnowledge

variable {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- **The extraction half with the error of the ideal direct close, over a uniform
permutation.** Every experiment of at most `n` forward and backward queries to a uniform
permutation has `AnchoredExtractionFails`, over the permutation and the coins, with
probability at most `coinError` at `n + coinCloseCalls rt bound` queries. No setup and no game
is in the statement. The hypotheses are those of `coinClose_knowledgeSound_trace`, and the
permutation is uniform (the ideal-permutation model, ePrint 2025/536). -/
theorem anchored_extraction_knowledge {lay : ∀ kind, R.Layout kind}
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
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.AnchoredExtractionFails lay C₀ ec bound res claimOf) ≤
      coinError R.steps rt roots err bound (n + coinCloseCalls R.steps Ds rt bound) :=
  anchored_extraction_share_le bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound) res claimOf I hI

end AnchoredKnowledge

section Knowledge

variable {Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- **Knowledge soundness of the game with drawn positions composed with the ideal direct
close, over the permutation and the coins.**

The experiment `I` asks at most `n` forward and backward queries to the permutation, draws the
verifier's coins, and ends in a result. On each permutation `σ` it is a run of the
state-restoration experiment of `(S σ).withLog.game` with `queries` restorations, whose named
positions are `LogLegal`. The probability of `CoinExtractionFails` is at most `queries · ε`
plus `coinError` at `n + coinCloseCalls rt bound` queries. The event does not mention the
declared word.

What `runs` restricts. Each first message that the experiment names carries a list of queries
that the experiment has asked, each accumulator's root is fixed on that list (`RootFixed`),
and the declared word is the one read from the list. An experiment that sends a root that none
of its queries fixes is not covered. The permutation is uniform (the ideal-permutation model,
ePrint 2025/536) and the committed word is read from the query table (ePrint 2016/116).

The terms. `ε` bounds every draw of the game, the positions' among them
(`DirectCloseCoin.Fits.spot`), so the positions cost `queries` times the count for one word.
`coinError` has each kind's step error once and the escapes of each kind's trees, and no term
of a squeeze. Compiling the coins by Fiat-Shamir is where a prover grinds the positions: no
theorem here is about that, and the `queries` restorations are its model.

`hval` and `hlt` say that the field's elements are numbered below its size. The other
hypotheses are those of `coinClose_knowledgeSound_trace`. The scope of the event and of the
register is in the module's header. -/
theorem coin_composed_knowledge {lay : ∀ kind, R.Layout kind}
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
    (S : ∀ σ : Perm (Block (ZMod q) rt cp), R.DirectCloseCoin Ds Shown σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) (queries : ℕ)
    (runs : ∀ σ, Restores (answer σ) res (S σ).withLog.game (S σ).LogLegal [] queries [] I) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.CoinExtractionFails lay C₀ ec bound res claimOf) ≤
      queries * ε +
        coinError R.steps rt roots err bound (n + coinCloseCalls R.steps Ds rt bound) :=
  DirectCloseCoin.composed_extraction bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound)
    S fits hval hlt res claimOf I hI queries runs

/-- **The same with Akita's openings.** Under `OracleRestoreKnowledge` for the games
`(S σ).withLog.game`, the legality `LogLegal` and the event `CoinExtractionFails`, with the
error `εAkita`, each prover with Akita's openings has the event with probability at most
`queries · ε`, plus `coinError` at `n + coinCloseCalls rt bound` queries, plus `εAkita`.

`akita` is a hypothesis on Akita, not proved here. It asks that the experiment with ideal
openings is a run with legal positions: each first message it names carries a list of queries
it has asked, on which each accumulator's root is fixed (`RootFixed`). Whoever discharges
`akita` must supply such an experiment. -/
theorem coin_composed_knowledge_real {lay : ∀ kind, R.Layout kind}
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
    (S : ∀ σ : Perm (Block (ZMod q) rt cp), R.DirectCloseCoin Ds Shown σ E)
    (fits : ∀ σ, (S σ).Fits ε)
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (queries : ℕ)
    {Real : Type} (winsOf : Real → ℝ) (εAkita : ℝ)
    (akita : OracleRestoreKnowledge (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) res
      (fun σ => (S σ).withLog.game) (fun σ => (S σ).LogLegal) winsOf
      (R.CoinExtractionFails lay C₀ ec bound res claimOf) n queries εAkita)
    (real : Real) :
    winsOf real ≤ queries * ε +
      coinError R.steps rt roots err bound (n + coinCloseCalls R.steps Ds rt bound) + εAkita := by
  obtain ⟨I, hI, runs, simulated⟩ := akita real
  exact simulated.trans (add_le_add_left
    (coin_composed_knowledge sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr
      hw hmid hval hlt bound S fits res claimOf I hI queries runs) _)

end Knowledge

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
