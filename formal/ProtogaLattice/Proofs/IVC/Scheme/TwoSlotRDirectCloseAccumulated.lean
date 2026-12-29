import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseAccumulated
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseFree

/-!
# Variant R: an accepted transcript past the first refresh holds the accumulators

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 23.

The relaxed predicate of the direct close asks an accumulator of a kind when the last running
instance holds a digest for it (`DirectClose.Opens`). It does not say that the running
instance holds one. `Proofs.IVC.Scheme.DirectCloseAccumulated` shows where that comes from:
the extractor's walk. Here that is stated for variant R and composed with the game on any
first table.

* `ExtractionSettled`: **the extraction is valid, and if it is a history the claim holds the
  digests that the schedule places** (`Protocols.IVC.Accumulated`).
* `Accumulated.light`, `Accumulated.refresh`, `Accumulated.early`: at cap `64`, a claim of at
  least `66` steps holds a light accumulator under the digest of its running instance, a claim
  of at least `4291` steps holds a refresh accumulator, and a claim of at most `65` steps has a
  running instance with no digest.
* `Accumulated.first`: the transcript's first table holds the accumulator of each kind with a
  digest.
* `coinClose_settled_trace`: **the count over the permutations**, with the error of the ideal
  direct close at given positions.
* `CoinSettlementFails`, `AnchoredSettlementFails`, `anchored_settlement_share_le`,
  `anchored_settlement_knowledge`: the events of the experiment and the extraction half over a
  uniform permutation.
* `Solved.free_settlement_at_on`: **the game half on one permutation, for the game on any
  first table.**
* `ExtractionSettled.collision_of_absent`, `Unplaced`, `unplaced_light`, `unplaced_refresh`,
  `ExtractionSettled.collision_of_unplaced`: what the extraction does with an accepted claim
  whose running instance holds no digest where the schedule places one, or whose final proof
  holds no accumulator there: it is a collision of a fixed sponge and no history.

Scope. The statements are about a run with `FreeLogLegal` positions of the game with the
query list, as `Solved.free_extraction_at_on`. The content of an accumulator is bound through
the accumulator hash and no further.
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

/-- **The extraction is valid, and if it is a history the claim holds the digests that the
schedule places.** On the queries `tr`, the extractor returns the witnesses of a valid run from
`z_0` to `z_n` or a collision of a fixed sponge; and when it returns a history, the last
running instance of the claim has the schedule after `n − 1` folds and holds an accumulator
digest exactly for the kinds of `TwoSlot.accumulated`, each the new digest that a satisfied
refresh circuit exports, with an accumulator of the final proof under it. -/
def ExtractionSettled (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp))
    (claim : R.DirectCloseIdealClaim Ds) : Prop :=
  R.IdealValid claim.1.statement (R.directExtractionOf Ds lay C₀ ec tr claim) ∧
    ∀ ws, R.directExtractionOf Ds lay C₀ ec tr claim = .history ws →
      Protocols.IVC.Accumulated (R.ideal lay) claim.1

variable {R Ds}

omit [DecidableEq K] in
/-- The default running instance of variant R holds no accumulator digest. -/
theorem hacc_default (lay : ∀ kind, R.Layout kind) (kind : CircuitKind) :
    (R.ideal lay).hacc (R.ideal lay).scheme.default kind = none := by
  cases kind <;> rfl

omit [DecidableEq K] in
/-- **At cap `64` a claim of at least `66` steps holds a light accumulator**: its running
instance holds a light digest, and its final proof holds an accumulator with that digest. -/
theorem Accumulated.light {lay : ∀ kind, R.Layout kind} {claim : R.DirectCloseClaim Ds}
    (held : Protocols.IVC.Accumulated (R.ideal lay) claim) (cap : X.cap = 64)
    (steps : 66 ≤ claim.steps)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    (proof : claim.proof = some p) :
    ∃ d a W, p.running.2.hacc.get .light = some d ∧ p.close.acc .light = some (a, W) ∧
      R.accHash .light a = d := by
  obtain ⟨-, digests⟩ := held p proof
  obtain ⟨some, under⟩ := digests .light
  have capped : (R.ideal lay).cap = 64 := cap
  rw [capped, accumulated_light (by omega)] at some
  obtain ⟨d, digest⟩ := Option.isSome_iff_exists.mp some
  obtain ⟨-, a, W, acc, hash⟩ := under d digest
  exact ⟨d, a, W, digest, acc, hash⟩

omit [DecidableEq K] in
/-- **At cap `64` a claim of at least `4291` steps holds a refresh accumulator**: its running
instance holds a refresh digest, and its final proof holds an accumulator with that digest. -/
theorem Accumulated.refresh {lay : ∀ kind, R.Layout kind} {claim : R.DirectCloseClaim Ds}
    (held : Protocols.IVC.Accumulated (R.ideal lay) claim) (cap : X.cap = 64)
    (steps : 4291 ≤ claim.steps)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    (proof : claim.proof = some p) :
    ∃ d a W, p.running.2.hacc.get .refresh = some d ∧ p.close.acc .refresh = some (a, W) ∧
      R.accHash .refresh a = d := by
  obtain ⟨-, digests⟩ := held p proof
  obtain ⟨some, under⟩ := digests .refresh
  have capped : (R.ideal lay).cap = 64 := cap
  rw [capped, accumulated_refresh (by omega)] at some
  obtain ⟨d, digest⟩ := Option.isSome_iff_exists.mp some
  obtain ⟨-, a, W, acc, hash⟩ := under d digest
  exact ⟨d, a, W, digest, acc, hash⟩

omit [DecidableEq K] in
/-- **At cap `64` a claim of at most `65` steps has a running instance with no accumulator
digest**: before the first refresh step the direct close asks no accumulator. -/
theorem Accumulated.early {lay : ∀ kind, R.Layout kind} {claim : R.DirectCloseClaim Ds}
    (held : Protocols.IVC.Accumulated (R.ideal lay) claim) (cap : X.cap = 64)
    (steps : claim.steps ≤ 65)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    (proof : claim.proof = some p) (kind : CircuitKind) :
    p.running.2.hacc.get kind = none := by
  obtain ⟨-, digests⟩ := held p proof
  have some := (digests kind).1
  have capped : (R.ideal lay).cap = 64 := cap
  rw [capped, accumulated_early kind _ (by omega)] at some
  exact Option.isSome_eq_false_iff.mp some |> Option.isNone_iff_eq_none.mp

omit [DecidableEq K] in
/-- **The first table of a transcript holds the accumulator of each kind that the schedule
places.** For the clear claim of a transcript's two tables, a kind with `accumulated` after
the claim's steps has an accumulator in the transcript's opening, whose digest is the one in
the running instance of the main table. -/
theorem Accumulated.first {lay : ∀ kind, R.Layout kind} {T : R.CloseTranscript Ds E}
    (held : Protocols.IVC.Accumulated (R.ideal lay) T.claim) (kind : CircuitKind)
    (placed : accumulated X.cap (T.opening.steps - 1) kind = true) :
    ∃ a w c, T.opening.first kind = some (a, w, c) ∧
      T.body.running.2.hacc.get kind = some (R.accHash kind a) := by
  obtain ⟨-, digests⟩ := held _ rfl
  obtain ⟨some, under⟩ := digests kind
  have present : ((R.ideal lay).hacc T.body.running kind).isSome = true := some.trans placed
  obtain ⟨d, digest⟩ := Option.isSome_iff_exists.mp present
  obtain ⟨-, a, W, acc, hash⟩ := under d digest
  change (T.opening.first kind).map _ = Option.some (a, W) at acc
  cases first : T.opening.first kind with
  | none =>
    rw [first] at acc
    cases acc
  | some f =>
    rw [first] at acc
    obtain ⟨rfl, -⟩ := Prod.mk.inj (Option.some.inj acc)
    exact ⟨f.1, f.2.1, f.2.2, rfl, digest.trans (congrArg Option.some hash.symm)⟩

section Sound

variable {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}
  {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
    (R.DirectCloseCoinIdealClaim Ds)}

open Classical in
/-- **The count over the permutations, for variant R.** Against an adversary of at most `Q`
permutation queries, count the permutations on which the ideal direct close accepts the
adversary's claim at the positions of its lists, each of the claim's spot openings is
spot-checked against the word under a root fixed on the adversary's trace, and the extraction
is not `ExtractionSettled`. They number at most `coinError` at `Q + coinCloseCalls rt bound`
queries times the number of permutations: the bound of `coinClose_knowledgeSound_trace` under
its hypotheses, for an event that holds its event. -/
theorem coinClose_settled_trace {lay : ∀ kind, R.Layout kind}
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
        ¬ R.ExtractionSettled Ds lay C₀ ec
          ((logGame A (coinCheckM bound)).trace (answer σ)) (A.run (answer σ)).1} : ℝ) ≤
      coinError R.steps rt roots err bound (Q + coinCloseCalls R.steps Ds rt bound) *
        (Fintype.card (Block (ZMod q) rt cp)).factorial := by
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (Protocols.IVC.coinClose_accumulated_trace (R.ideal lay) R.SpongeCollision
      (fun U => ∀ slot, U.1.schedule.depths.get slot < q)
      (top := fun U => U.1.schedule.within X.cap) (limit := q) (R.ideal_binds sound hsys)
      (fun kind x w _ => R.ideal_ranged ranged kind x w)
      (fun U h slot => lt_of_le_of_lt (h slot) hcap)
      (fun j z0 zi U kind x w _ hj hU h hne hh =>
        R.ideal_col sound ranged hsys hcap hq j z0 zi U kind x w hj hU h hne hh)
      (hacc_default lay) hstep hfl hfn hal han hfr had har haa hr hw hmid hA bound)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  exact ⟨hσ.1.1, hσ.2.1, fun settled =>
    hσ.2.2 ⟨R.idealValid_of_valid settled.1, settled.2⟩⟩

end Sound

variable (R)

/-- **The game accepts with valid certificates and the extraction is not settled**, on the
permutation `σ`, the experiment's queries `tr` and the prover's output `y`: `CoinCertified`,
and the extraction, on `tr` followed by the ideal verifier's calls at the drawn positions, is
not `ExtractionSettled`. It holds `CoinExtractionFails`, and beside it the outputs whose
extraction is a history while the claim does not hold the digests that the schedule places. -/
def CoinSettlementFails (lay : ∀ kind, R.Layout kind)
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
    ¬ R.ExtractionSettled Ds lay C₀ ec
      (tr ++ ((coinCheckM bound (claimOf y, T.coins.lists)).mapQuery Sum.inl).trace (answer σ))
      (claimOf y)

/-- **The extraction is not settled on a transcript that the run has shown sound and
anchored**: `CoinSettlementFails`, and an accepted transcript has the relaxed predicate on `σ`
at its drawn elements, is spot-checked against its declared word and declares the word under
each accumulator's root on `tr`. -/
def AnchoredSettlementFails (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)) (y : Y) : Prop :=
  (∀ T, res y = some (some T) →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T ∧
        WordAnchored tr T) ∧
    R.CoinSettlementFails lay C₀ ec bound res claimOf σ tr y

variable {R}

/-- **An accepted claim whose extraction is settled, and whose running instance holds no
digest where the schedule places one, has a collision of a fixed sponge for its
extraction.** -/
theorem ExtractionSettled.collision_of_absent {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)}
    {claim : R.DirectCloseIdealClaim Ds}
    (settled : R.ExtractionSettled Ds lay C₀ ec tr claim)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    (proof : claim.1.proof = some p) {kind : CircuitKind}
    (placed : accumulated X.cap (claim.1.steps - 1) kind = true)
    (absent : p.running.2.hacc.get kind = none) :
    R.IsCollision (R.directExtractionOf Ds lay C₀ ec tr claim) := by
  refine ((R.idealValid_iff _ _).mp settled.1).resolve_left ?_
  rintro ⟨ws, history, -⟩
  have some := ((settled.2 ws history p proof).2 kind).1
  have none : (R.ideal lay).hacc p.running kind = Option.none := absent
  have placed' : accumulated (R.ideal lay).cap (claim.1.steps - 1) kind = true := placed
  rw [none, placed'] at some
  cases some

variable (R Ds) in
/-- **A claim that lacks an accumulator that the schedule places**: it has a final proof, and
for some kind with `TwoSlot.accumulated` after the claim's steps, the running instance holds
no digest of that kind or the final proof holds no accumulator of it. -/
def Unplaced (claim : R.DirectCloseClaim Ds) : Prop :=
  ∃ p kind, claim.proof = some p ∧ accumulated X.cap (claim.steps - 1) kind = true ∧
    (p.running.2.hacc.get kind = none ∨ p.close.acc kind = none)

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- At cap `64`, a claim of at least `66` steps with no light digest in its running instance
or no light accumulator in its final proof is `Unplaced`. -/
theorem unplaced_light {claim : R.DirectCloseClaim Ds} (cap : X.cap = 64)
    (steps : 66 ≤ claim.steps)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    (proof : claim.proof = some p)
    (lacks : p.running.2.hacc.get .light = none ∨ p.close.acc .light = none) :
    R.Unplaced Ds claim :=
  ⟨p, .light, proof, by rw [cap]; exact accumulated_light (by omega), lacks⟩

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- At cap `64`, a claim of at least `4291` steps with no refresh digest in its running
instance or no refresh accumulator in its final proof is `Unplaced`. -/
theorem unplaced_refresh {claim : R.DirectCloseClaim Ds} (cap : X.cap = 64)
    (steps : 4291 ≤ claim.steps)
    {p : DirectCloseProof R.types R.shape (SpotOpenings R.steps Ds)}
    (proof : claim.proof = some p)
    (lacks : p.running.2.hacc.get .refresh = none ∨ p.close.acc .refresh = none) :
    R.Unplaced Ds claim :=
  ⟨p, .refresh, proof, by rw [cap]; exact accumulated_refresh (by omega), lacks⟩

/-- **A settled extraction of an `Unplaced` claim is a collision of a fixed sponge.** -/
theorem ExtractionSettled.collision_of_unplaced {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)}
    {claim : R.DirectCloseIdealClaim Ds}
    (settled : R.ExtractionSettled Ds lay C₀ ec tr claim) (unplaced : R.Unplaced Ds claim.1) :
    R.IsCollision (R.directExtractionOf Ds lay C₀ ec tr claim) := by
  obtain ⟨p, kind, proof, placed, lacks⟩ := unplaced
  rcases lacks with absent | missing
  · exact settled.collision_of_absent proof placed absent
  · refine ((R.idealValid_iff _ _).mp settled.1).resolve_left ?_
    rintro ⟨ws, history, -⟩
    obtain ⟨some, under⟩ := (settled.2 ws history p proof).2 kind
    have placed' : accumulated (R.ideal lay).cap (claim.1.steps - 1) kind = true := placed
    rw [placed'] at some
    obtain ⟨d, digest⟩ := Option.isSome_iff_exists.mp some
    obtain ⟨-, a, W, acc, -⟩ := under d digest
    rw [missing] at acc
    cases acc

open Classical in
/-- **The extraction half over a uniform permutation, with no setup and no game**, as
`anchored_extraction_share_le`: let `δ` bound, for every computation of at most `n`
permutation queries, the share of the permutations on which the ideal direct close accepts at
the given positions, the spot openings are anchored on the computation's queries, and the
extraction is not settled. Then every experiment of at most `n` queries has
`AnchoredSettlementFails`, over the permutation and the coins, with probability at most
`δ`. -/
theorem anchored_settlement_share_le {lay : ∀ kind, R.Layout kind}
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
        ¬ R.ExtractionSettled Ds lay C₀ ec
          ((logGame A (coinCheckM bound)).trace (answer σ)) (A.run (answer σ)).1} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.AnchoredSettlementFails lay C₀ ec bound res claimOf) ≤ δ := by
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

section AnchoredKnowledge

variable {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- **The extraction half with the error of the ideal direct close, over a uniform
permutation.** Every experiment of at most `n` forward and backward queries to a uniform
permutation has `AnchoredSettlementFails`, over the permutation and the coins, with
probability at most `coinError` at `n + coinCloseCalls rt bound` queries: the number of
`anchored_extraction_knowledge`, under its hypotheses. -/
theorem anchored_settlement_knowledge {lay : ∀ kind, R.Layout kind}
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
        (R.AnchoredSettlementFails lay C₀ ec bound res claimOf) ≤
      coinError R.steps rt roots err bound (n + coinCloseCalls R.steps Ds rt bound) :=
  anchored_settlement_share_le bound
    (fun _ hA => coinClose_settled_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound) res claimOf I hI

end AnchoredKnowledge

namespace DirectCloseCoin

variable {Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths}

namespace Solved

variable (D : S.Solved) (Φ : D.groups.Free)

/-- **The game half on one permutation, for the game on any first table.** A run with
`FreeLogLegal` positions of the game on a first message with a table and a list, on `σ`
queried forwards and backwards, has `CoinSettlementFails` with probability at most
`queries · ε` plus the probability of `AnchoredSettlementFails`: the statement of
`Solved.free_extraction_at_on` for the event that also holds the claims whose running
instance has not the digests that the schedule places. -/
theorem free_settlement_at_on {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y}
    {queries : ℕ}
    (run : Restores (answer σ) res (D.withLog.freeGame Φ.withLog) (D.FreeLogLegal Φ) [] queries
      [] I) :
    prob (answer σ) I (R.CoinSettlementFails lay C₀ ec bound res claimOf σ) ≤
      queries * ε +
        prob (answer σ) I (R.AnchoredSettlementFails lay C₀ ec bound res claimOf σ) :=
  (D.free_restores_le_add_on Φ opens fits hval hlt res run
    (R.CoinSettlementFails lay C₀ ec bound res claimOf σ)).trans
    (add_le_add_right (Interaction.prob_mono _ _ fun _ _ both =>
      ⟨fun T hres => ⟨((both.1 _ hres).1 T rfl).1, ((both.1 _ hres).1 T rfl).2,
        (both.1 _ hres).2 T rfl⟩, both.2⟩) _)

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
