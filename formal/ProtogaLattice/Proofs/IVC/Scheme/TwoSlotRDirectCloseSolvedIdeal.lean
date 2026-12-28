import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSolvedEvery
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdeal

/-!
# The ideal closing lane for the game of a register with a reduced message

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 19.

`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinIdeal` states the ideal closing lane for the first
register: the register has no row for a path's hashes, the final verifier checks each path's
hashes on the permutation in the clear (`PathsHashOn`), and one setup, one game and one
prover tree serve every permutation. Here the same statements are for the game of a register
`Solved`, with the events of the first register's theorems (`IdealLaneExtractionFails`,
`IdealLaneCertified`).

Where the first register's theorems take a setup with the ideal lane's binding
(`DirectCloseCoin.BindsShape`), these take `given`: what the register binds of the paths
gives, with the clear check of the paths on `σ`, the opened paths on `σ`. A register that
binds the shape of each path (`PathsShapedAt`) has it on every function at once, by
`pathsOpenAt_iff`, so the hypothesis does not idealise the register.

* `DirectCloseCoin.gameWith_avoids_given`, `Solved.game_avoids_given`: the game.
* `Solved.restores_le_add_given`, `Solved.extraction_at_given`,
  `Solved.lifted_extraction_at_given`, `Solved.composed_extraction_ideal`,
  `Solved.lift_certified_ideal`, `Solved.composed_certified_ideal`: the game half and the
  composition over a uniform permutation.
* `Solved.coin_composed_knowledge_ideal`, `Solved.coin_composed_knowledge_ideal_atMost`:
  **knowledge soundness over a uniform permutation for the lift of every prover.**
* `Solved.coin_certified_knowledge_ideal_output`, `Solved.coin_certified_knowledge_ideal`,
  `Solved.coin_certified_knowledge_ideal_atMost`, `Solved.ideal_prover_no_run`,
  `Solved.ideal_prover_no_run_atMost`: **the same for the prover's own event**, and at a
  statement with no valid run of the application.

What each form leaves is as for the first register. Knowledge soundness leaves no term. The
form at a statement with no valid run leaves the probability that the extractor returns a
collision of one of the instance's fixed sponges (`CoinCollisionExtracted`), which has no
bound over the permutation.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Equiv ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Compression.Game.Interaction ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {Y : Type}

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

/-- **What the game around an argument shows, given the clear check.** Suppose that on each
path that avoids its bad sets an accepted run of the argument has the lanes' checks, the paths
on `σ` when their hashes are right on `σ`, the check on each accumulator's two tables and each
bundled claim. Then on each path of the game that avoids the bad sets, an accepted transcript
whose paths hash on `σ` has `DirectCloseRelaxed` on `σ` at the drawn elements, and it is
spot-checked against the declared word. -/
theorem gameWith_avoids_given (S : R.DirectCloseCoin Ds Shown O E Paths)
    {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {arg : S.Argument}
    (shows : ∀ pl f point m batch, (arg pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧
        (PathsHashOn σ (S.transcript f point m batch) →
          PathsOpenAt σ pl (S.transcript f point m batch)) ∧
        JointAcceptedAt S.generator pl (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch)) :
    (S.gameWith arg).Avoids fun res => ∀ T, res = some T →
      (PathsHashOn σ T.close → R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim) ∧
        SpotChecked T := by
  classical
  rintro (_ | f)
  · intro T h
    cases h
  intro x spot_good point point_good
  rintro (_ | m)
  · intro T h
    cases h
  intro batch batch_good
  dsimp only
  rw [avoids_bind]
  refine (shows (R.placesAt Ds x.lists) f point m batch).mono fun ok shown T hT => ?_
  split_ifs at hT with accepted
  obtain rfl := Option.some.inj hT
  obtain ⟨lanes, paths, joint, bundled⟩ := shown accepted
  refine ⟨fun hashed => directCloseRelaxed_of_checks (g := S.generator) lanes (paths hashed)
    bundled fun kind a w c h => ?_, fun kind a w c h far => ?_⟩
  · by_contra false_claim
    have consistent : w ≠ sysMessage S.generator c →
        point ∉ consistencyHolds S.generator w c := fun differs inside => by
      apply point_good
      have member : point ∈ kindPointExceptions S.generator (S.opening f) kind :=
        mem_filter.mpr ⟨mem_univ _, a, w, c, h, differs, inside⟩
      cases kind
      · exact mem_union_left _ member
      · exact mem_union_right _ member
    apply batch_good
    have member : batch ∈ kindBatchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f)
        point (S.body f m) kind :=
      mem_filter.mpr ⟨mem_univ _, a, w, c, h, false_claim, consistent, joint kind a w c h⟩
    cases kind
    · exact mem_union_left _ member
    · exact mem_union_right _ member
  · by_contra agree
    push Not at agree
    apply spot_good
    have member : x.of kind ∈ S.kindSpotExceptions f kind := by
      unfold kindSpotExceptions
      rw [show (S.opening f).first kind = some (a, w, c) from h]
      exact mem_filter.mpr ⟨mem_univ _, far, agree⟩
    refine mem_filter.mpr ⟨mem_univ _, ?_⟩
    cases kind
    · exact Or.inl member
    · exact Or.inr member

namespace Solved

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Solved)

/-- **On each path of the register's game that avoids the bad sets, an accepted transcript
whose paths hash on `σ` has the relaxed predicate on `σ`, and it is spot-checked.** -/
theorem game_avoids_given {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (given : ∀ pl T, Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) :
    D.game.Avoids fun res => ∀ T, res = some T →
      (PathsHashOn σ T.close → R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim) ∧
        SpotChecked T :=
  S.gameWith_avoids_given fun pl f point m batch =>
    (D.argument_avoids pl f point m batch).mono fun _ shown accept =>
      ⟨(shown accept).1, given _ _ (shown accept).2.1, (shown accept).2.2⟩

/-- **The composition on one function, given the clear check.** `Solved.restores_le_add_on` for a
register with `given` on `σ`: an accepted transcript whose paths hash on `σ` has the relaxed
predicate on `σ`. -/
theorem restores_le_add_given {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (given : ∀ pl T, Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) {ε : ℝ}
    (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res D.withLog.game D.LogLegal [] queries [] I)
    (Fails : QueryLog q rt cp → Y → Prop) :
    prob O' I Fails ≤ queries * ε + prob O' I fun tr y => (∀ b, res y = some b →
        (∀ T, b = some T →
          (PathsHashOn σ T.close → R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim) ∧
            SpotChecked T) ∧
        ∀ T, b = some T → WordAnchored tr T) ∧ Fails tr y :=
  run.prob_le_add _ (fun tr b => ∀ T, b = some T → WordAnchored tr T)
    (D.withLog.game_avoids_given given)
    (D.withLog.game_densityLe (D.split.base.withLog_fits fits) hval hlt) fits.shell.nonneg
    (fun _ _ _ _ legal walked => D.walk_anchored legal walked) Fails

/-- **The game half on one permutation, for the ideal lane.** -/
theorem extraction_at_given {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (given : ∀ pl T, Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y}
    {queries : ℕ} (run : Restores (answer σ) res D.withLog.game D.LogLegal [] queries [] I) :
    prob (answer σ) I (R.IdealLaneExtractionFails Ds lay C₀ ec bound res claimOf σ) ≤
      queries * ε + prob (answer σ) I (R.AnchoredExtractionFails lay C₀ ec bound res claimOf σ) :=
  (D.restores_le_add_given given fits hval hlt res run
    (R.IdealLaneExtractionFails Ds lay C₀ ec bound res claimOf σ)).trans
    (add_le_add_right (Interaction.prob_mono _ _ fun _ _ both =>
      ⟨fun T hres => ⟨((both.1 _ hres).1 T rfl).1 (both.2.2 T hres),
        ((both.1 _ hres).1 T rfl).2, (both.1 _ hres).2 T rfl⟩, both.2.1⟩) _)

/-- **The game half on one permutation, for the lift of any prover, with the ideal lane.** -/
theorem lifted_extraction_at_given {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {σ : Perm (Block (ZMod q) rt cp)}
    (given : ∀ pl T, Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) ((D.lift prover).erase [])
        (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) ≤
      n * ε + prob (answer σ) ((D.lift prover).erase [])
        (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  D.extraction_at_given bound given fits hval hlt Prod.snd (claimOf ∘ Prod.fst)
    (D.lift_restores har hary (answer σ) rounds)

open Classical in
/-- **The composed bound over a uniform permutation, for the lift of any prover, with the
ideal lane.** One register, one game, one prover tree. The register's rows read no
permutation, and the event holds the clear check of the paths on the sampled permutation. -/
theorem composed_extraction_ideal {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseCoinIdealClaim Ds), A.QueryBound (m + 2 * (n + 1)) →
      (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseCoinIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            (R.steps kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (coinCheckM bound)).trace (answer σ)) (A.run (answer σ)).1)} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (given : ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) pl T,
      Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
        (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + δ :=
  (share_le_add (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) _ _
    (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst))
    fun σ => D.lifted_extraction_at_given bound (given σ) fits hval hlt har hary claimOf
      rounds).trans
    (add_le_add_right (anchored_extraction_share_le bound ideal Prod.snd (claimOf ∘ Prod.fst) _
      (Restorer.asks_erase (D.lift_asks asks rounds) [])) _)

/-- **The lift is accepted by the ideal final verifier at least as often as the prover**, with
valid certificates and any property `P` of the output, on every oracle and for the clear check
on any permutation. The clear check reads the two tables, which the lift keeps. -/
theorem lift_certified_ideal {α : Type}
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp) (bound : CircuitKind → ℕ)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp)) (P : α → Prop)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α) :
    prob O' (prover.erase [])
        (fun _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
      prob O' ((D.lift prover).erase [])
        fun _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1 :=
  (Interaction.prob_mono _ _ fun _ _ ⟨⟨⟨T, result, claim, certs⟩, hashed⟩, holds⟩ =>
      ⟨T, result, claim, certs, hashed T result, holds⟩).trans
    ((D.lift_le O' (fun a close _ => (claimOf a).1 = close.claim ∧
      (∀ p, close.claim.proof = some p →
        (∀ kind, ((claimOf a).2 kind).length ≤ bound kind) ∧
        (∀ kind, ∀ C ∈ (claimOf a).2 kind, R.Verified σ kind C) ∧
        ∀ kind, chainDigest (R.expHash kind) (((claimOf a).2 kind).map R.stmt) =
          p.running.2.exp.get kind) ∧
      PathsHashOn σ close ∧ P a) prover).trans
      (Interaction.prob_mono _ _ fun _ _ ⟨T, result, claim, certs, hashed, holds⟩ =>
        ⟨⟨⟨T, result, claim, certs⟩, fun T' result' => by
          obtain rfl : T = T' := Option.some.inj (Option.some.inj (result.symm.trans result'))
          exact hashed⟩, holds⟩))

open Classical in
/-- **The composed bound over a uniform permutation, for every prover, with the ideal lane.**
Let `D` be one register with `given` on every function whose draws fit `ε`, and take any
state-restoration prover of `D.game` with at most `m` queries and `n` restorations. The
probability, over the permutation and the coins, that the ideal final verifier accepts it with
valid certificates (`IdealLaneCertified`) on an output with the property `P` is at most
`n · ε + δ` plus the probability that the extractor succeeds on the queries of its lift on such
an output (`CoinExtracted`). The event on the left is the prover's own. -/
theorem composed_certified_ideal {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {m n : ℕ} {ε δ : ℝ}
    (ideal : ∀ A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (R.DirectCloseCoinIdealClaim Ds), A.QueryBound (m + 2 * (n + 1)) →
      (#{σ : Perm (Block (ZMod q) rt cp) |
        R.DirectCloseCoinIdealAccepts Ds σ bound (A.run (answer σ)) ∧
        (∀ p, (A.run (answer σ)).1.1.proof = some p →
          ∀ kind a W, p.close.acc kind = some (a, W) →
            (R.steps kind).SpotAnchored (Ds kind) (A.trace (answer σ)) a W.msg
              ((A.run (answer σ)).2 kind)) ∧
        ¬ R.IdealValid (A.run (answer σ)).1.1.statement (R.directExtractionOf Ds lay C₀ ec
          ((logGame A (coinCheckM bound)).trace (answer σ)) (A.run (answer σ)).1)} : ℝ) ≤
        δ * (Fintype.card (Block (ZMod q) rt cp)).factorial)
    (given : ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) pl T,
      Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (P : α → Prop)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
      n * ε + δ +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
          fun σ tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
            P y.1 := by
  have split := share_le_add_share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
    (prover.erase []) ((D.lift prover).erase [])
    (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1)
    (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst))
    (fun σ tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
      P y.1) fun σ =>
      (D.lift_certified_ideal (answer σ) bound claimOf σ P prover).trans
        ((Interaction.prob_mono _ _ fun _ _ both =>
          (idealLaneCertified_split both.1).imp_right fun extracted => ⟨extracted, both.2⟩).trans
          (Interaction.prob_or_le _ _ _ _))
  exact split.trans (add_le_add_left (D.composed_extraction_ideal bound ideal given fits hval
    hlt har hary claimOf asks rounds) _)

variable {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- **Knowledge soundness past the first refresh with the ideal lane and the ideal step
circuits, over a uniform permutation, for the lift of every prover.** `sound` is at
`fun _ _ => True`, the hypothesis that the ideal step circuits meet. -/
theorem coin_composed_knowledge_ideal {α : Type} {lay : ∀ kind, R.Layout kind}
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
    (given : ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) pl T,
      Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
        (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + coinError R.steps rt roots err bound
        (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) :=
  D.composed_extraction_ideal bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound)
    given fits hval hlt har hary claimOf asks rounds

/-- **The same for the lift of every prover with at most `n` restorations**:
`coin_composed_knowledge_ideal` for the prover padded to `n` restorations. -/
theorem coin_composed_knowledge_ideal_atMost {α : Type} {lay : ∀ kind, R.Layout kind}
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
    (given : ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) pl T,
      Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
        ((D.lift (prover.padTo n)).erase [])
        (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + coinError R.steps rt roots err bound
        (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) :=
  D.coin_composed_knowledge_ideal sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound given fits claimOf
    (Restorer.asks_padTo asks n) (Restorer.rounds_padTo atMost)

/-- **The prover's own event over a uniform permutation, on the outputs with a property.** For
any state-restoration prover of `D.game` with at most `m` queries and `n` restorations, the
probability that the ideal final verifier accepts it with valid certificates
(`IdealLaneCertified`) on an output with the property `P` is at most `n · ε`, plus `coinError`
at `m + 2 · (n + 1) + coinCloseCalls rt bound` queries, plus the probability that the
extractor succeeds on the queries of the lift on such an output (`CoinExtracted`). -/
theorem coin_certified_knowledge_ideal_output {α : Type} {lay : ∀ kind, R.Layout kind}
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
    (given : ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) pl T,
      Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (P : α → Prop)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
          fun σ tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
            P y.1 :=
  D.composed_certified_ideal bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound)
    given fits hval hlt har hary claimOf P asks rounds

/-- **The prover's own event over a uniform permutation.** The probability that the ideal
final verifier accepts the prover with valid certificates (`IdealLaneCertified`) is at most
`n · ε`, plus `coinError`, plus the probability that the extractor succeeds on the queries of
the lift (`CoinExtracted`). -/
theorem coin_certified_knowledge_ideal {α : Type} {lay : ∀ kind, R.Layout kind}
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
    (given : ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) pl T,
      Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) :=
  (share_mono_event _ _ fun _ _ _ certified => ⟨certified, trivial⟩).trans
    ((D.coin_certified_knowledge_ideal_output (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound given fits claimOf
      (fun _ => True) asks rounds).trans
      (add_le_add_right (share_mono_event _ _ fun _ _ _ both => both.1) _))

/-- **The prover's own event, with at most `n` restorations**: `coin_certified_knowledge_ideal`
for the prover padded to `n` restorations, which is the same experiment. -/
theorem coin_certified_knowledge_ideal_atMost {α : Type} {lay : ∀ kind, R.Layout kind}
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
    (given : ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) pl T,
      Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
          ((D.lift (prover.padTo n)).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) := by
  have bounded := D.coin_certified_knowledge_ideal (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound given fits claimOf
    (Restorer.asks_padTo asks n) (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

/-- **Every prover over a uniform permutation, at a statement with no valid run, with the
ideal lane and the ideal step circuits.** Let `D` be one register with `given` on every
function whose draws fit `ε`, and take any state-restoration prover of `D.game` with at most
`m` queries and `n` restorations. The probability, over the permutation and the coins, that
the ideal final verifier accepts it with valid certificates for a claim that has no valid run
of the application (`NoValidRun`) is at most `n · ε`, plus `coinError`, plus the probability
that the extractor returns a collision of a fixed sponge on the lift's queries
(`CoinCollisionExtracted`).

The event on the left is the prover's own and reads no query. The last term is not a
quantity of the ideal model and has no bound over the permutation: the collision is of the
instance's own sponge `X.sponge`, a fixed function that the step circuits compute by rows,
and the permutation is not sampled into it. The bound with no term left is
`coin_composed_knowledge_ideal`. -/
theorem ideal_prover_no_run {α : Type} {lay : ∀ kind, R.Layout kind}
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
    (given : ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) pl T,
      Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((D.lift prover).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) :=
  (D.coin_certified_knowledge_ideal_output (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound given fits claimOf
    (fun a => R.NoValidRun (claimOf a).1.statement) asks rounds).trans
    (add_le_add_right (share_mono_event _ _ fun _ _ _ both => both.1.collision both.2) _)

/-- **The same with at most `n` restorations**: `ideal_prover_no_run` for the prover padded to
`n` restorations, which is the same experiment. -/
theorem ideal_prover_no_run_atMost {α : Type} {lay : ∀ kind, R.Layout kind}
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
    (given : ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) pl T,
      Paths pl T → PathsHashOn σ T → PathsOpenAt σ pl T) (fits : D.split.base.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) D.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
          ((D.lift (prover.padTo n)).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) := by
  have bounded := D.ideal_prover_no_run (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound given fits claimOf
    (Restorer.asks_padTo asks n) (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
