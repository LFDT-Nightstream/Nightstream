import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery
import ProtogaLattice.Proofs.Compression.Game.Completeness

/-!
# Variant R: the ideal closing lane of the direct close

Decision record: `paper/decisions/DR-048-ideal-closing-lane.md`.

`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery` bounds every prover over a uniform permutation
for a setup whose register binds on every permutation (`DirectCloseCoin.BindsOn`). A register
whose rows hash each path on one fixed function binds on that function alone, and
`degenerate_of_binds_every` shows what the hypothesis forces: the paths of every cleared table
hash on every function at once.

Here the register has no row for a path's hashes. Its rows give the shape of each path
(`PathsShapedAt`), and the final verifier checks each path's hashes on the permutation in the
clear (`PathsHashOn`). It is the construction of ePrint 2023/1646, sections 1.1.2 and 2.3: the
oracle's gates are removed, the query-answer pairs are read from the instance, and the
verifier checks them against the oracle. One setup, one game and one prover tree serve every
permutation, because no row reads the permutation. The ideal verifier is not succinct: it
holds the two tables.

* `CodePathsHashOn`, `codePathsHashOn_of_relaxed`: the clear check on the codeword's symbols,
  which the ideal direct close's check already holds.
* `DirectCloseCoin.ClearsNamed`, `BindsShape`, `BindsGiven`, `BindsShape.given`, `BindsOn.shape`,
  `bindsShape_of_shaped`, `deployed_gives_ideal`: **the ideal lane's binding**, what it gives on
  each function, and that the deployed register has it with the clear check on its own
  function.
* `degenerate_of_binds_every`: what `∀ σ, S.BindsOn σ` forces on a cleared transcript.
* `argument_avoids_given`, `game_avoids_given`, `game_avoids_code`: the game.
* `IdealLaneExtractionFails`, `IdealLaneCertified`: **the events**, with the clear check.
* `restores_le_add_given`, `extraction_at_given`, `lifted_extraction_at_given`,
  `composed_extraction_ideal`, `composed_certified_ideal`: the game half and the composition
  over a uniform permutation.
* `coin_composed_knowledge_ideal`, `coin_composed_knowledge_ideal_atMost`: **knowledge
  soundness over a uniform permutation for the lift of every prover.**
* `coin_certified_knowledge_ideal`, `coin_certified_knowledge_ideal_atMost`,
  `ideal_prover_no_run`, `ideal_prover_no_run_atMost`: **the same for the prover's own
  event**, and at a statement with no valid run of the application.

Two forms, and what each leaves. Knowledge soundness (`coin_composed_knowledge_ideal`) leaves no
term: the extractor fails with probability at most `n · ε + coinError`, where it succeeds by
returning a run or a collision of one of the instance's sponges. The form at a statement with
no valid run (`ideal_prover_no_run`) leaves the probability that the extractor returns such a
collision (`CoinCollisionExtracted`). That term is not a quantity of the ideal model. The
state hash and the pending, accumulator and export digests are on the instance's own sponge
`X.sponge`, a fixed function that the step circuits compute by rows, and the sampled
permutation is used by the trees, the spot sponge and the certificates alone. So the term has
no bound over the permutation: it is zero exactly when the fixed sponges have no collision,
which no sampled permutation supplies. An instance whose state hash is on the sampled
permutation would need step circuits that compute that permutation by rows, and for a hash
that rows compute this file's own `degenerate_of_binds_every` shows what every permutation at
once forces. Collision resistance of the fixed sponges is a separate assumption.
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
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E Y : Type}

/-- The paths hash on `O` to the symbols of the message's codeword at the positions that the
elements `l` name: the part of `SpotAcceptsAt` that reads the permutation. -/
def CodePathsHashOn (O : Block (ZMod q) rt cp → Block (ZMod q) rt cp)
    (l : CircuitKind → List (ZMod q)) (T : R.CloseTranscript Ds E) : Prop :=
  ∀ kind a w c, T.opening.first kind = some (a, w, c) →
    ∀ j, (R.steps kind).acc.VerifiesOn O a.root
      ((R.steps kind).coords ((R.steps kind).step.code.encode w (R.placesAt Ds l kind j)))
      (T.body.paths kind j)

/-- The ideal direct close at given positions holds the clear check of the paths. -/
theorem codePathsHashOn_of_relaxed [Fact (NonSquare q r)] [NeZero N]
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {l : CircuitKind → List (ZMod q)}
    {T : R.CloseTranscript Ds E} (relaxed : R.DirectCloseRelaxed Ds O l T.claim) :
    CodePathsHashOn O l T := fun kind a w c h j =>
  ((relaxed.2 _ rfl).1 kind a ⟨w, T.body.paths kind⟩ (by
    change (T.opening.first kind).map (fun f => (f.1, (⟨f.2.1, T.body.paths kind⟩ :
      (R.steps kind).SpotOpening (Ds kind)))) = _
    rw [h]
    rfl)).2.1 j

namespace DirectCloseCoin

variable [Field E] [Fintype E] [DecidableEq E] [Algebra E K] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- The hypothesis of `binds`: the rows clear, and a named message agrees with the table. -/
def ClearsNamed (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch' : E) : Prop :=
  (∀ j, (∀ i < 2 ^ (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).n,
        (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).residual
          ((S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).lane j)
          ((S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).columns S.wVars
            (S.table f m)
            (S.weights (CompactView.at pl (S.opening f) (S.shown f m) point batch'))) i = 0) ∧
      ∀ i < 2 ^ (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).n,
        (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).residual
          ((S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).ccs j)
          ((S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).columns S.wVars
            (S.table f m)
            (S.weights (CompactView.at pl (S.opening f) (S.shown f m) point batch'))) i = 0) ∧
    ∃ at' : List E, ∃ msg : S.Named,
      at'.length = (S.batch (CompactView.at pl (S.opening f) (S.shown f m) point batch')).n ∧
      ∀ c e, cubeSum S.wVars (fun x => S.table f m x *
          S.forms (CompactView.at pl (S.opening f) (S.shown f m) point batch') at' c e x) =
        S.named (CompactView.at pl (S.opening f) (S.shown f m) point batch') msg c e

/-- **The ideal lane's binding**: no permutation is read. -/
def BindsShape : Prop :=
  ∀ pl f point m batch', S.ClearsNamed pl f point m batch' →
    LaneChecked (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      PathsShapedAt pl (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      JointAcceptedAt S.generator pl
        (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E)

/-- **Binding on `σ` given the clear path check on `σ`.** -/
def BindsGiven (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) : Prop :=
  ∀ pl f point m batch', S.ClearsNamed pl f point m batch' →
    LaneChecked (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      (PathsHashOn σ (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) →
        PathsOpenAt σ pl (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E)) ∧
      JointAcceptedAt S.generator pl
        (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E)

omit [DecidableEq K] in
/-- The ideal lane binds, given the clear check, on every function at once. -/
theorem BindsShape.given {S : R.DirectCloseCoin Ds Shown O E Paths} (shape : BindsShape S)
    (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) : S.BindsGiven σ :=
  fun pl f point m batch' clears =>
    ⟨(shape pl f point m batch' clears).1,
      fun hashed => pathsOpenAt_iff.mpr ⟨(shape pl f point m batch' clears).2.1, hashed⟩,
      (shape pl f point m batch' clears).2.2⟩

omit [DecidableEq K] in
/-- The deployed lane's binding on one function gives the ideal lane's binding. -/
theorem BindsOn.shape {S : R.DirectCloseCoin Ds Shown O E Paths}
    {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (binds : BindsOn S σ) : S.BindsShape :=
  fun pl f point m batch' clears =>
    ⟨(binds pl f point m batch' clears.1 clears.2).1,
      (pathsOpenAt_iff.mp (binds pl f point m batch' clears.1 clears.2).2.1).1,
      (binds pl f point m batch' clears.1 clears.2).2.2⟩

omit [DecidableEq K] in
/-- **What `∀ σ, S.BindsOn σ` forces.** A setup whose rows do not read the function and that
binds on every function has, for every table that clears its batch, paths whose hashes are
right on every function at once. -/
theorem degenerate_of_binds_every {S : R.DirectCloseCoin Ds Shown O E Paths}
    (binds : ∀ σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp, S.BindsOn σ)
    {pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool} {f : S.First} {point : Fin ℓz → E}
    {m : S.Main} {batch' : E} (clears : S.ClearsNamed pl f point m batch') :
    ∀ σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp,
      PathsHashOn σ (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) :=
  fun σ => (pathsOpenAt_iff.mp (binds σ pl f point m batch' clears.1 clears.2).2.1).2

omit [DecidableEq K] in
/-- **A register with no row for a path's hashes has the ideal lane's binding**: it is the
setup's field `binds`. -/
theorem bindsShape_of_shaped
    (S : R.DirectCloseCoin Ds Shown O E fun pl T => PathsShapedAt pl T) : S.BindsShape :=
  fun pl f point m batch' clears => S.binds pl f point m batch' clears.1 clears.2

omit [DecidableEq K] in
/-- **The deployed register at its own function.** A setup whose rows hash each path on `O`
has, for every table that clears its batch, the ideal lane's conclusions and the clear check
of the paths on `O`. This is one direction for one table: a table that clears the deployed
batch has what the ideal lane's binding and the clear check on `O` give. That a table of the
ideal lane whose paths hash on `O` completes to one of the deployed lane is not proved, so the
two games are not shown to accept the same provers. On another function the deployed rows say
nothing of the paths' hashes. -/
theorem deployed_gives_ideal (S : R.DirectCloseCoin Ds Shown O E)
    {pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool} {f : S.First} {point : Fin ℓz → E}
    {m : S.Main} {batch' : E} (clears : S.ClearsNamed pl f point m batch') :
    (LaneChecked (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      PathsShapedAt pl (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) ∧
      JointAcceptedAt S.generator pl
        (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E)) ∧
    PathsHashOn O (⟨S.opening f, point, S.body f m, batch'⟩ : R.CloseTranscript Ds E) :=
  ⟨BindsOn.shape (σ := O) S.binds pl f point m batch' clears,
    (pathsOpenAt_iff.mp (S.binds pl f point m batch' clears.1 clears.2).2.1).2⟩

omit [DecidableEq K] in
/-- **What an accepted argument shows of the two tables, given the clear check**, on a path
that avoids the bad sets: the lanes' checks, the paths on `σ` when their hashes are right on
`σ`, the check on each accumulator's two tables, and each bundled claim. -/
theorem argument_avoids_given {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (binds : S.BindsGiven σ) (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    (S.argument pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧
        (PathsHashOn σ (S.transcript f point m batch) →
          PathsOpenAt σ pl (S.transcript f point m batch)) ∧
        JointAcceptedAt S.generator pl (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) := by
  intro ζ ζgood
  have ends : ∀ at' : List E, at'.length = (S.batch (S.view pl f point m batch)).n →
      (S.toCompact.side (S.transcript f point m batch) ζ).truth
          (at'.take (S.toCompact.side (S.transcript f point m batch) ζ).rounds) =
        S.finish (S.view pl f point m batch) ζ at' fun c e =>
          cubeSum S.wVars fun x =>
            S.table f m x * S.forms (S.view pl f point m batch) at' c e x := by
    intro at' full
    unfold finish DirectCloseCompact.side
    dsimp only
    congr 1
    funext kind
    have ended := S.bundle_end pl f point m batch kind at' full
    have accs : (S.view pl f point m batch).accs kind = ((S.opening f).first kind).map fun a =>
        (⟨a.1.claim.α, a.1.claim.τ, a.1.claim.η⟩ : AccShown K (ℓ₀ + ℓ₁) ν) := rfl
    rw [accs]
    change (match (S.opening f).first kind with
      | none => fun _ => (0 : K)
      | some _ => S.bundleTruth (S.transcript f point m batch) kind) _ = _
    rcases h : (S.opening f).first kind with _ | a
    · rfl
    · exact ended (by rw [h]; rfl)
  refine (sharedGame_avoids (S.degrees _) (S.fits _)
    (S.toCompact.side_truth (S.transcript f point m batch) ζ) (S.rounds _) S.two
    (S.forms_lanes _) ends).mono fun ok shown accept => ?_
  obtain ⟨rows, sideTrue, named⟩ := shown accept
  obtain ⟨lanes, paths, joint⟩ := binds pl f point m batch ⟨rows, named⟩
  refine ⟨lanes, paths, joint, fun kind a w c h => ?_⟩
  have each := S.toCompact.claimed_of_mix (S.transcript f point m batch) ζgood sideTrue kind
  unfold claimedOf DirectCloseCompact.truthOf at each
  rw [h] at each
  rw [← S.bundle_start _ kind a w c h]
  exact each.symm

/-- On each path of the game that avoids the bad sets, an accepted transcript whose paths hash
on `σ` has the relaxed predicate on `σ`, and it is spot-checked. -/
theorem game_avoids_given {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (binds : S.BindsGiven σ) :
    S.game.Avoids fun res => ∀ T, res = some T →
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
  refine (S.argument_avoids_given binds (R.placesAt Ds x.lists) f point m batch).mono
    fun ok shown T hT => ?_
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

/-- On each path of the game of a setup with the ideal lane's binding that avoids the bad sets,
an accepted transcript whose paths hash on `σ` to the symbols of the message's codeword at the
drawn positions has the relaxed predicate on `σ`. The hypothesis is the part of
`SpotAcceptsAt` that the ideal direct close's check `coinCheckM` computes with the tree's
calls, so the event of the compiled verifier with its check already holds it. -/
theorem game_avoids_code (shape : S.BindsShape)
    (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp) :
    S.game.Avoids fun res => ∀ T, res = some T →
      (CodePathsHashOn σ T.coins.lists T.close →
        R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim) ∧ SpotChecked T := by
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
  refine (S.argument_avoids_given (BindsShape.given shape σ) (R.placesAt Ds x.lists) f point m
    batch).mono fun ok shown T hT => ?_
  split_ifs at hT with accepted
  obtain rfl := Option.some.inj hT
  obtain ⟨lanes, paths, joint, bundled⟩ := shown accepted
  have claimed : JointClaimedAt S.generator (R.placesAt Ds x.lists)
      (S.transcript f point m batch) := fun kind a w c h => by
    by_contra false_claim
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
  refine ⟨fun coded => directCloseRelaxed_of_checks (g := S.generator) lanes
    (paths fun kind a w c h j => ?_) bundled claimed, fun kind a w c h far => ?_⟩
  · have opened := coded kind a w c h j
    rw [(claimed kind a w c h).2.2 j] at opened
    exact opened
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

end DirectCloseCoin

variable (R Ds) in
/-- **The event of the ideal lane**: `CoinExtractionFails`, and the accepted transcript's paths
hash on `σ`. The second part is the clear check of the ideal final verifier, which reads the
two tables and the permutation. -/
def IdealLaneExtractionFails [NeZero N] [Fact (NonSquare q r)] [DecidableEq K]
    (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp))
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)) (y : Y) : Prop :=
  R.CoinExtractionFails lay C₀ ec bound res claimOf σ tr y ∧
    ∀ T, res y = some (some T) → PathsHashOn σ T.close

variable (R Ds) in
/-- **The ideal final verifier accepts with valid certificates**, on the permutation `σ` and
the output `y`: `CoinCertified`, and the accepted transcript's paths hash on `σ`. It reads no
query of the prover. -/
def IdealLaneCertified [NeZero N] [Fact (NonSquare q r)] [DecidableEq K]
    (bound : CircuitKind → ℕ) (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp)) (y : Y) : Prop :=
  R.CoinCertified Ds bound res claimOf σ y ∧
    ∀ T, res y = some (some T) → PathsHashOn σ T.close

/-- **Accepted by the ideal final verifier with valid certificates: the extractor fails or it
succeeds.** -/
theorem idealLaneCertified_split [NeZero N] [Fact (NonSquare q r)] [DecidableEq K]
    {lay : ∀ kind, R.Layout kind} {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    {bound : CircuitKind → ℕ} {res : Y → Option (Option (R.CoinTranscript Ds E))}
    {claimOf : Y → R.DirectCloseIdealClaim Ds} {σ : Perm (Block (ZMod q) rt cp)}
    {tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp)} {y : Y}
    (certified : R.IdealLaneCertified Ds bound res claimOf σ y) :
    R.IdealLaneExtractionFails Ds lay C₀ ec bound res claimOf σ tr y ∨
      R.CoinExtracted Ds lay C₀ ec bound res claimOf σ tr y :=
  (coinCertified_iff.mp certified.1).imp_left fun fails => ⟨fails, certified.2⟩

/-- An event that implies another on each oracle has at most its probability over the
oracles. -/
theorem share_mono_event {T' F' α : Type} {Ω : Type} [Fintype Ω] (ans : Ω → T' → F')
    (I : Interaction T' F' α) {E₁ E₂ : Ω → List (T' × F') → α → Prop}
    (each : ∀ ω tr a, E₁ ω tr a → E₂ ω tr a) : share ans I E₁ ≤ share ans I E₂ :=
  div_le_div_of_nonneg_right
    (Finset.sum_le_sum fun ω _ => Interaction.prob_mono (ans ω) I (each ω)) (Nat.cast_nonneg _)

namespace DirectCloseCoin

variable [Field E] [Fintype E] [DecidableEq E] [Algebra E K] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {Shown : Type}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

/-- **The composition on one function, given the clear check.** `restores_le_add` for a
register that binds on `σ` given the clear check of the paths on `σ`: an accepted transcript
whose paths hash on `σ` has the relaxed predicate on `σ`. -/
theorem restores_le_add_given {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E Paths) {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (binds : S.BindsGiven σ) {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp}
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y} {queries : ℕ}
    (run : Restores O' res S.withLog.game S.LogLegal [] queries [] I)
    (Fails : QueryLog q rt cp → Y → Prop) :
    prob O' I Fails ≤ queries * ε + prob O' I fun tr y => (∀ b, res y = some b →
        (∀ T, b = some T →
          (PathsHashOn σ T.close → R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim) ∧
            SpotChecked T) ∧
        ∀ T, b = some T → WordAnchored tr T) ∧ Fails tr y :=
  run.prob_le_add _ (fun tr b => ∀ T, b = some T → WordAnchored tr T)
    (S.withLog.game_avoids_given fun pl f => binds pl f.1)
    (S.withLog.game_densityLe (S.withLog_fits fits) hval hlt) fits.nonneg
    (fun _ _ _ _ legal walked => S.walk_anchored legal walked) Fails

/-- **The game half on one permutation, for the ideal lane.** -/
theorem extraction_at_given {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E Paths) {σ : Perm (Block (ZMod q) rt cp)}
    (binds : S.BindsGiven σ) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    {I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y}
    {queries : ℕ} (run : Restores (answer σ) res S.withLog.game S.LogLegal [] queries [] I) :
    prob (answer σ) I (R.IdealLaneExtractionFails Ds lay C₀ ec bound res claimOf σ) ≤
      queries * ε + prob (answer σ) I (R.AnchoredExtractionFails lay C₀ ec bound res claimOf σ) :=
  (S.restores_le_add_given binds fits hval hlt res run
    (R.IdealLaneExtractionFails Ds lay C₀ ec bound res claimOf σ)).trans
    (add_le_add_right (Interaction.prob_mono _ _ fun _ _ both =>
      ⟨fun T hres => ⟨((both.1 _ hres).1 T rfl).1 (both.2.2 T hres),
        ((both.1 _ hres).1 T rfl).2, (both.1 _ hres).2 T rfl⟩, both.2.1⟩) _)

/-- **The game half on one permutation, for the lift of any prover, with the ideal lane.** -/
theorem lifted_extraction_at_given {α : Type} {lay : ∀ kind, R.Layout kind}
    {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
    {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
    (bound : CircuitKind → ℕ) {ε : ℝ} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E Paths) {σ : Perm (Block (ZMod q) rt cp)}
    (binds : S.BindsGiven σ) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    {n : ℕ} (rounds : prover.Rounds n) :
    prob (answer σ) ((S.lift prover).erase [])
        (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) ≤
      n * ε + prob (answer σ) ((S.lift prover).erase [])
        (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ) :=
  extraction_at_given bound S binds fits hval hlt Prod.snd (claimOf ∘ Prod.fst)
    (S.lift_restores har hary (answer σ) rounds)

open Classical in
/-- **The composed bound over a uniform permutation, for the lift of any prover, with the
ideal lane.** One setup's data, one game, one prover tree. The register's rows read no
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E Paths)
    (shape : S.BindsShape) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
        (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + δ :=
  (share_le_add (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) _ _
    (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst))
    fun σ => lifted_extraction_at_given bound S (BindsShape.given shape σ) fits hval hlt har hary claimOf
      rounds).trans
    (add_le_add_right (anchored_extraction_share_le bound ideal Prod.snd (claimOf ∘ Prod.fst) _
      (Restorer.asks_erase (S.lift_asks asks rounds) [])) _)

/-- **The lift is accepted by the ideal final verifier at least as often as the prover**, with
valid certificates and any property `P` of the output, on every oracle and for the clear check
on any permutation. The clear check reads the two tables, which the lift keeps. -/
theorem lift_certified_ideal {α : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E Paths)
    (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp) (bound : CircuitKind → ℕ)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (σ : Perm (Block (ZMod q) rt cp)) (P : α → Prop)
    (prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α) :
    prob O' (prover.erase [])
        (fun _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
      prob O' ((S.lift prover).erase [])
        fun _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1 :=
  (Interaction.prob_mono _ _ fun _ _ ⟨⟨⟨T, result, claim, certs⟩, hashed⟩, holds⟩ =>
      ⟨T, result, claim, certs, hashed T result, holds⟩).trans
    ((S.lift_le O' (fun a close _ => (claimOf a).1 = close.claim ∧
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
Let `S` be one setup's data with the ideal lane's binding whose draws fit `ε`, and take any
state-restoration prover of `S.game` with at most `m` queries and `n` restorations. The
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E Paths)
    (shape : S.BindsShape) (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (P : α → Prop)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
      n * ε + δ +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
          fun σ tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
            P y.1 := by
  have split := share_le_add_share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
    (prover.erase []) ((S.lift prover).erase [])
    (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1)
    (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst))
    (fun σ tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
      P y.1) fun σ =>
      (S.lift_certified_ideal (answer σ) bound claimOf σ P prover).trans
        ((Interaction.prob_mono _ _ fun _ _ both =>
          (idealLaneCertified_split both.1).imp_right fun extracted => ⟨extracted, both.2⟩).trans
          (Interaction.prob_or_le _ _ _ _))
  exact split.trans (add_le_add_left (composed_extraction_ideal bound ideal S shape fits hval
    hlt har hary claimOf asks rounds) _)

end DirectCloseCoin

section Knowledge

variable {Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K]
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E Paths)
    (shape : S.BindsShape) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
        (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + coinError R.steps rt roots err bound
        (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) :=
  DirectCloseCoin.composed_extraction_ideal bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound)
    S shape fits hval hlt har hary claimOf asks rounds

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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E Paths)
    (shape : S.BindsShape) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
        ((S.lift (prover.padTo n)).erase [])
        (R.IdealLaneExtractionFails Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) ≤
      n * ε + coinError R.steps rt roots err bound
        (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) :=
  coin_composed_knowledge_ideal sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound S shape fits claimOf
    (Restorer.asks_padTo asks n) (Restorer.rounds_padTo atMost)

/-- **The prover's own event over a uniform permutation, on the outputs with a property.** For
any state-restoration prover of `S.game` with at most `m` queries and `n` restorations, the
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E Paths)
    (shape : S.BindsShape) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds) (P : α → Prop)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧ P y.1) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
          fun σ tr y => R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst) σ tr y ∧
            P y.1 :=
  DirectCloseCoin.composed_certified_ideal bound
    (fun _ hA => R.coinClose_knowledgeSound_trace sound ranged hsys hcap hq hstep hfl hfn hal
      han hfr had har haa hr hw hmid hA bound)
    S shape fits hval hlt har hary claimOf P asks rounds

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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E Paths)
    (shape : S.BindsShape) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) :=
  (share_mono_event _ _ fun _ _ _ certified => ⟨certified, trivial⟩).trans
    ((coin_certified_knowledge_ideal_output (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound S shape fits claimOf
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E Paths)
    (shape : S.BindsShape) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
          ((S.lift (prover.padTo n)).erase [])
          (R.CoinExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) := by
  have bounded := coin_certified_knowledge_ideal (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound S shape fits claimOf
    (Restorer.asks_padTo asks n) (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

/-- **Every prover over a uniform permutation, at a statement with no valid run, with the
ideal lane and the ideal step circuits.** Let `S` be one setup's data with the ideal lane's
binding whose draws fit `ε`, and take any state-restoration prover of `S.game` with at most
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E Paths)
    (shape : S.BindsShape) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (rounds : prover.Rounds n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift prover).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) :=
  (coin_certified_knowledge_ideal_output (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound S shape fits claimOf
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
    {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E Paths)
    (shape : S.BindsShape) (fits : S.Fits ε)
    (claimOf : α → R.DirectCloseIdealClaim Ds)
    {prover : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game α}
    (asks : prover.Asks m) (atMost : prover.AtMost n) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (prover.erase [])
        (fun σ _ y => R.IdealLaneCertified Ds bound Prod.snd (claimOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (claimOf y.1).1.statement) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
          ((S.lift (prover.padTo n)).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (claimOf ∘ Prod.fst)) := by
  have bounded := ideal_prover_no_run (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal
    han hfr had har haa hr hw hmid hary hval hlt bound S shape fits claimOf
    (Restorer.asks_padTo asks n) (Restorer.rounds_padTo atMost)
  rwa [Restorer.erase_padTo] at bounded

end Knowledge


end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
