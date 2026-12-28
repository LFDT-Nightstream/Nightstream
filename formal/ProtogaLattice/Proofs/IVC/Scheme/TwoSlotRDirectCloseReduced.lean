import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseShell

/-!
# Variant R: a second register on the two tables of a setup, and its game

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 3. A setup
`DirectCloseCoin` fixes the two messages, the two tables that they hold and one register on the
packed table, with one sum-check of the setup's degree. `DirectCloseCoin.Reduced` is a second
register on the same packed table: its own batch, weights, round encoding and named values, of
its own degree, and its own sums for the bundled claims. The game around its argument has the
first game's messages before the argument and the first game's conclusion.

Against the fields of `DirectCloseCoin`:

* `sideTruth` reads both messages, where `bundleTruth` reads the two tables. A sum of a lower
  degree reads cells that only the main message holds, the cubes among them.
* `binds` gives that each kind's sum starts at the bundled sum of the accumulator's message,
  for a table that clears the batch. `bundle_start` asks it of every table. A sum over
  committed cubes is the bundled sum only when the cubes are the cubes.

* `DirectCloseCoin.Reduced`: **the second register.**
* `Reduced.argument`, `Reduced.game`: **its argument and its game.**
* `Reduced.argument_avoids`, `Reduced.game_avoids`: what an accepted run shows off the bad sets:
  the relaxed predicate `DirectCloseRelaxed` and the spot check, as the first game.
* `Reduced.Fits`, `Reduced.Fits.of_sizes`, `Reduced.game_densityLe`, `Reduced.sound`: the
  draws' sizes and **knowledge with ideal openings**, `Q · ε`.
* `Reduced.game_avoids_clear`, `Reduced.sound_clear`, `Reduced.real_sound_clear`: on a setup
  with no hash accumulator, **knowledge for the clear final verifier**, with ideal openings and
  with Akita's.
* `Reduced.Clears`, `Reduced.Lossless`, `Reduced.argument_complete`, `Reduced.game_complete`,
  `Reduced.game_complete_prob`: **the game accepts** a prover whose table clears the second
  register.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type}
  [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}

/-- **A second register on the two tables of the setup `S`.**

* `batch`, `weights`, `forms`, `forms_lanes`, `degrees`, `fits`, `rounds`: the batch of a view
  on `lanes` lanes of `values` named values, of degree at most `degree`, and what the verifier
  evaluates at the sum-check's point.
* `codec`, `Named`, `named`: the encoding of a round's message and the message of the named
  values.
* `sideTruth`, `sideRound`, `side_rounds`, `sideEnd`, `side_end`: for each kind a sum over the
  rows of the kind's system with true rounds of degree at most `degree`, and what it ends in of
  the named values.
* `binds`: a table that clears the batch has the lanes' checks, the paths and the check on
  each accumulator's two tables, and each kind's sum starts at the bundled sum of the
  accumulator's message. -/
structure Reduced (S : R.DirectCloseCoin Ds Shown O E Paths) where
  lanes : ℕ
  values : ℕ
  degree : ℕ
  positive : 1 ≤ degree
  batch : R.CompactView Ds Shown E → DirectBatch E lanes values
  weights : R.CompactView Ds Shown E → Fin lanes → Fin values → ℕ → ℕ → E
  codec : ∀ V, (Fin (batch V).n → E) → RoundCodec E degree
  degrees : ∀ V, (batch V).Degree
  fits : ∀ V, (batch V).d ≤ degree
  rounds : ∀ V, ℓ₀ + ℓ₁ ≤ (batch V).n
  forms : R.CompactView Ds Shown E → List E → Fin lanes → Fin values → ℕ → E
  forms_lanes : ∀ V point j e x, forms V point ((batch V).run j) e x =
    mle point fun i => weights V ((batch V).run j) e i x
  Named : Type
  named_nonempty : Nonempty Named
  named : R.CompactView Ds Shown E → Named → Fin lanes → Fin values → E
  sideTruth : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → S.First → (Fin ℓz → E) →
    S.Main → E → CircuitKind → List K → K
  sideRound : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → S.First → (Fin ℓz → E) →
    S.Main → E → CircuitKind → List K → Polynomial K
  side_rounds : ∀ pl f point m batch' kind, RoundTruth degree (ℓ₀ + ℓ₁)
    (sideTruth pl f point m batch' kind) (sideRound pl f point m batch' kind)
  sideEnd : R.CompactView Ds Shown E → CircuitKind → List E → (Fin lanes → Fin values → E) → K
  side_end : ∀ pl f point m batch' kind (at' : List E),
    at'.length = (batch (S.view pl f point m batch')).n →
    ((S.opening f).first kind).isSome →
    sideTruth pl f point m batch' kind (embed (at'.take (ℓ₀ + ℓ₁))) =
      sideEnd (S.view pl f point m batch') kind at'
        fun c e => cubeSum S.wVars fun x => S.table f m x *
          forms (S.view pl f point m batch') at' c e x
  binds : ∀ pl f point m batch',
    (∀ j, (∀ i < 2 ^ (batch (S.view pl f point m batch')).n,
        (batch (S.view pl f point m batch')).residual
          ((batch (S.view pl f point m batch')).lane j)
          ((batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (weights (S.view pl f point m batch'))) i = 0) ∧
      ∀ i < 2 ^ (batch (S.view pl f point m batch')).n,
        (batch (S.view pl f point m batch')).residual
          ((batch (S.view pl f point m batch')).ccs j)
          ((batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (weights (S.view pl f point m batch'))) i = 0) →
    (∃ at' : List E, ∃ msg : Named,
      at'.length = (batch (S.view pl f point m batch')).n ∧
      ∀ c e, cubeSum S.wVars (fun x => S.table f m x *
          forms (S.view pl f point m batch') at' c e x) =
        named (S.view pl f point m batch') msg c e) →
    LaneChecked (S.transcript f point m batch') ∧
      Paths pl (S.transcript f point m batch') ∧
      JointAcceptedAt S.generator pl (S.transcript f point m batch') ∧
      ∀ kind a w c, (S.opening f).first kind = some (a, w, c) →
        sideTruth pl f point m batch' kind [] =
          (R.steps kind).step.system.bundle a.claim.τ a.claim.x w

namespace Reduced

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Reduced)

instance : Nonempty D.Named := D.named_nonempty

/-- A kind's sum, and the zero sum for a kind with no hash accumulator. -/
noncomputable def truthOf (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) (kind : CircuitKind) : List K → K :=
  match (S.opening f).first kind with
  | none => fun _ => 0
  | some _ => D.sideTruth pl f point m batch kind

/-- A kind's true round polynomials, and zero for a kind with no hash accumulator. -/
noncomputable def roundOf (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) (kind : CircuitKind) :
    List K → Polynomial K :=
  match (S.opening f).first kind with
  | none => fun _ => 0
  | some _ => D.sideRound pl f point m batch kind

omit [DecidableEq K] in
theorem roundTruth_of (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) (kind : CircuitKind) :
    RoundTruth D.degree (ℓ₀ + ℓ₁) (D.truthOf pl f point m batch kind)
      (D.roundOf pl f point m batch kind) := by
  unfold truthOf roundOf
  rcases (S.opening f).first kind with _ | a
  · exact RoundTruth.zero _ _
  · exact D.side_rounds pl f point m batch kind

/-- **The bad set of the mixing challenge**: the roots of the polynomial of the coordinate
claims' errors. -/
noncomputable def mixBad (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) : Finset E :=
  zeros (Lib.coeffPoly fun j : Fin (S.coords + S.coords) =>
    S.coord (S.toCompact.slot j).2 (claimedOf (S.transcript f point m batch) (S.toCompact.slot j).1 -
      D.truthOf pl f point m batch (S.toCompact.slot j).1 []))

/-- **The side claim of the second register's sum-check**: both kinds' claims, mixed. -/
noncomputable def side (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch ζ : E) : SideClaim E where
  rounds := ℓ₀ + ℓ₁
  claim := S.toCompact.mix ζ (claimedOf (S.transcript f point m batch))
  truth at' := S.toCompact.mix ζ fun kind => D.truthOf pl f point m batch kind (embed at')
  round at' := ∑ j : Fin (S.coords + S.coords),
    C (ζ ^ (j : ℕ)) * mapCoeffs (S.coord (S.toCompact.slot j).2)
      (D.roundOf pl f point m batch (S.toCompact.slot j).1 (embed at'))

omit [DecidableEq K] in
theorem side_truth (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch ζ : E) :
    RoundTruth D.degree (D.side pl f point m batch ζ).rounds (D.side pl f point m batch ζ).truth
      (D.side pl f point m batch ζ).round :=
  RoundTruth.sum univ fun j _ =>
    ((D.roundTruth_of pl f point m batch (S.toCompact.slot j).1).restrict
      (S.coord (S.toCompact.slot j).2)).const_mul _

/-- **What the side claim ends in**: the mix of each kind's `sideEnd` of the named values. -/
noncomputable def finish (V : R.CompactView Ds Shown E) (ζ : E) (at' : List E)
    (v : Fin D.lanes → Fin D.values → E) : E :=
  S.toCompact.mix ζ fun kind => match V.accs kind with
    | none => 0
    | some _ => D.sideEnd V kind at' v

/-- **The second register's argument on the two tables at the positions `pl`**: the mixing
challenge, then one sum-check for the batch and both kinds' sums, the named values, and the
scalar main sum-check. -/
noncomputable def argument : S.Argument := fun pl f point m batch =>
  .draw E (D.mixBad pl f point m batch) fun ζ =>
    sharedGame (D.batch (S.view pl f point m batch)) (D.weights (S.view pl f point m batch))
      (S.table f m) S.wVars (D.codec (S.view pl f point m batch))
      (D.side pl f point m batch ζ) (D.forms (S.view pl f point m batch))
      (D.finish (S.view pl f point m batch) ζ) D.Named (D.named (S.view pl f point m batch))

/-- **The game of the second register**: the first game's moves around the second register's
argument. -/
noncomputable def game : Game (Option (R.CoinTranscript Ds E)) :=
  S.gameWith D.argument

omit [DecidableEq K] in
theorem side_ends (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch ζ : E) (at' : List E)
    (full : at'.length = (D.batch (S.view pl f point m batch)).n) :
    (D.side pl f point m batch ζ).truth (at'.take (D.side pl f point m batch ζ).rounds) =
      D.finish (S.view pl f point m batch) ζ at' fun c e =>
        cubeSum S.wVars fun x =>
          S.table f m x * D.forms (S.view pl f point m batch) at' c e x := by
  unfold finish side
  dsimp only
  congr 1
  funext kind
  have ended := D.side_end pl f point m batch kind at' full
  have accs : (S.view pl f point m batch).accs kind = ((S.opening f).first kind).map fun a =>
      (⟨a.1.claim.α, a.1.claim.τ, a.1.claim.η⟩ : AccShown K (ℓ₀ + ℓ₁) ν) := rfl
  rw [accs]
  unfold truthOf
  rcases h : (S.opening f).first kind with _ | a
  · rfl
  · exact ended (by rw [h]; rfl)

/-- Outside the bad set of the mixing challenge, a true mixed claim has each kind's claim
true. -/
theorem claimed_of_mix (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) {ζ : E}
    (good : ζ ∉ D.mixBad pl f point m batch)
    (same : S.toCompact.mix ζ (claimedOf (S.transcript f point m batch)) =
      S.toCompact.mix ζ fun kind => D.truthOf pl f point m batch kind []) (kind : CircuitKind) :
    claimedOf (S.transcript f point m batch) kind = D.truthOf pl f point m batch kind [] := by
  by_contra differ
  apply good
  obtain ⟨i, nonzero⟩ : ∃ i, S.coord i (claimedOf (S.transcript f point m batch) kind -
      D.truthOf pl f point m batch kind []) ≠ 0 := by
    by_contra none
    push Not at none
    exact differ (sub_eq_zero.mp (S.coord_faithful _ none))
  have slotted : ∃ j, S.toCompact.slot j = (kind, i) := by
    cases kind
    · exact ⟨Fin.castAdd _ i, Fin.append_left _ _ i⟩
    · exact ⟨Fin.natAdd _ i, Fin.append_right _ _ i⟩
  obtain ⟨j, hj⟩ := slotted
  have hpoly := coeffPoly_ne_zero_of_exists (c := fun j : Fin (S.coords + S.coords) =>
    S.coord (S.toCompact.slot j).2 (claimedOf (S.transcript f point m batch)
      (S.toCompact.slot j).1 - D.truthOf pl f point m batch (S.toCompact.slot j).1 []))
    ⟨j, by rw [hj]; exact nonzero⟩
  rw [mixBad, zeros, ite_eq_right hpoly]
  refine mem_filter.mpr ⟨mem_univ _, ?_⟩
  rw [Lib.coeffPoly_eval]
  have zero := sub_eq_zero.mpr same
  rw [S.toCompact.mix_sub] at zero
  rw [← zero]
  exact Finset.sum_congr rfl fun j _ => mul_comm _ _

/-- **What an accepted run of the second register's argument shows**, on a path that avoids the
bad sets: the lanes' checks, the paths, the check on each accumulator's two tables, and each
bundled claim. -/
theorem argument_avoids (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) :
    (D.argument pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧
        Paths pl (S.transcript f point m batch) ∧
        JointAcceptedAt S.generator pl (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch) := by
  intro ζ ζgood
  refine (sharedGame_avoids (D.degrees _) (D.fits _) (D.side_truth pl f point m batch ζ)
    (D.rounds _) S.two (D.forms_lanes _) (D.side_ends pl f point m batch ζ)).mono
    fun ok shown accept => ?_
  obtain ⟨rows, sideTrue, named⟩ := shown accept
  obtain ⟨lanes, paths, joint, starts⟩ := D.binds pl f point m batch rows named
  refine ⟨lanes, paths, joint, fun kind a w c h => ?_⟩
  have each := D.claimed_of_mix pl f point m batch ζgood sideTrue kind
  have held : (S.opening f).first kind = some (a, w, c) := h
  unfold claimedOf truthOf at each
  rw [h] at each
  rw [← starts kind a w c held]
  exact each.symm

/-- **The sizes of the second game's draws**, each at most `ε`: the three draws outside the
argument, the mixing challenge, a draw of the second register's sum-check, and a draw of the
scalar main sum-check. -/
structure Fits (ε : ℝ) : Prop where
  shell : ShellFits (R := R) (Ds := Ds) (E := E) ε
  mix : ((S.coords + S.coords : ℕ) : ℝ) / Fintype.card E ≤ ε
  shared : ∀ V, (((D.batch V).n + D.degree + (D.batch V).members : ℕ) : ℝ) /
    Fintype.card E ≤ ε
  main : ((D.lanes + D.values + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε

omit [DecidableEq K] in
/-- **The draws fit when the positions' size is at most `ε` and every other size is at most
`bound`** with `bound / |E| ≤ ε`. -/
theorem Fits.of_sizes {bound : ℕ} {ε : ℝ} (size : (bound : ℝ) / Fintype.card E ≤ ε)
    (spot : (R.steps .light).spotShare (Ds .light) +
      (R.steps .refresh).spotShare (Ds .refresh) ≤ ε)
    (point : 2 * ℓz ≤ bound)
    (batch : (Ds .light).queries + (Ds .refresh).queries + 2 ≤ bound)
    (mix : S.coords + S.coords ≤ bound)
    (shared : ∀ V, (D.batch V).n + D.degree + (D.batch V).members ≤ bound)
    (main : D.lanes + D.values + 2 ≤ bound) : D.Fits ε := by
  have under {x : ℕ} (le : x ≤ bound) : (x : ℝ) / Fintype.card E ≤ ε :=
    (div_le_div_of_nonneg_right (Nat.cast_le.mpr le) (Nat.cast_nonneg _)).trans size
  exact ⟨⟨le_trans (by positivity) size, spot, under point, under batch⟩, under mix,
    fun V => under (shared V), under main⟩

omit [DecidableEq K] in
/-- Each draw of the second register's argument has density at most `ε`. -/
theorem argument_densityLe {ε : ℝ} (fits : D.Fits ε)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : (D.argument pl f point m batch).DensityLe ε := by
  refine ⟨?_, fun ζ => ?_⟩
  · exact (density_zeros_le (coeffPoly_natDegree_le _)).trans fits.mix
  · exact sharedGame_densityLe (D.degrees _) (D.fits _) D.positive
      (D.side_truth pl f point m batch ζ) (fits.shared _) fits.main

/-- **On each path of the second game that avoids the bad sets, an accepted transcript has the
relaxed predicate on `σ` at the drawn elements and is spot-checked against the declared word**,
for a function `σ` on which the register's paths open. It is the conclusion of
`DirectCloseCoin.game_avoids_on` for the first game. -/
theorem game_avoids {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) :
    D.game.Avoids fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T :=
  S.gameWith_avoids fun pl f point m batch =>
    (D.argument_avoids pl f point m batch).mono fun _ shown accept =>
      ⟨(shown accept).1, opens _ _ (shown accept).2.1, (shown accept).2.2⟩

/-- **Each draw of the second game has density at most `ε`**, for values that are distinct and
below `q`. -/
theorem game_densityLe {ε : ℝ} (fits : D.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) : D.game.DensityLe ε :=
  S.gameWith_densityLe fits.shell hval hlt (D.argument_densityLe fits)

/-- **Knowledge of the second game, with ideal openings.** In the state-restoration experiment
with `Q` queries, against every strategy of the prover, the verifier accepts a transcript that
does not have the relaxed predicate on `σ` at its drawn elements, or is not spot-checked
against the declared word, with probability at most `Q · ε`. The event is that of
`DirectCloseCoin.sound` for the first game. -/
theorem sound {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore D.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ≤ Q * ε :=
  restore_sound D.game st (fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ε
    (D.game_avoids opens) (D.game_densityLe fits hval hlt) fits.shell.nonneg Q

/-- **On a setup with no hash accumulator, the second game accepts only clear claims that the
clear final verifier accepts** on `σ`, on each path that avoids the bad sets. -/
theorem game_avoids_clear {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T)
    (absent : ∀ f kind, (S.opening f).first kind = none) :
    D.game.Avoids fun res => ∀ T, res = some T → R.DirectCloseAccepts Ds σ T.close.claim :=
  S.gameWith_avoids_clear absent fun pl f point m batch =>
    (D.argument_avoids pl f point m batch).mono fun _ shown accept =>
      ⟨(shown accept).1, opens _ _ (shown accept).2.1, (shown accept).2.2⟩

/-- **Knowledge of the second game for the clear final verifier, with ideal openings**, on a
setup with no hash accumulator. In the state-restoration experiment with `Q` queries, against
every strategy of the prover, the verifier accepts two tables whose clear claim the clear final
verifier rejects on `σ` with probability at most `Q · ε`. The event is that of
`DirectCloseCoin.sound_clear` for the first game. -/
theorem sound_clear {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T)
    (absent : ∀ f kind, (S.opening f).first kind = none) {ε : ℝ} (fits : D.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore D.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseAccepts Ds σ T.close.claim) ≤ Q * ε :=
  restore_sound D.game st (fun res => ∀ T, res = some T →
      R.DirectCloseAccepts Ds σ T.close.claim) ε
    (D.game_avoids_clear opens absent) (D.game_densityLe fits hval hlt) fits.shell.nonneg Q

/-- **Knowledge of the second game for the clear final verifier, with Akita's openings.**
Under `OpeningKnowledge` for the second game and that event with the error `εAkita`, each real
prover wins with probability at most `Q · ε + εAkita`. -/
theorem real_sound_clear {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T)
    (absent : ∀ f kind, (S.opening f).first kind = none) {ε : ℝ} (fits : D.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge D.game winsOf
      (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
        R.DirectCloseAccepts Ds σ T.close.claim) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita
    (fun st => D.sound_clear opens absent fits hval hlt st Q) real

/-- **A main message's table clears the second register** at the positions `pl` and the two
challenges: every residual of every member of its batch vanishes on the packed table. -/
def Clears (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch' : E) : Prop :=
  ∀ j, (∀ i < 2 ^ (D.batch (S.view pl f point m batch')).n,
      (D.batch (S.view pl f point m batch')).residual
        ((D.batch (S.view pl f point m batch')).lane j)
        ((D.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
          (D.weights (S.view pl f point m batch'))) i = 0) ∧
    ∀ i < 2 ^ (D.batch (S.view pl f point m batch')).n,
      (D.batch (S.view pl f point m batch')).residual
        ((D.batch (S.view pl f point m batch')).ccs j)
        ((D.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
          (D.weights (S.view pl f point m batch'))) i = 0

/-- **The second register's encodings lose nothing of the prover's messages.** The round
encoding has a message for each true round polynomial of the batch and the side claim, and the
named message can hold the table's true named values at each point. -/
structure Lossless : Prop where
  encodes : ∀ pl f point m batch' ζ α γ β mix (at' : List E),
    at'.length < (D.batch (S.view pl f point m batch')).n →
    ∃ msg, (D.codec (S.view pl f point m batch') α).decode at'
        ((D.batch (S.view pl f point m batch')).truth
            ((D.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
              (D.weights (S.view pl f point m batch'))) α γ β at' +
          mix * padTruth (D.side pl f point m batch' ζ).rounds
            (D.batch (S.view pl f point m batch')).n
            (D.side pl f point m batch' ζ).truth at') msg =
      (D.batch (S.view pl f point m batch')).rounds
          ((D.batch (S.view pl f point m batch')).columns S.wVars (S.table f m)
            (D.weights (S.view pl f point m batch'))) α γ β at' +
        C mix * padRound (D.side pl f point m batch' ζ).rounds
          (D.batch (S.view pl f point m batch')).n
          (D.side pl f point m batch' ζ).truth
          (D.side pl f point m batch' ζ).round at'
  names : ∀ pl f point m batch' (at' : List E), ∃ msg,
    D.named (S.view pl f point m batch') msg = fun c e => cubeSum S.wVars fun x =>
      S.table f m x * D.forms (S.view pl f point m batch') at' c e x

omit [DecidableEq K] in
/-- **The second register's argument accepts a table that clears it and whose bundled claims
are true**, for lossless encodings, at every challenge. -/
theorem argument_complete (lossless : D.Lossless)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) (cleared : D.Clears pl f point m batch)
    (bundled : Bundled (S.transcript f point m batch)) :
    CanEnsure (D.argument pl f point m batch) fun ok => ok = true := by
  intro ζ
  obtain ⟨at₀, full₀⟩ : ∃ at₀ : List E, at₀.length = (D.batch (S.view pl f point m batch)).n :=
    ⟨List.replicate _ 0, List.length_replicate⟩
  obtain ⟨msg₀, named₀⟩ := lossless.names pl f point m batch at₀
  have starts := (D.binds pl f point m batch cleared
    ⟨at₀, msg₀, full₀, fun c e => (congrFun (congrFun named₀ c) e).symm⟩).2.2.2
  have claimed : (D.side pl f point m batch ζ).claim = (D.side pl f point m batch ζ).truth [] := by
    unfold side
    dsimp only
    congr 1
    funext kind
    unfold claimedOf truthOf
    rcases h : (S.opening f).first kind with _ | ⟨a, w, c⟩
    · rfl
    · have held : (S.transcript f point m batch).opening.first kind = some (a, w, c) := h
      dsimp only
      rw [show embed (K := K) ([] : List E) = [] from rfl, starts kind a w c h]
      exact (bundled kind a w c held).symm
  exact sharedGame_complete (D.degrees _) (D.fits _) (D.side_truth pl f point m batch ζ)
    (D.rounds _) (D.forms_lanes _) (D.side_ends pl f point m batch ζ) cleared claimed
    (lossless.encodes pl f point m batch ζ) (lossless.names pl f point m batch)

/-- **The second game accepts a prover whose table clears the second register.** The prover
names the first message `f`. At each draw of the positions and each consistency point it has a
main message whose table clears the batch at every batching challenge, with true bundled
claims and a property `Good` of the two tables. Then the verifier accepts at every challenge,
and the accepted transcript has `Good`. -/
theorem game_complete (lossless : D.Lossless) (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.Clears (R.placesAt Ds x.lists) f point m batch ∧
        Bundled (S.transcript f point m batch) ∧ Good (S.transcript f point m batch)) :
    CanEnsure D.game fun res => ∃ T, res = some T ∧ Good T.close :=
  S.gameWith_complete f Good fun x point => by
    obtain ⟨m, each⟩ := honest x point
    exact ⟨m, fun batch => ⟨D.argument_complete lossless _ f point m batch (each batch).1
      (each batch).2.1, (each batch).2.2⟩⟩

/-- **The second game accepts that prover with probability 1**, under the strategy
`ensuring`. -/
theorem game_complete_prob (lossless : D.Lossless) (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.Clears (R.placesAt Ds x.lists) f point m batch ∧
        Bundled (S.transcript f point m batch) ∧ Good (S.transcript f point m batch)) :
    prob (ensuring fun res => ∃ T, res = some T ∧ Good T.close) D.game
      (fun res => ∃ T, res = some T ∧ Good T.close) = 1 :=
  (D.game_complete lossless f Good honest).prob_one

end Reduced

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
