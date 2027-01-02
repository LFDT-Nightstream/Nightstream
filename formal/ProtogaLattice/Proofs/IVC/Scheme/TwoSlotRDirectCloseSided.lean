import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseReduced

/-!
# Variant R: a register with any number of sums in its one sum-check, and its game

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11.
`DirectCloseCoin.Reduced` carries one sum for each kind, the bundled sum, whose claimed value
is the accumulator's `η`. A register that keeps an accumulator's points committed carries a
second sum for each kind, the evaluation claim, whose claimed value is zero. `Sided` is a
register on the two tables of a setup with `claims` sums of its own, each with a claimed value
that the view fixes.

Against the fields of `Reduced`:

* `claimed` is the claimed value of each sum, a function of the verifier's view.
* `binds` takes that every sum starts at its claimed value, and gives the bundled claims with
  the lanes' checks, the paths and the check on each accumulator's two tables.

* `DirectCloseCoin.Sided`: **the register.**
* `Sided.mix`, `Sided.mixBad`, `Sided.side`, `Sided.argument`, `Sided.game`: the mix of the
  sums' coordinates, **its argument and its game.**
* `Sided.argument_avoids`, `Sided.game_avoids`: what an accepted run shows off the bad sets:
  the relaxed predicate `DirectCloseRelaxed` and the spot check, as the first game.
* `Sided.Fits`, `Sided.Fits.of_sizes`, `Sided.game_densityLe`, `Sided.sound`,
  `Sided.real_sound`: the draws' sizes and **knowledge**, `Q · ε` with ideal openings.
* `Sided.Clears`, `Sided.Starts`, `Sided.Lossless`, `Sided.argument_complete`,
  `Sided.game_complete`, `Sided.game_complete_prob`: **the game accepts** a prover whose table
  clears the register and whose sums start at their claimed values.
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

/-- **A register with `claims` sums on the two tables of the setup `S`.**

* `batch`, `weights`, `forms`, `forms_lanes`, `degrees`, `fits`, `rounds`: the batch of a view
  on `lanes` lanes of `values` named values, of degree at most `degree`, and what the verifier
  evaluates at the sum-check's point.
* `codec`, `Named`, `named`: the encoding of a round's message and the message of the named
  values.
* `claimed`, `sideTruth`, `sideRound`, `side_rounds`, `sideEnd`, `side_end`: for each of
  `claims` sums its claimed value, a sum over the rows of a kind's system with true rounds of
  degree at most `degree`, and what it ends in of the named values.
* `binds`: a table that clears the batch and whose sums start at their claimed values has the
  lanes' checks, the paths, the check on each accumulator's two tables and the bundled
  claims. -/
structure Sided (S : R.DirectCloseCoin Ds Shown O E Paths) where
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
  claims : ℕ
  claimed : R.CompactView Ds Shown E → Fin claims → K
  sideTruth : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → S.First → (Fin ℓz → E) →
    S.Main → E → Fin claims → List K → K
  sideRound : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → S.First → (Fin ℓz → E) →
    S.Main → E → Fin claims → List K → Polynomial K
  side_rounds : ∀ pl f point m batch' i, RoundTruth degree (ℓ₀ + ℓ₁)
    (sideTruth pl f point m batch' i) (sideRound pl f point m batch' i)
  sideEnd : R.CompactView Ds Shown E → Fin claims → List E → (Fin lanes → Fin values → E) → K
  side_end : ∀ pl f point m batch' i (at' : List E),
    at'.length = (batch (S.view pl f point m batch')).n →
    sideTruth pl f point m batch' i (embed (at'.take (ℓ₀ + ℓ₁))) =
      sideEnd (S.view pl f point m batch') i at'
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
    (∀ i, sideTruth pl f point m batch' i [] = claimed (S.view pl f point m batch') i) →
    LaneChecked (S.transcript f point m batch') ∧
      Paths pl (S.transcript f point m batch') ∧
      JointAcceptedAt S.generator pl (S.transcript f point m batch') ∧
      Bundled (S.transcript f point m batch')

namespace Sided

variable {S : R.DirectCloseCoin Ds Shown O E Paths} (D : S.Sided)

instance : Nonempty D.Named := D.named_nonempty

/-- The sum and the coordinate of each of the `claims · coords` coordinate claims. -/
def slot (j : Fin (D.claims * S.coords)) : Fin D.claims × Fin S.coords :=
  finProdFinEquiv.symm j

omit [DecidableEq K] in
theorem slot_surjective (i : Fin D.claims) (c : Fin S.coords) : ∃ j, D.slot j = (i, c) :=
  ⟨finProdFinEquiv (i, c), finProdFinEquiv.symm_apply_apply _⟩

/-- **The mix of the sums' values of `K`**: their coordinates over `E` with the powers of
`ζ`. -/
noncomputable def mix (ζ : E) (v : Fin D.claims → K) : E :=
  ∑ j : Fin (D.claims * S.coords), ζ ^ (j : ℕ) * S.coord (D.slot j).2 (v (D.slot j).1)

omit [DecidableEq K] in
theorem mix_sub (ζ : E) (v u : Fin D.claims → K) :
    D.mix ζ v - D.mix ζ u =
      ∑ j : Fin (D.claims * S.coords),
        ζ ^ (j : ℕ) * S.coord (D.slot j).2 (v (D.slot j).1 - u (D.slot j).1) := by
  unfold mix
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [map_sub, mul_sub]

/-- **The bad set of the mixing challenge**: the roots of the polynomial of the coordinate
claims' errors. -/
noncomputable def mixBad (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) : Finset E :=
  zeros (Lib.coeffPoly fun j : Fin (D.claims * S.coords) =>
    S.coord (D.slot j).2 (D.claimed (S.view pl f point m batch) (D.slot j).1 -
      D.sideTruth pl f point m batch (D.slot j).1 []))

/-- **The side claim of the register's sum-check**: every sum's claim, mixed. -/
noncomputable def side (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch ζ : E) : SideClaim E where
  rounds := ℓ₀ + ℓ₁
  claim := D.mix ζ (D.claimed (S.view pl f point m batch))
  truth at' := D.mix ζ fun i => D.sideTruth pl f point m batch i (embed at')
  round at' := ∑ j : Fin (D.claims * S.coords),
    C (ζ ^ (j : ℕ)) * mapCoeffs (S.coord (D.slot j).2)
      (D.sideRound pl f point m batch (D.slot j).1 (embed at'))

omit [DecidableEq K] in
theorem side_truth (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch ζ : E) :
    RoundTruth D.degree (D.side pl f point m batch ζ).rounds (D.side pl f point m batch ζ).truth
      (D.side pl f point m batch ζ).round :=
  RoundTruth.sum univ fun j _ =>
    ((D.side_rounds pl f point m batch (D.slot j).1).restrict
      (S.coord (D.slot j).2)).const_mul _

/-- **What the side claim ends in**: the mix of each sum's `sideEnd` of the named values. -/
noncomputable def finish (V : R.CompactView Ds Shown E) (ζ : E) (at' : List E)
    (v : Fin D.lanes → Fin D.values → E) : E :=
  D.mix ζ fun i => D.sideEnd V i at' v

/-- **The register's argument on the two tables at the positions `pl`**: the mixing challenge,
then one sum-check for the batch and every sum, the named values, and the scalar main
sum-check. -/
noncomputable def argument : S.Argument := fun pl f point m batch =>
  .draw E (D.mixBad pl f point m batch) fun ζ =>
    sharedGame (D.batch (S.view pl f point m batch)) (D.weights (S.view pl f point m batch))
      (S.table f m) S.wVars (D.codec (S.view pl f point m batch))
      (D.side pl f point m batch ζ) (D.forms (S.view pl f point m batch))
      (D.finish (S.view pl f point m batch) ζ) D.Named (D.named (S.view pl f point m batch))

/-- **The game of the register**: the first game's moves around the register's argument. -/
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
  funext i
  exact D.side_end pl f point m batch i at' full

/-- Outside the bad set of the mixing challenge, a true mixed claim has each sum's claim
true. -/
theorem claimed_of_mix (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch : E) {ζ : E}
    (good : ζ ∉ D.mixBad pl f point m batch)
    (same : D.mix ζ (D.claimed (S.view pl f point m batch)) =
      D.mix ζ fun i => D.sideTruth pl f point m batch i []) (i : Fin D.claims) :
    D.sideTruth pl f point m batch i [] = D.claimed (S.view pl f point m batch) i := by
  by_contra differ
  apply good
  obtain ⟨c, nonzero⟩ : ∃ c, S.coord c (D.claimed (S.view pl f point m batch) i -
      D.sideTruth pl f point m batch i []) ≠ 0 := by
    by_contra none
    push Not at none
    exact differ (sub_eq_zero.mp (S.coord_faithful _ none)).symm
  obtain ⟨j, hj⟩ := D.slot_surjective i c
  have hpoly := coeffPoly_ne_zero_of_exists (c := fun j : Fin (D.claims * S.coords) =>
    S.coord (D.slot j).2 (D.claimed (S.view pl f point m batch) (D.slot j).1 -
      D.sideTruth pl f point m batch (D.slot j).1 []))
    ⟨j, by rw [hj]; exact nonzero⟩
  rw [mixBad, zeros, ite_eq_right hpoly]
  refine mem_filter.mpr ⟨mem_univ _, ?_⟩
  rw [Lib.coeffPoly_eval]
  have zero := sub_eq_zero.mpr same
  rw [D.mix_sub] at zero
  rw [← zero]
  exact Finset.sum_congr rfl fun j _ => mul_comm _ _

/-- **What an accepted run of the register's argument shows**, on a path that avoids the bad
sets: the lanes' checks, the paths, the check on each accumulator's two tables, and each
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
  exact D.binds pl f point m batch rows named
    (D.claimed_of_mix pl f point m batch ζgood sideTrue)

/-- **The sizes of the register's draws**, each at most `ε`: the three draws outside the
argument, the mixing challenge of `claims · coords` coordinate claims, a draw of the
register's sum-check, and a draw of the scalar main sum-check. -/
structure Fits (ε : ℝ) : Prop where
  shell : ShellFits (R := R) (Ds := Ds) (E := E) ε
  mix : ((D.claims * S.coords : ℕ) : ℝ) / Fintype.card E ≤ ε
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
    (mix : D.claims * S.coords ≤ bound)
    (shared : ∀ V, (D.batch V).n + D.degree + (D.batch V).members ≤ bound)
    (main : D.lanes + D.values + 2 ≤ bound) : D.Fits ε := by
  have under {x : ℕ} (le : x ≤ bound) : (x : ℝ) / Fintype.card E ≤ ε :=
    (div_le_div_of_nonneg_right (Nat.cast_le.mpr le) (Nat.cast_nonneg _)).trans size
  exact ⟨⟨le_trans (by positivity) size, spot, under point, under batch⟩, under mix,
    fun V => under (shared V), under main⟩

omit [DecidableEq K] in
/-- Each draw of the register's argument has density at most `ε`. -/
theorem argument_densityLe {ε : ℝ} (fits : D.Fits ε)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) : (D.argument pl f point m batch).DensityLe ε := by
  refine ⟨?_, fun ζ => ?_⟩
  · exact (density_zeros_le (coeffPoly_natDegree_le _)).trans fits.mix
  · exact sharedGame_densityLe (D.degrees _) (D.fits _) D.positive
      (D.side_truth pl f point m batch ζ) (fits.shared _) fits.main

/-- **On each path of the register's game that avoids the bad sets, an accepted transcript has
the relaxed predicate on `σ` at the drawn elements and is spot-checked against the declared
word**, for a function `σ` on which the register's paths open. It is the conclusion of
`DirectCloseCoin.game_avoids_on` for the first game. The accepted transcript is the two
committed tables: its claim names each accumulator's whole instance, the points that the
register keeps out of the clear among them. -/
theorem game_avoids {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) :
    D.game.Avoids fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T :=
  S.gameWith_avoids fun pl f point m batch =>
    (D.argument_avoids pl f point m batch).mono fun _ shown accept =>
      ⟨(shown accept).1, opens _ _ (shown accept).2.1, (shown accept).2.2⟩

/-- **Each draw of the register's game has density at most `ε`**, for values that are distinct
and below `q`. -/
theorem game_densityLe {ε : ℝ} (fits : D.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) : D.game.DensityLe ε :=
  S.gameWith_densityLe fits.shell hval hlt (D.argument_densityLe fits)

/-- **Knowledge of the register's game, with ideal openings.** In the state-restoration
experiment with `Q` queries, against every strategy of the prover, the verifier accepts a
transcript that does not have the relaxed predicate on `σ` at its drawn elements, or is not
spot-checked against the declared word, with probability at most `Q · ε`. The event is that of
`DirectCloseCoin.sound` for the first game and of `Reduced.sound`. -/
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

/-- **Knowledge of the register's game, with Akita's openings.** Under `OpeningKnowledge` for
the register's game and that event with the error `εAkita`, each real prover wins with
probability at most `Q · ε + εAkita`. -/
theorem real_sound {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (opens : ∀ pl T, Paths pl T → PathsOpenAt σ pl T) {ε : ℝ} (fits : D.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge D.game winsOf
      (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
        R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => D.sound opens fits hval hlt st Q) real

/-- **A main message's table clears the register** at the positions `pl` and the two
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

/-- **Every sum starts at its claimed value** on the two messages. -/
def Starts (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First)
    (point : Fin ℓz → E) (m : S.Main) (batch' : E) : Prop :=
  ∀ i, D.sideTruth pl f point m batch' i [] = D.claimed (S.view pl f point m batch') i

/-- **The register's encodings lose nothing of the prover's messages.** The round encoding has
a message for each true round polynomial of the batch and the side claim, and the named
message can hold the table's true named values at each point. -/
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
/-- **The register's argument accepts a table that clears it and whose sums start at their
claimed values**, for lossless encodings, at every challenge. -/
theorem argument_complete (lossless : D.Lossless)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (f : S.First) (point : Fin ℓz → E)
    (m : S.Main) (batch : E) (cleared : D.Clears pl f point m batch)
    (starts : D.Starts pl f point m batch) :
    CanEnsure (D.argument pl f point m batch) fun ok => ok = true := by
  intro ζ
  have claimed : (D.side pl f point m batch ζ).claim = (D.side pl f point m batch ζ).truth [] := by
    unfold side
    dsimp only
    congr 1
    funext i
    rw [show embed (K := K) ([] : List E) = [] from rfl]
    exact (starts i).symm
  exact sharedGame_complete (D.degrees _) (D.fits _) (D.side_truth pl f point m batch ζ)
    (D.rounds _) (D.forms_lanes _) (D.side_ends pl f point m batch ζ) cleared claimed
    (lossless.encodes pl f point m batch ζ) (lossless.names pl f point m batch)

/-- **The register's game accepts a prover whose table clears the register.** The prover names
the first message `f`. At each draw of the positions and each consistency point it has a main
message whose table clears the batch at every batching challenge, with every sum at its
claimed value and a property `Good` of the two tables. Then the verifier accepts at every
challenge, and the accepted transcript has `Good`. -/
theorem game_complete (lossless : D.Lossless) (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.Clears (R.placesAt Ds x.lists) f point m batch ∧
        D.Starts (R.placesAt Ds x.lists) f point m batch ∧
        Good (S.transcript f point m batch)) :
    CanEnsure D.game fun res => ∃ T, res = some T ∧ Good T.close :=
  S.gameWith_complete f Good fun x point => by
    obtain ⟨m, each⟩ := honest x point
    exact ⟨m, fun batch => ⟨D.argument_complete lossless _ f point m batch (each batch).1
      (each batch).2.1, (each batch).2.2⟩⟩

/-- **The register's game accepts that prover with probability 1**, under the strategy
`ensuring`. -/
theorem game_complete_prob (lossless : D.Lossless) (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      D.Clears (R.placesAt Ds x.lists) f point m batch ∧
        D.Starts (R.placesAt Ds x.lists) f point m batch ∧
        Good (S.transcript f point m batch)) :
    prob (ensuring fun res => ∃ T, res = some T ∧ Good T.close) D.game
      (fun res => ∃ T, res = some T ∧ Good T.close) = 1 :=
  (D.game_complete lossless f Good honest).prob_one

end Sided

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
