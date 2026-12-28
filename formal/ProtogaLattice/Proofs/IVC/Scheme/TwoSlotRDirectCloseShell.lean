import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinClear
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComplete

/-!
# Variant R: the game with drawn positions around any argument on the two tables

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 3. The game
`DirectCloseCoin.game` runs the setup's argument on the two tables after the two messages and
the three draws. Here the argument is a parameter. A second argument on the same two tables,
with other round messages and other named values, then has the game's theorems from what the
argument alone shows.

* `DirectCloseCoin.gameWith`, `game_eq_gameWith`: **the game around an argument**, and the
  setup's game as the game around its own argument.
* `DirectCloseCoin.ShellFits`, `Fits.shell`: the sizes of the three draws outside the argument.
* `DirectCloseCoin.gameWith_avoids`: an accepted transcript off the bad sets has the relaxed
  predicate and the spot check when the argument shows the four parts.
* `DirectCloseCoin.gameWith_avoids_clear`: on a setup with no hash accumulator, the clear final
  verifier accepts the accepted transcript's clear claim.
* `DirectCloseCoin.gameWith_densityLe`, `gameWith_sound`: the draws' sizes and **knowledge with
  ideal openings**, `Q · ε` in the state-restoration experiment.
* `DirectCloseCoin.gameWith_complete`, `gameWith_complete_prob`: **the game accepts** a prover
  whose main message makes the argument accept at every challenge.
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
  (S : R.DirectCloseCoin Ds Shown O E Paths)

/-- **An argument on the two tables**: a game at the positions, the two messages and the two
challenges, whose result says whether the verifier accepts. -/
abbrev Argument : Type 1 :=
  (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → S.First → (Fin ℓz → E) → S.Main → E →
    Game Bool

/-- **The game with drawn positions around the argument `arg`**: the moves of
`DirectCloseCoin.game` with `arg` in place of the setup's argument. -/
noncomputable def gameWith (arg : S.Argument) : Game (Option (R.CoinTranscript Ds E)) :=
  .recv (Option S.First) fun
    | none => .pure none
    | some f => .draw (SpotCoins Ds) (S.spotExceptions f) fun x =>
      .draw (Fin ℓz → E) (pointExceptions S.generator (S.opening f)) fun point =>
        .recv (Option S.Main) fun
          | none => .pure none
          | some m =>
            .draw E (batchExceptionsAt S.generator (R.placesAt Ds x.lists) (S.opening f) point
                (S.body f m)) fun batch =>
              Game.bind (arg (R.placesAt Ds x.lists) f point m batch) fun ok =>
                .pure (if ok then some ⟨S.transcript f point m batch, x, S.word f⟩ else none)

/-- The setup's game is the game around the setup's argument. -/
theorem game_eq_gameWith : S.game = S.gameWith S.argument := by
  unfold game gameWith
  congr 1
  funext first
  cases first with
  | none => rfl
  | some f =>
    dsimp only
    congr 1
    funext x
    congr 1
    funext point
    congr 1
    funext main
    cases main <;> rfl

/-- **The sizes of the three draws outside the argument**, each at most `ε`: the positions, the
consistency point and the batching challenge. -/
structure ShellFits (ε : ℝ) : Prop where
  nonneg : 0 ≤ ε
  spot : (R.steps .light).spotShare (Ds .light) + (R.steps .refresh).spotShare (Ds .refresh) ≤ ε
  point : ((2 * ℓz : ℕ) : ℝ) / Fintype.card E ≤ ε
  batch : (((Ds .light).queries + (Ds .refresh).queries + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε

omit [DecidableEq K] in
/-- The sizes of a setup's draws hold those of the three draws outside its argument. -/
theorem Fits.shell {ε : ℝ} (fits : S.Fits ε) : ShellFits (R := R) (Ds := Ds) (E := E) ε :=
  ⟨fits.nonneg, fits.spot, fits.point, fits.batch⟩

/-- **What the game around an argument shows.** Suppose that on each path that avoids its bad
sets an accepted run of the argument has the lanes' checks, the paths on `σ`, the check on each
accumulator's two tables and each bundled claim. Then on each path of the game that avoids the
bad sets, an accepted transcript has `DirectCloseRelaxed` on `σ` at the drawn elements and is
spot-checked against the declared word. -/
theorem gameWith_avoids {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {arg : S.Argument}
    (shows : ∀ pl f point m batch, (arg pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧
        PathsOpenAt σ pl (S.transcript f point m batch) ∧
        JointAcceptedAt S.generator pl (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch)) :
    (S.gameWith arg).Avoids fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T := by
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
  refine ⟨directCloseRelaxed_of_checks (g := S.generator) lanes paths bundled
    fun kind a w c h => ?_, fun kind a w c h far => ?_⟩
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

/-- **On a setup with no hash accumulator, the game around an argument that shows the checks
accepts only clear claims that the clear final verifier accepts** on `σ`, on each path that
avoids the bad sets. -/
theorem gameWith_avoids_clear {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {arg : S.Argument} (absent : ∀ f kind, (S.opening f).first kind = none)
    (shows : ∀ pl f point m batch, (arg pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧
        PathsOpenAt σ pl (S.transcript f point m batch) ∧
        JointAcceptedAt S.generator pl (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch)) :
    (S.gameWith arg).Avoids fun res => ∀ T, res = some T →
      R.DirectCloseAccepts Ds σ T.close.claim := by
  classical
  rintro (_ | f)
  · intro T h
    cases h
  intro x _ point _
  rintro (_ | m)
  · intro T h
    cases h
  intro batch _
  dsimp only
  rw [avoids_bind]
  refine (shows (R.placesAt Ds x.lists) f point m batch).mono fun ok shown T hT => ?_
  split_ifs at hT with accepted
  obtain rfl := Option.some.inj hT
  obtain ⟨lanes, paths, -, bundled⟩ := shown accepted
  refine directCloseAccepts_of_relaxed (absent f)
    (directCloseRelaxed_of_checks (g := S.generator) (l := x.lists) lanes paths bundled
      fun kind a w c h => ?_)
  have none := absent f kind
  change (S.opening f).first kind = some (a, w, c) at h
  rw [none] at h
  cases h

/-- **Each draw of the game around an argument has density at most `ε`**, for values that are
distinct and below `q`, when the three draws outside the argument and each draw of the
argument do. -/
theorem gameWith_densityLe {ε : ℝ} {arg : S.Argument}
    (fits : ShellFits (R := R) (Ds := Ds) (E := E) ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (dense : ∀ pl f point m batch, (arg pl f point m batch).DensityLe ε) :
    (S.gameWith arg).DensityLe ε := by
  rintro (_ | f)
  · trivial
  refine ⟨(S.spotExceptions_density hval hlt f).trans fits.spot, fun x => ?_⟩
  refine ⟨(pointExceptions_density S.generator (S.opening f)).trans fits.point, fun point => ?_⟩
  rintro (_ | m)
  · trivial
  refine ⟨(batchExceptionsAt_density _ (S.opening f) point (S.body f m) S.evaluates).trans
    fits.batch, fun batch => ?_⟩
  exact densityLe_bind (dense _ f point m batch)
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

/-- **Knowledge of the game around an argument, with ideal openings.** In the
state-restoration experiment with `Q` queries, the verifier accepts a transcript that does not
have the relaxed predicate on `σ` at its drawn elements, or is not spot-checked against the
declared word, with probability at most `Q · ε`. -/
theorem gameWith_sound {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp} {arg : S.Argument}
    {ε : ℝ} (fits : ShellFits (R := R) (Ds := Ds) (E := E) ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (shows : ∀ pl f point m batch, (arg pl f point m batch).Avoids fun ok => ok = true →
      LaneChecked (S.transcript f point m batch) ∧
        PathsOpenAt σ pl (S.transcript f point m batch) ∧
        JointAcceptedAt S.generator pl (S.transcript f point m batch) ∧
        Bundled (S.transcript f point m batch))
    (dense : ∀ pl f point m batch, (arg pl f point m batch).DensityLe ε)
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore (S.gameWith arg) Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ≤ Q * ε :=
  restore_sound (S.gameWith arg) st (fun res => ∀ T, res = some T →
      R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ε
    (S.gameWith_avoids shows) (S.gameWith_densityLe fits hval hlt dense) fits.nonneg Q

/-- **The game around an argument accepts** a prover who names the first message `f` and has,
at each draw of the positions and each consistency point, a main message with which the
argument accepts at every batching challenge and whose two tables have `Good`. -/
theorem gameWith_complete {arg : S.Argument} (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      CanEnsure (arg (R.placesAt Ds x.lists) f point m batch) (fun ok => ok = true) ∧
        Good (S.transcript f point m batch)) :
    CanEnsure (S.gameWith arg) fun res => ∃ T, res = some T ∧ Good T.close := by
  refine ⟨some f, fun x point => ?_⟩
  obtain ⟨m, each⟩ := honest x point
  refine ⟨some m, fun batch => ?_⟩
  obtain ⟨accepts, good⟩ := each batch
  refine accepts.bind _ ?_
  rintro _ rfl
  exact ⟨_, rfl, good⟩

/-- **The game around an argument accepts that prover with probability 1**, under the strategy
`ensuring`. -/
theorem gameWith_complete_prob {arg : S.Argument} (f : S.First)
    (Good : R.CloseTranscript Ds E → Prop)
    (honest : ∀ (x : SpotCoins Ds) (point : Fin ℓz → E), ∃ m, ∀ batch,
      CanEnsure (arg (R.placesAt Ds x.lists) f point m batch) (fun ok => ok = true) ∧
        Good (S.transcript f point m batch)) :
    prob (ensuring fun res => ∃ T, res = some T ∧ Good T.close) (S.gameWith arg)
      (fun res => ∃ T, res = some T ∧ Good T.close) = 1 :=
  (S.gameWith_complete f Good honest).prob_one

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
