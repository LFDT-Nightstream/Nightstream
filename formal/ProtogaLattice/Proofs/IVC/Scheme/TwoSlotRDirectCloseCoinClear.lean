import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoin

/-!
# Variant R: the game with drawn positions on a setup with no hash accumulator

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.

A setup of the game with drawn positions whose first message holds no hash accumulator of
either kind opens no path and draws no position that matters. Its relaxed predicate
`DirectCloseRelaxed` is then the clear final verifier `DirectCloseAccepts` on the same
permutation, so the game's knowledge statement is about the clear final verifier, with no
declared word and no event on the prover's queries.

* `directCloseAccepts_of_relaxed`: **the relaxed predicate of two tables with no hash
  accumulator is the clear final verifier's.**
* `DirectCloseCoin.game_avoids_clear`, `sound_clear`, `real_sound_clear`: **knowledge for the
  clear final verifier.** On a setup with no hash accumulator, a prover with `Q` queries makes
  the verifier accept two tables whose clear claim `DirectCloseAccepts` rejects with
  probability at most `Q · ε`, and `Q · ε + εAkita` under `OpeningKnowledge`.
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
  [Fact (NonSquare q r)] [NeZero N]

/-- **The relaxed predicate of two tables with no hash accumulator is the clear final
verifier's**, on the same permutation and at any elements. -/
theorem directCloseAccepts_of_relaxed {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    {l : CircuitKind → List (ZMod q)} {T : R.CloseTranscript Ds E}
    (absent : ∀ kind, T.opening.first kind = none)
    (relaxed : R.DirectCloseRelaxed Ds O l T.claim) : R.DirectCloseAccepts Ds O T.claim := by
  refine (R.directCloseAccepts_iff_at Ds O _).mpr ⟨relaxed.1, fun p hp => ⟨?_, (relaxed.2 p hp).2⟩⟩
  obtain rfl : _ = p := Option.some.inj hp
  intro kind a W hacc
  change (T.opening.first kind).map (fun f => (f.1, (⟨f.2.1, T.body.paths kind⟩ :
    (R.steps kind).SpotOpening (Ds kind)))) = some (a, W) at hacc
  rw [absent kind] at hacc
  cases hacc

namespace DirectCloseCoin

variable [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [DecidableEq K] {Shown : Type}
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)

/-- **On a setup with no hash accumulator, an accepted transcript's clear claim is accepted by
the clear final verifier**, on each path of the game that avoids the bad sets. -/
theorem game_avoids_clear (absent : ∀ f kind, (S.opening f).first kind = none) :
    S.game.Avoids fun res => ∀ T, res = some T → R.DirectCloseAccepts Ds O T.close.claim := by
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
  refine (S.argument_avoids (R.placesAt Ds x.lists) f point m batch).mono fun ok shown T hT => ?_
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

/-- **Knowledge for the clear final verifier, with ideal openings.** On a setup with no hash
accumulator, in the state-restoration experiment with `Q` queries the verifier accepts two
tables whose clear claim `DirectCloseAccepts` rejects on `O` with probability at most
`Q · ε`. -/
theorem sound_clear (absent : ∀ f kind, (S.opening f).first kind = none) {ε : ℝ}
    (fits : S.Fits ε) (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (st : Strategy (Option (Option (R.CoinTranscript Ds E)))) (Q : ℕ) :
    prob st (restore S.game Q [])
        (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
          R.DirectCloseAccepts Ds O T.close.claim) ≤ Q * ε :=
  restore_sound S.game st (fun res => ∀ T, res = some T →
      R.DirectCloseAccepts Ds O T.close.claim) ε
    (S.game_avoids_clear absent) (S.game_densityLe fits hval hlt) fits.nonneg Q

/-- **Knowledge for the clear final verifier with Akita's openings.** Under DR-028's opening
knowledge for this game and the event that the clear final verifier rejects an accepted
transcript's clear claim, with the error `εAkita`, each prover with Akita's openings has that
event with probability at most `Q · ε + εAkita`. -/
theorem real_sound_clear (absent : ∀ f kind, (S.opening f).first kind = none) {ε : ℝ}
    (fits : S.Fits ε) (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {Real : Type}
    (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ)
    (akita : OpeningKnowledge S.game winsOf
      (fun res => ¬ ∀ a, res = some a → ∀ T, a = some T →
        R.DirectCloseAccepts Ds O T.close.claim) Q εAkita)
    (real : Real) : winsOf real ≤ Q * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun st => S.sound_clear absent fits hval hlt st Q) real

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
