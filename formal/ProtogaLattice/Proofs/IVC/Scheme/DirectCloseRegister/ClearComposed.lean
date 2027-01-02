import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed

/-!
# The composed bound for a setup with no hash accumulator: no word to anchor

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.

`CoinExtractionFails` has no condition on a declared word. For a setup with an accumulator
the composed bound gets the word from a run with legal positions of the game with the list
(`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComposed`). A setup whose opening holds no hash
accumulator has no declared word, so every transcript of its game is anchored, and the composed
bound holds for any run of the game without the list (`Plays`), with no legality.

* `wordAnchored_of_absent`: a transcript with no hash accumulator is anchored.
* `DirectCloseCoin.game_ends_absent`: **every transcript of the game of a setup with no hash
  accumulator holds none.**
* `DirectCloseCoin.composed_extraction_clear`: **the composed bound**, for a setup with no hash
  accumulator on every permutation.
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
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] {E Y : Type}

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- **A transcript with no hash accumulator is anchored**: it declares no word. -/
theorem wordAnchored_of_absent
    (tr : List (PermQuery (Block (ZMod q) rt cp) × Block (ZMod q) rt cp))
    {T : R.CoinTranscript Ds E} (absent : ∀ kind, T.close.opening.first kind = none) :
    WordAnchored tr T := fun kind a w c held => by
  rw [absent kind] at held
  cases held

namespace DirectCloseCoin

variable {Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]

/-- **Every transcript of the game of a setup with no hash accumulator holds none.** -/
theorem game_ends_absent {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
    (S : R.DirectCloseCoin Ds Shown O E) (absent : ∀ f kind, (S.opening f).first kind = none) :
    S.game.Ends fun res => ∀ T, res = some T → ∀ kind, T.close.opening.first kind = none := by
  rintro (_ | f)
  · intro T held
    cases held
  intro x point
  rintro (_ | m)
  · intro T held
    cases held
  intro batch
  dsimp only
  rw [ends_bind]
  refine Game.Ends.of_forall (fun ok T held => ?_) _
  split_ifs at held
  obtain rfl := Option.some.inj held
  exact absent f

open Classical in
/-- **The composed bound for a setup with no hash accumulator, with no condition on the
run.** For a setup `S σ` on each permutation whose opening holds no hash accumulator and whose
draws fit `ε`: an experiment of at most `n` permutation queries that is a run of the
state-restoration experiment of `(S σ).game` has `CoinExtractionFails`, over the
permutation and the coins, with probability at most `queries · ε + δ`, where `δ` is the bound
of the ideal direct close at given positions at `n` queries. -/
theorem composed_extraction_clear {lay : ∀ kind, R.Layout kind}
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
    (absent : ∀ σ f kind, ((S σ).opening f).first kind = none)
    (fits : ∀ σ, (S σ).Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (res : Y → Option (Option (R.CoinTranscript Ds E)))
    (claimOf : Y → R.DirectCloseIdealClaim Ds)
    (I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) Y)
    (hI : I.QueryBound n) (queries : ℕ)
    (plays : ∀ σ, Plays (answer σ) res I (restore (S σ).game queries [])) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
        (R.CoinExtractionFails lay C₀ ec bound res claimOf) ≤ queries * ε + δ := by
  refine share_composed_restore (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) res I hI
    (fun σ => (S σ).game)
    (fun σ b => (∀ T, b = some T →
        R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ∧
      ∀ T, b = some T → ∀ kind, T.close.opening.first kind = none) queries plays
    (fun σ => (S σ).game_avoids.and_ends ((S σ).game_ends_absent (absent σ)))
    (fun σ => (S σ).game_densityLe (fits σ) hval hlt) (fits (Equiv.refl _)).nonneg _
    fun A hA => ?_
  rw [Fintype.card_perm]
  refine le_trans (Nat.cast_le.mpr (card_le_card fun σ hσ => ?_))
    (ideal (coinClaimOf res claimOf <$> A) hA.map)
  simp only [mem_filter, mem_univ, true_and] at hσ ⊢
  obtain ⟨accepts, T, hres, hclaim, certs, fails⟩ := hσ
  obtain ⟨holds, none⟩ := accepts _ hres
  obtain ⟨relaxed, checked⟩ := holds T rfl
  have pick : coinClaimOf res claimOf (A.run (answer σ)) =
      (claimOf (A.run (answer σ)), T.coins.lists) := by
    simp only [coinClaimOf, coinsOf, hres]
  have split : claimOf (A.run (answer σ)) = (T.close.claim, (claimOf (A.run (answer σ))).2) :=
    Prod.ext hclaim rfl
  rw [logGame, OracleComp.trace_bind, OracleComp.trace_map, OracleComp.run_map, pick]
  refine ⟨?_, fun p hp kind a W hacc => ?_, fails⟩
  · rw [split, R.directCloseCoinIdealAccepts_iff]
    exact ⟨relaxed, certs⟩
  · exact spotAnchored_of_wordAnchored checked
      (wordAnchored_of_absent _ (none T rfl)) (hclaim ▸ hp) kind a W hacc

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
