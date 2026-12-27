import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinChecked
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimSound

/-!
# Variant R: the compiled direct close against one explicit interactive prover

Decision records: `paper/decisions/DR-045-direct-close-compression.md`, section 10, and
`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`DirectCloseCoin.compiled_no_run_le_value`
(`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinChecked`) bounds the compiled direct close by
`noRunValue`, a supremum over the provers with positions. Here the supremum is one prover: the
simulator of the adversary, the compiled verifier and the check (`sim`, Chiesa and Orrù, ePrint
2025/536, Section 5.4).

* `DirectCloseCoin.compiled_no_run_le_sim`: for every adversary of at most `Q` forward and
  inverse queries, with `N = Q + calls S.game cod rt + coinCloseCalls rt bound`, the simulator
  asks at most `N` queries and restores at most `6 · N` times, and the share of the
  permutations on which the compiled verifier accepts with `AcceptedNoRun` is at most
  `permSlack` times the simulator's probability of being accepted with valid certificates at a
  claim with no valid run, plus the capacity collisions of `N` queries.

Scope. The simulator is a prover with coins of the interactive game `S.game` on the same
permutation; its probability is not bounded here. Each tape of its coins gives a prover with
positions within the same counts (`CoinRestorer.asks_fix`, `CoinRestorer.atMost_fix`,
`expect_share_fix`), which `noRunValue` covers; that comparison is not stated here.
The game, its codec and the tag are fixed before the permutation is drawn, as in
`compiled_no_run_le_value`, and the hybrid past the first refresh that its module names is the
same here.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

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
  [DecidableEq K] {E : Type} {Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)

open Classical in
/-- **The compiled direct close against the simulator of its adversary.** Let `cod` be a codec
of the setup's game whose draws each read an element, over the field and the rate of the hash
trees' sponge, and let each kind's five capacities be roots other than the compiled verifier's
tag. Take any adversary of at most `Q` forward and inverse queries of the permutation that
returns a proof string and an ideal claim, and let `N = Q + calls S.game cod rt +
coinCloseCalls rt bound`. The simulator of the adversary, the verifier and the check asks at
most `N` queries and restores at most `6 · N` times, and the share of the permutations on which
the compiled verifier accepts the proof string and the output has `AcceptedNoRun` is at most
`permSlack` times the probability, over a uniform permutation and the simulator's coins, that
the simulator is accepted with valid certificates at a claim with no valid run, plus the
capacity collisions of `N` queries. -/
theorem compiled_no_run_le_sim (cod : Codec (ZMod q) S.game)
    (positive : Codec.Positive S.game cod) (hr : 0 < rt)
    {roots : Finset (Fin cp → ZMod q)} {tag : Fin cp → ZMod q} (htag : tag ∈ roots)
    (off : ∀ kind, (R.steps kind).StepRootsOff roots tag)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (bound : CircuitKind → ℕ)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (List (ZMod q) × R.DirectCloseIdealClaim Ds)} {Q : ℕ} (hA : A.QueryBound Q)
    (hN : Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound ≤
      Fintype.card (ZMod q) ^ rt) (hC : 2 ≤ Fintype.card (ZMod q) ^ cp) :
    (sim S.game cod tag 6 (fun b : R.CheckedOutput Ds E => b.1.2)
        (compiledAux S.game tag cod A (R.closeCheck Ds bound))).Asks
          (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) ∧
      (sim S.game cod tag 6 (fun b : R.CheckedOutput Ds E => b.1.2)
        (compiledAux S.game tag cod A (R.closeCheck Ds bound))).AtMost
          (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)) ∧
      (#{σ : Perm (Block (ZMod q) rt cp) |
            ((compiledAux S.game tag cod A (R.closeCheck Ds bound)).run (answer σ)).1.2.isSome ∧
            R.AcceptedNoRun Ds
              ((compiledAux S.game tag cod A (R.closeCheck Ds bound)).run (answer σ))} : ℝ) /
          (Fintype.card (Block (ZMod q) rt cp)).factorial ≤
        permSlack (Fintype.card (Block (ZMod q) rt cp))
            (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) *
            share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
              ((sim S.game cod tag 6 (fun b : R.CheckedOutput Ds E => b.1.2)
                (compiledAux S.game tag cod A (R.closeCheck Ds bound))).erase [])
              (fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
                R.NoValidRun (auxOf y.1).1.statement) +
          ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ rt)
            (Fintype.card (ZMod q) ^ cp)
            (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℚ) : ℝ) := by
  obtain ⟨asks, atMost, simulated⟩ := compiled_aux_checked_sim S.game cod positive S.game_runsLe
    hr htag hA (queryBound_closeCheck hr hw hmid bound) (offTag_closeCheck off bound) hN hC
    (R.AcceptedNoRun Ds)
  refine ⟨asks, atMost, simulated.trans (add_le_add (mul_le_mul_of_nonneg_left
    (share_mono_answered _ _ fun _ _ _ _ event =>
      certified_of_checked event.1 event.2.1 event.2.2) (permSlack_nonneg _ _)) le_rfl)⟩

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
