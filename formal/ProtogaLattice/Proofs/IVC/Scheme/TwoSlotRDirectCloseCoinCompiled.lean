import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinRuns
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Composed

/-!
# Variant R: the direct close's game compiled over a duplex sponge

Decision records: `paper/decisions/DR-045-direct-close-compression.md`, section 10, and
`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The compile theorem `Game.compiled_le_density` (`Proofs.Transcript.Duplex.GameCompile.Sound`) at
the game of the direct close with drawn positions, `DirectCloseCoin.game`: its runs of draws are
at most six (`DirectCloseCoin.game_runsLe`), its bad sets have density at most `ε` under
`DirectCloseCoin.Fits` and its paths off them end in a transcript with the relaxed predicate
that is spot-checked (`DirectCloseCoin.game_avoids_on`).

* `DirectCloseCoin.compiled_relaxed_on`: **the share of the sponge's permutations on which the
  compiled verifier accepts a transcript without the relaxed predicate on a fixed function**, or
  not spot-checked, is at most `permSlack · 6 · N · ε` plus the capacity collisions.
* `DirectCloseCoin.compiled_composed_on`: the same composed with a bound for the accepted runs
  (`Game.compiled_composed`), for an event of the sponge's permutation and queries.

Scope. The proof string is the encodings of the game's messages under a codec that is a
parameter: an injective encoding of each of the setup's `First` and `Main` and of the lanes'
round messages, and a regular decoding of each draw from at least one squeezed element. The
function `σ` of the relaxed predicate is fixed before the sponge's permutation is drawn and the
register binds on it. The relaxed predicate on the sponge's own permutation, which the hash trees
of the direct close use, is not a statement of this module: `Game.compiled_le_density` takes a
property of the result that does not read the permutation.

No codec over a finite field exists for a setup whose first message type is infinite
(`DirectCloseCoin.not_codec_of_infinite_first`). The setups of
`Proofs.IVC.Scheme.DirectCloseRegister` are such: their first message holds a natural number
and their main message a table on the naturals
(`tests.V1R.TwoSlotRDirectCloseCoinCompiled`). The two bounds say nothing of those setups. They
need a setup whose messages are finite: the commitments to the tables in place of the tables.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin

open Finset Equiv
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.Compression ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]
  {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E)
  {F : Type} [AddCommGroup F] [Fintype F] [DecidableEq F] {rate cap : ℕ} {tag : Fin cap → F}
  {roots : Finset (Fin cap → F)}

omit [AddCommGroup F] [DecidableEq F] in
/-- **A setup whose first message type is infinite has no codec over a finite field**: a codec
encodes each first message injectively in a fixed number of elements. -/
theorem not_codec_of_infinite_first [Infinite S.First] : IsEmpty (Codec F S.game) :=
  ⟨fun cod => by
    have enc : {enc : Option S.First → Fin cod.1 → F // Function.Injective enc} := cod.2.1
    have := Codec.finite_recv enc
    exact not_finite (Option S.First)⟩

open Classical in
/-- **The compiled direct close accepts a transcript without the relaxed predicate on a fixed
function with at most the compiled game's error.** Let the setup's draws fit `ε`, let its
register bind on the function `σ`, and let `cod` be a codec of its game over a sponge of positive
rate whose draws each read an element. For an adversary of at most `Q` queries to the sponge's
permutation, with `N = Q + calls S.game cod rate`, the share of the permutations on which the
compiled verifier accepts the adversary's proof with a transcript that lacks
`DirectCloseRelaxed` on `σ` at its drawn elements, or is not spot-checked, is at most
`permSlack · 6 · N · ε` plus the capacity collisions of `N` queries. -/
theorem compiled_relaxed_on {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (binds : S.BindsOn σ)
    (cod : Codec F S.game) (positive : Codec.Positive S.game cod) (hr : 0 < rate)
    (htag : tag ∈ roots)
    {A : OracleComp (PermQuery (Block F rate cap)) (Block F rate cap) (List F)} {Q : ℕ}
    (hA : A.QueryBound Q) (hN : Q + calls S.game cod rate ≤ Fintype.card F ^ rate)
    (hC : 2 ≤ Fintype.card F ^ cap) :
    (#{τ : Perm (Block F rate cap) | CompiledFails S.game tag cod
          (fun res => ¬ ∀ T, res = some T →
            R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) A τ} : ℝ) /
        (Fintype.card (Block F rate cap)).factorial ≤
      permSlack (Fintype.card (Block F rate cap)) (Q + calls S.game cod rate) *
          (((6 * (Q + calls S.game cod rate) : ℕ) : ℝ) * ε) +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ rate) (Fintype.card F ^ cap)
          (Q + calls S.game cod rate) : ℚ) : ℝ) :=
  compiled_le_density S.game cod positive S.game_runsLe hr htag _ (S.game_avoids_on binds)
    (S.game_densityLe fits hval hlt) fits.nonneg hA hN hC

open Classical in
/-- **The compiled direct close composed with a bound on its accepted runs.** Under the
hypotheses of `compiled_relaxed_on`, let `δ` bound, for every computation of at most
`N = Q + calls S.game cod rate` queries that returns a proof and a result, the share of the
permutations on which its result, if a transcript, has the relaxed predicate on `σ` and is
spot-checked, and it has the property `Fails` of the permutation, its queries and what it
returns. Then the adversary's proof followed by the compiled verifier has `Fails` on at most a
share `permSlack · 6 · N · ε`, plus the capacity collisions, plus `δ`. -/
theorem compiled_composed_on {ε δ : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    {σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (binds : S.BindsOn σ)
    (cod : Codec F S.game) (positive : Codec.Positive S.game cod) (hr : 0 < rate)
    (htag : tag ∈ roots)
    {A : OracleComp (PermQuery (Block F rate cap)) (Block F rate cap) (List F)} {Q : ℕ}
    (hA : A.QueryBound Q) (hN : Q + calls S.game cod rate ≤ Fintype.card F ^ rate)
    (hC : 2 ≤ Fintype.card F ^ cap)
    (Fails : Perm (Block F rate cap) →
      List (PermQuery (Block F rate cap) × Block F rate cap) →
      List F × Option (Option (R.CoinTranscript Ds E)) → Prop)
    (clear : ∀ B : OracleComp (PermQuery (Block F rate cap)) (Block F rate cap)
        (List F × Option (Option (R.CoinTranscript Ds E))),
      B.QueryBound (Q + calls S.game cod rate) →
        (#{τ : Perm (Block F rate cap) |
            (∀ res, (B.run (PermQuery.answer τ)).2 = some res → ∀ T, res = some T →
              R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) ∧
            Fails τ (B.trace (PermQuery.answer τ)) (B.run (PermQuery.answer τ))} : ℝ) ≤
          δ * (Fintype.card (Block F rate cap)).factorial) :
    (#{τ : Perm (Block F rate cap) |
          Fails τ ((compiledExperiment S.game tag cod A).trace (PermQuery.answer τ))
            ((compiledExperiment S.game tag cod A).run (PermQuery.answer τ))} : ℝ) /
        (Fintype.card (Block F rate cap)).factorial ≤
      permSlack (Fintype.card (Block F rate cap)) (Q + calls S.game cod rate) *
          (((6 * (Q + calls S.game cod rate) : ℕ) : ℝ) * ε) +
        ((Duplex.spongeError #roots 0 (Fintype.card F ^ rate) (Fintype.card F ^ cap)
          (Q + calls S.game cod rate) : ℚ) : ℝ) + δ := by
  have bound := compiled_composed S.game cod positive S.game_runsLe hr htag _
    (S.game_avoids_on binds) (S.game_densityLe fits hval hlt) fits.nonneg hA hN hC Fails
    fun B hB => by convert clear B hB
  convert bound

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
