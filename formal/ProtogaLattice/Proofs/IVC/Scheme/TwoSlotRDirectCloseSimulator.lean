import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinChecked
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimSound
import ProtogaLattice.Proofs.Compression.Game.SeededCoins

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

* `DirectCloseCoin.sim_share_le_noRunValue`: the simulator's probability is at most
  `noRunValue N (6 · N)`, as the mean over its tapes of provers with positions within the
  counts (`CoinRestorer.asks_fix`, `CoinRestorer.atMost_fix`, `expect_share_fix` of
  `Proofs.Compression.Game.SeededCoins`).
* `DirectCloseCoin.compiled_no_run_le_value_sharper`: so the adversary's share is at most
  `permSlack · noRunValue N (6 · N)` plus the capacity collisions. `compiled_no_run_le_value`
  has `permSlack · (6 · N · ε + noRunValue N (6 · N))` there and asks in addition that the
  draws fit `ε` and that each kind's `val` is injective and below the field's size.
* `DirectCloseCoin.simCollision`, `DirectCloseCoin.sim_share_no_run_le`,
  `DirectCloseCoin.compiled_no_run_sim`: for a setup whose register binds on every
  permutation, the simulator's probability is at most `6 · N · ε`, plus `coinError`, plus the
  simulator's own collision share: the mean over its tapes of the probability that the
  extractor returns a collision on the queries of the tape's lift
  (`share_no_run_le_lift` at each tape). So the adversary's share is at most `permSlack` times
  that sum, plus the capacity collisions, with no supremum over provers.
  `DirectCloseCoin.simCollision_le_collisionValue`: that share is at most `collisionValue`.

Scope. The simulator is a prover with coins of the interactive game `S.game` on the same
permutation. `simCollision` is a quantity of a fixed sponge, as `collisionValue` is, and no
number is given for it. The game, its codec and the tag are fixed before the permutation is drawn, as in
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
open scoped BigOperators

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

/-- **The simulator's probability is at most `noRunValue` at its counts.** The probability, over
a uniform permutation and the simulator's coins, that the simulator of an adversary of at most
`Q` queries is accepted with valid certificates at a claim with no valid run is at most
`noRunValue` at `N = Q + calls S.game cod rt + coinCloseCalls rt bound` queries and `6 · N`
restorations: it is the mean over the simulator's tapes of the probabilities of provers with
positions within those counts. -/
theorem sim_share_le_noRunValue (cod : Codec (ZMod q) S.game) (hr : 0 < rt)
    (tag : Fin cp → ZMod q)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (bound : CircuitKind → ℕ)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (List (ZMod q) × R.DirectCloseIdealClaim Ds)} {Q : ℕ} (hA : A.QueryBound Q) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
        ((sim S.game cod tag 6 (fun b : R.CheckedOutput Ds E => b.1.2)
          (compiledAux S.game tag cod A (R.closeCheck Ds bound))).erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (auxOf y.1).1.statement) ≤
      S.noRunValue bound (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
        (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)) := by
  have qb := compiledAux_queryBound S.game tag cod hA (queryBound_closeCheck hr hw hmid bound)
  rw [← expect_share_fix]
  exact expect_le univ_nonempty fun ρ _ =>
    S.share_le_noRunValue bound
      (CoinRestorer.atMost_fix (sim_atMost S.game cod tag 6 _ qb) ρ)
      (CoinRestorer.asks_fix (sim_asks S.game cod tag 6 _ qb) ρ)

open Classical in
/-- **The compiled direct close against `noRunValue`, with the game's error not taken out.**
Under the hypotheses of `compiled_no_run_le_sim`, the share of the permutations on which the
compiled verifier accepts the proof string and the output has `AcceptedNoRun` is at most
`permSlack · noRunValue N (6 · N)` plus the capacity collisions of `N` queries. Against
`compiled_no_run_le_value` the term `6 · N · ε` is absent, and so are the hypotheses that the
draws fit `ε` and that each kind's `val` is injective and below the field's size. -/
theorem compiled_no_run_le_value_sharper (cod : Codec (ZMod q) S.game)
    (positive : Codec.Positive S.game cod) (hr : 0 < rt)
    {roots : Finset (Fin cp → ZMod q)} {tag : Fin cp → ZMod q} (htag : tag ∈ roots)
    (off : ∀ kind, (R.steps kind).StepRootsOff roots tag)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (bound : CircuitKind → ℕ)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (List (ZMod q) × R.DirectCloseIdealClaim Ds)} {Q : ℕ} (hA : A.QueryBound Q)
    (hN : Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound ≤
      Fintype.card (ZMod q) ^ rt) (hC : 2 ≤ Fintype.card (ZMod q) ^ cp) :
    (#{σ : Perm (Block (ZMod q) rt cp) |
          ((compiledAux S.game tag cod A (R.closeCheck Ds bound)).run (answer σ)).1.2.isSome ∧
          R.AcceptedNoRun Ds
            ((compiledAux S.game tag cod A (R.closeCheck Ds bound)).run (answer σ))} : ℝ) /
        (Fintype.card (Block (ZMod q) rt cp)).factorial ≤
      permSlack (Fintype.card (Block (ZMod q) rt cp))
          (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) *
            S.noRunValue bound (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
              (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)) +
        ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ rt) (Fintype.card (ZMod q) ^ cp)
          (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℚ) : ℝ) :=
  (S.compiled_no_run_le_sim cod positive hr htag off hw hmid bound hA hN hC).2.2.trans
    (add_le_add (mul_le_mul_of_nonneg_left
      (S.sim_share_le_noRunValue cod hr tag hw hmid bound hA) (permSlack_nonneg _ _)) le_rfl)

section Knowledge

variable {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- **The simulator's own collision share.** The mean, over the tapes of the simulator of the
adversary `A`, of the probability over a uniform permutation that the extractor returns a
collision of a fixed sponge on the queries of the lift of the tape's prover with positions,
padded to `6 · N` restorations, `N = Q + calls S.game cod rt + coinCloseCalls rt bound`. It is
a quantity of the one family of provers that the simulator's tapes give. -/
noncomputable def simCollision (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (cod : Codec (ZMod q) S.game) (tag : Fin cp → ZMod q) (bound : CircuitKind → ℕ)
    (A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (List (ZMod q) × R.DirectCloseIdealClaim Ds)) (Q : ℕ) : ℝ :=
  𝔼 ρ : (sim S.game cod tag 6 (fun b : R.CheckedOutput Ds E => b.1.2)
      (compiledAux S.game tag cod A (R.closeCheck Ds bound))).Coins,
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
      ((S.lift (((sim S.game cod tag 6 (fun b : R.CheckedOutput Ds E => b.1.2)
      (compiledAux S.game tag cod A (R.closeCheck Ds bound))).fix ρ).padTo
        (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)))).erase [])
      (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst))

/-- The simulator's collision share is at most the largest over the provers within its
counts. -/
theorem simCollision_le_collisionValue (lay : ∀ kind, R.Layout kind)
    (cod : Codec (ZMod q) S.game) (hr : 0 < rt) (tag : Fin cp → ZMod q)
    (hw : ∀ kind, 0 < (R.steps kind).acc.width) (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (bound : CircuitKind → ℕ)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (List (ZMod q) × R.DirectCloseIdealClaim Ds)} {Q : ℕ} (hA : A.QueryBound Q) :
    S.simCollision lay C₀ ec cod tag bound A Q ≤
      S.collisionValue lay C₀ ec bound (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
        (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)) := by
  have qb := compiledAux_queryBound S.game tag cod hA (queryBound_closeCheck hr hw hmid bound)
  exact expect_le univ_nonempty fun ρ _ =>
    S.share_le_collisionValue lay C₀ ec bound
      (CoinRestorer.atMost_fix (sim_atMost S.game cod tag 6 _ qb) ρ)
      (CoinRestorer.asks_fix (sim_asks S.game cod tag 6 _ qb) ρ)

/-- **The simulator at a claim with no valid run, with its own collision share.** For a setup
whose register binds on every permutation and whose draws fit `ε`, the probability, over a
uniform permutation and the simulator's coins, that the simulator of an adversary of at most
`Q` queries is accepted with valid certificates at a claim with no valid run is at most
`6 · N · ε`, plus `coinError` at `N + 2 · (6 · N + 1) + coinCloseCalls rt bound` queries, plus
`simCollision`, where `N = Q + calls S.game cod rt + coinCloseCalls rt bound`. It is
`share_no_run_le_lift` at each tape of the simulator. -/
theorem sim_share_no_run_le {lay : ∀ kind, R.Layout kind}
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
    (bound : CircuitKind → ℕ) {ε : ℝ}
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (cod : Codec (ZMod q) S.game) (tag : Fin cp → ZMod q)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (List (ZMod q) × R.DirectCloseIdealClaim Ds)} {Q : ℕ} (hA : A.QueryBound Q) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
        ((sim S.game cod tag 6 (fun b : R.CheckedOutput Ds E => b.1.2)
      (compiledAux S.game tag cod A (R.closeCheck Ds bound))).erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (auxOf y.1).1.statement) ≤
      ((6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε +
          coinError R.steps rt roots err bound
            ((Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) +
              2 * (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) + 1) +
              coinCloseCalls R.steps Ds rt bound) +
        S.simCollision lay C₀ ec cod tag bound A Q := by
  have qb := compiledAux_queryBound S.game tag cod hA (queryBound_closeCheck hr hw hmid bound)
  rw [← expect_share_fix, simCollision, ← Fintype.expect_const (ι := (sim S.game cod tag 6 (fun b : R.CheckedOutput Ds E => b.1.2)
      (compiledAux S.game tag cod A (R.closeCheck Ds bound))).Coins)
    (((6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε +
      coinError R.steps rt roots err bound
        ((Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) +
          2 * (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) + 1) +
          coinCloseCalls R.steps Ds rt bound)), ← Finset.expect_add_distrib]
  exact expect_le_expect fun ρ _ =>
    S.share_no_run_le_lift sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr hw
      hmid hary hval hlt bound binds fits
      (CoinRestorer.atMost_fix (sim_atMost S.game cod tag 6 _ qb) ρ)
      (CoinRestorer.asks_fix (sim_asks S.game cod tag 6 _ qb) ρ)

open Classical in
/-- **The compiled direct close with the simulator's own collision share.** For a setup whose
register binds on every permutation, under the hypotheses of `compiled_no_run_le_sim` and of
the knowledge soundness of the ideal direct close at given positions, with
`N = Q + calls S.game cod rt + coinCloseCalls rt bound`: the share of the permutations on which
the compiled verifier accepts the proof string and the output has `AcceptedNoRun` is at most

`permSlack · (6 · N · ε + coinError (N + 2 · (6 · N + 1) + coinCloseCalls) + simCollision)`

plus the capacity collisions of `N` queries. Against `compiled_no_run` the game's error is paid
once, and the supremum `collisionValue` is replaced by the collision share of the simulator of
this adversary, which is at most it (`simCollision_le_collisionValue`). -/
theorem compiled_no_run_sim {lay : ∀ kind, R.Layout kind}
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
    (bound : CircuitKind → ℕ) {ε : ℝ}
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    (cod : Codec (ZMod q) S.game) (positive : Codec.Positive S.game cod)
    {tag : Fin cp → ZMod q} (htag : tag ∈ roots)
    (off : ∀ kind, (R.steps kind).StepRootsOff roots tag)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (List (ZMod q) × R.DirectCloseIdealClaim Ds)} {Q : ℕ} (hA : A.QueryBound Q)
    (hN : Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound ≤
      Fintype.card (ZMod q) ^ rt) (hC : 2 ≤ Fintype.card (ZMod q) ^ cp) :
    (#{σ : Perm (Block (ZMod q) rt cp) |
          ((compiledAux S.game tag cod A (R.closeCheck Ds bound)).run (answer σ)).1.2.isSome ∧
          R.AcceptedNoRun Ds
            ((compiledAux S.game tag cod A (R.closeCheck Ds bound)).run (answer σ))} : ℝ) /
        (Fintype.card (Block (ZMod q) rt cp)).factorial ≤
      permSlack (Fintype.card (Block (ZMod q) rt cp))
          (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) *
          (((6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε +
              coinError R.steps rt roots err bound
                ((Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) +
                  2 * (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) + 1) +
                  coinCloseCalls R.steps Ds rt bound) +
            S.simCollision lay C₀ ec cod tag bound A Q) +
        ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ rt) (Fintype.card (ZMod q) ^ cp)
          (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℚ) : ℝ) :=
  (S.compiled_no_run_le_sim cod positive hr htag off hw hmid bound hA hN hC).2.2.trans
    (add_le_add (mul_le_mul_of_nonneg_left
      (S.sim_share_no_run_le sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr
        hw hmid hary hval hlt bound binds fits cod tag hA) (permSlack_nonneg _ _)) le_rfl)

end Knowledge

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
