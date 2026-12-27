import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinRuns
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseCoinOffTag
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.JointAux

/-!
# Variant R: the compiled direct close followed by the ideal check on the same permutation

Decision records: `paper/decisions/DR-045-direct-close-compression.md`, section 10, and
`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

`Game.compiled_aux_checked` (`Proofs.Transcript.Duplex.GameCompile.JointAux`) at the game of the
direct close with drawn positions, `DirectCloseCoin.game`, over the permutation that the hash
trees use. The adversary returns a proof string and an ideal claim: a clear claim with each
kind's exported certificates. The compiled verifier runs on the proof string. The check is the
ideal direct close at the drawn positions, `coinCheckM`, on the ideal claim.

* `VariantR.closeCheck`, `queryBound_closeCheck`, `offTag_closeCheck`: **the check**, its
  calls, and its queries off the sponge's tag.
* `VariantR.AcceptedNoRun`: **the event.** The check accepts, the verifier's result is a
  transcript, the ideal claim's first half is the clear claim of the transcript's two tables,
  the certificates open the export digests, and the claim has no valid run of the application
  (`NoValidRun`).
* `VariantR.certified_of_checked`: **the bridge.** The event with the check's result on a
  permutation gives `CoinCertified` on that permutation with `NoValidRun`.
* `DirectCloseCoin.noRunValue`, `DirectCloseCoin.collisionValue`: **the named terms.** The
  first is the largest probability, over the state-restoration provers of the game with a
  query bound and a restoration bound, that a prover is accepted with valid certificates on a
  uniform permutation at a claim with no valid run. The second is the largest probability that
  the extractor returns a collision of a fixed sponge on the queries of a prover's lift.
* `DirectCloseCoin.compiled_no_run_le_value`: **the compiled bound for any setup**, with
  `noRunValue` in it.
* `DirectCloseCoin.share_no_run_le_lift`: for a setup whose register binds on every
  permutation, one prover is accepted at a claim with no valid run with probability at most
  `n · ε`, plus `coinError`, plus the probability that the extractor returns a collision on
  the queries of that prover's lift.
* `DirectCloseCoin.noRunValue_le`: so `noRunValue` is at most `n · ε`, plus `coinError`, plus
  `collisionValue`.
* `DirectCloseCoin.compiled_no_run`: **the compiled bound for a setup whose register binds on
  every permutation.**

Scope. The class of adversaries is every computation of at most `Q` forward and inverse
queries of the permutation that returns a proof string and an ideal claim. The game is fixed
before the permutation, and so is its codec. `collisionValue` is a quantity of a fixed sponge
and is not bounded here: a fixed function with more inputs than outputs has a collision, and a
prover can have one built in. `noRunValue` is not bounded for a setup whose register binds on
one permutation only.

A hybrid past the first refresh. `compiled_no_run_le_value` draws one permutation for the
verifier's sponge, the hash trees and the check. At a setup whose register binds its table to
paths on a fixed function, as past the first refresh, an honest proof's paths are on that
function and not on the drawn permutation. There the statement is a hybrid that describes no
honest experiment: the honest system has the sponge on one permutation and the trees and the
register on the fixed one, with the adversary's calls of the fixed one as queries, and no
theorem here is about that two-permutation experiment
(`paper/decisions/DR-013-fiat-shamir-assumption.md`, the entries of 2026-12-27).
-/

namespace ProtogaLattice.Compression.Game

/-- Every path ends in the property that always holds. -/
theorem avoids_true {α : Type} : ∀ g : Game α, g.Avoids fun _ => True
  | pure _ => trivial
  | draw _ _ next => fun c _ => avoids_true (next c)
  | recv _ next => fun m => avoids_true (next m)

namespace Interaction

variable {T U β : Type} {Ω : Type} [Fintype Ω]

theorem share_nonneg (ans : Ω → T → U) (I : Interaction T U β)
    (E : Ω → List (T × U) → β → Prop) : 0 ≤ share ans I E :=
  div_nonneg (Finset.sum_nonneg fun ω _ => prob_nonneg (ans ω) I (E ω)) (Nat.cast_nonneg _)

theorem share_le_one (ans : Ω → T → U) (I : Interaction T U β)
    (E : Ω → List (T × U) → β → Prop) : share ans I E ≤ 1 := by
  rcases isEmpty_or_nonempty Ω with empty | nonempty
  · simp [share]
  · have card : (0 : ℝ) < Fintype.card Ω := by exact_mod_cast Fintype.card_pos
    rw [share, div_le_one card]
    calc ∑ ω, prob (ans ω) I (E ω) ≤ ∑ _ω : Ω, (1 : ℝ) :=
          Finset.sum_le_sum fun ω _ => prob_le_one (ans ω) I (E ω)
      _ = Fintype.card Ω := by simp

/-- A bound that holds on each oracle between an experiment and two events of another holds
over the oracles. -/
theorem share_le_add_add {α : Type} [Nonempty Ω] (ans : Ω → T → U) (I : Interaction T U α)
    (I' : Interaction T U β) (E : Ω → List (T × U) → α → Prop)
    (E' E'' : Ω → List (T × U) → β → Prop) {cost : ℝ}
    (each : ∀ ω, prob (ans ω) I (E ω) ≤
      cost + prob (ans ω) I' (E' ω) + prob (ans ω) I' (E'' ω)) :
    share ans I E ≤ cost + share ans I' E' + share ans I' E'' := by
  have card : (0 : ℝ) < Fintype.card Ω := by exact_mod_cast Fintype.card_pos
  rw [share, share, share, div_le_iff₀ card, add_mul, add_mul, div_mul_cancel₀ _ card.ne',
    div_mul_cancel₀ _ card.ne']
  calc ∑ ω, prob (ans ω) I (E ω)
      ≤ ∑ ω, (cost + prob (ans ω) I' (E' ω) + prob (ans ω) I' (E'' ω)) :=
        Finset.sum_le_sum fun ω _ => each ω
    _ = cost * Fintype.card Ω + ∑ ω, prob (ans ω) I' (E' ω) + ∑ ω, prob (ans ω) I' (E'' ω) := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ,
          nsmul_eq_mul, mul_comm]

end Interaction

end ProtogaLattice.Compression.Game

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
  {rt cp ν lam l₂ sp tq ρ : ℕ} (R : X.VariantR K cp ν lam l₂ sp tq ρ)
  (Ds : CircuitKind → SpotDecider (ZMod q) cp) [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K] (E : Type)

/-- **What the adversary, the compiled verifier and the check return**: the proof string with
the ideal claim, the verifier's result, and the check's. -/
abbrev CheckedOutput : Type :=
  ((List (ZMod q) × R.DirectCloseIdealClaim Ds) × Option (Option (R.CoinTranscript Ds E))) × Bool

variable {E}

/-- **The check that follows the compiled verifier**: on an accepted transcript, the ideal
direct close on the adversary's ideal claim at the transcript's drawn elements. It rejects
when the verifier has. -/
noncomputable def closeCheck (bound : CircuitKind → ℕ) :
    (List (ZMod q) × R.DirectCloseIdealClaim Ds) × Option (Option (R.CoinTranscript Ds E)) →
      BlockComp (ZMod q) rt cp Bool
  | (pa, some (some T)) => coinCheckM bound (pa.2, T.coins.lists)
  | _ => .pure false

/-- **The event of the compiled direct close with its check.** The check accepts; the
verifier's result is a transcript; the ideal claim's first half is the clear claim of the
transcript's two tables; for a claim with a proof, the statements of each kind's certificates
open that kind's export digest in the last running instance; and the claim has no valid run of
the application of its steps less the schedule's refresh steps (`NoValidRun`). -/
def AcceptedNoRun (out : R.CheckedOutput Ds E) : Prop :=
  out.2 = true ∧ ∃ T, out.1.2 = some (some T) ∧ out.1.1.2.1 = T.close.claim ∧
    (∀ p, T.close.claim.proof = some p →
      ∀ kind, chainDigest (R.expHash kind) ((out.1.1.2.2 kind).map R.stmt) =
        p.running.2.exp.get kind) ∧
    R.NoValidRun out.1.1.2.1.statement

variable {R Ds}

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- The check calls the permutation at most `coinCloseCalls` times. -/
theorem queryBound_closeCheck (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) (bound : CircuitKind → ℕ)
    (x : (List (ZMod q) × R.DirectCloseIdealClaim Ds) ×
      Option (Option (R.CoinTranscript Ds E))) :
    (R.closeCheck Ds (rt := rt) bound x).QueryBound (coinCloseCalls R.steps Ds rt bound) := by
  obtain ⟨pa, _ | _ | T⟩ := x
  · exact .pure _ _
  · exact .pure _ _
  · exact queryBound_coinCheckM hr hw hmid bound _

omit [NeZero q] [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] in
/-- The check queries off the tag when each kind's five capacities are roots other than it. -/
theorem offTag_closeCheck {roots : Finset (Fin cp → ZMod q)} {tag : Fin cp → ZMod q}
    (off : ∀ kind, (R.steps kind).StepRootsOff roots tag) (bound : CircuitKind → ℕ)
    (x : (List (ZMod q) × R.DirectCloseIdealClaim Ds) ×
      Option (Option (R.CoinTranscript Ds E))) :
    OffTag roots tag (R.closeCheck Ds (rt := rt) bound x) := by
  obtain ⟨pa, _ | _ | T⟩ := x
  · exact OffTag.pure _
  · exact OffTag.pure _
  · exact offTag_coinCheckM off bound _

/-- The ideal claim in the output of a prover with positions. -/
abbrev auxOf {L : Type} (a : R.CheckedOutput Ds E × L) : R.DirectCloseIdealClaim Ds :=
  a.1.1.1.2

omit [DecidableEq K] in
/-- **The bridge.** Let the game's result on a prover's path be the verdict in its output, let
the output have `AcceptedNoRun`, and let the check on the permutation `σ` return what the
output holds. Then the game accepts with valid certificates on `σ` (`CoinCertified`), for a
claim with no valid run of the application. -/
theorem certified_of_checked {L : Type} {bound : CircuitKind → ℕ}
    {σ : Perm (Block (ZMod q) rt cp)}
    {y : (R.CheckedOutput Ds E × L) × Option (Option (R.CoinTranscript Ds E))}
    (verdict : ∃ a, y.2 = some a ∧ y.1.1.1.2 = some a) (holds : R.AcceptedNoRun Ds y.1.1)
    (checked : (R.closeCheck Ds bound y.1.1.1).run σ = y.1.1.2) :
    R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
      R.NoValidRun (auxOf y.1).1.statement := by
  obtain ⟨a, result, same⟩ := verdict
  obtain ⟨accepted, T, hT, claim, digests, none⟩ := holds
  obtain rfl : a = some T := Option.some.inj (same.symm.trans hT)
  refine ⟨⟨T, result, claim, fun p hp => ?_⟩, none⟩
  have run : (coinCheckM bound (auxOf y.1, T.coins.lists)).run σ = true := by
    rw [← accepted, ← checked]
    obtain ⟨⟨⟨⟨pa, res⟩, z⟩, l⟩, verdict'⟩ := y
    cases hT
    rfl
  have hp' : (auxOf y.1).1.proof = some p := by rw [claim]; exact hp
  obtain ⟨lengths, kinds⟩ := (run_coinCheckM (⇑σ) bound hp').mp run
  exact ⟨lengths, fun kind C hC => (verify_run _ _ _ _ _).mp
    (((run_coinKindCheckM (⇑σ) kind _ _ _).mp (kinds kind)).1 C hC), digests p hp⟩

namespace DirectCloseCoin

variable {Shown : Type} [Field E] [Fintype E] [DecidableEq E] [Algebra E K]
  {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp} (S : R.DirectCloseCoin Ds Shown O E)

/-- What a prover with positions of the compiled bound returns: the output of the adversary,
the verifier and the check, with the pairs it claims. -/
abbrev Out : Type :=
  R.CheckedOutput Ds E × List (Block (ZMod q) rt cp × Block (ZMod q) rt cp)

/-- **The largest probability that a prover with positions is accepted with valid certificates
at a claim with no valid run**, over a uniform permutation and the coins, among the provers of
`S.game` with at most `m` queries and `n` restorations. -/
noncomputable def noRunValue (bound : CircuitKind → ℕ) (m n : ℕ) : ℝ :=
  ⨆ P : {P : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game
      (Out (R := R) (Ds := Ds) (E := E) (rt := rt)) // P.AtMost n ∧ P.Asks m},
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (P.1.erase [])
      fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
        R.NoValidRun (auxOf y.1).1.statement

/-- **The largest probability that the extractor returns a collision of a fixed sponge on the
queries of a prover's lift**, over a uniform permutation and the coins, among the provers of
`S.game` with at most `m` queries and `n` restorations, each padded to `n` restorations. -/
noncomputable def collisionValue (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (m n : ℕ) : ℝ :=
  ⨆ P : {P : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game
      (Out (R := R) (Ds := Ds) (E := E) (rt := rt)) // P.AtMost n ∧ P.Asks m},
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift (P.1.padTo n)).erase [])
      (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst))

theorem noRunValue_nonneg (bound : CircuitKind → ℕ) (m n : ℕ) : 0 ≤ S.noRunValue bound m n :=
  Real.iSup_nonneg fun _ => share_nonneg _ _ _

theorem noRunValue_le_one (bound : CircuitKind → ℕ) (m n : ℕ) : S.noRunValue bound m n ≤ 1 :=
  Real.iSup_le (fun _ => share_le_one _ _ _) zero_le_one

theorem collisionValue_nonneg (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (m n : ℕ) : 0 ≤ S.collisionValue lay C₀ ec bound m n :=
  Real.iSup_nonneg fun _ => share_nonneg _ _ _

theorem collisionValue_le_one (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) (m n : ℕ) : S.collisionValue lay C₀ ec bound m n ≤ 1 :=
  Real.iSup_le (fun _ => share_le_one _ _ _) zero_le_one

/-- A prover's probability is at most the value. -/
theorem share_le_noRunValue (bound : CircuitKind → ℕ) {m n : ℕ}
    {P : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game
      (Out (R := R) (Ds := Ds) (E := E) (rt := rt))}
    (atMost : P.AtMost n) (asks : P.Asks m) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (P.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (auxOf y.1).1.statement) ≤ S.noRunValue bound m n :=
  le_ciSup (f := fun P : {P : Restorer (PermQuery (Block (ZMod q) rt cp))
      (Block (ZMod q) rt cp) S.game (Out (R := R) (Ds := Ds) (E := E) (rt := rt)) //
        P.AtMost n ∧ P.Asks m} =>
      share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (P.1.erase [])
        fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (auxOf y.1).1.statement)
    ⟨1, fun _ ⟨_, eq⟩ => eq ▸ share_le_one _ _ _⟩ ⟨P, atMost, asks⟩

/-- The collisions on the queries of a prover's lift have at most the value. -/
theorem share_le_collisionValue (lay : ∀ kind, R.Layout kind)
    (C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν))
    (ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K))
    (bound : CircuitKind → ℕ) {m n : ℕ}
    {P : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game
      (Out (R := R) (Ds := Ds) (E := E) (rt := rt))}
    (atMost : P.AtMost n) (asks : P.Asks m) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) ((S.lift (P.padTo n)).erase [])
        (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst)) ≤
      S.collisionValue lay C₀ ec bound m n :=
  le_ciSup (f := fun P : {P : Restorer (PermQuery (Block (ZMod q) rt cp))
      (Block (ZMod q) rt cp) S.game (Out (R := R) (Ds := Ds) (E := E) (rt := rt)) //
        P.AtMost n ∧ P.Asks m} =>
      share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
        ((S.lift (P.1.padTo n)).erase [])
        (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst)))
    ⟨1, fun _ ⟨_, eq⟩ => eq ▸ share_le_one _ _ _⟩ ⟨P, atMost, asks⟩

open Classical in
/-- **The compiled direct close with its check, for any setup.** Let the setup's draws fit `ε`,
let `cod` be a codec of its game whose draws each read an element, over the field and the rate
of the hash trees' sponge, and let each kind's five capacities be roots other than the compiled
verifier's tag. Take any adversary of at most `Q` forward and inverse queries of the permutation
that returns a proof string and an ideal claim, and let `N = Q + calls S.game cod rt +
coinCloseCalls rt bound`. The share of the permutations on which the compiled verifier accepts
the proof string and the output has `AcceptedNoRun` is at most
`permSlack · (6 · N · ε + noRunValue bound N (6 · N))` plus the capacity collisions of `N`
queries. -/
theorem compiled_no_run_le_value {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (cod : Codec (ZMod q) S.game) (positive : Codec.Positive S.game cod) (hr : 0 < rt)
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
          (((6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε +
            S.noRunValue bound (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
              (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound))) +
        ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ rt) (Fintype.card (ZMod q) ^ cp)
          (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℚ) : ℝ) :=
  compiled_aux_checked S.game cod positive S.game_runsLe hr htag (fun _ => True)
    (avoids_true _) (S.game_densityLe fits hval hlt) fits.nonneg hA
    (queryBound_closeCheck hr hw hmid bound) (offTag_closeCheck off bound) hN hC
    (R.AcceptedNoRun Ds) (S.noRunValue_nonneg bound _ _) fun _ atMost asks =>
      (share_mono_answered _ _ fun _ _ _ _ event =>
        certified_of_checked event.2.1 event.2.2.1 event.2.2.2).trans
        (S.share_le_noRunValue bound atMost asks)

section Knowledge

variable {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

omit [Field E] [Fintype E] [DecidableEq E] [Algebra E K] in
/-- The error of the ideal direct close at given positions is not negative, under the
hypotheses of its knowledge soundness and for a type of ideal claims with an element: it
bounds the probability of an event of an experiment that asks nothing. -/
theorem coinError_nonneg {lay : ∀ kind, R.Layout kind}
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
    (inhabited : Nonempty (R.DirectCloseIdealClaim Ds)) (bound : CircuitKind → ℕ) (n : ℕ) :
    0 ≤ coinError R.steps rt roots err bound (n + coinCloseCalls R.steps Ds rt bound) :=
  (share_nonneg _ _ _).trans (anchored_extraction_knowledge (E := Unit) (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr hw hmid bound
    (fun _ : Unit => none) (fun _ => Classical.choice inhabited) (.done ()) (.done () n))

/-- **The same with the prover's own collision share.** For a setup whose register binds on
every permutation, a prover with positions of at most `m` queries and `n` restorations is
accepted with valid certificates at a claim with no valid run with probability at most
`n · ε`, plus `coinError` at `m + 2 · (n + 1) + coinCloseCalls rt bound` queries, plus the
probability that the extractor returns a collision of a fixed sponge on the queries of that
prover's lift. No supremum over the provers is taken. -/
theorem share_no_run_le_lift {lay : ∀ kind, R.Layout kind}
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
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    {P : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game
      (Out (R := R) (Ds := Ds) (E := E) (rt := rt))}
    (atMost : P.AtMost n) (asks : P.Asks m) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (P.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (auxOf y.1).1.statement) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
          ((S.lift (P.padTo n)).erase [])
          (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst)) := by
  have split := share_le_add_add (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
    (P.erase []) ((S.lift (P.padTo n)).erase [])
    (fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
      R.NoValidRun (auxOf y.1).1.statement)
    (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst))
    (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst))
    (cost := n * ε) fun σ => by
      have bounded := every_prover_at_no_run (lay := lay) (C₀ := C₀) (ec := ec) bound S
        (binds σ) fits hval hlt har hary auxOf (Restorer.rounds_padTo atMost)
      rwa [Restorer.erase_padTo] at bounded
  have lifted := (S.lift_preserves_atMost har hary asks atMost).2.2.1
  exact split.trans (add_le_add (add_le_add le_rfl
    (anchored_extraction_knowledge sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr hw hmid bound Prod.snd (auxOf ∘ Prod.fst) _ lifted))
    le_rfl)


/-- **For a setup whose register binds on every permutation, every prover with positions is
accepted with valid certificates at a claim with no valid run with probability at most
`n · ε`, plus `coinError`, plus the collisions of a fixed sponge on the queries of its lift.**
The prover asks at most `m` queries and restores at most `n` times, and `coinError` is at
`m + 2 · (n + 1) + coinCloseCalls rt bound` queries. -/
theorem share_no_run_le {lay : ∀ kind, R.Layout kind}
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
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    {P : Restorer (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp) S.game
      (Out (R := R) (Ds := Ds) (E := E) (rt := rt))}
    (atMost : P.AtMost n) (asks : P.Asks m) :
    share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) (P.erase [])
        (fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
          R.NoValidRun (auxOf y.1).1.statement) ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        S.collisionValue lay C₀ ec bound m n :=
  (S.share_no_run_le_lift sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr hw
    hmid hary hval hlt bound binds fits atMost asks).trans
    (add_le_add le_rfl (S.share_le_collisionValue lay C₀ ec bound atMost asks))

/-- The same as a bound on the value, for a type of ideal claims with an element. -/
theorem noRunValue_le {lay : ∀ kind, R.Layout kind}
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
    (inhabited : Nonempty (R.DirectCloseIdealClaim Ds))
    (bound : CircuitKind → ℕ) (m n : ℕ) {ε : ℝ}
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε) :
    S.noRunValue bound m n ≤
      n * ε + coinError R.steps rt roots err bound
          (m + 2 * (n + 1) + coinCloseCalls R.steps Ds rt bound) +
        S.collisionValue lay C₀ ec bound m n :=
  Real.iSup_le (fun P => S.share_no_run_le sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr hw hmid hary hval hlt bound binds fits P.2.1 P.2.2)
    (add_nonneg (add_nonneg (mul_nonneg (Nat.cast_nonneg _) fits.nonneg)
      (coinError_nonneg (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal han hfr had har haa hr hw hmid inhabited bound _))
      (S.collisionValue_nonneg lay C₀ ec bound m n))

open Classical in
/-- **The compiled direct close with its check, for a setup whose register binds on every
permutation.** Under the hypotheses of `compiled_no_run_le_value` and of the knowledge
soundness of the ideal direct close at given positions, take any adversary of at most `Q`
forward and inverse queries of the permutation that returns a proof string and an ideal claim,
and let `N = Q + calls S.game cod rt + coinCloseCalls rt bound`. The share of the permutations
on which the compiled verifier accepts the proof string, the ideal direct close accepts the
ideal claim at the drawn positions, the certificates open the export digests, and the claim has
no valid run of the application is at most

`permSlack · (6 · N · ε + 6 · N · ε + coinError (N + 2 · (6 · N + 1) + coinCloseCalls) +
collisionValue N (6 · N))`

plus the capacity collisions of `N` queries. The compiled verifier's sponge, the hash trees and
the certificates' transcripts are on the one permutation. `collisionValue` is the one term
that is not a number: the largest probability that the extractor returns a collision of a
fixed sponge of the scheme on the queries of a prover's lift. -/
theorem compiled_no_run {lay : ∀ kind, R.Layout kind}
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
            (((6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε +
              coinError R.steps rt roots err bound
                (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound +
                  2 * (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) + 1) +
                  coinCloseCalls R.steps Ds rt bound) +
              S.collisionValue lay C₀ ec bound
                (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
                (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)))) +
        ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ rt) (Fintype.card (ZMod q) ^ cp)
          (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℚ) : ℝ) := by
  have value := S.noRunValue_le (lay := lay) sound ranged hsys hcap hq hstep hfl hfn hal han hfr
    had har haa hr hw hmid hary hval hlt ⟨(A.run (answer 1)).2⟩ bound
    (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
    (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)) binds fits
  have slack := permSlack_nonneg (Fintype.card (Block (ZMod q) rt cp))
    (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
  have first := S.compiled_no_run_le_value fits hval hlt cod positive hr htag off hw hmid bound
    hA hN hC
  exact first.trans (add_le_add (mul_le_mul_of_nonneg_left (add_le_add le_rfl value) slack)
    le_rfl)

end Knowledge

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
