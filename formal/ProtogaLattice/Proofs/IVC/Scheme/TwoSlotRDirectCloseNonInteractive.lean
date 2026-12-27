import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinChecked
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinWire
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinCompiled
import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Complete

/-!
# Variant R: the non-interactive direct close, with handles of field elements

Decision records: `paper/decisions/DR-045-direct-close-compression.md`, section 10, and
`paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The final proof of the direct close is a string of elements of `ZMod q`: the encodings of the
messages of `DirectCloseCoin.game`, with each challenge read from a duplex sponge on the
permutation of the hash trees. Its first and main messages are handles, vectors of fixed
numbers of elements, read through fixed maps to the setup's messages
(`DirectCloseCoin.restrict`).

* `DirectCloseCoin.noRunValue_le_of`, `DirectCloseCoin.compiled_no_run_of`: the bounds of
  `Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinChecked` with the extraction half as a hypothesis
  at the experiment's query count, in place of `coinError`.
* `DirectCloseCoin.handles_accepts_no_run_le`: **soundness of the non-interactive direct close
  with handles.** For a setup whose register binds on every permutation, with stated lengths,
  and every pair of handle maps, there is a codec whose draws each read an element, with at
  most `wireLength` calls of the verifier, such that every adversary of `Q` forward and inverse
  queries makes the compiled verifier and the ideal direct close accept a claim with no valid
  run of the application on at most the stated share of the permutations.
* `DirectCloseCoin.handles_accepts_le_value`: **the same for any setup**, with `noRunValue` in
  the bound, and the game alone against a fixed function on which the register binds.
* `DirectCloseCoin.canEnsure_handles`: handle maps that name the honest prover's messages: one
  first handle, and a main handle for each draw of the positions and the consistency point.
* `DirectCloseCoin.handles_honest_accepted`: **completeness.** For a prover of the setup's game
  that wins with probability 1 and main handles at least as many as the draws before the main
  message, there are handle maps under which, for every codec, tag and function in place of
  the permutation, the compiled verifier accepts the honest proof string.
  `DirectCloseCoin.vector_handles_honest_accepted` is the same for handles of field elements.

What a handle is. The maps from handles to messages are fixed before the permutation is drawn
and are not computed by the verifier. This is a commitment that binds perfectly and opens
ideally: a handle names one table. It is the model of `DirectCloseCoin.game` itself, whose
main message is the table. Replacing it by a lattice commitment with a proof of opening is the
step that `LiftedOpeningKnowledge` (`Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery`) states
for the interactive experiment. That step is not stated or proved for the compiled verifier
here, and the bounds of this module are conditional on it for a proof whose handle is a
commitment that the prover opens.

The word that a first message declares under an accumulator's root is not a handle: it is read
from the prover's queries by `DirectCloseCoin.lift`, inside `every_prover_at_no_run`, which
`noRunValue_le_of` uses. The binding used there is that of the hash tree on the same
permutation, within `coinError` or the hypothesis `anchored`.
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
  {C₀ : Code.LinearCode (ZMod q) (2 ^ ℓz) (2 ^ ν)}
  {ec : ((Fin ν → Bool) → Option K) → Option ((Fin ν → Bool) → K)}
  {roots : Finset (Fin cp → ZMod q)}

/-- **`noRunValue` with the extraction half as a hypothesis.** For a setup whose register binds
on every permutation, let `δ` bound the probability of `AnchoredExtractionFails` over a uniform
permutation for every experiment of `m + 2 · (n + 1)` queries. Then `noRunValue` at `m`
queries and `n` restorations is at most `n · ε + δ` plus `collisionValue`. -/
theorem noRunValue_le_of {lay : ∀ kind, R.Layout kind}
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (bound : CircuitKind → ℕ) (m n : ℕ) {ε δ : ℝ}
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε) (hδ : 0 ≤ δ)
    (anchored : ∀ I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Out (R := R) (Ds := Ds) (E := E) (rt := rt) × Option (Option (R.CoinTranscript Ds E))),
      I.QueryBound (m + 2 * (n + 1)) →
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst)) ≤ δ) :
    S.noRunValue bound m n ≤ n * ε + δ + S.collisionValue lay C₀ ec bound m n := by
  refine Real.iSup_le (fun P => ?_) (add_nonneg (add_nonneg
    (mul_nonneg (Nat.cast_nonneg _) fits.nonneg) hδ) (S.collisionValue_nonneg lay C₀ ec bound m n))
  have split := share_le_add_add (fun σ : Perm (Block (ZMod q) rt cp) => answer σ)
    (P.1.erase []) ((S.lift (P.1.padTo n)).erase [])
    (fun σ _ y => R.CoinCertified Ds bound Prod.snd (auxOf ∘ Prod.fst) σ y ∧
      R.NoValidRun (auxOf y.1).1.statement)
    (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst))
    (R.CoinCollisionExtracted Ds lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst))
    (cost := n * ε) fun σ => by
      have bounded := every_prover_at_no_run (lay := lay) (C₀ := C₀) (ec := ec) bound S
        (binds σ) fits hval hlt har hary auxOf (Restorer.rounds_padTo P.2.1)
      rwa [Restorer.erase_padTo] at bounded
  have lifted := (S.lift_preserves_atMost har hary P.2.2 P.2.1).2.2.1
  exact split.trans (add_le_add (add_le_add le_rfl (anchored _ lifted))
    (S.share_le_collisionValue lay C₀ ec bound P.2.1 P.2.2))

open Classical in
/-- **The compiled direct close with its check, with the extraction half as a hypothesis.**
`compiled_no_run` with `δ` in place of `coinError`, where `δ` bounds the probability of
`AnchoredExtractionFails` over a uniform permutation for every experiment of
`N + 2 · (6 · N + 1)` queries, `N = Q + calls S.game cod rt + coinCloseCalls rt bound`. -/
theorem compiled_no_run_of {lay : ∀ kind, R.Layout kind}
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize)
    (bound : CircuitKind → ℕ) {ε δ : ℝ}
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε) (hδ : 0 ≤ δ)
    (cod : Codec (ZMod q) S.game) (positive : Codec.Positive S.game cod)
    {tag : Fin cp → ZMod q} (htag : tag ∈ roots)
    (off : ∀ kind, (R.steps kind).StepRootsOff roots tag)
    {A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
      (List (ZMod q) × R.DirectCloseIdealClaim Ds)} {Q : ℕ} (hA : A.QueryBound Q)
    (hN : Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound ≤
      Fintype.card (ZMod q) ^ rt) (hC : 2 ≤ Fintype.card (ZMod q) ^ cp)
    (anchored : ∀ I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
        (Out (R := R) (Ds := Ds) (E := E) (rt := rt) × Option (Option (R.CoinTranscript Ds E))),
      I.QueryBound (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound +
          2 * (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) + 1)) →
        share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
          (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst)) ≤ δ) :
    (#{σ : Perm (Block (ZMod q) rt cp) |
          ((compiledAux S.game tag cod A (R.closeCheck Ds bound)).run (answer σ)).1.2.isSome ∧
          R.AcceptedNoRun Ds
            ((compiledAux S.game tag cod A (R.closeCheck Ds bound)).run (answer σ))} : ℝ) /
        (Fintype.card (Block (ZMod q) rt cp)).factorial ≤
      permSlack (Fintype.card (Block (ZMod q) rt cp))
          (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) *
          (((6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε +
            (((6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε +
              δ +
              S.collisionValue lay C₀ ec bound
                (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
                (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)))) +
        ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ rt) (Fintype.card (ZMod q) ^ cp)
          (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound) : ℚ) : ℝ) := by
  have value := S.noRunValue_le_of (lay := lay) har hary hval hlt bound
    (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
    (6 * (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)) binds fits hδ anchored
  have slack := permSlack_nonneg (Fintype.card (Block (ZMod q) rt cp))
    (Q + calls S.game cod rt + coinCloseCalls R.steps Ds rt bound)
  have first := S.compiled_no_run_le_value fits hval hlt cod positive hr htag off hw hmid bound
    hA hN hC
  exact first.trans (add_le_add (mul_le_mul_of_nonneg_left (add_le_add le_rfl value) slack)
    le_rfl)

variable {S}

/-- **Handle maps that name the honest prover's messages.** Let a prover of the setup's game
end at every challenge in a transcript with the property `Good`, let the first handles have an
element, and let there be at least as many main handles as draws of the positions and the
consistency point. Then there are handle maps under which a prover of the game with handles
does the same. -/
theorem canEnsure_handles {First' Main' : Type} [Nonempty First'] [Fintype Main']
    (Good : R.CoinTranscript Ds E → Prop)
    (ensure : CanEnsure S.game fun res => ∃ T, res = some T ∧ Good T)
    (room : Fintype.card (SpotCoins Ds × (Fin ℓz → E)) ≤ Fintype.card Main') :
    ∃ (toFirst : First' → S.First) (toMain : First' → Main' → S.Main),
      CanEnsure (S.restrict toFirst toMain).game fun res => ∃ T, res = some T ∧ Good T := by
  classical
  rw [game_eq_tail] at ensure
  obtain ⟨o, after⟩ := ensure
  cases o with
  | none =>
    obtain ⟨T, absent, -⟩ := after
    cases absent
  | some f =>
    have each : ∀ p : SpotCoins Ds × (Fin ℓz → E), ∃ m : S.Main,
        CanEnsure (S.tail f p.1 p.2 m) fun res => ∃ T, res = some T ∧ Good T := fun p => by
      obtain ⟨o', sure⟩ := after p.1 p.2
      cases o' with
      | none =>
        obtain ⟨T, absent, -⟩ := sure
        cases absent
      | some m => exact ⟨m, sure⟩
    choose mainOf sure using each
    obtain ⟨name⟩ := Function.Embedding.nonempty_of_card_le room
    refine ⟨fun _ => f, fun _ h => if known : ∃ p, name p = h then mainOf known.choose
      else mainOf (0, fun _ => 0), ?_⟩
    rw [restrict_game]
    refine ⟨some (Classical.arbitrary First'), fun x point => ⟨some (name (x, point)), ?_⟩⟩
    have known : ∃ p, name p = name (x, point) := ⟨_, rfl⟩
    have same : known.choose = (x, point) := name.injective known.choose_spec
    show CanEnsure (S.tail f x point (if known : ∃ p, name p = name (x, point) then
      mainOf known.choose else mainOf (0, fun _ => 0))) _
    rw [dite_eq_left known, same]
    exact sure (x, point)

/-- **Completeness of the non-interactive direct close with handles.** Let a strategy of the
setup's game end in a transcript with the property `Good` with probability 1, let the first
handles have an element, and let there be at least as many main handles as draws of the
positions and the consistency point. Then there are handle maps such that for every codec of
the game with handles, every tag and every answer to the forward and inverse queries, the
compiled verifier accepts the honest prover's proof string with a transcript that has
`Good`. -/
theorem handles_honest_accepted {First' Main' : Type} [Nonempty First'] [Fintype Main']
    (Good : R.CoinTranscript Ds E → Prop)
    {st : Strategy (Option (R.CoinTranscript Ds E))}
    (wins : prob st S.game (fun res => ∃ T, res = some T ∧ Good T) = 1)
    (room : Fintype.card (SpotCoins Ds × (Fin ℓz → E)) ≤ Fintype.card Main') :
    ∃ (toFirst : First' → S.First) (toMain : First' → Main' → S.Main),
      ∀ (cod : Codec (ZMod q) (S.restrict toFirst toMain).game) (tag : Fin cp → ZMod q)
        (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp),
        ∃ T, (compiledVerify (S.restrict toFirst toMain).game tag cod
            ((honestProver (fun res => ∃ T, res = some T ∧ Good T)
              (S.restrict toFirst toMain).game tag cod).run O')).run O' = some (some T) ∧
          Good T := by
  obtain ⟨toFirst, toMain, ensure⟩ :=
    canEnsure_handles (First' := First') Good (CanEnsure.of_prob_one st wins) room
  refine ⟨toFirst, toMain, fun cod tag O' => ?_⟩
  obtain ⟨a, accepted, T, rfl, good⟩ := compiledVerify_honest ensure tag cod O'
  exact ⟨T, accepted, good⟩

variable (S)

open Classical in
/-- **Soundness of the non-interactive direct close with handles of field elements.** Take a
setup whose register binds on every permutation, whose draws fit `ε` and whose messages have
the lengths `lengths`, and maps from first handles of `first` elements and main handles of
`main` elements to its messages. The game with handles has a codec whose draws each read an
element, under which the compiled verifier calls the permutation at most
`wireLength e (first + 1) (main + 1) round named rows` times, such that the following holds.

For every set of roots with the tag, off which the hash trees and the certificates' transcripts
start, and every adversary of at most `Q` forward and inverse queries of the permutation that
returns a proof string and an ideal claim, let `N = Q + calls + coinCloseCalls rt bound`, with
`N ≤ q^rt`, and let `δ` bound the probability of `AnchoredExtractionFails` over a uniform
permutation for every experiment of `N + 2 · (6 · N + 1)` queries. The share of the
permutations on which the compiled verifier accepts the proof string, the ideal direct close
accepts the ideal claim at the drawn positions, the certificates open the export digests, and
the claim has no valid run of the application is at most

`permSlack · (6 · N · ε + 6 · N · ε + δ + collisionValue N (6 · N))`

plus the capacity collisions of `N` queries. `collisionValue` is the one term that is not a
number: the largest probability that the extractor returns a collision of a fixed sponge of
the scheme on the queries of a prover's lift. -/
theorem handles_accepts_no_run_le {lay : ∀ kind, R.Layout kind}
    (har : ∀ kind, (R.steps kind).acc.digest ≤ rt)
    (hary : ∀ kind, 0 < (R.steps kind).acc.arity)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) {ε : ℝ}
    (binds : ∀ σ : Perm (Block (ZMod q) rt cp), S.BindsOn σ) (fits : S.Fits ε)
    {e round named rows : ℕ} (lengths : S.Lengths e round named rows) (first main : ℕ)
    (toFirst : (Fin first → ZMod q) → S.First)
    (toMain : (Fin first → ZMod q) → (Fin main → ZMod q) → S.Main) :
    ∃ cod : Codec (ZMod q) (S.restrict toFirst toMain).game,
      Codec.Positive (S.restrict toFirst toMain).game cod ∧
      calls (S.restrict toFirst toMain).game cod rt ≤
        S.wireLength e (first + 1) (main + 1) round named rows ∧
      ∀ (roots : Finset (Fin cp → ZMod q)) (tag : Fin cp → ZMod q), tag ∈ roots →
        (∀ kind, (R.steps kind).StepRootsOff roots tag) →
        ∀ (bound : CircuitKind → ℕ) (A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
          (List (ZMod q) × R.DirectCloseIdealClaim Ds)) (Q : ℕ), A.QueryBound Q →
        Q + calls (S.restrict toFirst toMain).game cod rt + coinCloseCalls R.steps Ds rt bound ≤
          Fintype.card (ZMod q) ^ rt → 2 ≤ Fintype.card (ZMod q) ^ cp →
        ∀ δ : ℝ, 0 ≤ δ →
        (∀ I : Interaction (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
            (Out (R := R) (Ds := Ds) (E := E) (rt := rt) ×
              Option (Option (R.CoinTranscript Ds E))),
          I.QueryBound (Q + calls (S.restrict toFirst toMain).game cod rt +
              coinCloseCalls R.steps Ds rt bound +
              2 * (6 * (Q + calls (S.restrict toFirst toMain).game cod rt +
                coinCloseCalls R.steps Ds rt bound) + 1)) →
            share (fun σ : Perm (Block (ZMod q) rt cp) => answer σ) I
              (R.AnchoredExtractionFails lay C₀ ec bound Prod.snd (auxOf ∘ Prod.fst)) ≤ δ) →
        (#{σ : Perm (Block (ZMod q) rt cp) |
              ((compiledAux (S.restrict toFirst toMain).game tag cod A
                (R.closeCheck Ds bound)).run (answer σ)).1.2.isSome ∧
              R.AcceptedNoRun Ds ((compiledAux (S.restrict toFirst toMain).game tag cod A
                (R.closeCheck Ds bound)).run (answer σ))} : ℝ) /
            (Fintype.card (Block (ZMod q) rt cp)).factorial ≤
          permSlack (Fintype.card (Block (ZMod q) rt cp))
              (Q + calls (S.restrict toFirst toMain).game cod rt +
                coinCloseCalls R.steps Ds rt bound) *
              (((6 * (Q + calls (S.restrict toFirst toMain).game cod rt +
                  coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε +
                (((6 * (Q + calls (S.restrict toFirst toMain).game cod rt +
                    coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε + δ +
                  (S.restrict toFirst toMain).collisionValue lay C₀ ec bound
                    (Q + calls (S.restrict toFirst toMain).game cod rt +
                      coinCloseCalls R.steps Ds rt bound)
                    (6 * (Q + calls (S.restrict toFirst toMain).game cod rt +
                      coinCloseCalls R.steps Ds rt bound)))) +
            ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ rt)
              (Fintype.card (ZMod q) ^ cp)
              (Q + calls (S.restrict toFirst toMain).game cod rt +
                coinCloseCalls R.steps Ds rt bound) : ℚ) : ℝ) := by
  obtain ⟨cod, positive, within⟩ :=
    exists_codec (lengths.restrict_vectors first main toFirst toMain) rt
  exact ⟨cod, positive, within, fun roots tag htag off bound A Q hA hN hC δ hδ anchored =>
    (S.restrict toFirst toMain).compiled_no_run_of (lay := lay) har hary hval hlt hr hw hmid
      bound (fun σ => S.restrict_bindsOn toFirst toMain (binds σ))
      (S.restrict_fits toFirst toMain fits) hδ cod positive htag off hA hN hC anchored⟩

open Classical in
/-- **The non-interactive direct close with handles, for any setup.** For a setup whose draws
fit `ε` and whose messages have the lengths `lengths`, and every pair of handle maps, the game
with handles has a codec whose draws each read an element, with at most `wireLength` calls of
the compiled verifier, such that both of the following hold.

* **With the check, on one permutation.** For every adversary of `Q` forward and inverse
  queries that returns a proof string and an ideal claim, with
  `N = Q + calls + coinCloseCalls rt bound ≤ q^rt`, the share of the permutations on which the
  compiled verifier and the ideal direct close accept a claim with no valid run of the
  application is at most `permSlack · (6 · N · ε + noRunValue N (6 · N))` plus the capacity
  collisions. `noRunValue` is not bounded here for a setup whose register binds on one function
  only.
* **The game alone, against a fixed function.** For each function `σ` on which the register
  binds and every adversary of `Q` queries that returns a proof string, with
  `N = Q + calls ≤ q^rt`, the share of the sponge's permutations on which the compiled verifier
  accepts a transcript that lacks the relaxed predicate on `σ`, or is not spot-checked, is at
  most `permSlack · 6 · N · ε` plus the capacity collisions. The hash trees of the transcript
  are on `σ` and the sponge is on the drawn permutation. -/
theorem handles_accepts_le_value
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q))
    (hr : 0 < rt) (hw : ∀ kind, 0 < (R.steps kind).acc.width)
    (hmid : ∀ kind, 0 < (R.steps kind).midSize) {ε : ℝ} (fits : S.Fits ε)
    {e round named rows : ℕ} (lengths : S.Lengths e round named rows) (first main : ℕ)
    (toFirst : (Fin first → ZMod q) → S.First)
    (toMain : (Fin first → ZMod q) → (Fin main → ZMod q) → S.Main) :
    ∃ cod : Codec (ZMod q) (S.restrict toFirst toMain).game,
      Codec.Positive (S.restrict toFirst toMain).game cod ∧
      calls (S.restrict toFirst toMain).game cod rt ≤
        S.wireLength e (first + 1) (main + 1) round named rows ∧
      (∀ (roots : Finset (Fin cp → ZMod q)) (tag : Fin cp → ZMod q), tag ∈ roots →
        (∀ kind, (R.steps kind).StepRootsOff roots tag) →
        ∀ (bound : CircuitKind → ℕ) (A : OracleComp (PermQuery (Block (ZMod q) rt cp))
          (Block (ZMod q) rt cp) (List (ZMod q) × R.DirectCloseIdealClaim Ds)) (Q : ℕ),
        A.QueryBound Q →
        Q + calls (S.restrict toFirst toMain).game cod rt + coinCloseCalls R.steps Ds rt bound ≤
          Fintype.card (ZMod q) ^ rt → 2 ≤ Fintype.card (ZMod q) ^ cp →
        (#{σ : Perm (Block (ZMod q) rt cp) |
              ((compiledAux (S.restrict toFirst toMain).game tag cod A
                (R.closeCheck Ds bound)).run (answer σ)).1.2.isSome ∧
              R.AcceptedNoRun Ds ((compiledAux (S.restrict toFirst toMain).game tag cod A
                (R.closeCheck Ds bound)).run (answer σ))} : ℝ) /
            (Fintype.card (Block (ZMod q) rt cp)).factorial ≤
          permSlack (Fintype.card (Block (ZMod q) rt cp))
              (Q + calls (S.restrict toFirst toMain).game cod rt +
                coinCloseCalls R.steps Ds rt bound) *
              (((6 * (Q + calls (S.restrict toFirst toMain).game cod rt +
                  coinCloseCalls R.steps Ds rt bound) : ℕ) : ℝ) * ε +
                (S.restrict toFirst toMain).noRunValue bound
                  (Q + calls (S.restrict toFirst toMain).game cod rt +
                    coinCloseCalls R.steps Ds rt bound)
                  (6 * (Q + calls (S.restrict toFirst toMain).game cod rt +
                    coinCloseCalls R.steps Ds rt bound))) +
            ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ rt)
              (Fintype.card (ZMod q) ^ cp)
              (Q + calls (S.restrict toFirst toMain).game cod rt +
                coinCloseCalls R.steps Ds rt bound) : ℚ) : ℝ)) ∧
      ∀ (σ : Block (ZMod q) rt cp → Block (ZMod q) rt cp), S.BindsOn σ →
        ∀ (roots : Finset (Fin cp → ZMod q)) (tag : Fin cp → ZMod q), tag ∈ roots →
        ∀ (A : OracleComp (PermQuery (Block (ZMod q) rt cp)) (Block (ZMod q) rt cp)
          (List (ZMod q))) (Q : ℕ), A.QueryBound Q →
        Q + calls (S.restrict toFirst toMain).game cod rt ≤ Fintype.card (ZMod q) ^ rt →
        2 ≤ Fintype.card (ZMod q) ^ cp →
        (#{τ : Perm (Block (ZMod q) rt cp) | CompiledFails (S.restrict toFirst toMain).game tag
              cod (fun res => ¬ ∀ T, res = some T →
                R.DirectCloseRelaxed Ds σ T.coins.lists T.close.claim ∧ SpotChecked T) A τ} :
              ℝ) / (Fintype.card (Block (ZMod q) rt cp)).factorial ≤
          permSlack (Fintype.card (Block (ZMod q) rt cp))
              (Q + calls (S.restrict toFirst toMain).game cod rt) *
              (((6 * (Q + calls (S.restrict toFirst toMain).game cod rt) : ℕ) : ℝ) * ε) +
            ((Duplex.spongeError #roots 0 (Fintype.card (ZMod q) ^ rt)
              (Fintype.card (ZMod q) ^ cp)
              (Q + calls (S.restrict toFirst toMain).game cod rt) : ℚ) : ℝ) := by
  obtain ⟨cod, positive, within⟩ :=
    exists_codec (lengths.restrict_vectors first main toFirst toMain) rt
  exact ⟨cod, positive, within, fun roots tag htag off bound A Q hA hN hC =>
    (S.restrict toFirst toMain).compiled_no_run_le_value (S.restrict_fits toFirst toMain fits)
      hval hlt cod positive hr htag off hw hmid bound hA hN hC,
    fun σ binds roots tag htag A Q hA hN hC =>
      (S.restrict toFirst toMain).compiled_relaxed_on (S.restrict_fits toFirst toMain fits)
        hval hlt (S.restrict_bindsOn toFirst toMain binds) cod positive hr htag hA hN hC⟩

variable {S}

/-- **Completeness with handles of field elements.** `handles_honest_accepted` for first
handles of `first` elements and main handles of `main` elements, where `main` is at least the
elements of the positions and the consistency point. -/
theorem vector_handles_honest_accepted (Good : R.CoinTranscript Ds E → Prop)
    {st : Strategy (Option (R.CoinTranscript Ds E))}
    (wins : prob st S.game (fun res => ∃ T, res = some T ∧ Good T) = 1) {e : ℕ}
    (field : Fintype.card E = Fintype.card (ZMod q) ^ e) (first : ℕ) {main : ℕ}
    (room : (Ds .light).queries + (Ds .refresh).queries + e * ℓz ≤ main) :
    ∃ (toFirst : (Fin first → ZMod q) → S.First)
      (toMain : (Fin first → ZMod q) → (Fin main → ZMod q) → S.Main),
      ∀ (cod : Codec (ZMod q) (S.restrict toFirst toMain).game) (tag : Fin cp → ZMod q)
        (O' : PermQuery (Block (ZMod q) rt cp) → Block (ZMod q) rt cp),
        ∃ T, (compiledVerify (S.restrict toFirst toMain).game tag cod
            ((honestProver (fun res => ∃ T, res = some T ∧ Good T)
              (S.restrict toFirst toMain).game tag cod).run O')).run O' = some (some T) ∧
          Good T :=
  handles_honest_accepted Good wins (card_draws_le field room)

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR.DirectCloseCoin
