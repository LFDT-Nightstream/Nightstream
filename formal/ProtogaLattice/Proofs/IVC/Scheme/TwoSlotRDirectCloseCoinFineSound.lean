import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinFine
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinEvery
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinHonestWithin

/-!
# Variant R: what the opening assumption and the final verifier ask of the fine protocol

Decision record: `paper/decisions/DR-050-final-composition.md`.

`two_checkpoint_opening_assumption` has three premises about a protocol: its shape, the
stage errors of its ideal game, and nothing else. `final_composition` asks that an explained
path's view and accepted result agree on the statement. The final verifier's completeness
asks that the ideal game can be won and that the opening argument is complete. All are
proved here for `DirectCloseCoin.fine` from the theorems of the table game.

* `DirectCloseCoin.fine_idealAt_densityLe`, `fine_idealAt_drawsLe`, `fine_stageCostLe`:
  **the stage errors**: each draw of the ideal game has density at most the `ε` of
  `DirectCloseCoin.Fits`, and a path has at most `rounds + wVars + 10` draws.
* `DirectCloseCoin.fine_ideal_ends`, `fine_explained_statement`: **the view of an explained
  path holds the statement of the accepted transcript.**
* `DirectCloseCoin.fine_argueComplete`: the opening argument is complete along the protocol
  if it can be won at every view whose test the two committed tables pass.
* `DirectCloseCoin.fine_final_complete`: **completeness of the final verifier**: where the
  table game can be won and the opening argument is complete, some proof string is accepted.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep
  ProtogaLattice.RoK ProtogaLattice.RoK.Code ProtogaLattice.RoK.HashTree
  ProtogaLattice.Compression ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game
  ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Compression.Game.Interaction

open ProtogaLattice.RoK.PermQuery

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {rt cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {E : Type} [Field E] [Algebra E K]
  [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

private theorem canEnsure_and_ends {α : Type} {P Q : α → Prop} :
    ∀ {g : Game α}, g.CanEnsure P → g.Ends Q → g.CanEnsure fun a => P a ∧ Q a := by
  intro g
  induction g with
  | pure a => exact fun ensure ends => ⟨ensure, ends⟩
  | draw C bad next ih => exact fun ensure ends c => ih c (ensure c) (ends c)
  | recv M next ih => exact fun ⟨m, ensure⟩ ends => ⟨m, ih m ensure (ends m)⟩

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E)

omit [DecidableEq K] in
/-- Each draw of the public argument on two tables has density at most `ε`, at every view
and every claimed values, those of other tables included. -/
theorem publicArgument_densityLe {ε : ℝ} (fits : S.Fits ε) (V : R.CompactView Ds Shown E)
    (claimed : CircuitKind → K) (point : Fin ℓz → E) (batch : E) (ts : S.First × S.Main) :
    ((S.publicArgument V claimed point batch).run ts).DensityLe ε := by
  refine ⟨(density_zeros_le (coeffPoly_natDegree_le _)).trans fits.mix, fun ζ => ?_⟩
  have shared := sharedGame_eq_public (S.batch V) (S.weights V)
    (fun ts : S.First × S.Main => S.table ts.1 ts.2) S.wVars (S.codec V) (ℓ₀ + ℓ₁)
    (S.toCompact.mix ζ claimed)
    (fun ts => (S.toCompact.side (S.transcript ts.1 point ts.2 batch) ζ).truth)
    (fun ts => (S.toCompact.side (S.transcript ts.1 point ts.2 batch) ζ).round)
    (S.forms V) (S.finish V ζ) S.Named (S.named V) ts
  exact DensityLe.of_bind_pure _ ((congrArg (fun g => Game.DensityLe g ε) shared).mp
    (sharedGame_densityLe (S.degrees V) (S.fits V) S.positive
      (S.toCompact.side_truth (S.transcript ts.1 point ts.2 batch) ζ) (fits.shared V) fits.main))

omit [DecidableEq K] in
/-- A path of the public argument has at most `rounds + wVars + 7` draws. -/
theorem publicArgument_drawsLe (V : R.CompactView Ds Shown E) (claimed : CircuitKind → K)
    (point : Fin ℓz → E) (batch : E) (ts : S.First × S.Main) :
    ((S.publicArgument V claimed point batch).run ts).DrawsLe
      ((S.batch V).n + S.wVars + 7) := by
  refine ⟨by omega, fun ζ => ?_⟩
  have shared := sharedGame_eq_public (S.batch V) (S.weights V)
    (fun ts : S.First × S.Main => S.table ts.1 ts.2) S.wVars (S.codec V) (ℓ₀ + ℓ₁)
    (S.toCompact.mix ζ claimed)
    (fun ts => (S.toCompact.side (S.transcript ts.1 point ts.2 batch) ζ).truth)
    (fun ts => (S.toCompact.side (S.transcript ts.1 point ts.2 batch) ζ).round)
    (S.forms V) (S.finish V ζ) S.Named (S.named V) ts
  exact DrawsLe.of_bind_pure _ ((congrArg (fun g => Game.DrawsLe g _) shared).mp
    (sharedGame_drawsLe (S.batch V) (S.weights V) (S.table ts.1 ts.2) S.wVars (S.codec V) _
      (S.forms V) (S.finish V ζ) S.Named (S.named V)))

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂] (sized : Shown → Prop)
  (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
  (argue : Key → Com₁ → Com₂ → S.FineView → Game Bool)

/-- **Each draw of the protocol's ideal game after the first message has density at most
`ε`**, for values that are distinct and below `q`, at every clear part and every first
table, a table with another clear part included. -/
theorem fine_idealAt_densityLe {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) (x₁ : Option {x : R.Seen // x.Sized})
    (first : Option S.First) :
    ((S.fine sized commit₁ commit₂ argue).idealAt x₁ first).DensityLe ε := by
  have empty : ∀ C : Type, [Fintype C] → ((∅ : Finset C).card : ℝ) / Fintype.card C ≤ ε :=
    fun C _ => by rw [card_empty, Nat.cast_zero, zero_div]; exact fits.nonneg
  rcases x₁ with _ | x₁
  · trivial
  rcases first with _ | f
  · exact ⟨empty _, fun x => ⟨empty _, fun point m => trivial⟩⟩
  refine ⟨(S.spotExceptions_density hval hlt f).trans fits.spot, fun x => ?_⟩
  refine ⟨(pointExceptions_density S.generator (S.opening f)).trans fits.point, fun point => ?_⟩
  rintro (_ | m)
  · trivial
  show (CommitProtocol.ideal (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m)).DensityLe ε
  rcases sizedPart sized (S.shown f m) with _ | x₂
  · trivial
  refine ⟨(batchExceptionsAt_density _ (S.opening f) point (S.body f m) S.evaluates).trans
    fits.batch, fun batch => ?_⟩
  refine (congrArg (fun g => Game.DensityLe g ε)
    (S.fine_ideal_argument argue x₁.1 x point x₂.1 batch (some f) f m rfl)).mpr ?_
  exact densityLe_bind (S.publicArgument_densityLe fits _ _ point batch (f, m))
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) fun _ _ => trivial

/-- **A path of the protocol's ideal game after the first message has at most
`rounds + wVars + 10` draws**, where every batch has at most `rounds` rounds: the positions,
the consistency point, the batching challenge, the mixing challenge, the batch's four
challenges, the rounds of the shared sum-check, and the two challenges and the `wVars`
rounds of the main sum-check. -/
theorem fine_idealAt_drawsLe {rounds : ℕ} (bound : ∀ V, (S.batch V).n ≤ rounds)
    (x₁ : Option {x : R.Seen // x.Sized}) (first : Option S.First) :
    ((S.fine sized commit₁ commit₂ argue).idealAt x₁ first).DrawsLe (rounds + S.wVars + 10) := by
  rcases x₁ with _ | x₁
  · trivial
  refine ⟨by omega, fun x => ⟨by omega, fun point => ?_⟩⟩
  rcases first with _ | f
  · exact fun m => trivial
  rintro (_ | m)
  · trivial
  show (CommitProtocol.ideal (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m)).DrawsLe _
  rcases sizedPart sized (S.shown f m) with _ | x₂
  · trivial
  refine ⟨by omega, fun batch => ?_⟩
  have rounds_le := bound (x₁.1.view (R.placesAt Ds x.lists) x₂.1 point batch)
  refine DrawsLe.mono (d := (S.batch (x₁.1.view (R.placesAt Ds x.lists) x₂.1 point
    batch)).n + S.wVars + 7 + 0) ?_ (by omega)
  refine (congrArg (fun g => Game.DrawsLe g _)
    (S.fine_ideal_argument argue x₁.1 x point x₂.1 batch (some f) f m rfl)).mpr ?_
  refine DrawsLe.bind (S.publicArgument_drawsLe _ _ point batch (f, m)) ?_
  exact fun _ => trivial

/-- **The stage errors of the protocol's ideal game**: `rounds + wVars + 10` stages of error
`ε` each. It is the premise of `two_checkpoint_opening_assumption` about the ideal game. -/
theorem fine_stageCostLe {ε : ℝ} (fits : S.Fits ε)
    (hval : ∀ kind, Function.Injective (R.steps kind).val)
    (hlt : ∀ kind x, (R.steps kind).val x < Fintype.card (ZMod q)) {rounds : ℕ}
    (bound : ∀ V, (S.batch V).n ≤ rounds) (x₁ : Option {x : R.Seen // x.Sized}) (first : Option S.First) :
    ((S.fine sized commit₁ commit₂ argue).idealAt x₁ first).StageCostLe
      (List.replicate (rounds + S.wVars + 10) ε) :=
  StageCostLe.of_density (S.fine_idealAt_densityLe sized commit₁ commit₂ argue fits hval hlt x₁ first)
    (S.fine_idealAt_drawsLe sized commit₁ commit₂ argue bound x₁ first)

/-- **At every end of the protocol's ideal game the view holds the statement of the accepted
transcript.** -/
theorem fine_ideal_ends :
    ((S.fine sized commit₁ commit₂ argue).protocol.ideal ()).Ends fun y =>
      ∀ T, y.2 = some T → FineView.statement S y.1 = some T.close.claim.statement := by
  rintro (_ | f)
  · exact fun T accepted => absurd accepted (by simp)
  show ((S.fineRest sized commit₂ argue (sizedPart Seen.Sized (S.opening f).seen)).ideal
    ((), some f)).Ends _
  rcases first : sizedPart Seen.Sized (S.opening f).seen with _ | x₁
  · exact fun T accepted => absurd accepted (by simp)
  intro x point
  rintro (_ | m)
  · exact fun T accepted => absurd accepted (by simp)
  show (CommitProtocol.ideal (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m)).Ends _
  rcases sizedPart sized (S.shown f m) with _ | x₂
  · exact fun T accepted => absurd accepted (by simp)
  intro batch
  refine (congrArg (fun g => Game.Ends g _) (S.fine_ideal_argument argue x₁.1 x
    point x₂.1 batch (some f) f m rfl)).mpr ?_
  refine (ends_bind _ _ _).mpr (Ends.of_forall (fun p T accepted => ?_) _)
  dsimp only at accepted
  split at accepted
  · obtain rfl := Option.some.inj accepted
    exact congrArg (fun x : R.Seen => some x.statement) (sizedPart_eq_some first)
  · exact absurd accepted (by simp)

/-- **The view of an explained path holds the statement of the accepted transcript.** If the
committed verifier accepts and the rewinding strategy's tables explain the accepted path
with the view `y.1` and the transcript `y.2`, then the statement of the view is that of the
transcript's claim. -/
theorem fine_explained_statement {α Sol : Type}
    (rel : (S.fine sized commit₁ commit₂ argue).protocol.Relaxation) (key : Key)
    (z : (S.fine sized commit₁ commit₂ argue).Run key α ×
      (S.fine sized commit₁ commit₂ argue).PathOut Sol × ℕ)
    (y : S.FineView × R.CoinTranscript Ds E)
    (explained : Committed.PathExplained rel key z y) :
    FineView.statement S y.1 = some y.2.close.claim.statement := by
  obtain ⟨-, w, -, path⟩ := explained
  exact CommitProtocol.explainsWith_ends _ _ rel w key () () _ y
    (S.fine_ideal_ends sized commit₁ commit₂ argue) path y.2 rfl

/-- **The opening argument is complete along the protocol**, if it can be won on the key and
the commitments of two tables at every view whose last test the two tables pass. The premise
is about the parameter `argue` and is proved of no argument here. -/
theorem fine_argueComplete (key : Key)
    (complete : ∀ (f : S.First) (m : S.Main) (x : SpotCoins Ds) (point : Fin ℓz → E) (batch : E)
      (p : S.ArgEnd),
      S.argumentTest ((S.opening f).seen.view (R.placesAt Ds x.lists) (S.shown f m) point batch)
        (f, m) p = true →
      (argue key (commit₁ key (some f)) (commit₂ key (some m))
        (some ((S.opening f).seen, x, point, some ((S.shown f m, p), batch)))).CanEnsure
          (· = true)) :
    (S.fine sized commit₁ commit₂ argue).protocol.ArgueComplete key () () := by
  rintro (_ | f)
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  show (S.fineRest sized commit₂ argue (sizedPart Seen.Sized (S.opening f).seen)).ArgueComplete
    key ((), some f) ((), commit₁ key (some f))
  rcases first : sizedPart Seen.Sized (S.opening f).seen with _ | x₁
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  obtain ⟨x₁, sized₁⟩ := x₁
  obtain rfl : x₁ = (S.opening f).seen := sizedPart_eq_some first
  intro x point
  rintro (_ | m)
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  show CommitProtocol.ArgueComplete key (match sizedPart sized (S.shown f m) with
    | none => _
    | some x₂ => _) (((), some f), some m) (((), commit₁ key (some f)), commit₂ key (some m))
  rcases second : sizedPart sized (S.shown f m) with _ | x₂
  · exact fun (accepted : (none : Option (R.CoinTranscript Ds E)).isSome = true) =>
      absurd accepted (by simp)
  obtain ⟨x₂, sized₂⟩ := x₂
  obtain rfl : x₂ = S.shown f m := sizedPart_eq_some second
  intro batch
  refine TGame.protocol_argueComplete _ _ _ key _ _ _ _ _ fun p t present accepted => ?_
  obtain rfl : (f, m) = t := Option.some.inj present
  dsimp only at accepted
  split at accepted
  · exact complete f m x point batch p ‹_›
  · exact absurd accepted (by simp)

/-- **Completeness of the final verifier of the protocol.** If the table game can be won
with an accepted transcript in `Good`, every transcript in `Good` has its two clear parts
within the bounds (`within`), and the opening argument is complete, then on every
function `O'` in place of the permutation, at every tag and every codec, some proof string
makes the compiled verifier of the committed game accept with a view that holds the
statement of a transcript in `Good`. -/
theorem fine_final_complete {F : Type} [Add F] [Zero F] {rate cap : ℕ} (key : Key)
    (tag : Fin cap → F) (cod : Codec F ((S.fine sized commit₁ commit₂ argue).real key))
    (O' : PermQuery (Block F rate cap) → Block F rate cap)
    (Good : R.CoinTranscript Ds E → Prop)
    (within : ∀ f x point m batch, Good ⟨S.transcript f point m batch, x, S.word f⟩ →
      (S.opening f).seen.Sized ∧ sized (S.shown f m))
    (ensure : CanEnsure S.game fun res => ∃ T, res = some T ∧ Good T)
    (complete : (S.fine sized commit₁ commit₂ argue).protocol.ArgueComplete key () ()) :
    ∃ proof v, (S.fine sized commit₁ commit₂ argue).finalResult key tag cod O' proof =
        some (v, true) ∧
      ∃ T, FineView.statement S v = some T.close.claim.statement ∧ Good T := by
  have ideal := canEnsure_and_ends
    (S.fine_ideal_canEnsure sized commit₁ commit₂ argue
      (fun res => ∃ T, res = some T ∧ Good T) (by rintro ⟨T, absent, -⟩; cases absent)
      (fun f x point m batch ⟨T, same, good⟩ =>
        within f x point m batch (Option.some.inj same ▸ good)) ensure)
    (S.fine_ideal_ends sized commit₁ commit₂ argue)
  exact Committed.final_complete _ key tag cod O'
    (fun v => ∃ T, FineView.statement S v = some T.close.claim.statement ∧ Good T) complete
    (ideal.mono fun y ⟨⟨T, accepted, good⟩, statement⟩ =>
      ⟨by rw [CommitProtocol.IdealAccepts, accepted]; rfl, T, statement T accepted, good⟩)

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
