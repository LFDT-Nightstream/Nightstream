import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedHidden
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinFineCodec

/-!
# Variant R: the committed game around an argument with public rounds has a codec

Decision records: `paper/decisions/DR-050-final-composition.md`,
`paper/decisions/DR-051-final-proof-size-reduction.md`, section 20.

`DirectCloseCoin.fine_real_codable` gives the committed game of the first register a codec.
Here is the same statement for the committed game around any argument with public rounds
(`Argued.fine`), with its two conditions on the argument proved for a register on two
committed tables and for the clear part without the points.

* `publicSplitSumcheck_codable`, `publicPairMainGame_codable`,
  `publicSolvedSplitGame_codable`: the public games of the sum-check in two phases, of the
  main sum-check on two committed tables and of the game with values left out are codable.
* `Blind.finite_sized`: the clear parts without the points within the bound are finitely
  many.
* `Solved.argued_codable`: the rounds of a register's argument are codable.
* `Argued.fine_real_codable`, `Argued.fine_exists_codec`: **the committed game is codable,
  and has a codec in which each draw reads at least one element**, where the rounds are
  codable and the clear parts within the bound are finitely many.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Game

variable {F : Type} [Fintype F] {E : Type} [Field E] [Fintype E] [DecidableEq E] {Ts : Type}

theorem publicSplitSumcheck_codable {d : ℕ} (head : RoundCodec E d) (tail : E → RoundCodec E d)
    [Finite head.Msg] [∀ hint, Finite (tail hint).Msg]
    (power : ∃ e, Fintype.card E = Fintype.card F ^ e) (round : Ts → List E → E[X])
    (first rest : ℕ) (claim : E) :
    (publicSplitSumcheck head tail round first rest claim).Codable F := by
  refine TGame.Codable.bind (fun mid => ?_) (publicSumcheck_codable _ power _ _ _ _)
  exact ⟨inferInstance, fun hint => publicSumcheck_codable _ power _ _ _ _⟩

theorem publicPairMainGame_codable (power : ∃ e, Fintype.card E = Fintype.card F ^ e)
    (wVars k eCount : ℕ) (early : ℕ → Bool) (first main : Ts → ℕ → E)
    (G : Fin k → Fin eCount → ℕ → E) (v : Fin k → Fin eCount → E) :
    (publicPairMainGame wVars k eCount early first main G v).Codable F := by
  have : Finite (RoundCodec.derived (K := E) 1).Msg := inferInstanceAs (Finite (Fin 2 → E))
  refine ⟨power, fun ω => ⟨power, fun μ => ?_⟩⟩
  refine TGame.Codable.bind (fun _ => ?_) (publicSumcheck_codable _ power _ _ _ _)
  trivial

theorem publicSolvedSplitGame_codable (power : ∃ e, Fintype.card E = Fintype.card F ^ e)
    {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : Ts → ℕ → E)
    (w : ℕ) (early : ℕ → Bool) (first main : Ts → ℕ → E) {D : ℕ}
    (head : (Fin B.n → E) → RoundCodec E D) (tail : (Fin B.n → E) → E → RoundCodec E D)
    [∀ α, Finite (head α).Msg] [∀ α hint, Finite (tail α hint).Msg] (sideRounds : ℕ)
    (sideClaim : E) (truth : Ts → List E → E) (round : Ts → List E → E[X])
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (free : Fin k → Fin eqs → Bool) (pivot : Fin k × Fin eqs) (Sent : Type) [Nonempty Sent]
    [Finite Sent] (sent : Sent → Fin k → Fin eqs → E) :
    (publicSolvedSplitGame B A W w early first main head tail sideRounds sideClaim truth round G
      finish free pivot Sent sent).Codable F := by
  obtain ⟨e, size⟩ := power
  refine ⟨⟨e * B.n, by rw [Fintype.card_fun, Fintype.card_fin, size, pow_mul]⟩, fun α =>
    ⟨⟨e, size⟩, fun γ => ⟨⟨e, size⟩, fun β => ⟨⟨e, size⟩, fun mix => ?_⟩⟩⟩⟩
  refine TGame.Codable.bind (fun res => ?_)
    (publicSplitSumcheck_codable _ _ ⟨e, size⟩ _ _ _ _)
  refine ⟨inferInstance, fun m => ?_⟩
  refine TGame.Codable.bind (fun _ => ?_)
    (publicPairMainGame_codable ⟨e, size⟩ _ _ _ _ _ _ _ _)
  trivial

end ProtogaLattice.Exec.IVC.DirectFresh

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

omit [NeZero q] in
/-- **The clear parts without the points within the bound are finitely many**, where the
scheme's field and the application's states are: a step count below `q`, two states and at
most one element of the field for each kind. -/
theorem Blind.finite_sized [Finite K] [Finite R.types.State] :
    Finite {c : R.Blind // c.seen.Sized} := by
  let code : {c : R.Blind // c.seen.Sized} →
      Fin q × R.types.State × R.types.State × Option K × Option K :=
    fun c => (⟨c.1.steps, c.2⟩, c.1.z0, c.1.zn, c.1.etas .light, c.1.etas .refresh)
  refine Finite.of_injective code ?_
  rintro ⟨⟨steps, z0, zn, etas⟩, sized⟩ ⟨⟨steps', z0', zn', etas'⟩, sized'⟩ same
  obtain ⟨count, same⟩ := Prod.mk.inj same
  obtain ⟨rfl, same⟩ := Prod.mk.inj same
  obtain ⟨rfl, same⟩ := Prod.mk.inj same
  obtain ⟨light, refresh⟩ := Prod.mk.inj same
  obtain rfl : steps = steps' := congrArg Fin.val count
  obtain rfl : etas = etas' := funext fun kind => by cases kind <;> assumption
  rfl

variable [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths}

omit [DecidableEq K] in
/-- **The rounds of a register's argument are codable** where the challenge field has a
power of `q` elements and the round messages of the two phases and the sent values have
finitely many values. -/
theorem Solved.argued_codable (D : S.Solved) (power : ∃ e, Fintype.card E = q ^ e)
    [∀ V α, Finite (D.split.base.codec V α).Msg] [∀ V α hint, Finite (D.split.tail V α hint).Msg]
    [Finite D.Sent] (V : R.CompactView Ds Shown E) :
    (D.argued.rounds V).Codable (ZMod q) := by
  have power' : ∃ e, Fintype.card E = Fintype.card (ZMod q) ^ e := by rwa [ZMod.card]
  refine ⟨power', fun ζ => ?_⟩
  refine TGame.Codable.bind (fun _ => ?_)
    (publicSolvedSplitGame_codable power' _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _)
  trivial

namespace Argued

variable (A : S.Argued) {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
  (commit₂ : Key → Option S.Main → Com₂) (argue : Key → Com₁ → Com₂ → A.FineView → Game Bool)

/-- **The committed game around the argument is codable** over `ZMod q`, where the challenge
field has a power of `q` elements, the clear parts of the first message within the bound,
the shown values within `sized` and the two commitments have finitely many values, the
rounds are codable at every view, and the opening argument is codable at every view. -/
theorem fine_real_codable (power : ∃ e, Fintype.card E = q ^ e)
    [Finite {c : A.Clear // A.ClearSized c}] [Finite {x : Shown // sized x}] [Finite Com₁]
    [Finite Com₂] (rounds : ∀ V, (A.rounds V).Codable (ZMod q))
    (codable : ∀ key c₁ c₂ v, (argue key c₁ c₂ v).Codable (ZMod q)) (key : Key) :
    ((A.fine sized commit₁ commit₂ argue).real key).Codable (ZMod q) := by
  have power' : ∃ e, Fintype.card E = Fintype.card (ZMod q) ^ e := by rwa [ZMod.card]
  obtain ⟨e, size⟩ := power'
  have : Finite (A.fine sized commit₁ commit₂ argue).X :=
    inferInstanceAs (Finite (Option {c : A.Clear // A.ClearSized c}))
  have : Finite (A.fine sized commit₁ commit₂ argue).Com := inferInstanceAs (Finite Com₁)
  refine Committed.real_codable _ (fun x₁ => ?_) key
  show (A.fineRest sized commit₂ argue x₁).RealCodable (ZMod q)
  rcases x₁ with _ | x₁
  · exact fun _ _ => trivial
  refine ⟨⟨(Ds .light).queries + (Ds .refresh).queries, by
    rw [Fintype.card_prod, Fintype.card_fun, Fintype.card_fun, Fintype.card_fin,
      Fintype.card_fin, pow_add]⟩, fun x => ⟨⟨e * ℓz, by
    rw [Fintype.card_fun, Fintype.card_fin, size, pow_mul]⟩, fun point =>
      ⟨inferInstance, inferInstance, fun x₂ => ?_⟩⟩⟩
  rcases x₂ with _ | x₂
  · exact fun _ _ => trivial
  exact ⟨⟨e, size⟩, fun batch => TGame.protocol_realCodable _ _ _
    (fun key (cs : Com₁ × Com₂) p => codable key cs.1 cs.2 _) _ (rounds _) _ _⟩

/-- **The committed game around the argument has a codec in which each draw reads at least
one element**, under the conditions of `fine_real_codable`. The codec is chosen and not
computed. -/
theorem fine_exists_codec (power : ∃ e, Fintype.card E = q ^ e)
    [Finite {c : A.Clear // A.ClearSized c}] [Finite {x : Shown // sized x}] [Finite Com₁]
    [Finite Com₂] (rounds : ∀ V, (A.rounds V).Codable (ZMod q))
    (codable : ∀ key c₁ c₂ v, (argue key c₁ c₂ v).Codable (ZMod q)) (key : Key) :
    ∃ cod : Codec (ZMod q) ((A.fine sized commit₁ commit₂ argue).real key),
      Codec.Positive ((A.fine sized commit₁ commit₂ argue).real key) cod :=
  (A.fine_real_codable sized commit₁ commit₂ argue power rounds codable key).exists_codec (by
    rw [ZMod.card]
    exact (Fact.out : q.Prime).two_le)

end Argued

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
