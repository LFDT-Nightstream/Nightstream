import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinFine
import ProtogaLattice.Proofs.Compression.Commit.CodableProtocol

/-!
# Variant R: the committed game of the direct close has a codec

Decision record: `paper/decisions/DR-050-final-composition.md`.

The committed game of `DirectCloseCoin.fine` has a codec over `ZMod q` where the challenge
field has a power of `q` elements, the scheme's field, the application's states, the shown
values within the bound, the commitments, the named messages and the round messages have
finitely many values, and the opening argument is codable.

* `Seen.finite_sized`: the clear parts of the first table within the bound are finitely many.
* `publicSumcheck_codable`, `publicMainGame_codable`, `publicSharedGame_codable`,
  `DirectCloseCoin.publicArgument_codable`: the public games are codable.
* `DirectCloseCoin.fine_real_codable`, `DirectCloseCoin.fine_exists_codec`: **the committed
  game is codable, and has a codec in which each draw reads at least one element.**
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Polynomial ProtogaLattice.Compression ProtogaLattice.Compression.Game

variable {F : Type} [Fintype F] {E : Type} [Field E] [Fintype E] [DecidableEq E] {Ts : Type}

theorem publicSumcheck_codable {d : ℕ} (codec : RoundCodec E d) [Finite codec.Msg]
    (power : ∃ e, Fintype.card E = Fintype.card F ^ e) (round : Ts → List E → E[X]) :
    ∀ (rounds : ℕ) (point : List E) (claim : E),
      (publicSumcheck codec round rounds point claim).Codable F := by
  intro rounds
  induction rounds with
  | zero => exact fun _ _ => trivial
  | succ rounds ih => exact fun point claim => ⟨inferInstance, fun m => ⟨power, fun c => ih _ _⟩⟩

theorem publicMainGame_codable (power : ∃ e, Fintype.card E = Fintype.card F ^ e)
    (wVars k eCount : ℕ) (W : Ts → ℕ → E) (G : Fin k → Fin eCount → ℕ → E)
    (v : Fin k → Fin eCount → E) : (publicMainGame wVars k eCount W G v).Codable F := by
  have : Finite (RoundCodec.derived (K := E) 1).Msg := inferInstanceAs (Finite (Fin 2 → E))
  refine ⟨power, fun ω => ⟨power, fun μ => ?_⟩⟩
  refine TGame.Codable.bind (fun _ => ?_) (publicSumcheck_codable _ power _ _ _ _)
  trivial

theorem publicSharedGame_codable (power : ∃ e, Fintype.card E = Fintype.card F ^ e)
    {k eqs : ℕ} (B : DirectBatch E k eqs) (A : Fin k → Fin eqs → ℕ → ℕ → E) (W : Ts → ℕ → E)
    (w : ℕ) {D : ℕ} (codec : (Fin B.n → E) → RoundCodec E D) [∀ α, Finite (codec α).Msg]
    (sideRounds : ℕ) (sideClaim : E) (truth : Ts → List E → E) (round : Ts → List E → E[X])
    (G : List E → Fin k → Fin eqs → ℕ → E) (finish : List E → (Fin k → Fin eqs → E) → E)
    (Named : Type) [Nonempty Named] [Finite Named] (named : Named → Fin k → Fin eqs → E) :
    (publicSharedGame B A W w codec sideRounds sideClaim truth round G finish Named
      named).Codable F := by
  obtain ⟨e, size⟩ := power
  refine ⟨⟨e * B.n, by rw [Fintype.card_fun, Fintype.card_fin, size, pow_mul]⟩, fun α =>
    ⟨⟨e, size⟩, fun γ => ⟨⟨e, size⟩, fun β => ⟨⟨e, size⟩, fun mix => ?_⟩⟩⟩⟩
  refine TGame.Codable.bind (fun res => ?_) (publicSumcheck_codable _ ⟨e, size⟩ _ _ _ _)
  refine ⟨inferInstance, fun m => ?_⟩
  dsimp only
  split
  · refine TGame.Codable.bind (fun _ => ?_) (publicMainGame_codable ⟨e, size⟩ _ _ _ _ _ _)
    trivial
  · trivial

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
/-- **The clear parts of the first table within the bound are finitely many**, where the
scheme's field and the application's states are. -/
theorem Seen.finite_sized [Finite K] [Finite R.types.State] : Finite {x : R.Seen // x.Sized} := by
  let shown : AccShown K (ℓ₀ + ℓ₁) ν → (Fin ν → K) × (Fin (ℓ₀ + ℓ₁) → K) × K :=
    fun a => (a.α, a.τ, a.η)
  have shown_injective : Function.Injective shown := by
    rintro ⟨α, τ, η⟩ ⟨α', τ', η'⟩ same
    obtain ⟨rfl, same⟩ := Prod.mk.inj same
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj same
    rfl
  have : Finite (AccShown K (ℓ₀ + ℓ₁) ν) := Finite.of_injective shown shown_injective
  let code : {x : R.Seen // x.Sized} → Fin q × R.types.State × R.types.State ×
      Option (AccShown K (ℓ₀ + ℓ₁) ν) × Option (AccShown K (ℓ₀ + ℓ₁) ν) :=
    fun x => (⟨x.1.steps, x.2⟩, x.1.z0, x.1.zn, x.1.accs .light, x.1.accs .refresh)
  refine Finite.of_injective code ?_
  rintro ⟨⟨steps, z0, zn, accs⟩, sized⟩ ⟨⟨steps', z0', zn', accs'⟩, sized'⟩ same
  obtain ⟨count, same⟩ := Prod.mk.inj same
  obtain ⟨rfl, same⟩ := Prod.mk.inj same
  obtain ⟨rfl, same⟩ := Prod.mk.inj same
  obtain ⟨light, refresh⟩ := Prod.mk.inj same
  obtain rfl : steps = steps' := congrArg Fin.val count
  obtain rfl : accs = accs' := funext fun kind => by cases kind <;> assumption
  rfl

variable [Fact (NonSquare q r)] [NeZero N] [DecidableEq K] [Fintype E] [DecidableEq E]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  (S : R.DirectCloseCoin Ds Shown O E)

omit [DecidableEq K] in
/-- The public argument is codable where the challenge field has a power of `q` elements
and the round messages and the named messages have finitely many values. -/
theorem publicArgument_codable (power : ∃ e, Fintype.card E = q ^ e)
    [∀ V α, Finite (S.codec V α).Msg] [Finite S.Named] (V : R.CompactView Ds Shown E)
    (claimed : CircuitKind → K) (point : Fin ℓz → E) (batch : E) :
    (S.publicArgument V claimed point batch).Codable (ZMod q) := by
  have power' : ∃ e, Fintype.card E = Fintype.card (ZMod q) ^ e := by rwa [ZMod.card]
  exact ⟨power', fun ζ => publicSharedGame_codable power' _ _ _ _ _ _ _ _ _ _ _ _ _⟩

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]
  (sized : Shown → Prop) (commit₁ : Key → Option S.First → Com₁)
  (commit₂ : Key → Option S.Main → Com₂) (argue : Key → Com₁ → Com₂ → S.FineView → Game Bool)

/-- **The committed game of the protocol is codable** over `ZMod q`, where the challenge
field has a power of `q` elements, the scheme's field, the application's states, the shown
values within `sized`, the two commitments, the round messages and the named messages have
finitely many values, and the opening argument is codable at every view. -/
theorem fine_real_codable (power : ∃ e, Fintype.card E = q ^ e) [Finite K]
    [Finite R.types.State] [Finite {x : Shown // sized x}] [Finite Com₁] [Finite Com₂]
    [∀ V α, Finite (S.codec V α).Msg] [Finite S.Named]
    (codable : ∀ key c₁ c₂ v, (argue key c₁ c₂ v).Codable (ZMod q)) (key : Key) :
    ((S.fine sized commit₁ commit₂ argue).real key).Codable (ZMod q) := by
  have := Seen.finite_sized (R := R)
  have power' : ∃ e, Fintype.card E = Fintype.card (ZMod q) ^ e := by rwa [ZMod.card]
  obtain ⟨e, size⟩ := power'
  have : Finite (S.fine sized commit₁ commit₂ argue).X :=
    inferInstanceAs (Finite (Option {x : R.Seen // x.Sized}))
  have : Finite (S.fine sized commit₁ commit₂ argue).Com := inferInstanceAs (Finite Com₁)
  refine Committed.real_codable _ (fun x₁ => ?_) key
  show (S.fineRest sized commit₂ argue x₁).RealCodable (ZMod q)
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
    (fun key (cs : Com₁ × Com₂) p => codable key cs.1 cs.2 _) _
    (S.publicArgument_codable ⟨e, by rw [size, ZMod.card]⟩ _ _ _ _) _ _⟩

/-- **The committed game of the protocol has a codec in which each draw reads at least one
element**, under the conditions of `fine_real_codable`. The codec is chosen and not
computed. -/
theorem fine_exists_codec (power : ∃ e, Fintype.card E = q ^ e) [Finite K]
    [Finite R.types.State] [Finite {x : Shown // sized x}] [Finite Com₁] [Finite Com₂]
    [∀ V α, Finite (S.codec V α).Msg] [Finite S.Named]
    (codable : ∀ key c₁ c₂ v, (argue key c₁ c₂ v).Codable (ZMod q)) (key : Key) :
    ∃ cod : Codec (ZMod q) ((S.fine sized commit₁ commit₂ argue).real key),
      Codec.Positive ((S.fine sized commit₁ commit₂ argue).real key) cod :=
  (S.fine_real_codable sized commit₁ commit₂ argue power codable key).exists_codec (by
    rw [ZMod.card]
    exact (Fact.out : q.Prime).two_le)

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
