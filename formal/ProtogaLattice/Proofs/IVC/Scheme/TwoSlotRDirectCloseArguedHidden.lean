import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseArguedSolved
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenBatch

/-!
# Variant R: the committed protocol of an argument that reads no point

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, sections 17 and 20.

The clear part of the first message of `Argued.fine` is a field of the argument
(`Argued.Clear`). At the setup's own argument and at `Solved.argued` it is `Seen`, which
holds each accumulator's `α`, `τ` and `η`. A register with committed points sends `η` alone:
its points are cells of the first committed table. Here is the argument of such a register
with the clear part that it sends.

* `Blind`, `Seen.blind`, `Blind.seen`: **the clear part without the points**: the statement
  and the `η` of each accumulator that the first table holds.
* `Seen.blind_eq_iff`: two clear parts are equal exactly when the statements, the kinds held
  and the `η`s are.
* `Blind.ext_of_held`: **it is the step count, the two states and one element of `K` for
  each kind held**, the fields that `SplitOutside` counts at a shape with `η` alone.
* `Seen.blind_view`: the verifier's view at a clear part without the points is the view
  without the points (`CompactView.hide`).
* `Argued.hidden`: **an argument whose rounds and test read no point, with the clear part
  without the points.** Its game, its rounds and its test are the argument's.
* `Argued.hidden_clear_eq`: **the clear part of its first message is the same at two first
  tables with one statement and the same `η`s**, whatever their points.
* `CompactView.hide_hide`, `heq_of_rounds`: the view without the points has no point to
  leave out, and a family of encodings at equal numbers of rounds.
* `Solved.argued_congr`: the rounds and the test of a register's argument are the same at two
  views with the same positions and challenges where the register's parts are the same.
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

variable (R) in
/-- **The clear part of a first table without the points**: the statement and the claimed
bundled value `η` of each accumulator that the table holds. -/
structure Blind where
  steps : ℕ
  z0 : R.types.State
  zn : R.types.State
  etas : CircuitKind → Option K

/-- The clear part without the points of a clear part. -/
def Seen.blind (x : R.Seen) : R.Blind :=
  ⟨x.steps, x.z0, x.zn, fun kind => (x.accs kind).map (·.η)⟩

/-- **The `Seen` at which the verifier reads a clear part without the points**: its
statement and its `η`s, with zeros for the points. -/
def Blind.seen (c : R.Blind) : R.Seen :=
  ⟨c.steps, c.z0, c.zn, fun kind => (c.etas kind).map fun η => ⟨fun _ => 0, fun _ => 0, η⟩⟩

omit [NeZero q] in
theorem Seen.blind_statement (x : R.Seen) : x.blind.seen.statement = x.statement :=
  rfl

omit [NeZero q] in
/-- **Two clear parts without the points are equal exactly when the statements, the kinds
held and the `η`s are.** -/
theorem Seen.blind_eq_iff (x x' : R.Seen) :
    x.blind = x'.blind ↔ x.statement = x'.statement ∧
      ∀ kind, (x.accs kind).map (·.η) = (x'.accs kind).map (·.η) := by
  constructor
  · intro same
    exact ⟨congrArg (fun c : R.Blind => (⟨c.steps, c.z0, c.zn, none⟩ : Claim R.types Unit)) same,
      fun kind => congrFun (congrArg Blind.etas same) kind⟩
  · rintro ⟨statement, etas⟩
    obtain ⟨steps, z0, zn, accs⟩ := x
    obtain ⟨steps', z0', zn', accs'⟩ := x'
    simp only [Seen.statement, IVC.Claim.mk.injEq, and_true] at statement
    obtain ⟨rfl, rfl, rfl⟩ := statement
    exact congrArg (Blind.mk _ _ _) (funext etas)

omit [NeZero q] in
/-- **A clear part without the points is its step count, its two states and one element of
`K` for each kind that it holds.** Two of them with the same step count, the same states and
the same kinds held, whose `η`s are equal at each kind that both hold, are equal. These are
the fields `steps`, `z0`, `zn` and `accs` that `SplitOutside` counts at a shape with `η` alone
of each accumulator; the kinds held are the shape's there, and are not sent. -/
theorem Blind.ext_of_held {c c' : R.Blind} (steps : c.steps = c'.steps) (z0 : c.z0 = c'.z0)
    (zn : c.zn = c'.zn) (held : ∀ kind, (c.etas kind).isSome = (c'.etas kind).isSome)
    (etas : ∀ kind η η', c.etas kind = some η → c'.etas kind = some η' → η = η') : c = c' := by
  obtain ⟨_, _, _, e⟩ := c
  obtain ⟨_, _, _, e'⟩ := c'
  simp only at steps z0 zn held etas
  subst steps z0 zn
  refine congrArg (Blind.mk _ _ _) (funext fun kind => ?_)
  have same := held kind
  have value := etas kind
  rcases h : e kind with _ | η <;> rcases h' : e' kind with _ | η'
  · rfl
  · rw [h, h'] at same
    exact absurd same (by simp)
  · rw [h, h'] at same
    exact absurd same (by simp)
  · exact congrArg some (value η η' h h')

omit [NeZero q] in
/-- **The view at a clear part without the points is the view without the points.** -/
theorem Seen.blind_view {Shown : Type} (x : R.Seen)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool) (shown : Shown) (point : Fin ℓz → E)
    (batch : E) :
    x.blind.seen.view pl shown point batch = (x.view pl shown point batch).hide := by
  unfold Seen.view CompactView.hide Blind.seen Seen.blind
  simp only [CompactView.mk.injEq, true_and, and_true]
  funext kind
  cases x.accs kind <;> rfl

omit [NeZero q] in
/-- The view without the points has no point to leave out. -/
theorem CompactView.hide_hide {Shown : Type} (V : R.CompactView Ds Shown E) :
    V.hide.hide = V.hide :=
  CompactView.hide_eq rfl rfl rfl rfl rfl rfl rfl fun kind => by
    show Option.map AccShown.η (Option.map _ (V.accs kind)) =
      Option.map AccShown.η (V.accs kind)
    cases V.accs kind <;> rfl

/-- A family of functions on the points of `n` rounds is the same, up to its type, at equal
numbers of rounds. -/
theorem heq_of_rounds {n n' : ℕ} (same : n = n') {β : Type*} (T : ∀ n, (Fin n → E) → β) :
    HEq (T n) (T n') := by
  subst same
  rfl

variable [Field E] [Algebra E K] [Fintype E] [DecidableEq E] [Fact (NonSquare q r)] [NeZero N]
  [DecidableEq K]

namespace DirectCloseCoin

variable {Shown : Type} {O : Block (ZMod q) rt cp → Block (ZMod q) rt cp}
  {Paths : (∀ kind, Fin (Ds kind).queries → Fin ν → Bool) → R.CloseTranscript Ds E → Prop}
  {S : R.DirectCloseCoin Ds Shown O E Paths}

namespace Argued

variable (A : S.Argued)

/-- **The rounds and the test read no point**: they are the same at a view and at the view
without the points. -/
def Blind : Prop :=
  ∀ V : R.CompactView Ds Shown E, A.rounds V.hide = A.rounds V ∧ A.test V.hide = A.test V

variable {A}

/-- **The argument with the clear part without the points.** The rounds, the test and the
argument are those of `A`. The clear part of a first table is its statement and its `η`s
(`Seen.blind`), and the verifier reads it at zeros for the points. -/
def hidden (blind : A.Blind) : S.Argued where
  End := A.End
  rounds := A.rounds
  test := A.test
  argument := A.argument
  argument_eq := A.argument_eq
  Clear := R.Blind
  clear := Seen.blind
  fill := Blind.seen
  fill_statement _ := rfl
  rounds_fill x pl shown point batch := by
    rw [Seen.blind_view]
    exact (blind _).1
  test_fill x pl shown point batch := by
    rw [Seen.blind_view]
    exact (blind _).2

/-- The game around the argument is the game around `A`. -/
theorem hidden_game (blind : A.Blind) : (hidden blind).game = A.game :=
  rfl

omit [DecidableEq K] in
/-- The draws fit where those of `A` do. -/
theorem hidden_fits (blind : A.Blind) {ε : ℝ} {draws : ℕ} (fits : A.Fits ε draws) :
    (hidden blind).Fits ε draws :=
  ⟨fits.shell, fits.dense, fits.short⟩

variable {Key Com₁ Com₂ : Type} [Nonempty Com₁] [Nonempty Com₂]

/-- **The clear part of the first message holds no point.** Two first tables with one
statement, the same kinds held and the same `η`s have the same clear part in the committed
protocol of `hidden`, whatever their `α`s and `τ`s. -/
theorem hidden_clear_eq (blind : A.Blind) (sized : Shown → Prop)
    (commit₁ : Key → Option S.First → Com₁) (commit₂ : Key → Option S.Main → Com₂)
    (argue : Key → Com₁ → Com₂ → (hidden blind).FineView → Game Bool) (f f' : S.First)
    (statement : (S.opening f).seen.statement = (S.opening f').seen.statement)
    (etas : ∀ kind, ((S.opening f).seen.accs kind).map (·.η) =
      ((S.opening f').seen.accs kind).map (·.η)) :
    ((hidden blind).fine sized commit₁ commit₂ argue).clear (some f) =
      ((hidden blind).fine sized commit₁ commit₂ argue).clear (some f') := by
  have same : (S.opening f).seen.blind = (S.opening f').seen.blind :=
    (Seen.blind_eq_iff _ _).mpr ⟨statement, etas⟩
  show sizedPart _ (S.opening f).seen.blind = sizedPart _ (S.opening f').seen.blind
  rw [same]

end Argued

namespace Solved

variable (D : S.Solved)

omit [DecidableEq K] in
/-- **The rounds and the test of the register's argument are the same at two views with the
same positions and challenges where the register's parts are the same**: the batch, the
weights, the two encodings, the forms, the claimed values, the ends of the sums and the sent
values. -/
theorem argued_congr {V V' : R.CompactView Ds Shown E} (places : V.places = V'.places)
    (point : V.point = V'.point) (batch : V.batch = V'.batch)
    (batches : D.split.base.batch V = D.split.base.batch V')
    (weights : D.split.base.weights V = D.split.base.weights V')
    (codecs : HEq (D.split.base.codec V) (D.split.base.codec V'))
    (tails : HEq (D.split.tail V) (D.split.tail V'))
    (forms : D.split.base.forms V = D.split.base.forms V')
    (claimed : D.split.base.claimed V = D.split.base.claimed V')
    (ends : D.split.base.sideEnd V = D.split.base.sideEnd V')
    (sent : D.sent V = D.sent V') :
    D.argued.rounds V = D.argued.rounds V' ∧ D.argued.test V = D.argued.test V' := by
  unfold argued
  dsimp only
  have finish : ∀ (W : R.CompactView Ds Shown E) (ζ : E), D.split.base.finish W ζ =
      fun at' v => D.split.base.mix ζ fun i => D.split.base.sideEnd W i at' v :=
    fun _ _ => rfl
  simp only [finish]
  rw [places, point, batch, weights, forms, claimed, ends, sent]
  generalize D.split.base.codec V = c at codecs ⊢
  generalize D.split.tail V = u at tails ⊢
  generalize D.split.base.codec V' = c' at codecs ⊢
  generalize D.split.tail V' = u' at tails ⊢
  revert c u c' u'
  generalize D.split.base.batch V = b at batches ⊢
  subst batches
  intro c u c' codecs u' tails
  cases codecs
  cases tails
  exact ⟨rfl, rfl⟩

end Solved

end DirectCloseCoin

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR
