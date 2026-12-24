import ProtogaLattice.Implementation.FPrime.TwoSlot.RStepIdeal
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepSound

/-!
# Soundness of the ideal step circuits of variant R for their layouts

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R) and
"Security argument". The ideal step circuits of variant R are `rStepFC` over each kind's fold
verifier with the light update and the ideal refresh update `idealMidFC`, which runs no compiled
verifier. Each is sound for its layout in the sense of `VariantR.StepSound` with nothing asked
of the exported statement, and its layout reads both depths below `q`. These are the hypotheses
`sound` and `ranged` of `VariantR.ideal_knowledgeSound_trace`.

* `OpenForms.DependsBelow`, `openOf_depends`, `idealMidFC_assume`: where the ideal refresh
  update's assumptions hold.
* `idealRefreshSide`, `idealSides`: the ideal refresh update as an update of the side state, and
  both kinds' updates of the ideal circuits.
* `idealRefreshSide_gives`: the ideal refresh update's rows give `MidFacts` with no check of the
  statement.
* `idealStep_sound`, `idealStep_ranged`: **both kinds' ideal circuits are sound for their
  layouts, and their layouts are ranged.**

No hypothesis here names a compiled verifier, a dummy claim or a certificate.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-! ## The ideal refresh update -/

section Mid

variable {w d m κ ν : ℕ}

/-- Every form of what a statement opens depends only on the columns below `n`. -/
def OpenForms.DependsBelow (F : OpenForms w d m κ ν) (n : ℕ) : Prop :=
  (∀ j c, (F.xs j c).DependsBelow n) ∧ F.old.DependsBelow n ∧ F.new.DependsBelow n

theorem OpenForms.DependsBelow.mono {F : OpenForms w d m κ ν} {n n' : ℕ}
    (h : F.DependsBelow n) (hn : n ≤ n') : F.DependsBelow n' :=
  ⟨fun j c => (h.1 j c).mono hn, AccInstForms.DependsBelow.mono h.2.1 hn,
    AccInstForms.DependsBelow.mono h.2.2 hn⟩

/-- The forms of what a statement opens depend only on its columns. -/
theorem openOf_depends (w d m κ ν c : ℕ) :
    (openOf w d m κ ν c).DependsBelow (c + (openRaw w d m κ ν).width) := by
  obtain ⟨h1, h2, h3⟩ := (openRaw w d m κ ν).depends c
  exact ⟨h1, instOf_depends h2, instOf_depends h3⟩

theorem idealMidFC_assume (T : RConsts) {F : OpenForms w d m κ ν} {p e : Lin Q}
    {sel : Fin 13 → Lin Q} {pa : Fin 4 → Lin Q} {n : ℕ} (hF : F.DependsBelow n)
    (hp : p.DependsBelow n) (he : e.DependsBelow n) (hsel : ∀ j, (sel j).DependsBelow n)
    (hpa : ∀ j, (pa j).DependsBelow n) :
    (idealMidFC T F p e sel pa).Assumptions n ∧
      MidOutDepends ((idealMidFC T F p e sel pa).main.output n)
        ((idealMidFC T F p e sel pa).main.next n) :=
  refreshCoreFC_assume T hF.1 hF.2.1 hF.2.2 (fun _ _ => trivial) hp he hsel hpa

/-- **The ideal refresh kind's update of the side state**, whose columns hold what the exported
statement opens: `w` public inputs of `κ` elements and two accumulator instances with roots of
`d` elements. It runs no compiled verifier and has no column for a proof. -/
def idealRefreshSide (T : RConsts) (w d m κ ν : ℕ) : SideGadget where
  Val := _
  Form := OpenForms w d m κ ν
  width := (openRaw w d m κ ν).width
  coord := (openRaw w d m κ ν).coord
  forms := openOf w d m κ ν
  Depends := OpenForms.DependsBelow
  fc := idealMidFC T
  depends := openOf_depends w d m κ ν
  mono _ _ _ h hn := h.mono hn
  assumptions hF hp he hsel hpa := idealMidFC_assume T hF hp he hsel hpa

/-- **Both kinds' updates of the side state in the ideal step circuits**: the light one, and the
ideal refresh one. -/
def idealSides (T : RConsts) (w d m κ ν : ℕ) : CircuitKind → SideGadget
  | .light => lightSide
  | .refresh => idealRefreshSide T w d m κ ν

/-- **The ideal refresh update's rows give `MidFacts` with nothing asked of the statement**: the
side state after the fold has the empty pending digest, the statement's new digest and the
export hash of the statement, and when enabled the statement passes the two checks of
`VariantR.RefreshChecks`. -/
theorem idealRefreshSide_gives (T : RConsts) (w d m κ ν : ℕ) :
    (idealRefreshSide T w d m κ ν).Gives T .refresh fun _ _ => True := by
  intro F p e sel pa n env _ hspec
  obtain ⟨-, -, -, ⟨ex, hout, hex⟩, hchk1, hchk2, -⟩ :=
    refreshCoreFC_sound T F.xs F.old F.new (FormalCircuit.pureFC ()) p e sel pa hspec
  show MidFacts _ _ _ _ _ _ _
    (fun j => (((idealMidFC T F p e sel pa).main.output n).1 j).eval env)
    (((idealMidFC T F p e sel pa).main.output n).2.eval env)
  unfold idealMidFC
  generalize (refreshCoreFC T F.xs F.old F.new (FormalCircuit.pureFC ()) p e sel
    pa).main.output n = out at *
  refine ⟨?_, fun he => funext (hchk1 he), fun he hf => funext (hchk2 he hf), trivial⟩
  rw [hout]
  funext j
  unfold sideOf
  split_ifs
  · exact Lin.eval_ofConst _ _
  · exact Lin.eval_ofConst _ _
  · rfl
  · exact congrFun hex _

end Mid

/-! ## The ideal step circuits are sound -/

section Final

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐈" =>
  idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁) (4 + 4) ν
local notation "𝐑" =>
  rVariant X h8 G (rConsts X (CompiledStep.accLen Z))
    (idealSides (rConsts X (CompiledStep.accLen Z)) Z.fresh.width Z.acc.digest (ℓ₀ + ℓ₁)
      (4 + 4) ν) lays words Z S hold

/-- **Each kind's ideal step circuit of variant R is sound for its layout** (`VariantR.StepSound`
with nothing asked of the exported statement), for DR-008's sponge and rows that fit with the
block's in `2^{ℓ₀+ℓ₁}`. The refresh circuit runs no compiled verifier, so no hypothesis names
one. -/
theorem idealStep_sound (hX : X.sponge = Duplex.v1)
    (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q) (kind : CircuitKind)
    (hR : 4 + 4 + (rRows (G kind) 𝐓 (𝐈 kind)).length + X.app.rows.length ≤ 2 ^ (ℓ₀ + ℓ₁)) :
    𝐑.StepSound kind (rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold cols kind) fun _ _ => True := by
  cases kind with
  | light =>
    exact rstep_sound_of G 𝐈 lays words Z S hold hX cols .light (lightSide_gives _ _) hR
  | refresh =>
    exact rstep_sound_of G 𝐈 lays words Z S hold hX cols .refresh
      (idealRefreshSide_gives _ _ _ _ _ _) hR

/-- **Each kind's layout of the ideal step circuits reads both depths below `q`.** -/
theorem idealStep_ranged (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q)
    (kind : CircuitKind) :
    𝐑.StepRanged kind (rStepLayout X h8 G 𝐓 𝐈 lays words Z S hold cols kind) :=
  rstep_ranged_of G 𝐈 lays words Z S hold cols kind

end Final

end ProtogaLattice.Exec.Circuit.TwoSlotStep
