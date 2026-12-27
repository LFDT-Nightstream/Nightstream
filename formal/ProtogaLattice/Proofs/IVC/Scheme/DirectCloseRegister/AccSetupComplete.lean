import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetup
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseCoinComplete

/-!
# The setup for a run past its first refresh: its encodings lose nothing

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

* `accNamedOf`, `accNamed_of`: the message that holds given named values, when the values are
  zero where the message has no place: the last two values of the linear claims' lane, and the
  bundled lanes of a kind that the register does not host.
* `accSetup_lossless`: **the setup's encodings lose nothing** (`DirectCloseCoin.Lossless`). A
  round's message holds every coefficient but the linear one, so it has a message for each
  true round polynomial of the batch and the side claim, of degree at most 8. The named
  message holds the true named values.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]

/-- **The message that holds the named values `val`.** -/
def accNamedOf (a : ℕ) (val : Fin 8 → Fin 4 → Fq2 Q r) : AccNamed r a :=
  (fun k e => val (Fin.castLE (by norm_num) k) e, fun e => val 3 (Fin.castLE (by norm_num) e),
    fun k e l => val (bundleLane (kindAt k.val) e) l)

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The message holds the values**, when the last two values of the linear claims' lane are
zero and so are the bundled lanes of a kind that is not hosted. -/
theorem accNamed_of (a : ℕ) (val : Fin 8 → Fin 4 → Fq2 Q r)
    (joint : val 3 2 = 0 ∧ val 3 3 = 0)
    (unhosted : ∀ kind e l, ¬kindIndex kind < a → val (bundleLane kind e) l = 0) :
    accNamed (accNamedOf a val) = val := by
  have bundled : ∀ kind e,
      hostedNamed (accNamedOf a val) kind e = val (bundleLane kind e) := fun kind e => by
    funext l
    unfold hostedNamed
    split_ifs with hosted
    · change val (bundleLane (kindAt (kindIndex kind)) e) l = _
      rw [kindAt_kindIndex]
    · exact (unhosted kind e l hosted).symm
  funext c
  fin_cases c
  · rfl
  · rfl
  · rfl
  · funext e
    fin_cases e
    · rfl
    · rfl
    · exact joint.1.symm
    · exact joint.2.symm
  · exact bundled .light 0
  · exact bundled .light 1
  · exact bundled .refresh 0
  · exact bundled .refresh 1

variable {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}
  {hq : ∀ kind, (Ds kind).queries = pq}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The setup's encodings lose nothing.** -/
theorem accSetup_lossless [CloseMode Z.acc] {a wVars fbase pbase base index : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0) :
    (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long g
      evaluates two).Lossless := by
  refine ⟨fun pl f point m batch' ζ α γ β mix at' inside => ?_,
    fun pl f point m batch' at' => ⟨accNamedOf a _, accNamed_of a _ ⟨?_, ?_⟩ ?_⟩⟩
  · exact derived_encodes_rounds (d := 7) (AccRegister.degree _ _ _ _ _ _ long) le_rfl
      (DirectCloseCompact.side_truth (accSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes
        hX hc hν hQ hleaves hS long g evaluates two).toCompact _ ζ) _ α γ β mix at' inside
  · change cubeSum wVars (fun x => _ * mle at' fun _ => (0 : 𝐄)) = 0
    simp only [mle_const, mul_zero, Lib.cubeSum_zero]
  · change cubeSum wVars (fun x => _ * mle at' fun _ => (0 : 𝐄)) = 0
    simp only [mle_const, mul_zero, Lib.cubeSum_zero]
  · intro kind e l unhosted
    have zero : ∀ x, accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch') at'
        (bundleLane kind e) l x = 0 := fun x => by
      rw [accForms_bundle]
      exact ite_eq_right unhosted
    change cubeSum wVars (fun x => _ * accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a
      fbase pbase base g
      (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch') at'
      (bundleLane kind e) l x) = 0
    simp only [zero, mul_zero, Lib.cubeSum_zero]

end ProtogaLattice.Exec.Circuit.TwoSlotStep
