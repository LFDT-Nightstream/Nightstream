import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSetup
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccSetupComplete

/-!
# Completeness of the register that keeps each accumulator's points committed

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11.

* `hiddenNamed_of`: the message that holds given named values, when the values are zero where
  the message has no place.
* `hiddenRegister_lossless`: **the register's encodings lose nothing**
  (`DirectCloseCoin.Sided.Lossless`): a round's message of 4 elements holds each true round
  polynomial of the batch and the four sums, and the named message holds the true named values.
* `hiddenRegister_starts`: **a table that clears the register has every sum at its claimed
  value**, when each accumulator's bundled claim and evaluation claim are true.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation
open ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.RoK ProtogaLattice.RoK.Code
open ProtogaLattice.RoK.HashTree ProtogaLattice.Compression ProtogaLattice.Compression.Lib
open ProtogaLattice.Compression.Game
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.Exec.IVC.DirectFresh.SharedLane
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap pq : ℕ) (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
  (hq : ∀ kind, (Ds kind).queries = pq)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐄" => Fq2 Q r

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The message holds the values**, when they are zero where the message has no place: the
last two values of the linear claims' lane, a cube lane's values past the first, and every
lane of a kind that is not hosted. -/
theorem hiddenNamed_of (a : ℕ) (val : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → Fq2 Q r)
    (joint : val (Fin.castAdd _ (Fin.castAdd _ 3)) 2 = 0 ∧
      val (Fin.castAdd _ (Fin.castAdd _ 3)) 3 = 0)
    (matrices : ∀ kind e l, ¬kindIndex kind < a → val (matrixLane kind e) l = 0)
    (cubes : ∀ (t : Fin 3) (e : Fin 4), e ≠ 0 →
      val (Fin.castAdd _ (Fin.natAdd 8 (Fin.castAdd 2 t))) e = 0)
    (towers : ∀ (k : Fin 2) (e : Fin 4), ¬k.val < a →
      val (Fin.castAdd _ (Fin.natAdd 8 (Fin.natAdd 3 k))) e = 0)
    (leaves : ∀ kind t e, ¬kindIndex kind < a → val (leafLane kind t) e = 0) :
    ∃ msg : HiddenNamed r a, hiddenNamed msg = val := by
  have base := accNamed_of a (fun c e => val (Fin.castAdd _ (Fin.castAdd _ c)) e) joint matrices
  obtain ⟨cmsg, cubed⟩ := accCubesNamed_of a
    (fun t e => val (Fin.castAdd _ (Fin.natAdd 8 t)) e) cubes towers
  refine ⟨(accNamedOf a fun c e => val (Fin.castAdd _ (Fin.castAdd _ c)) e, cmsg,
    fun t e => val (Fin.natAdd _ (Fin.castAdd _ t)) e,
    fun k t e => val (leafLane (kindAt k.val) t) e), ?_⟩
  funext c e
  unfold hiddenNamed
  induction c using Fin.addCases with
  | left c =>
    rw [Fin.append_left]
    induction c using Fin.addCases with
    | left c =>
      rw [Fin.append_left]
      exact congrFun (congrFun base c) e
    | right t =>
      rw [Fin.append_right]
      exact congrFun (congrFun cubed t) e
  | right t =>
    rw [Fin.append_right]
    induction t using Fin.addCases with
    | left t => rw [Fin.append_left]
    | right t =>
      rw [Fin.append_right]
      induction t using Fin.addCases with
      | left t =>
        rw [Fin.append_left]
        unfold leafNamed
        by_cases hosted : kindIndex CircuitKind.light < a
        · rw [dite_eq_left hosted]
          rfl
        · rw [dite_eq_right hosted]
          exact (leaves .light t e hosted).symm
      | right t =>
        rw [Fin.append_right]
        unfold leafNamed
        by_cases hosted : kindIndex CircuitKind.refresh < a
        · rw [dite_eq_left hosted]
          rfl
        · rw [dite_eq_right hosted]
          exact (leaves .refresh t e hosted).symm

variable {cap pq Ds hq} {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The register's encodings lose nothing.** -/
theorem hiddenRegister_lossless [mode : CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) :
    (hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube).Lossless := by
  refine ⟨fun pl f point m batch' ζ α γ β mix at' inside => ?_,
    fun pl f point m batch' at' => ?_⟩
  · exact derived_encodes_rounds (d := 3)
      ((hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube).degrees _) le_rfl
      (DirectCloseCoin.Sided.side_truth (hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq :=
          hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube) pl f point m batch' ζ) _ α γ β mix at'
          inside
  · refine hiddenNamed_of a _ ⟨?_, ?_⟩ (fun kind e l unhosted => ?_) (fun t e later => ?_)
      (fun k e unhosted => ?_) fun kind t e unhosted => ?_
    · have zero : ∀ x, fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo
          hi tbase g cube ycube
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
              at' (Fin.castAdd _ (Fin.castAdd _ 3)) 2 x = 0 := fun x => by
        unfold fullForms
        simp only [Fin.append_left]
        exact mle_const _ _
      change cubeSum wVars (fun x => _ * fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a
          fbase pbase base lo hi tbase g cube ycube
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
            at' (Fin.castAdd _ (Fin.castAdd _ 3)) 2 x) = 0
      simp only [zero, mul_zero, Lib.cubeSum_zero]
    · have zero : ∀ x, fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo
          hi tbase g cube ycube
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
              at' (Fin.castAdd _ (Fin.castAdd _ 3)) 3 x = 0 := fun x => by
        unfold fullForms
        simp only [Fin.append_left]
        exact mle_const _ _
      change cubeSum wVars (fun x => _ * fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a
          fbase pbase base lo hi tbase g cube ycube
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
            at' (Fin.castAdd _ (Fin.castAdd _ 3)) 3 x) = 0
      simp only [zero, mul_zero, Lib.cubeSum_zero]
    · have zero : ∀ x, fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo
          hi tbase g cube ycube
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
              at' (matrixLane kind e) l x = 0 := fun x => by
        rw [fullForms_matrix, accForms_bundle]
        exact ite_eq_right unhosted
      change cubeSum wVars (fun x => _ * fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a
          fbase pbase base lo hi tbase g cube ycube
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
            at' (matrixLane kind e) l x) = 0
      simp only [zero, mul_zero, Lib.cubeSum_zero]
    · have zero : ∀ x, fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo
          hi tbase g cube ycube
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
              at' (Fin.castAdd _ (Fin.natAdd 8 (Fin.castAdd 2 t))) e x = 0 := fun x => by
        unfold fullForms cubedCells
        simp only [Fin.append_left, Fin.append_right, cubeCells, ite_eq_right later, mle_const]
      change cubeSum wVars (fun x => _ * fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a
          fbase pbase base lo hi tbase g cube ycube
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
            at' (Fin.castAdd _ (Fin.natAdd 8 (Fin.castAdd 2 t))) e x) = 0
      simp only [zero, mul_zero, Lib.cubeSum_zero]
    · have none : ¬kindIndex (kindAt k.val) < a := by rwa [kindIndex_kindAt]
      have zero : ∀ x, fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo
          hi tbase g cube ycube
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
              at' (Fin.castAdd _ (Fin.natAdd 8 (Fin.natAdd 3 k))) e x = 0 := fun x => by
        unfold fullForms cubedCells
        simp only [Fin.append_left, Fin.append_right, towerWeights, ite_eq_right none, mle_const]
      change cubeSum wVars (fun x => _ * fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a
          fbase pbase base lo hi tbase g cube ycube
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
            at' (Fin.castAdd _ (Fin.natAdd 8 (Fin.natAdd 3 k))) e x) = 0
      simp only [zero, mul_zero, Lib.cubeSum_zero]
    · have zero : ∀ x, fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo
          hi tbase g cube ycube
          (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
              at' (leafLane kind t) e x = 0 := fun x => by
        unfold fullForms leafLane tieCells
        cases kind <;>
          simp only [leafIndex, Fin.append_left, Fin.append_right, kindLeaves,
            ite_eq_right unhosted, mle_const]
      change cubeSum wVars (fun x => _ * fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a
          fbase pbase base lo hi tbase g cube ycube
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
            at' (leafLane kind t) e x) = 0
      simp only [zero, mul_zero, Lib.cubeSum_zero]

/-- **A table that clears the register has every sum at its claimed value**, when each
accumulator's bundled sum is its `η` and its word's extension at `α` is its `µ`. -/
theorem hiddenRegister_starts [mode : CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase : ℕ}
    (sizes : AccSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (two : (2 : 𝐄) ≠ 0)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
        long g
      evaluates two).First) (point : Fin ℓz → 𝐄)
    (m : (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
        long g
      evaluates two).Main) (batch' : 𝐄)
    (cleared : (hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX
        hc hν hQ
      hleaves hS long g evaluates two short cube ycube).Clears pl f point m batch')
    (claims : ∀ kind acc w c, hostedFirst a f.2.2.2.1 kind = some (acc, w, c) →
      ((𝐗).cs kind).toSystem.bundle acc.claim.τ acc.claim.x w = acc.claim.η ∧
        ∑ n, c n * powerWeight g acc.claim.α n = acc.claim.μ) :
    (hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube).Starts pl f point m batch' := by
  have apart : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase := by
    rw [← pointBlock_eq]
    exact hidden.apart
  have inputs : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ 2 ^ wVars := by
    rw [← pointBlock_eq]
    exact hidden.inputs
  have hosted := hostedFirst_hosted a f.2.2.2.1
  have whole : HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base
      index lo hi tbase g cube ycube
      (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide
      (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase (hostedFirst a f.2.2.2.1)
        (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2) x)) := cleared
  have tied := hiddenFull_tied G Ms lays words Z S hold trees inputs whole
  intro i
  induction i using Fin.addCases with
  | left k =>
    change hiddenTruth G Ms lays words Z cap pq a wVars fbase lo hi tbase g ycube
        (hostedFirst a f.2.2.2.1) (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2)
        (Fin.castAdd 2 k) [] =
      hiddenClaimed G Ms lays words Z S hold Ds (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1,
          hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide (Fin.castAdd 2 k)
    simp only [hiddenTruth, hiddenClaimed, Fin.append_left]
    change _ = (((hostedFirst a f.2.2.2.1 (kindAt k.val)).map _).map _).elim 0 _
    rcases held : hostedFirst a f.2.2.2.1 (kindAt k.val) with _ | ⟨acc, w, c⟩
    · unfold hiddenBundleTruth
      rw [held]
      rfl
    · have present : (hostedFirst a f.2.2.2.1 (kindAt k.val)).isSome := by rw [held]; rfl
      refine (hiddenBundle_starts G Ms lays words Z S hold trees hidden.first apart g
        (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1, hostedFirst a f.2.2.2.1⟩ m.1 point batch')
        (hostedFirst a f.2.2.2.1) (fun _ => rfl) m.2 (kindAt k.val) (hosted _ present)
        (acc, w, c) held ycube (fun i small => hiddenFull_towers G Ms lays words Z S hold whole
          k i (lt_of_lt_of_le small (Nat.pow_le_pow_right two_pos (Nat.le_add_right _ _))))
        tied).trans ?_
      exact (claims _ acc w c held).1
  | right k =>
    change hiddenTruth G Ms lays words Z cap pq a wVars fbase lo hi tbase g ycube
        (hostedFirst a f.2.2.2.1) (pointTable 𝐖 (hostedFirst a f.2.2.2.1) m.2)
        (Fin.natAdd 2 k) [] =
      hiddenClaimed G Ms lays words Z S hold Ds (CompactView.at pl ⟨f.1, f.2.1, f.2.2.1,
          hostedFirst a f.2.2.2.1⟩ m.1 point batch').hide (Fin.natAdd 2 k)
    simp only [hiddenTruth, hiddenClaimed, Fin.append_right]
    rcases held : hostedFirst a f.2.2.2.1 (kindAt k.val) with _ | ⟨acc, w, c⟩
    · unfold hiddenEvalTruth
      rw [held]
      rfl
    · have present : (hostedFirst a f.2.2.2.1 (kindAt k.val)).isSome := by rw [held]; rfl
      refine (hiddenEval_starts trees hidden.first (Or.inl apart) g m.2 (hosted _ present) held
        tied).trans ?_
      exact sub_eq_zero.mpr (claims _ acc w c held).2

end ProtogaLattice.Exec.Circuit.TwoSlotStep
