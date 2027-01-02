import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenComplete
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSidedRenamed

/-!
# The register with committed points, with each tower lane's `D` read from the matrices' lanes

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13. The
register `hiddenRegister` names the two coordinates of each hosted kind's value `D` twice: as
value `3` of the kind's two matrix lanes, which the bundled sum reads, and as values `0` and `1`
of the kind's tower lane, which the tower member's rows read. The two are the same form of the
table at every point. Here the named message has them once, and the decoding copies them to
the tower lane. The batch, the weights, the sums and the checks are those of `hiddenRegister`.

* `mle_periodic_any`, `towerD_form`, `tower_matrix_forms`: **the tower lane's form of `D` is
  the matrix lane's**, at every view and every point.
* `SharedNamed`, `sharedNamed`, `sharedNamed_covered`, `sharedNamed_of`: the message with
  each `D` once and its decoding.
* `hiddenShared`: **the register.**
* `hiddenShared_lossless`: **its encodings lose nothing.**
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

/-- **The extension of a table that repeats with period `2^m`** reads the first `m`
coordinates of the point, at a point of any length. -/
theorem mle_periodic_any {K : Type} [Field K] (m : ℕ) (at' : List K) (t : ℕ → K) :
    mle at' (fun i => t (i % 2 ^ m)) = mle (at'.take m) t := by
  rcases le_total m at'.length with long | short
  · exact mle_periodic m at' long t
  · rw [List.take_of_length_le short]
    exact mle_congr _ fun i small => by
      rw [Nat.mod_eq_of_lt (small.trans_le (Nat.pow_le_pow_right (by norm_num) short))]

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

/-- **The extension over the rows of the weights of `D`'s coordinate is the weight of the
matrix's row extension**: the tower member reads matrix `3` at each row, and the bundled sum
reads its extension at the first `ℓ₀ + ℓ₁` coordinates of the point. -/
theorem towerD_form (kind : CircuitKind) (ψ : Fq4 Q r →ₗ[𝐄] 𝐄)
    (addr : Fin (2 ^ ℓz) → Fin 4 → ℕ) (at' : List 𝐄) (x : ℕ) :
    mle at' (fun i => formWeight ψ addr
        (cubeRowCoef G Ms lays words Z kind (i % 2 ^ (ℓ₀ + ℓ₁))) x) =
      formWeight ψ addr (bundleCoef G Ms lays words Z kind 3 (at'.take (ℓ₀ + ℓ₁))) x := by
  rw [mle_periodic_any (ℓ₀ + ℓ₁) at' fun i =>
    formWeight ψ addr (cubeRowCoef G Ms lays words Z kind i) x]
  unfold formWeight
  rw [mle_finset_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [mle_finset_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  by_cases here : addr j b = x
  · simp only [ite_eq_left here]
    unfold cubeRowCoef bundleCoef
    by_cases zero : j.val = 0
    · simp only [ite_eq_left zero, mul_zero, map_zero]
      exact mle_const _ _
    · have scale : ∀ e : 𝐄, ψ ((Fq4.basis b : Fq4 Q r) * algebraMap 𝐄 (Fq4 Q r) e) =
          ψ (Fq4.basis b : Fq4 Q r) * e := fun e => by
        rw [mul_comm (Fq4.basis b : Fq4 Q r), ← Algebra.smul_def, map_smul, smul_eq_mul, mul_comm]
      simp only [ite_eq_right zero, scale]
      unfold rowExt
      exact mle_mul_left _ _ _
  · simp only [ite_eq_right here]
    exact mle_const _ _

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

/-- **The tower lane's form of coordinate `e` of `D` is value `3` of the matrix lane of that
coordinate**, at every view and every point. -/
theorem tower_matrix_forms [CloseMode Z.acc] (a fbase pbase base lo hi tbase : ℕ) (g : Fq4 Q r)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (at' : List 𝐄) (kind : CircuitKind) (e : Fin 2)
    (x : ℕ) :
    fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g cube
        ycube V at' (towerLane kind) (Fin.castAdd 2 e) x =
      fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g cube
        ycube V at' (matrixLane kind e) 3 x := by
  have matrix : fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi
      tbase g cube ycube V at' (matrixLane kind e) 3 x =
        bundleForm G Ms lays words Z S hold Ds a fbase V kind e 3 at' x := by
    unfold fullForms matrixLane
    simp only [Fin.append_left]
    cases kind <;> fin_cases e <;> rfl
  rw [matrix, fullForms_tower]
  by_cases hosted : kindIndex kind < a
  · cases held : V.accs kind with
    | none =>
      have zero : ∀ i, towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind
          (Fin.castAdd 2 e) i x = 0 := fun i => by
        unfold towerWeights
        rw [ite_eq_left hosted, held]
        rfl
      simp only [zero, mle_const]
      unfold bundleForm
      rw [ite_eq_left hosted, held]
      rfl
    | some shown =>
      have present : (V.accs kind).isSome := by
        rw [held]
        rfl
      simp only [towerWeights_form G Ms lays words Z S hold a fbase V ycube kind hosted present e]
      unfold bundleForm
      rw [ite_eq_left hosted, held]
      exact towerD_form G Ms lays words Z kind _ _ at' x
  · have zero : ∀ i, towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind
        (Fin.castAdd 2 e) i x = 0 := fun i => by
      unfold towerWeights
      rw [ite_eq_right hosted]
    simp only [zero, mle_const]
    unfold bundleForm
    exact (ite_eq_right hosted).symm

/-- **The named values that a message holds when each `D` is named once**: those of
`HiddenNamed` with two values of each hosted kind's tower lane, the cube's coordinates, where
`HiddenNamed` has four. -/
abbrev SharedNamed (r a : ℕ) : Type :=
  AccNamed r a × ((Fin 3 → Fq2 Q r) × (Fin a → Fin 2 → Fq2 Q r)) ×
    ((Fin 2 → Fin 4 → Fq2 Q r) × (Fin a → Fin 3 → Fin 4 → Fq2 Q r))

/-- The message of `HiddenNamed` with each tower lane's `D` copied from the matrices'
lanes. -/
def sharedWhole {a : ℕ} (msg : SharedNamed r a) : HiddenNamed r a :=
  (msg.1, (msg.2.1.1, fun k => ![msg.1.2.2 k 0 3, msg.1.2.2 k 1 3, msg.2.1.2 k 0, msg.2.1.2 k 1]),
    msg.2.2)

/-- **The named values of a message**, lane by lane. -/
def sharedNamed {a : ℕ} (msg : SharedNamed r a) :
    Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → Fq2 Q r :=
  hiddenNamed (sharedWhole msg)

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **Every decoded message is a decoding of a message of `HiddenNamed`.** -/
theorem sharedNamed_covered {a : ℕ} (msg : SharedNamed r a) :
    ∃ whole : HiddenNamed r a, hiddenNamed whole = sharedNamed msg :=
  ⟨sharedWhole msg, rfl⟩

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The message holds the values of a message of `HiddenNamed`** whose tower lanes' first
two values are value `3` of the matrices' lanes. -/
theorem sharedNamed_of {a : ℕ} (whole : HiddenNamed r a)
    (tie : ∀ (k : Fin a) (e : Fin 2), whole.2.1.2 k (Fin.castAdd 2 e) = whole.1.2.2 k e 3) :
    ∃ msg : SharedNamed r a, sharedNamed msg = hiddenNamed whole := by
  refine ⟨(whole.1, (whole.2.1.1, fun k e => whole.2.1.2 k (Fin.natAdd 2 e)), whole.2.2), ?_⟩
  have same : sharedWhole (r := r)
      (whole.1, (whole.2.1.1, fun k e => whole.2.1.2 k (Fin.natAdd 2 e)), whole.2.2) = whole := by
    unfold sharedWhole
    refine Prod.ext rfl (Prod.ext (Prod.ext rfl ?_) rfl)
    funext k e
    fin_cases e
    · exact (tie k 0).symm
    · exact (tie k 1).symm
    · rfl
    · rfl
  unfold sharedNamed
  rw [same]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- A hosted kind's tower lane in the decoded values. -/
theorem hiddenNamed_towerLane {a : ℕ} (msg : HiddenNamed r a) (kind : CircuitKind)
    (hosted : kindIndex kind < a) (e : Fin 4) :
    hiddenNamed msg (towerLane kind) e = msg.2.1.2 ⟨kindIndex kind, hosted⟩ e := by
  unfold hiddenNamed towerLane
  simp only [Fin.append_left, Fin.append_right]
  exact dite_eq_left hosted

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- A hosted kind's matrix lane in the decoded values. -/
theorem hiddenNamed_matrixLane {a : ℕ} (msg : HiddenNamed r a) (kind : CircuitKind)
    (hosted : kindIndex kind < a) (e : Fin 2) (l : Fin 4) :
    hiddenNamed msg (matrixLane kind e) l = msg.1.2.2 ⟨kindIndex kind, hosted⟩ e l := by
  unfold hiddenNamed matrixLane
  simp only [Fin.append_left]
  cases kind <;> fin_cases e <;> exact dite_eq_left hosted

variable {cap pq Ds hq} {hT hT2}

/-- **The register with committed points and each `D` named once**: `hiddenRegister` with the
named message `SharedNamed`. Its batch, weights, round encoding, sums and what it binds are
those of `hiddenRegister`. -/
noncomputable def hiddenShared [mode : CloseMode Z.acc]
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
    (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two).Sided :=
  (hiddenRegister G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
    hleaves hS long g evaluates two short cube ycube).renamed (SharedNamed r a) ⟨0⟩
    (fun _ msg => sharedNamed msg) fun _ msg => sharedNamed_covered msg

/-- **The register's encodings lose nothing**, with at most two hosted kinds: the message
with each `D` once holds the true named values of every table at every point. -/
theorem hiddenShared_lossless [mode : CloseMode Z.acc]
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
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (few : a ≤ 2) :
    (hiddenShared G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube).Lossless := by
  have whole := hiddenRegister_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes
    hidden trees hX hc hν hQ hleaves hS long g evaluates two short cube ycube
  refine DirectCloseCoin.Sided.renamed_lossless whole fun pl f point m batch' at' => ?_
  obtain ⟨msg, holds⟩ := whole.names pl f point m batch' at'
  have grid : hiddenNamed msg = _ := holds
  obtain ⟨shared, same⟩ := sharedNamed_of msg fun k e => by
    have index : kindIndex (kindAt k.val) = k.val :=
      kindIndex_kindAt ⟨k.val, k.isLt.trans_le few⟩
    have hosted : kindIndex (kindAt k.val) < a := by
      rw [index]
      exact k.isLt
    have name : (⟨kindIndex (kindAt k.val), hosted⟩ : Fin a) = k := Fin.ext index
    have tower := hiddenNamed_towerLane msg (kindAt k.val) hosted (Fin.castAdd 2 e)
    have matrix := hiddenNamed_matrixLane msg (kindAt k.val) hosted e 3
    rw [name] at tower matrix
    rw [← tower, ← matrix, grid]
    exact congrArg (Lib.cubeSum _) (funext fun x => congrArg (_ * ·)
      (tower_matrix_forms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi
        tbase g cube ycube _ at' (kindAt k.val) e x))
  exact ⟨shared, same.trans grid⟩

end ProtogaLattice.Exec.Circuit.TwoSlotStep
