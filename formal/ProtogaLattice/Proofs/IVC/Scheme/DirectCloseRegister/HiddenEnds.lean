import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenSide

/-!
# What the sums of the register with committed points end in

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 11. After the
last challenge each sum is a function of the named values: the two coordinates of each leaf
table, of the word's and `µ`'s tables, of the cube and of each matrix. The verifier computes it
with no coordinate of `α` or `τ`.

* `leafLane`, `towerLane`, `matrixLane`: the lanes of a kind's named values.
* `fullForms_leaf_left`, `fullForms_leaf_right`, `fullForms_tower`, `fullForms_matrix`: the
  forms of those lanes.
* `hiddenEvalEnd`, `hiddenEval_ends`: **what the evaluation claim's sum ends in.**
* `hiddenBundleEnd`, `hiddenBundle_ends`: **what the bundled sum ends in.**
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

/-- The member of table pair `t` of a kind, among the six members that name tables. -/
def leafIndex : CircuitKind → Fin 3 → Fin (3 + 3)
  | .light, t => Fin.castAdd 3 t
  | .refresh, t => Fin.natAdd 3 t

/-- **The lane that names a kind's tables `(t, 0)` and `(t, 1)`.** -/
def leafLane (kind : CircuitKind) (t : Fin 3) : Fin (8 + (3 + 2) + (2 + (3 + 3))) :=
  Fin.natAdd (8 + (3 + 2)) (Fin.natAdd 2 (leafIndex kind t))

/-- **The lane of a kind's tower member.** -/
def towerLane (kind : CircuitKind) : Fin (8 + (3 + 2) + (2 + (3 + 3))) :=
  Fin.castAdd (2 + (3 + 3)) (Fin.natAdd 8 (Fin.natAdd 3 ⟨kindIndex kind, kindIndex_lt_two kind⟩))

/-- **The lane of coordinate `e` of a kind's matrices.** -/
def matrixLane (kind : CircuitKind) (e : Fin 2) : Fin (8 + (3 + 2) + (2 + (3 + 3))) :=
  Fin.castAdd (2 + (3 + 3)) (Fin.castAdd (3 + 2) (bundleLane kind e))

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

theorem fullForms_member [CloseMode Z.acc] (a fbase pbase base lo hi tbase : ℕ) (g : Fq4 Q r)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (at' : List 𝐄) (kind : CircuitKind)
    (hosted : kindIndex kind < a) (present : (V.accs kind).isSome) (t : Fin 3) (v : Fin 4)
    (x : ℕ) :
    fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g cube
        ycube V at' (leafLane kind t) v x =
      mle at' fun i => leafMember (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase) lo hi
        (fun n : Fin (2 ^ ℓz) => vecCell ℓz fbase 1 kind n.val) (headCell ℓz a fbase kind 0) g
        (kindIndex kind) t v i x := by
  obtain ⟨shown, held⟩ := Option.isSome_iff_exists.mp present
  unfold fullForms leafLane tieCells
  simp only [Fin.append_right]
  cases kind
  · simp only [leafIndex, Fin.append_left, kindLeaves, hosted, ite_true, held, Option.elim_some]
  · simp only [leafIndex, Fin.append_right, kindLeaves, hosted, ite_true, held,
      Option.elim_some]

/-- **The form of a coordinate of a kind's table `(t, 0)`**: the extension of the table's
weights on its window of the row. -/
theorem fullForms_leaf_left [CloseMode Z.acc] (a fbase pbase base lo hi tbase : ℕ)
    (g : Fq4 Q r) (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (at' : List 𝐄) (kind : CircuitKind)
    (hosted : kindIndex kind < a) (present : (V.accs kind).isSome) (t : Fin 3) (e : Fin 2)
    (x : ℕ) :
    fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g cube
        ycube V at' (leafLane kind t) (Fin.castAdd 2 e) x =
      mle at' fun i => kindTable 𝐖 (ℓ₀ + ℓ₁) ν ℓz a fbase lo hi tbase g kind t 0 e
        (i / 2 ^ (leafWindow lo hi t 0).1 % 2 ^ (leafWindow lo hi t 0).2) x := by
  rw [fullForms_member G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase
      g cube ycube V at' kind hosted present]
  unfold leafMember kindTable
  simp only [Fin.append_left]

/-- **The form of a coordinate of a kind's table `(t, 1)`.** -/
theorem fullForms_leaf_right [CloseMode Z.acc] (a fbase pbase base lo hi tbase : ℕ)
    (g : Fq4 Q r) (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (at' : List 𝐄) (kind : CircuitKind)
    (hosted : kindIndex kind < a) (present : (V.accs kind).isSome) (t : Fin 3) (e : Fin 2)
    (x : ℕ) :
    fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g cube
        ycube V at' (leafLane kind t) (Fin.natAdd 2 e) x =
      mle at' fun i => kindTable 𝐖 (ℓ₀ + ℓ₁) ν ℓz a fbase lo hi tbase g kind t 1 e
        (i / 2 ^ (leafWindow lo hi t 1).1 % 2 ^ (leafWindow lo hi t 1).2) x := by
  rw [fullForms_member G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase
      g cube ycube V at' kind hosted present]
  unfold leafMember kindTable
  simp only [Fin.append_right]

/-- **The form of a coordinate of a kind's cube**: the extension of the tower member's
weights. -/
theorem fullForms_tower [CloseMode Z.acc] (a fbase pbase base lo hi tbase : ℕ) (g : Fq4 Q r)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (at' : List 𝐄) (kind : CircuitKind) (v : Fin 4)
    (x : ℕ) :
    fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g cube
        ycube V at' (towerLane kind) v x =
      mle at' fun i => towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind v i x := by
  unfold fullForms towerLane cubedCells
  simp only [Fin.append_left, Fin.append_right, kindAt_kindIndex]

/-- **The form of a coordinate of a kind's matrix** is that of the setup past the first
refresh at the view with the points. -/
theorem fullForms_matrix [CloseMode Z.acc] (a fbase pbase base lo hi tbase : ℕ) (g : Fq4 Q r)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (at' : List 𝐄) (kind : CircuitKind) (e : Fin 2)
    (l : Fin 4) (x : ℕ) :
    fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g cube
        ycube V.hide at' (matrixLane kind e) l x =
      accForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V at' (bundleLane
          kind e) l x := by
  rw [accForms_bundle, ← bundleForm_hide]
  unfold fullForms matrixLane
  simp only [Fin.append_left]
  cases kind <;> fin_cases e <;> rfl

/-- **What a kind's evaluation claim ends in**, of the named values: the product of the two
leaf tables of `α` at the point, times the word's table minus the table of `µ`. -/
noncomputable def hiddenEvalEnd (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (kind : CircuitKind)
    (named : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → 𝐄) : Fq4 Q r :=
  (V.accs kind).elim 0 fun _ =>
    (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (named (leafLane kind 1) (Fin.castAdd 2 e)) *
        (Fq4.towerBasis (q := Q) (r := r)) e) *
      (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (named (leafLane kind 1) (Fin.natAdd 2 e)) *
        (Fq4.towerBasis (q := Q) (r := r)) e) *
      ((∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (named (leafLane kind 2) (Fin.castAdd 2 e)) *
          (Fq4.towerBasis (q := Q) (r := r)) e) -
        ∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (named (leafLane kind 2) (Fin.natAdd 2 e)) *
          (Fq4.towerBasis (q := Q) (r := r)) e)

/-- **What a kind's bundled sum ends in**, of the named values: the product of the two leaf
tables of `τ` at the point, times the CCS's combination with cubes of, for each matrix, its
row extension at the constant column plus the value of its two named coordinates, and for the
cube the value of the tower lane's two named coordinates. -/
noncomputable def hiddenBundleEnd (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (kind : CircuitKind)
    (at' : List 𝐄) (named : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → 𝐄) : Fq4 Q r :=
  (V.accs kind).elim 0 fun _ =>
    (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (named (leafLane kind 0) (Fin.castAdd 2 e)) *
        (Fq4.towerBasis (q := Q) (r := r)) e) *
      (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (named (leafLane kind 0) (Fin.natAdd 2 e)) *
        (Fq4.towerBasis (q := Q) (r := r)) e) *
      MvPolynomial.eval (fun o : Option (Fin 4) => o.elim
          (∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (named (towerLane kind) (Fin.natAdd 2 e)) *
            (Fq4.towerBasis (q := Q) (r := r)) e)
          fun l => algebraMap 𝐄 (Fq4 Q r)
              (rowExt ((𝐗).cs kind) l (at'.take (ℓ₀ + ℓ₁)) ⟨0, Nat.two_pow_pos ℓz⟩) +
            ∑ e : Fin 2, algebraMap 𝐄 (Fq4 Q r) (named (matrixLane kind e) l) *
              (Fq4.towerBasis (q := Q) (r := r)) e)
        (((𝐗).cs kind).cubedComb (K := Fq4 Q r) 3)

variable {cap pq Ds hq} {hT hT2}

/-- **A kind's evaluation claim ends in `hiddenEvalEnd` of the table's named values**, at the
view without the points, when every kind with an accumulator in the first table is hosted. -/
theorem hiddenEval_ends [CloseMode Z.acc] {a wVars fbase pbase base lo hi tbase : ℕ}
    (split : lo + hi = ℓ₀ + ℓ₁) (g : Fq4 Q r) (cube : Fin 3 → ℕ → ℕ → 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (hosted : ∀ kind, (first kind).isSome → kindIndex kind < a) (W : ℕ → ZMod Q)
    (kind : CircuitKind) (at' : List 𝐄) (long : ℓ₀ + ℓ₁ ≤ at'.length) :
    hiddenEvalTruth 𝐖 (ℓ₀ + ℓ₁) ν ℓz a wVars fbase lo hi tbase g first W kind
        (embed (at'.take (ℓ₀ + ℓ₁))) =
      hiddenEvalEnd G Ms lays words Z S hold Ds V.hide kind fun c e =>
        cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
          fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g
              cube ycube V.hide at' c e x := by
  have hidden : V.hide.accs kind = (first kind).map fun f => ⟨fun _ => 0, fun _ => 0,
      f.1.claim.η⟩ := by
    change (V.accs kind).map _ = _
    rw [accs kind, Option.map_map]
    rfl
  unfold hiddenEvalTruth hiddenEvalEnd
  rcases held : first kind with _ | entry'
  · rw [hidden, held]
    rfl
  · have host := hosted kind (by rw [held]; rfl)
    have present : (V.hide.accs kind).isSome := by rw [hidden, held]; rfl
    rw [hidden, held]
    simp only [Option.map_some, Option.elim_some]
    rw [split_final lo hi (ℓ₀ + ℓ₁) wVars split _ _ _ _ _ at' long]
    simp only [fullForms_leaf_left G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
        lo hi tbase g cube ycube V.hide at' kind
        host present,
      fullForms_leaf_right G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi
          tbase g cube ycube V.hide at' kind
        host present]
    have word := (window_value 0 (lo + hi) wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase
        first W x))
      (kindTable 𝐖 (ℓ₀ + ℓ₁) ν ℓz a fbase lo hi tbase g kind 2 0) at' (by omega)).trans
        (by rw [List.drop_zero, split])
    have mu := (window_value 0 (lo + hi) wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase
        first W x))
      (kindTable 𝐖 (ℓ₀ + ℓ₁) ν ℓz a fbase lo hi tbase g kind 2 1) at' (by omega)).trans
        (by rw [List.drop_zero, split])
    refine congrArg₂ (· * ·) rfl ?_
    simp only [map_sub, MvPolynomial.eval_X, Matrix.cons_val_zero, Matrix.cons_val_one]
    exact congrArg₂ (· - ·) word.symm mu.symm

/-- **A kind's bundled sum ends in `hiddenBundleEnd` of the table's named values**, at the view
without the points, when every kind with an accumulator in the first table is hosted. -/
theorem hiddenBundle_ends [CloseMode Z.acc] {a wVars fbase pbase base lo hi tbase : ℕ}
    (inFirst : fbase + firstWidth ℓz a ≤ 2 ^ wVars) (split : lo + hi = ℓ₀ + ℓ₁) (g : Fq4 Q r)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (hosted : ∀ kind, (first kind).isSome → kindIndex kind < a) (W : ℕ → ZMod Q)
    (kind : CircuitKind) (at' : List 𝐄) (long : ℓ₀ + ℓ₁ ≤ at'.length) :
    hiddenBundleTruth G Ms lays words Z 𝐖 a wVars fbase lo hi tbase g ycube first W kind
        (embed (at'.take (ℓ₀ + ℓ₁))) =
      hiddenBundleEnd G Ms lays words Z S hold Ds V.hide kind at' fun c e =>
        cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x) *
          fullForms G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g
              cube ycube V.hide at' c e x := by
  have hidden : V.hide.accs kind = (first kind).map fun f => ⟨fun _ => 0, fun _ => 0,
      f.1.claim.η⟩ := by
    change (V.accs kind).map _ = _
    rw [accs kind, Option.map_map]
    rfl
  unfold hiddenBundleTruth hiddenBundleEnd
  rcases held : first kind with _ | entry'
  · rw [hidden, held]
    rfl
  · have host := hosted kind (by rw [held]; rfl)
    have present : (V.hide.accs kind).isSome := by rw [hidden, held]; rfl
    rw [hidden, held]
    simp only [Option.map_some, Option.elim_some]
    rw [split_final lo hi (ℓ₀ + ℓ₁) wVars split _ _ _ _ _ at' long]
    simp only [fullForms_leaf_left G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
        lo hi tbase g cube ycube V.hide at' kind
        host present,
      fullForms_leaf_right G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi
          tbase g cube ycube V.hide at' kind
        host present,
      fullForms_tower G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase g
          cube ycube V.hide at' kind,
      fullForms_matrix G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base lo hi tbase
          g cube ycube V at' kind]
    refine congrArg₂ (· * ·) rfl (congrArg (fun v => MvPolynomial.eval v
      (((𝐗).cs kind).cubedComb (K := Fq4 Q r) 3)) (funext fun o => ?_))
    cases o with
    | none =>
      simp only [Option.elim_none]
      refine (mle_cubeTable (ℓ₀ + ℓ₁) wVars _ (ycube kind) (at'.take (ℓ₀ + ℓ₁))
        (by rw [List.length_take]; exact Nat.min_eq_left long)).trans ?_
      refine Finset.sum_congr rfl fun e _ => ?_
      have weights : ∀ x, (mle at' fun i => towerWeights G Ms lays words Z S hold Ds a fbase
          V.hide ycube kind (Fin.natAdd 2 e) i x) =
            mle (at'.take (ℓ₀ + ℓ₁)) fun i => ycube kind e i x := fun x => by
        simp only [towerWeights_cube G Ms lays words Z S hold a fbase V.hide ycube kind host
          present]
        exact mle_periodic (ℓ₀ + ℓ₁) at' long fun i => ycube kind e i x
      simp only [weights]
    | some l =>
      simp only [Option.elim_some]
      exact accMatrix_named G Ms lays words Z S hold inFirst g V first accs W kind host entry'
        held at' long l

end ProtogaLattice.Exec.Circuit.TwoSlotStep
