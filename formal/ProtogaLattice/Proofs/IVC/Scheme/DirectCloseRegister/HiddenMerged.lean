import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenShared
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSidedRecombined
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRDirectCloseSplit
import ProtogaLattice.Proofs.Compression.Fresh.Direct.TieRowsLeaves

/-!
# The register with committed points, each `µ` named with its word, and a shorter encoding of
the rounds past the sums' rounds

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 13.

Two reductions of the counted part of `hiddenShared`, each with the event and the bound of
`hiddenRegister`:

* *`µ` with the word.* The evaluation claim ends in the product of two leaf values times the
  word's value less `µ`'s (`hiddenEvalEnd`), and no row reads either. The third lane of a
  kind's tables names the two coordinates of the difference, and its other two values are the
  zero form, which the message leaves out.
* *The rounds past the sums' rounds.* The sums have `ℓ₀ + ℓ₁` variables. In each later round
  the batch's part is the round's equality factor times a quotient of degree at most 3, and
  the sums' part is a constant that the prover names once. A later round's message is three
  elements.

* `muLane`, `muMat`, `muMat_plain`, `muMat_merged`, `muMat_dropped`: the matrix of the lanes'
  values.
* `MergedNamed`, `mergedNamed`, `mergedNamed_of`: the message and its decoding.
* `hiddenFull_members`: every row of the batch has degree at most 3.
* `merged_rows`, `merged_ends`: no row reads the lanes of a word and its `µ`, and each sum
  ends in the same of the combined values.
* `hiddenMerged`, `hiddenMerged_lossless`: **the register with each `µ` named with its word.**
* `hiddenSplit`, `hiddenSplit_lossless`: **the register with the shorter encoding too.**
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

section Matrix

variable {E : Type} [Field E]

/-- **The lanes that name a kind's word and its `µ`**: the third of each kind's three lanes
that name the tables of its sums. -/
def muLane : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Bool :=
  Fin.append (fun _ => false)
    (Fin.append (fun _ : Fin 2 => false) (Fin.append ![false, false, true] ![false, false, true]))

/-- **The matrix of a lane's values**: on a lane of a word and its `µ`, the word's two
coordinates less `µ`'s on the first two values and zero on the last two; the identity on every
other lane. -/
def muMat (c : Fin (8 + (3 + 2) + (2 + (3 + 3)))) (e e' : Fin 4) : E :=
  if muLane c then
    Fin.addCases (m := 2) (n := 2) (motive := fun _ => E)
      (fun e₂ : Fin 2 => (if e' = Fin.castAdd 2 e₂ then 1 else 0) -
        (if e' = Fin.natAdd 2 e₂ then 1 else 0)) (fun _ => 0) e
  else if e' = e then 1 else 0

theorem muMat_plain {c : Fin (8 + (3 + 2) + (2 + (3 + 3)))} (plain : muLane c = false)
    (v : Fin 4 → E) (e : Fin 4) : ∑ e', muMat c e e' * v e' = v e := by
  simp only [muMat, plain, Bool.false_eq_true, ite_false, ite_mul, one_mul, zero_mul,
    Finset.sum_ite_eq', Finset.mem_univ, ite_true]

theorem muMat_merged {c : Fin (8 + (3 + 2) + (2 + (3 + 3)))} (merged : muLane c = true)
    (v : Fin 4 → E) (e : Fin 2) :
    ∑ e', muMat c (Fin.castAdd 2 e) e' * v e' = v (Fin.castAdd 2 e) - v (Fin.natAdd 2 e) := by
  simp only [muMat, merged, ite_true, Fin.addCases_left, sub_mul, ite_mul, one_mul, zero_mul,
    Finset.sum_sub_distrib, Finset.sum_ite_eq', Finset.mem_univ]

theorem muMat_dropped {c : Fin (8 + (3 + 2) + (2 + (3 + 3)))} (merged : muLane c = true)
    (v : Fin 4 → E) (e : Fin 2) : ∑ e', muMat c (Fin.natAdd 2 e) e' * v e' = 0 := by
  simp only [muMat, merged, ite_true, Fin.addCases_right, zero_mul, Finset.sum_const_zero]

theorem muLane_inner (c : Fin (8 + (3 + 2))) : muLane (Fin.castAdd (2 + (3 + 3)) c) = false :=
  Fin.append_left _ _ c

theorem muLane_tie (t : Fin 2) :
    muLane (Fin.natAdd (8 + (3 + 2)) (Fin.castAdd (3 + 3) t)) = false := by
  unfold muLane
  rw [Fin.append_right, Fin.append_left]

theorem muLane_leaf (kind : CircuitKind) (t : Fin 3) :
    muLane (leafLane kind t) = decide (t = 2) := by
  unfold muLane leafLane
  rw [Fin.append_right, Fin.append_right]
  cases kind
  · simp only [leafIndex, Fin.append_left]
    fin_cases t <;> rfl
  · simp only [leafIndex, Fin.append_right]
    fin_cases t <;> rfl

end Matrix

variable {r : ℕ} [Fact (NonSquare Q r)]

/-- **The named values that a message holds when each `D` is named once and each `µ` is named
with its word**: those of `SharedNamed` with, for each hosted kind, four values of each of its
two lanes of leaves and the two coordinates of its word less its `µ`. -/
abbrev MergedNamed (r a : ℕ) : Type :=
  AccNamed r a × ((Fin 3 → Fq2 Q r) × (Fin a → Fin 2 → Fq2 Q r)) ×
    ((Fin 2 → Fin 4 → Fq2 Q r) × (Fin a → Fin 2 → Fin 4 → Fq2 Q r) × (Fin a → Fin 2 → Fq2 Q r))

/-- The message of `SharedNamed` with the difference on the first two values of each kind's
third lane and zero on its last two. -/
def mergedShared {a : ℕ} (msg : MergedNamed r a) : SharedNamed r a :=
  (msg.1, msg.2.1, (msg.2.2.1, fun k =>
    ![msg.2.2.2.1 k 0, msg.2.2.2.1 k 1, Fin.append (msg.2.2.2.2 k) fun _ : Fin 2 => 0]))

/-- **The named values of a message**, lane by lane. -/
def mergedNamed {a : ℕ} (msg : MergedNamed r a) :
    Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → Fq2 Q r :=
  sharedNamed (mergedShared msg)

omit [Fact (NonSquare Q r)] in
/-- A kind's lanes of tables in the decoded values of `SharedNamed`. -/
theorem sharedNamed_leaf {a : ℕ} (msg : SharedNamed r a) (kind : CircuitKind) (t : Fin 3)
    (e : Fin 4) : sharedNamed msg (leafLane kind t) e = leafNamed msg.2.2.2 kind t e := by
  unfold sharedNamed hiddenNamed leafLane
  rw [Fin.append_right, Fin.append_right]
  cases kind
  · simp only [leafIndex, Fin.append_left]
    rfl
  · simp only [leafIndex, Fin.append_right]
    rfl

/-- **The message holds the combined values of a message of `SharedNamed`.** -/
theorem mergedNamed_of {a : ℕ} (msg : SharedNamed r a) :
    ∃ msg' : MergedNamed r a,
      mergedNamed msg' = fun c e => ∑ e', muMat c e e' * sharedNamed msg c e' := by
  refine ⟨(msg.1, msg.2.1, (msg.2.2.1, fun k => ![msg.2.2.2 k 0, msg.2.2.2 k 1],
    fun k e => msg.2.2.2 k 2 (Fin.castAdd 2 e) - msg.2.2.2 k 2 (Fin.natAdd 2 e))), ?_⟩
  have leaves : ∀ (kind : CircuitKind) (t : Fin 3) (e : Fin 4),
      mergedNamed (r := r) (msg.1, msg.2.1, (msg.2.2.1, fun k => ![msg.2.2.2 k 0, msg.2.2.2 k 1],
        fun k e => msg.2.2.2 k 2 (Fin.castAdd 2 e) - msg.2.2.2 k 2 (Fin.natAdd 2 e)))
          (leafLane kind t) e =
        ∑ e', muMat (leafLane kind t) e e' * sharedNamed msg (leafLane kind t) e' := by
    intro kind t
    have both : ∀ e : Fin (2 + 2),
        mergedNamed (r := r) (msg.1, msg.2.1, (msg.2.2.1,
          fun k => ![msg.2.2.2 k 0, msg.2.2.2 k 1],
          fun k e => msg.2.2.2 k 2 (Fin.castAdd 2 e) - msg.2.2.2 k 2 (Fin.natAdd 2 e)))
            (leafLane kind t) e =
          ∑ e', muMat (leafLane kind t) e e' * sharedNamed msg (leafLane kind t) e' := by
      intro e
      unfold mergedNamed
      simp only [sharedNamed_leaf]
      rcases (by decide : ∀ t : Fin 3, t = 0 ∨ t = 1 ∨ t = 2) t with rfl | rfl | rfl
      · rw [muMat_plain (by rw [muLane_leaf]; rfl)]
        unfold leafNamed mergedShared
        split_ifs <;> rfl
      · rw [muMat_plain (by rw [muLane_leaf]; rfl)]
        unfold leafNamed mergedShared
        split_ifs <;> rfl
      · have merged : muLane (leafLane kind (2 : Fin 3)) = true := by rw [muLane_leaf]; rfl
        induction e using Fin.addCases with
        | left e =>
          refine Eq.trans ?_ (muMat_merged merged _ e).symm
          unfold leafNamed mergedShared
          split_ifs
          · exact Fin.append_left (m := 2) (n := 2)
              (fun e₂ => msg.2.2.2 _ 2 (Fin.castAdd 2 e₂) - msg.2.2.2 _ 2 (Fin.natAdd 2 e₂))
              (fun _ => 0) e
          · exact (sub_zero _).symm
        | right e =>
          refine Eq.trans ?_ (muMat_dropped merged _ e).symm
          unfold leafNamed mergedShared
          split_ifs
          · exact Fin.append_right (m := 2) (n := 2)
              (fun e₂ => msg.2.2.2 _ 2 (Fin.castAdd 2 e₂) - msg.2.2.2 _ 2 (Fin.natAdd 2 e₂))
              (fun _ => 0) e
          · rfl
    exact both
  funext c e
  induction c using Fin.addCases with
  | left c =>
    rw [muMat_plain (muLane_inner c)]
    unfold mergedNamed sharedNamed hiddenNamed
    simp only [Fin.append_left]
    rfl
  | right t =>
    induction t using Fin.addCases with
    | left t =>
      rw [muMat_plain (muLane_tie t)]
      unfold mergedNamed sharedNamed hiddenNamed
      simp only [Fin.append_left, Fin.append_right]
      rfl
    | right u =>
      induction u using Fin.addCases with
      | left t => exact leaves .light t e
      | right t => exact leaves .refresh t e

variable {M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap pq : ℕ) (Ds : CircuitKind → SpotDecider (ZMod Q) 4)
  (hq : ∀ kind, (Ds kind).queries = pq)
  (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐄" => Fq2 Q r
local notation "𝐇" => hiddenFull G Ms lays words Z S hold cap pq Ds hq hT hT2
local notation "𝐔" => fullWeights G Ms lays words Z S hold cap pq Ds hq hT hT2
local notation "𝐏" => hiddenTies G Ms lays words Z S hold cap pq Ds hq hT hT2
local notation "𝐊" => hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2

/-- **Every row of the batch has degree at most 3**, for CCSs whose terms with cubes have at
most 3 factors. -/
theorem hiddenFull_members [CloseMode Z.acc] (a fbase pbase base index lo hi tbase : ℕ)
    (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (j : Fin (𝐇 a fbase pbase base index lo hi tbase V).members) :
    ((𝐇 a fbase pbase base index lo hi tbase V).lane j).totalDegree ≤ 3 ∧
      ((𝐇 a fbase pbase base index lo hi tbase V).ccs j).totalDegree ≤ 3 := by
  have inner := (𝐊 a fbase pbase base index V).members_degree (3 + 1)
    (AccRegister.lane_degree (RegisterClear G Ms lays words Z S hold Ds V))
    (AccRegister.towerCubes_degree _ _ _ _ _ _ _ _ short).2.1
    (AccRegister.towerCubes_degree _ _ _ _ _ _ _ _ short).2.2.1
    (AccRegister.towerCubes_degree _ _ _ _ _ _ _ _ short).2.2.2
  have ties := Extension.ties_degree ((𝐊 a fbase pbase base index V).extended (3 + 1))
    Fq2.root (3 + 3) (tieRoot (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)) (d := 3) (by norm_num)
    fun j => (inner j).2
  exact (𝐏 a fbase pbase base index lo hi tbase V).members_degree (3 + 1)
    (fun j => (inner j).1) ties.1 ties.2.1 ties.2.2 j

/-- **No row of the batch reads the lanes of a word and its `µ`**: the residuals are the same
with the combined weights. -/
theorem merged_rows [CloseMode Z.acc] (a fbase pbase base index lo hi tbase : ℕ) (g : Fq4 Q r)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (w : ℕ) (W : ℕ → 𝐄)
    (j : Fin (𝐇 a fbase pbase base index lo hi tbase V).members) (i : ℕ) :
    (𝐇 a fbase pbase base index lo hi tbase V).residual
        ((𝐇 a fbase pbase base index lo hi tbase V).lane j)
        ((𝐇 a fbase pbase base index lo hi tbase V).columns w W fun c e i x =>
          ∑ e', muMat c e e' * 𝐔 a fbase pbase base lo hi tbase g cube ycube V c e' i x) i =
      (𝐇 a fbase pbase base index lo hi tbase V).residual
        ((𝐇 a fbase pbase base index lo hi tbase V).lane j)
        ((𝐇 a fbase pbase base index lo hi tbase V).columns w W
          (𝐔 a fbase pbase base lo hi tbase g cube ycube V)) i ∧
    (𝐇 a fbase pbase base index lo hi tbase V).residual
        ((𝐇 a fbase pbase base index lo hi tbase V).ccs j)
        ((𝐇 a fbase pbase base index lo hi tbase V).columns w W fun c e i x =>
          ∑ e', muMat c e e' * 𝐔 a fbase pbase base lo hi tbase g cube ycube V c e' i x) i =
      (𝐇 a fbase pbase base index lo hi tbase V).residual
        ((𝐇 a fbase pbase base index lo hi tbase V).ccs j)
        ((𝐇 a fbase pbase base index lo hi tbase V).columns w W
          (𝐔 a fbase pbase base lo hi tbase g cube ycube V)) i := by
  have form : (fun c e i x =>
      ∑ e', muMat c e e' * 𝐔 a fbase pbase base lo hi tbase g cube ycube V c e' i x) =
      (𝐏 a fbase pbase base index lo hi tbase V).weights
        ((𝐊 a fbase pbase base index V).weights
          (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
          (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V))
        fun t e i x => ∑ e', muMat (Fin.natAdd (8 + (3 + 2)) t) e e' *
          tieCells G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V t e' i x := by
    funext c e i x
    induction c using Fin.addCases with
    | left c =>
      rw [muMat_plain (muLane_inner c)]
      unfold fullWeights Extension.weights
      rw [Fin.append_left, Fin.append_left]
    | right t =>
      unfold fullWeights Extension.weights
      simp only [Fin.append_right]
  rw [form]
  exact Extension.ties_residual_leaves _ Fq2.root (3 + 3)
    (tieRoot (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)) (3 + 1) w W _ _
    (tieCells G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V)
    (fun t => funext fun e => funext fun i => funext fun x =>
      muMat_plain (muLane_tie t) _ e) j i

/-- **What each sum ends in is the same of the combined values**: the bundled sums read no
lane of a word and its `µ`, and the evaluation claims read the word's value less `µ`'s. -/
theorem merged_ends (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (i : Fin (2 + 2)) (at' : List 𝐄)
    (v : Fin (8 + (3 + 2) + (2 + (3 + 3))) → Fin 4 → 𝐄) :
    hiddenEnd G Ms lays words Z S hold Ds V i at' (fun c e => ∑ e', muMat c e e' * v c e') =
      hiddenEnd G Ms lays words Z S hold Ds V i at' v := by
  have leaf : ∀ (kind : CircuitKind) (t : Fin 3), t ≠ 2 → ∀ e : Fin 4,
      ∑ e', muMat (leafLane kind t) e e' * v (leafLane kind t) e' = v (leafLane kind t) e :=
    fun kind t other e => muMat_plain (by rw [muLane_leaf]; exact decide_eq_false other) _ e
  have tower : ∀ (kind : CircuitKind) (e : Fin 4),
      ∑ e', muMat (towerLane kind) e e' * v (towerLane kind) e' = v (towerLane kind) e :=
    fun kind e => muMat_plain (muLane_inner _) _ e
  have matrix : ∀ (kind : CircuitKind) (b : Fin 2) (e : Fin 4),
      ∑ e', muMat (matrixLane kind b) e e' * v (matrixLane kind b) e' =
        v (matrixLane kind b) e :=
    fun kind b e => muMat_plain (muLane_inner _) _ e
  have word : ∀ (kind : CircuitKind) (e : Fin 2),
      ∑ e', muMat (leafLane kind 2) (Fin.castAdd 2 e) e' * v (leafLane kind 2) e' =
        v (leafLane kind 2) (Fin.castAdd 2 e) - v (leafLane kind 2) (Fin.natAdd 2 e) :=
    fun kind e => muMat_merged (by rw [muLane_leaf]; rfl) _ e
  have mu : ∀ (kind : CircuitKind) (e : Fin 2),
      ∑ e', muMat (leafLane kind 2) (Fin.natAdd 2 e) e' * v (leafLane kind 2) e' = 0 :=
    fun kind e => muMat_dropped (by rw [muLane_leaf]; rfl) _ e
  unfold hiddenEnd
  induction i using Fin.addCases with
  | left k =>
    simp only [Fin.append_left]
    unfold hiddenBundleEnd
    simp only [leaf _ 0 (by decide), tower, matrix]
  | right k =>
    simp only [Fin.append_right]
    unfold hiddenEvalEnd
    simp only [leaf _ 1 (by decide), word, mu, map_sub, map_zero, zero_mul, sub_mul,
      Finset.sum_sub_distrib, Finset.sum_const_zero, sub_zero]

variable {cap pq Ds hq} {hT hT2}

/-- **The register with committed points, each `D` named once and each `µ` named with its
word**: `hiddenShared` whose third lane of a kind's tables names the two coordinates of the
word's value less `µ`'s, with the named message `MergedNamed`. Its batch, round encoding, sums
and what it binds are those of `hiddenRegister`. -/
noncomputable def hiddenMerged [mode : CloseMode Z.acc]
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
    (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two).Sided :=
  (hiddenShared G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
    hleaves hS long g evaluates two short cube ycube).recombined muMat (MergedNamed r a) ⟨0⟩
    (fun _ msg => mergedNamed msg)
    (fun V w W j i => merged_rows G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
      index lo hi tbase g cube ycube V.hide w W j i)
    (fun V i at' v => merged_ends G Ms lays words Z S hold Ds V.hide i at' v)
    (hiddenShared_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX
      hc hν hQ hleaves hS long g evaluates two short cube ycube few).names

/-- **A table clears the register exactly when it clears `hiddenShared`.** -/
theorem hiddenMerged_clears [mode : CloseMode Z.acc]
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
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (few : a ≤ 2)
    (pl : ∀ kind, Fin (Ds kind).queries → Fin ν → Bool)
    (f : (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).First) (point : Fin ℓz → 𝐄)
    (m : (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS
      long g evaluates two).Main) (batch' : 𝐄) :
    (hiddenMerged G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube few).Clears pl f point m batch' ↔
      (hiddenShared G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν
        hQ hleaves hS long g evaluates two short cube ycube).Clears pl f point m batch' := by
  unfold hiddenMerged
  exact DirectCloseCoin.Sided.recombined_clears pl f point m batch'

/-- **The register's encodings lose nothing.** -/
theorem hiddenMerged_lossless [mode : CloseMode Z.acc]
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
    (hiddenMerged G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube few).Lossless := by
  refine ⟨fun pl f point m batch' ζ α γ β mix at' inside => ?_,
    fun pl f point m batch' at' => ?_⟩
  · exact derived_encodes_rounds (d := 3)
      ((hiddenMerged G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν
        hQ hleaves hS long g evaluates two short cube ycube few).degrees _) le_rfl
      (DirectCloseCoin.Sided.side_truth (hiddenMerged G Ms lays words Z S hold (Ds := Ds)
        (hq := hq) sizes hidden trees hX hc hν hQ hleaves hS long g evaluates two short cube
        ycube few) pl f point m batch' ζ) _ α γ β mix at' inside
  · obtain ⟨msg, holds⟩ := (hiddenShared_lossless G Ms lays words Z S hold (Ds := Ds)
      (hq := hq) sizes hidden trees hX hc hν hQ hleaves hS long g evaluates two short cube ycube
      few).names pl f point m batch' at'
    obtain ⟨msg', same⟩ := mergedNamed_of msg
    refine ⟨msg', same.trans ?_⟩
    have grid : sharedNamed msg = _ := holds
    rw [grid]
    exact (DirectCloseCoin.Sided.cubeSum_recombined (hiddenShared G Ms lays words Z S hold
      (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ hleaves hS long g evaluates two short
      cube ycube) muMat _ _ _).symm

/-- **The register with the shorter encoding of the rounds past the sums' rounds**:
`hiddenMerged`, with the later rounds encoded as the batch's equality factor times a quotient
plus the constant that the prover names. -/
noncomputable def hiddenSplit [mode : CloseMode Z.acc]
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
    (pointSetup G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hX hc hν hQ hleaves hS long
      g evaluates two).Split where
  base := hiddenMerged G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν
    hQ hleaves hS long g evaluates two short cube ycube few
  tail V α hint := RoundCodec.offsetQuotient (fun i => (List.ofFn α).getD i 0)
    (fun i => 2 ^ ((𝐇 a fbase pbase base index lo hi tbase V.hide).n - i - 1) * hint) 3

/-- **The register's encodings lose nothing**: at each point of the sums' rounds the prover
names the mixing challenge times the mixed sums there, and each later round has a message of
three elements. -/
theorem hiddenSplit_lossless [mode : CloseMode Z.acc]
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
    (hiddenSplit G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν hQ
      hleaves hS long g evaluates two short cube ycube few).Lossless := by
  refine ⟨hiddenMerged_lossless G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees
    hX hc hν hQ hleaves hS long g evaluates two short cube ycube few,
    fun pl f point m batch' ζ α γ β mix mid length => ⟨mix *
      (DirectCloseCoin.Sided.side (hiddenMerged G Ms lays words Z S hold (Ds := Ds) (hq := hq)
        sizes hidden trees hX hc hν hQ hleaves hS long g evaluates two short cube ycube few)
        pl f point m batch' ζ).truth mid, fun cs inside => ?_⟩⟩
  exact offsetQuotient_encodes_rounds (d := 3)
    (hiddenFull_members G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo
      hi tbase short _)
    ((hiddenMerged G Ms lays words Z S hold (Ds := Ds) (hq := hq) sizes hidden trees hX hc hν
      hQ hleaves hS long g evaluates two short cube ycube few).degrees _) le_rfl
    (DirectCloseCoin.Sided.side_truth (hiddenMerged G Ms lays words Z S hold (Ds := Ds)
      (hq := hq) sizes hidden trees hX hc hν hQ hleaves hS long g evaluates two short cube
      ycube few) pl f point m batch' ζ) _ α γ β mix mid length cs inside

end ProtogaLattice.Exec.Circuit.TwoSlotStep
