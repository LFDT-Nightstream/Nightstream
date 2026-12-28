import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenRegister

/-!
# The sums of the register that keeps each accumulator's points committed

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. Each
kind's accumulator has two sums in the register's one sum-check. Neither reads `α` or `τ`:
their leading factors are the leaves of the kind's four trees.

* The bundled sum (`hiddenBundleTruth`) is the sum of degree 4 with the cubes of the tower
  member, against the leaves of the two trees of `τ` in place of `eq(τ, ·)`. Its claimed value
  is the accumulator's `η`.
* The evaluation claim (`hiddenEvalTruth`) is the sum, against the leaves of the two trees of
  the padded `α`, of the word's symbols minus `µ`. Its claimed value is zero.

* `CompactView.hide_elim`, `towerKnown_hide`, `towerWeights_hide`, `bundleForm_hide`: the
  tower members and the matrices' forms read of a view which accumulators are present.
* `kindTable`, `leaf_inside`, `leaf_value`: a kind's six tables, and a leaf table's values.
* `hiddenEvalTruth`, `hiddenEvalRound`, `hiddenEval_rounds`, `hiddenEval_starts`: **the
  evaluation claim's sum**, its true rounds of degree at most 4, and its start at
  `∑ c_m · powerWeight g α m − µ` for a table whose trees are tied.
* `hiddenBundleTruth`, `hiddenBundleRound`, `hiddenBundle_rounds`, `hiddenBundle_starts`:
  **the bundled sum**, its true rounds of degree at most 4, and its start at the bundled sum
  of the accumulator's message for a table whose trees are tied and whose towers hold.
-/

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.TwoSlot
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep

variable {q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t : ℕ} [NeZero q] [Fact q.Prime]
  {X : LaneTwoSlotIVC q r N M κ ℓ₀ ℓ₁ ℓz s ℓ₂ t} {K : Type} [Field K] [Algebra (ZMod q) K]
  {cp ν lam l₂ sp tq ρ : ℕ} {R : X.VariantR K cp ν lam l₂ sp tq ρ}
  {Ds : CircuitKind → SpotDecider (ZMod q) cp} {Shown E : Type}

omit [NeZero q] in
/-- A value that reads of a kind's accumulator only that it is present is the same at the view
without the points. -/
theorem CompactView.hide_elim (V : R.CompactView Ds Shown E) (kind : CircuitKind) {β : Type}
    (z f : β) : (V.hide.accs kind).elim z (fun _ => f) = (V.accs kind).elim z fun _ => f := by
  change ((V.accs kind).map _).elim z _ = _
  cases V.accs kind <;> rfl

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC.VariantR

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

section Tables

variable {r D m ν ℓz : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]

/-- **The weights of the six tables of a kind**: the leaves of its four trees, the symbols of
the word of its coefficients, and its `µ`. -/
noncomputable def kindTable (qbase m ν ℓz a fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (kind : CircuitKind) : Fin 3 → Fin 2 → Fin 2 → ℕ → ℕ → Fq2 Q r :=
  leafTable (hiddenTrees qbase m ν lo hi tbase) lo hi
    (fun n : Fin (2 ^ ℓz) => vecCell ℓz fbase 1 kind n.val) (headCell ℓz a fbase kind 0) g
    (kindIndex kind)

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- **The cells of a leaf are cells of the table.** -/
theorem leaf_inside {wVars index lo hi tbase : ℕ}
    (sizes : TreeSizes m ν wVars index lo hi tbase) (qbase u d j : ℕ) (tree : u < 8)
    (depth : d ≤ max lo hi) (leaf : j < 2 ^ d) (b : Fin 4) :
    (hiddenTrees qbase m ν lo hi tbase).nodeAddr u (2 ^ d + j) b < 2 ^ wVars := by
  have level : 2 ^ (d + 1) ≤ 2 ^ (max lo hi + 1) :=
    Nat.pow_le_pow_right two_pos (Nat.succ_le_succ depth)
  refine Nat.lt_of_lt_of_le (hiddenTrees_node_inside qbase m ν lo hi tbase u _ tree ?_ b)
    sizes.cells
  rw [pow_succ] at level
  omega

/-- **The table of a tree's leaves holds the leaves**, for a tree of positive depth whose
leaves' cells are cells of the table. -/
theorem leaf_value (L : TieTrees) (w : ℕ) (W : ℕ → ZMod Q) (u d : ℕ) (positive : 1 ≤ d)
    (j : ℕ) (inside : ∀ b, L.nodeAddr u (2 ^ d + j) b < 2 ^ w) :
    rowValue w (fun x => algebraMap (ZMod Q) (Fq2 Q r) (W x))
      (fun e j x => cellWeight e (L.nodeAddr u (2 ^ d + j)) x) j = tieNode (r := r) L W u d j :=
  (rowValue_cell w W (fun j => L.nodeAddr u (2 ^ d + j)) j inside).trans
    (tieNode_leaf L W u d j positive).symm

variable {qbase : ℕ} {first : CircuitKind → Option (AccEntry r D m ν ℓz)} {kind : CircuitKind}
  {t : AccEntry r D m ν ℓz}

/-- **A kind's evaluation claim**: for a kind with an accumulator in the first table, the sum
over the rows of the product of a leaf of each tree of `α`, times the row's symbol of the
word of the coefficients minus `µ`. -/
noncomputable def hiddenEvalTruth (qbase m ν ℓz a wVars fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) : List (Fq4 Q r) → Fq4 Q r :=
  (first kind).elim (fun _ => 0) fun _ =>
    combTruth m
      (splitTables
        (fun x => rowValue wVars
          (fun x => algebraMap (ZMod Q) (Fq2 Q r) (accTable a fbase first W x))
          (kindTable qbase m ν ℓz a fbase lo hi tbase g kind 1 0) (x % 2 ^ lo))
        (fun x => rowValue wVars
          (fun x => algebraMap (ZMod Q) (Fq2 Q r) (accTable a fbase first W x))
          (kindTable qbase m ν ℓz a fbase lo hi tbase g kind 1 1) (x / 2 ^ lo))
        ![rowValue wVars (fun x => algebraMap (ZMod Q) (Fq2 Q r) (accTable a fbase first W x))
            (kindTable qbase m ν ℓz a fbase lo hi tbase g kind 2 0),
          rowValue wVars (fun x => algebraMap (ZMod Q) (Fq2 Q r) (accTable a fbase first W x))
            (kindTable qbase m ν ℓz a fbase lo hi tbase g kind 2 1)])
      (splitComb (MvPolynomial.X 0 - MvPolynomial.X 1))

/-- **The true round polynomials of a kind's evaluation claim.** -/
noncomputable def hiddenEvalRound (qbase m ν ℓz a wVars fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) : List (Fq4 Q r) → Polynomial (Fq4 Q r) :=
  (first kind).elim (fun _ => 0) fun _ =>
    combRound m
      (splitTables
        (fun x => rowValue wVars
          (fun x => algebraMap (ZMod Q) (Fq2 Q r) (accTable a fbase first W x))
          (kindTable qbase m ν ℓz a fbase lo hi tbase g kind 1 0) (x % 2 ^ lo))
        (fun x => rowValue wVars
          (fun x => algebraMap (ZMod Q) (Fq2 Q r) (accTable a fbase first W x))
          (kindTable qbase m ν ℓz a fbase lo hi tbase g kind 1 1) (x / 2 ^ lo))
        ![rowValue wVars (fun x => algebraMap (ZMod Q) (Fq2 Q r) (accTable a fbase first W x))
            (kindTable qbase m ν ℓz a fbase lo hi tbase g kind 2 0),
          rowValue wVars (fun x => algebraMap (ZMod Q) (Fq2 Q r) (accTable a fbase first W x))
            (kindTable qbase m ν ℓz a fbase lo hi tbase g kind 2 1)])
      (splitComb (MvPolynomial.X 0 - MvPolynomial.X 1))

/-- **Each kind's evaluation claim has true rounds of degree at most 4**, for every table. -/
theorem hiddenEval_rounds (qbase ℓz a wVars fbase lo hi tbase : ℕ) (split : lo + hi = m)
    (g : Fq4 Q r) (first : CircuitKind → Option (AccEntry r D m ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) :
    RoundTruth (3 + 1) m (hiddenEvalTruth qbase m ν ℓz a wVars fbase lo hi tbase g first W kind)
      (hiddenEvalRound qbase m ν ℓz a wVars fbase lo hi tbase g first W kind) := by
  unfold hiddenEvalTruth hiddenEvalRound
  rcases first kind with _ | entry
  · exact RoundTruth.zero _ _
  · refine (splitBundle_rounds lo hi 1 split _ _ _ _ ?_).mono (by norm_num)
    refine (MvPolynomial.totalDegree_sub _ _).trans (max_le ?_ ?_)
    · exact (MvPolynomial.totalDegree_X _).le
    · exact (MvPolynomial.totalDegree_X _).le

/-- **A table whose trees are tied starts the evaluation claim's sum at the claim**: the
extension of the word of the coefficients at `α`, minus `µ`. -/
theorem hiddenEval_starts {a fbase wVars index lo hi tbase : ℕ}
    (sizes : TreeSizes m ν wVars index lo hi tbase)
    (inFirst : fbase + firstWidth ℓz a ≤ 2 ^ wVars)
    (apart : qbase + 2 * pointWidth m ν ≤ fbase ∨ fbase + firstWidth ℓz a ≤ qbase)
    (g : Fq4 Q r) (W : ℕ → ZMod Q) (hosted : kindIndex kind < a) (entry : first kind = some t)
    (tied : ∀ u < 8, EqTied ((hiddenTrees qbase m ν lo hi tbase).depth u)
      (tiePoint (r := r) (hiddenTrees qbase m ν lo hi tbase) (accTable a fbase first (pointTable
          qbase first W)) u)
      (tieNode (r := r) (hiddenTrees qbase m ν lo hi tbase) (accTable a fbase first (pointTable
          qbase first W)) u)) :
    hiddenEvalTruth qbase m ν ℓz a wVars fbase lo hi tbase g first (pointTable qbase first W)
        kind [] = ∑ n, t.2.2 n * powerWeight g t.1.claim.α n - t.1.claim.μ := by
  obtain ⟨-, -, alphaLo, alphaHi⟩ := hiddenTrees_tied W entry apart lo hi tbase tied
  have index := kindIndex_lt_two kind
  unfold hiddenEvalTruth
  rw [entry]
  simp only [Option.elim_some]
  refine evaluation_start lo hi sizes.split sizes.pad t.1.claim.α _ _ alphaLo alphaHi _ _
    (fun j small => leaf_value _ wVars _ _ lo sizes.low j
      (leaf_inside sizes qbase _ lo j (by omega) (le_max_left _ _) small))
    (fun j small => leaf_value _ wVars _ _ hi sizes.high j
      (leaf_inside sizes qbase _ hi j (by omega) (le_max_right _ _) small))
    g t.2.2 _ (fun i _ => ?_) t.1.claim.μ _ fun i _ => ?_
  · refine (rowValue_form wVars (accTable a fbase first (pointTable qbase first W)) (fun n : Fin (2
        ^ ℓz) => vecCell ℓz fbase 1 kind n.val)
      (fun i n => (g ^ i) ^ n.val) i
      fun n b => Nat.lt_of_lt_of_le (vecCell_lt hosted (by norm_num) n b) inFirst).trans ?_
    refine Finset.sum_congr rfl fun n _ => ?_
    rw [cellK_vec _ hosted entry (by norm_num : 1 < 2) n, ite_eq_right (by norm_num)]
  · refine (rowValue_cell wVars (accTable a fbase first (pointTable qbase first W)) (fun _ =>
        headCell ℓz a fbase kind 0) i fun b =>
      Nat.lt_of_lt_of_le (headCell_inside (ℓz := ℓz) (fbase := fbase) hosted
        (o := 4 * 0 + b.val) (by have := b.isLt; omega) 0 (by norm_num)).2 inFirst).trans ?_
    exact cellK_mu _ hosted entry

end Tables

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

/-- **A tower member's known part reads of the view which accumulators are present.** -/
theorem towerKnown_hide (a : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (kind : CircuitKind) :
    towerKnown G Ms lays words Z S hold Ds a V.hide kind =
      towerKnown G Ms lays words Z S hold Ds a V kind := by
  funext o i
  unfold towerKnown
  rw [CompactView.hide_elim]

/-- **A tower member's weights read of the view which accumulators are present.** -/
theorem towerWeights_hide (a fbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄) (kind : CircuitKind) :
    towerWeights G Ms lays words Z S hold Ds a fbase V.hide ycube kind =
      towerWeights G Ms lays words Z S hold Ds a fbase V ycube kind := by
  funext e i x
  unfold towerWeights
  rw [CompactView.hide_elim]

/-- **A matrix's form reads of the view which accumulators are present.** -/
theorem bundleForm_hide (a fbase : ℕ) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (kind : CircuitKind)
    (e : Fin 2) (l : Fin 4) (point : List 𝐄) (x : ℕ) :
    bundleForm G Ms lays words Z S hold Ds a fbase V.hide kind e l point x =
      bundleForm G Ms lays words Z S hold Ds a fbase V kind e l point x := by
  unfold bundleForm
  rw [CompactView.hide_elim]

/-- **A kind's bundled sum against the leaves of the trees of `τ`**: for a kind with an
accumulator in the first table, the sum with cubes of its message whose leading factors are a
leaf of each tree. -/
noncomputable def hiddenBundleTruth (qbase a wVars fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) : List (Fq4 Q r) → Fq4 Q r :=
  (first kind).elim (fun _ => 0) fun entry' =>
    combTruth (ℓ₀ + ℓ₁)
      (splitTables
        (fun x => rowValue wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x))
          (kindTable qbase (ℓ₀ + ℓ₁) ν ℓz a fbase lo hi tbase g kind 0 0) (x % 2 ^ lo))
        (fun x => rowValue wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x))
          (kindTable qbase (ℓ₀ + ℓ₁) ν ℓz a fbase lo hi tbase g kind 0 1) (x / 2 ^ lo))
        fun j => onIndex (((𝐗).cs kind).cubedTables entry'.1.claim.x entry'.2.1
          (cubeTable (ℓ₀ + ℓ₁) wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x)) (ycube kind)) j))
      (splitComb (((𝐗).cs kind).cubedComb (K := Fq4 Q r) 3))

/-- **The true round polynomials of a kind's bundled sum.** -/
noncomputable def hiddenBundleRound (qbase a wVars fbase lo hi tbase : ℕ) (g : Fq4 Q r)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) : List (Fq4 Q r) → Polynomial (Fq4 Q r) :=
  (first kind).elim (fun _ => 0) fun entry' =>
    combRound (ℓ₀ + ℓ₁)
      (splitTables
        (fun x => rowValue wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x))
          (kindTable qbase (ℓ₀ + ℓ₁) ν ℓz a fbase lo hi tbase g kind 0 0) (x % 2 ^ lo))
        (fun x => rowValue wVars (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x))
          (kindTable qbase (ℓ₀ + ℓ₁) ν ℓz a fbase lo hi tbase g kind 0 1) (x / 2 ^ lo))
        fun j => onIndex (((𝐗).cs kind).cubedTables entry'.1.claim.x entry'.2.1
          (cubeTable (ℓ₀ + ℓ₁) wVars
            (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first W x)) (ycube kind)) j))
      (splitComb (((𝐗).cs kind).cubedComb (K := Fq4 Q r) 3))

/-- **Each kind's bundled sum has true rounds of degree at most 4**, for every table. -/
theorem hiddenBundle_rounds (short : ∀ kind, ((𝐗).cs kind).cubedLongest 3 ≤ 3)
    (qbase a wVars fbase lo hi tbase : ℕ) (split : lo + hi = ℓ₀ + ℓ₁) (g : Fq4 Q r)
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    (kind : CircuitKind) :
    RoundTruth (3 + 1) (ℓ₀ + ℓ₁)
      (hiddenBundleTruth G Ms lays words Z qbase a wVars fbase lo hi tbase g ycube first W kind)
      (hiddenBundleRound G Ms lays words Z qbase a wVars fbase lo hi tbase g ycube first W
        kind) := by
  unfold hiddenBundleTruth hiddenBundleRound
  rcases first kind with _ | entry'
  · exact RoundTruth.zero _ _
  · exact splitBundle_rounds lo hi 3 split _ _ _ _
      ((((𝐗).cs kind).cubedComb_degree 3).trans (short kind))

variable {cap pq Ds hq}

/-- **A table whose trees are tied and whose towers hold starts the bundled sum at the bundled
sum of the accumulator's message.** -/
theorem hiddenBundle_starts {a wVars fbase index lo hi tbase : ℕ}
    (sizes : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (inFirst : fbase + firstWidth ℓz a ≤ 2 ^ wVars)
    (apart : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ fbase) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (accs : ∀ kind, V.accs kind =
      (first kind).map fun f => ⟨f.1.claim.α, f.1.claim.τ, f.1.claim.η⟩)
    (W : ℕ → ZMod Q) (kind : CircuitKind) (hosted : kindIndex kind < a)
    (entry' : AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz) (held : first kind = some entry')
    (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (towers : ∀ i < 2 ^ (ℓ₀ + ℓ₁), TowerHeld G Ms lays words Z S hold a wVars fbase V.hide ycube
      (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first (pointTable 𝐖 first W) x)) kind i)
    (tied : ∀ u < 8, EqTied ((hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase).depth u)
      (tiePoint (r := r) (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)
        (accTable a fbase first (pointTable 𝐖 first W)) u)
      (tieNode (r := r) (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)
        (accTable a fbase first (pointTable 𝐖 first W)) u)) :
    hiddenBundleTruth G Ms lays words Z 𝐖 a wVars fbase lo hi tbase g ycube first
        (pointTable 𝐖 first W) kind [] =
      ((𝐗).cs kind).toSystem.bundle entry'.1.claim.τ entry'.1.claim.x entry'.2.1 := by
  obtain ⟨tauLo, tauHi, -, -⟩ := hiddenTrees_tied W held (Or.inl apart) lo hi tbase tied
  have index := kindIndex_lt_two kind
  have start := accCubed_starts G Ms lays words Z S hold inFirst V first accs
    (pointTable 𝐖 first W) kind hosted entry' held ycube
    (towerColumn G Ms lays words Z S hold a wVars fbase V.hide ycube
      (fun x => algebraMap (ZMod Q) 𝐄 (accTable a fbase first (pointTable 𝐖 first W) x)) kind)
    (fun e i => by
      unfold towerColumn
      rw [towerKnown_hide, towerWeights_hide])
    (fun i small => (towers i small).1) fun i small => (towers i small).2
  unfold accCubedTruth at start
  rw [held] at start
  unfold hiddenBundleTruth
  rw [held]
  simp only [Option.elim_some] at start ⊢
  refine Eq.trans ?_ start
  exact split_start lo hi sizes.split entry'.1.claim.τ _ _ tauLo tauHi _ _
    (fun j small => leaf_value _ wVars _ _ lo sizes.low j
      (leaf_inside sizes 𝐖 _ lo j (by omega) (le_max_left _ _) small))
    (fun j small => leaf_value _ wVars _ _ hi sizes.high j
      (leaf_inside sizes 𝐖 _ hi j (by omega) (le_max_right _ _) small)) _ _

end ProtogaLattice.Exec.Circuit.TwoSlotStep
