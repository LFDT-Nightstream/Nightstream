import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenClears
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HiddenComplete
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HonestClaim

/-!
# The honest table of the register that keeps each accumulator's points committed

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 14. A table
that clears the batch that reads no point (`hidden_clears`) is completed to a table that
clears the register's batch of 17 members. Past the first table's cells it holds, in order:

* the eight trees of the points, from `tbase` (`treeTable`);
* one cell for each cube of a value of `ℤ_q`, from `cubeBase` (`Register.cubeTable`);
* four cells for each row with a seventh power of the light kind, then of the refresh kind:
  the cube of the form of the seventh power's matrix on the accumulator's `(x, w)`
  (`towerTable`).

* `accStepRead_within`, `accRows_within`, `hiddenLane_depends`, `hiddenWeights_free`: the
  batch's weights are zero on every cell past the first table's.
* `towerBase`, `hiddenCube`, `towerValue`, `tower_written`: **a kind's tower member holds its
  cube** on a table whose cells hold the cubes.
* `hidden_extended`: **a table that clears the batch that reads no point, holds the cubes and
  holds the trees clears the register's batch.**
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Math
open ProtogaLattice.Protocols.HashAccumulation
    ProtogaLattice.Protocols.HashAccumulation.CompiledStep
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
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}
  {hq : ∀ kind, (Ds kind).queries = pq}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r
local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐇" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
  2 * pointBlock (ℓ₀ + ℓ₁) ν

/-- **A slot of a shared step lane reads the closing lane's input columns and its own
block**, which is inside the `cap + 1` slots of each kind from `base`. -/
theorem accStepRead_within (base : ℕ) (kind : CircuitKind) {s : ℕ} (real : s < cap + 1)
    (c : Fin (2 ^ ℓz)) {x : ℕ} (held : stepRead X h8 Z cap pq base 2 kind s c = some x) :
    x < 𝐖 ∨ base ≤ x ∧ x < base + 2 * (cap + 1) * 2 ^ ℓz := by
  have below := closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
  unfold stepRead readAt at held
  split_ifs at held
  · obtain rfl := Option.some.inj held
    refine Or.inl ?_
    split_ifs
    · exact below.1 _
    · exact below.2.2.1
  · obtain rfl := Option.some.inj held
    refine Or.inl ?_
    unfold stepCell
    split_ifs
    · exact below.2.1 _ _
    · exact below.2.2.2.1 _
  · obtain rfl := Option.some.inj held
    exact Or.inr (slotBlock_hosted ℓz base (both := true) (Or.inl rfl)
      (Nat.lt_succ_iff.mp real) c)

attribute [local semireducible] Row.DependsBelow in
/-- **The rows that a view adds depend on the cells below the end of the positions' cells and
of the first table's**, when every kind with an accumulator in the view is hosted. -/
theorem accRows_within {a fbase pbase m : ℕ} (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (hosted : ∀ kind, (V.accs kind).isSome → kindIndex kind < a) (digest : Z.acc.digest ≤ 64)
    (positions : pbase + 2 * pq ≤ m) (first : fbase + firstWidth ℓz a ≤ m) (wide : 𝐖 ≤ m)
    {row : Row Q}
    (member : row ∈ accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V) :
    row.DependsBelow m := by
  have equal : ∀ {c c' : ℕ}, c < 𝐖 → c' < fbase + firstWidth ℓz a →
      (eqRow c c').DependsBelow m := fun low high =>
    ⟨Lin.dependsBelow_var (Nat.lt_of_lt_of_le low wide), Lin.dependsBelow_ofConst _ _,
      Lin.dependsBelow_var (Nat.lt_of_lt_of_le high first), Lin.dependsBelow_ofConst _ _⟩
  have fixed : ∀ {c : ℕ} (v : Fin Q), c < pbase + 2 * pq → (constRow c v).DependsBelow m :=
    fun v low => ⟨Lin.dependsBelow_var (Nat.lt_of_lt_of_le low positions),
      Lin.dependsBelow_ofConst _ _, Lin.dependsBelow_ofConst _ _, Lin.dependsBelow_ofConst _ _⟩
  have tie : ∀ kind, kindIndex kind < a → row ∈ tieRows X h8 Z cap pq a fbase kind →
      row.DependsBelow m := fun kind hostedKind member => by
    have below := closeHead_below (X := X) (h8 := h8) Z (cap := cap) (pq := pq) kind
    rcases List.mem_append.mp member with root | rest
    · obtain ⟨i, rfl⟩ := List.mem_ofFn.mp root
      exact equal (below.1 i) (headCell_inside (ℓz := ℓz) (fbase := fbase) hostedKind
        (o := i.val) (Nat.lt_of_lt_of_le i.isLt digest) 1 (by norm_num)).2
    · rcases List.mem_append.mp rest with mu | xs
      · obtain ⟨b, rfl⟩ := List.mem_ofFn.mp mu
        exact equal (below.2.1 b) (headCell_inside (ℓz := ℓz) (fbase := fbase) hostedKind
          (o := 4 * 0 + b.val) (by have := b.isLt; omega) 0 (by norm_num)).2
      · obtain ⟨j, -, cell⟩ := List.mem_flatMap.mp xs
        obtain ⟨b, rfl⟩ := List.mem_ofFn.mp cell
        exact equal (below.2.2 j b) (headCell_inside (ℓz := ℓz) (fbase := fbase) hostedKind
          (o := 4 * (j.val + 1) + b.val) (by have := b.isLt; have := j.isLt; omega) 0
          (by norm_num)).2
  rcases List.mem_append.mp member with positions | ties
  · rcases List.mem_append.mp positions with light | refresh
    · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp light
      refine fixed _ ?_
      have := k.isLt
      simp only [posCell, kindIndex, zero_mul]
      omega
    · obtain ⟨k, rfl⟩ := List.mem_ofFn.mp refresh
      refine fixed _ ?_
      have := k.isLt
      simp only [posCell, kindIndex, one_mul]
      omega
  · rcases List.mem_append.mp ties with light | refresh
    · split_ifs at light with present
      · exact tie .light (hosted .light present) light
      · cases light
    · split_ifs at refresh with present
      · exact tie .refresh (hosted .refresh present) refresh
      · cases refresh

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q}

/-- **The rows of the lane with the points on columns depend on the cells below the end of the
first table's**, when the lane's own columns and the positions' cells end before it. -/
theorem hiddenLane_depends [CloseMode Z.acc] {a fbase pbase m : ℕ} (hX : X.sponge = Duplex.v1)
    (hν : ν ≤ 64) (hQ : Z.acc.arity ^ Z.accHeight < Q)
    (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight) (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (hosted : ∀ kind, (V.accs kind).isSome → kindIndex kind < a) (digest : Z.acc.digest ≤ 64)
    (own : 𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ≤ m)
    (positions : pbase + 2 * pq ≤ m) (first : fbase + firstWidth ℓz a ≤ m) :
    ∀ row ∈ (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows,
      row.DependsBelow m := by
  intro row member
  have checked := hiddenRegisterFC_check (X := X) (h8 := h8) Z cap pq hT hT2 hX hν hQ hleaves
    (𝐑).scheme.key (accPublic G Ms lays words Z S hold pq Ds hq V)
  have listed : row ∈ hiddenRows Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ++
        accRows G Ms lays words Z S hold cap pq Ds hq a fbase pbase V := member
  rcases List.mem_append.mp listed with close | added
  · exact ((hiddenRegisterFC Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V)).rows_depend _ (checked.assume _ le_rfl)
      row close).mono own
  · exact accRows_within G Ms lays words Z S hold V hosted digest positions first
      ((Nat.le_add_right _ _).trans ((Nat.le_add_right _ _).trans own)) added

/-- **The weights of the batch that reads no point are zero on every cell past the first
table's**, when the lane's own columns, the positions' cells and the step slots end before
it. -/
theorem hiddenWeights_free [CloseMode Z.acc] {a fbase pbase base m x : ℕ} (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (hosted : ∀ kind, (V.accs kind).isSome → kindIndex kind < a)
    (depends : ∀ row ∈
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V).rows,
      row.DependsBelow m)
    (slots : base + 2 * (cap + 1) * 2 ^ ℓz ≤ m) (first : fbase + firstWidth ℓz a ≤ m)
    (wide : 𝐖 ≤ m) (past : m ≤ x) (j : Fin 8) (e : Fin 4) (i : ℕ) :
    hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V j e i x =
      0 := by
  have weight : ∀ kind (e : Fin 2),
      hiddenWeight G Ms lays words Z S hold cap pq Ds hq a fbase g V kind e x = 0 :=
    fun kind e => by
      unfold hiddenWeight
      rcases held : V.accs kind with _ | shown
      · rfl
      · have hostedKind : kindIndex kind < a := hosted kind (by rw [held]; rfl)
        refine formWeight_off _ _ _ fun j b same => ?_
        have bound : jointAddr X h8 Z cap pq Ds hq a fbase kind j b < m := by
          rcases j with (n | n) | (_ | k)
          · exact Nat.lt_of_lt_of_le (vecCell_lt hostedKind (by norm_num) n b) first
          · exact Nat.lt_of_lt_of_le (vecCell_lt hostedKind (by norm_num) n b) first
          · exact Nat.lt_of_lt_of_le (headCell_inside (ℓz := ℓz) (fbase := fbase) hostedKind
              (o := 4 * 0 + b.val) (by have := b.isLt; omega) 0 (by norm_num)).2 first
          · exact Nat.lt_of_lt_of_le (leafColumn_lt Z cap pq kind _ b) wide
        omega
  have row : ∀ (e : Fin 2) (i : ℕ),
      hiddenJointRow G Ms lays words Z S hold cap pq Ds hq a fbase g V e i x = 0 :=
    fun e i => by
      unfold hiddenJointRow
      rw [weight, weight, ite_self, ite_self, add_zero]
  refine AccRegister.weights_free _ _ _ _ _ (fun _ => rfl) depends past
    (fun kind s real c reads => ?_) (fun e i => ?_) j e i
  · rcases accStepRead_within Z base kind real c reads with low | ⟨_, upto⟩ <;> omega
  · fin_cases e
    · exact row 0 i
    · exact row 1 i
    · rfl
    · rfl

/-! ## The cubes of a kind's tower member -/

variable (cap) in
/-- **The first cell of a kind's cubes over `F_{q^4}`**: the light kind's follow the cubes of
values of `ℤ_q` from `cubeBase`, and the refresh kind's follow the light kind's. -/
def towerBase (rows cubeBase : ℕ) : CircuitKind → ℕ
  | .light => cubeBase +
      Register.cubeCount (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows
  | .refresh => cubeBase +
      Register.cubeCount (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows +
        4 * sevenths ((𝐗).cs .light)

variable (cap) in
/-- **The weights of the cubes of the tower members**: coordinate `e` of the cube of row `p` of
a kind reads the four cells of the row, and nothing at a row with no seventh power. -/
noncomputable def hiddenCube (rows cubeBase : ℕ) (kind : CircuitKind) (e : Fin 2) (p x : ℕ) :
    𝐄 :=
  towerCube (RowUsed ((𝐗).cs kind) 3) (towerBase G Ms lays words Z cap rows cubeBase kind) e p x

/-- **The form of the seventh power's matrix on a kind's accumulator at row `p`**: the value
whose cube the tower member holds. It is zero for a kind with no accumulator. -/
noncomputable def towerValue
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (kind : CircuitKind) (p : ℕ) : Fq4 Q r :=
  (first kind).elim 0 fun entry =>
    if h : p < 2 ^ (ℓ₀ + ℓ₁) then
      MvPolynomial.aeval (Sum.elim entry.1.claim.x entry.2.1) (((𝐗).cs kind).linPoly 3 ⟨p, h⟩)
    else 0

/-- **A kind's tower member holds its cube at every row** of a table of cells of `ℤ_q` that
has the first table and whose cells of each row with a seventh power hold the cube of
`towerValue`. -/
theorem tower_written {a wVars fbase : ℕ} (inFirst : fbase + firstWidth ℓz a ≤ 2 ^ wVars)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (present : ∀ kind, (V.accs kind).isSome = (first kind).isSome) (rows cubeBase : ℕ)
    (T : ℕ → ZMod Q) (fixed : accTable a fbase first T = T) (kind : CircuitKind)
    (inside : towerBase G Ms lays words Z cap rows cubeBase kind +
      4 * sevenths ((𝐗).cs kind) ≤ 2 ^ wVars)
    (cells : ∀ p < 2 ^ (ℓ₀ + ℓ₁), RowUsed ((𝐗).cs kind) 3 p →
      cellK T (towerCell (RowUsed ((𝐗).cs kind) 3)
        (towerBase G Ms lays words Z cap rows cubeBase kind) p) =
        towerValue G Ms lays words Z first kind p ^ 3)
    (i : ℕ) :
    TowerHeld G Ms lays words Z S hold a wVars fbase V
      (hiddenCube G Ms lays words Z cap rows cubeBase)
      (fun x => algebraMap (ZMod Q) 𝐄 (T x)) kind i := by
  by_cases hostedKind : kindIndex kind < a
  swap
  · unfold TowerHeld towerColumn towerKnown towerWeights
    simp only [ite_eq_right hostedKind, mul_zero, Lib.cubeSum_zero]
    constructor <;> ring
  rcases held : first kind with _ | acc
  · have none : V.accs kind = none := Option.not_isSome_iff_eq_none.mp (by
      rw [present kind, held]
      simp)
    unfold TowerHeld towerColumn towerKnown towerWeights
    simp only [ite_eq_left hostedKind, none, Option.elim_none, mul_zero, Lib.cubeSum_zero]
    constructor <;> ring
  have someV : (V.accs kind).isSome := by
    rw [present kind, held]
    rfl
  obtain ⟨shown, accV⟩ := Option.isSome_iff_exists.mp someV
  have small : i % 2 ^ (ℓ₀ + ℓ₁) < 2 ^ (ℓ₀ + ℓ₁) := Nat.mod_lt _ (by positivity)
  have known0 : towerKnown G Ms lays words Z S hold Ds a V kind (some 0) i =
      entry (E := 𝐄) ((𝐗).cs kind) 3 (i % 2 ^ (ℓ₀ + ℓ₁)) ⟨0, Nat.two_pow_pos ℓz⟩ := by
    unfold towerKnown
    rw [ite_eq_left hostedKind, accV]
    rfl
  have knownE : ∀ e : Fin 4, e ≠ 0 →
      towerKnown G Ms lays words Z S hold Ds a V kind (some e) i = 0 := fun e other => by
    unfold towerKnown
    rw [ite_eq_left hostedKind, accV]
    exact ite_eq_right fun same => other (Option.some.inj same)
  have col0 : towerColumn G Ms lays words Z S hold a wVars fbase V
      (hiddenCube G Ms lays words Z cap rows cubeBase) (fun x => algebraMap (ZMod Q) 𝐄 (T x))
      kind 0 i =
      entry (E := 𝐄) ((𝐗).cs kind) 3 (i % 2 ^ (ℓ₀ + ℓ₁)) ⟨0, Nat.two_pow_pos ℓz⟩ +
        cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (T x) *
          formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord 0) (bundleAddr a fbase kind)
            (cubeRowCoef G Ms lays words Z kind (i % 2 ^ (ℓ₀ + ℓ₁))) x := by
    unfold towerColumn
    rw [known0]
    exact congrArg (_ + ·) (congrArg (Lib.cubeSum wVars) (funext fun x => congrArg (_ * ·)
      (towerWeights_form G Ms lays words Z S hold a fbase V _ kind hostedKind someV 0 i x)))
  have col1 : towerColumn G Ms lays words Z S hold a wVars fbase V
      (hiddenCube G Ms lays words Z cap rows cubeBase) (fun x => algebraMap (ZMod Q) 𝐄 (T x))
      kind 1 i =
      0 + cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (T x) *
          formWeight ((Fq4.towerBasis (q := Q) (r := r)).coord 1) (bundleAddr a fbase kind)
            (cubeRowCoef G Ms lays words Z kind (i % 2 ^ (ℓ₀ + ℓ₁))) x := by
    unfold towerColumn
    rw [knownE 1 (by decide)]
    exact congrArg (_ + ·) (congrArg (Lib.cubeSum wVars) (funext fun x => congrArg (_ * ·)
      (towerWeights_form G Ms lays words Z S hold a fbase V _ kind hostedKind someV 1 i x)))
  have col2 : towerColumn G Ms lays words Z S hold a wVars fbase V
      (hiddenCube G Ms lays words Z cap rows cubeBase) (fun x => algebraMap (ZMod Q) 𝐄 (T x))
      kind 2 i =
      cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (T x) *
        hiddenCube G Ms lays words Z cap rows cubeBase kind 0 (i % 2 ^ (ℓ₀ + ℓ₁)) x := by
    unfold towerColumn
    rw [knownE 2 (by decide), zero_add]
    exact congrArg (Lib.cubeSum wVars) (funext fun x => congrArg (_ * ·)
      (towerWeights_cube G Ms lays words Z S hold a fbase V _ kind hostedKind someV 0 i x))
  have col3 : towerColumn G Ms lays words Z S hold a wVars fbase V
      (hiddenCube G Ms lays words Z cap rows cubeBase) (fun x => algebraMap (ZMod Q) 𝐄 (T x))
      kind 3 i =
      cubeSum wVars fun x => algebraMap (ZMod Q) 𝐄 (T x) *
        hiddenCube G Ms lays words Z cap rows cubeBase kind 1 (i % 2 ^ (ℓ₀ + ℓ₁)) x := by
    unfold towerColumn
    rw [knownE 3 (by decide), zero_add]
    exact congrArg (Lib.cubeSum wVars) (funext fun x => congrArg (_ * ·)
      (towerWeights_cube G Ms lays words Z S hold a fbase V _ kind hostedKind someV 1 i x))
  have value : towerValue G Ms lays words Z first kind (i % 2 ^ (ℓ₀ + ℓ₁)) =
      MvPolynomial.aeval (Sum.elim acc.1.claim.x acc.2.1)
        (((𝐗).cs kind).linPoly 3 ⟨i % 2 ^ (ℓ₀ + ℓ₁), small⟩) := by
    unfold towerValue
    rw [held]
    exact dite_eq_left small
  have form := towerD_eq G Ms lays words Z inFirst first T kind hostedKind acc held
    ⟨i % 2 ^ (ℓ₀ + ℓ₁), small⟩
  rw [fixed] at form
  unfold TowerHeld
  rw [col0, col1, col2, col3]
  refine towerCube_rows (RowUsed ((𝐗).cs kind) 3)
    (towerBase G Ms lays words Z cap rows cubeBase kind) (2 ^ (ℓ₀ + ℓ₁)) wVars T
    (towerValue G Ms lays words Z first kind) small inside (cells _ small) _ _
    (form.trans value.symm) fun unused => ?_
  have none : ∀ c, entry (E := 𝐄) ((𝐗).cs kind) 3 (i % 2 ^ (ℓ₀ + ℓ₁)) c = 0 :=
    fun c => entry_unused _ 3 unused c
  have idle : ∀ c, cubeRowCoef G Ms lays words Z kind (i % 2 ^ (ℓ₀ + ℓ₁)) c = 0 := fun c => by
    unfold cubeRowCoef
    rw [none, map_zero, ite_self]
  simp only [formWeight_idle _ _ _ idle, mul_zero, Lib.cubeSum_zero, add_zero]
  exact ⟨none _, trivial⟩

/-! ## The register's batch on a table with the cubes and the trees -/

/-- **A table that clears the batch that reads no point, holds the cubes and holds the trees
clears the register's batch.** Take a table of cells of `ℤ_q` that clears the batch of 4
members, in which at every row each cube lane's cell holds the cube of value `3` of its
member, each tower member holds its cube (`TowerHeld`), and the nodes' cells of the eight
trees hold the trees of the points in the table's cells. Then it clears the batch of 17
members. -/
theorem hidden_extended [CloseMode Z.acc] {a wVars fbase pbase base index lo hi tbase : ℕ}
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase) (g : Fq4 Q r)
    (cube : Fin 3 → ℕ → ℕ → 𝐄) (ycube : CircuitKind → Fin 2 → ℕ → ℕ → 𝐄)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄) (T : ℕ → ZMod Q)
    (cleared : ∀ j,
      (∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
          index V).n,
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).lane j)
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (T x))
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0) ∧
      ∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
          index V).n,
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).ccs j)
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (T x))
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0)
    (cubes : ∀ (t : Fin 3) (i : ℕ),
      (cubeSum wVars fun z => algebraMap (ZMod Q) 𝐄 (T z) * cube t i z) =
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (T x))
          (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
          ((Fin.castLE (by norm_num) t : Fin 4), some 3) i ^ 3)
    (towers : ∀ (k : Fin 2) (i : ℕ), TowerHeld G Ms lays words Z S hold a wVars fbase V ycube
      (fun x => algebraMap (ZMod Q) 𝐄 (T x)) (kindAt k.val) i)
    (held : ∀ u < 8, ∀ h < 2 ^ (max lo hi + 1),
      cellK T ((hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase).nodeAddr u h) =
        eqTree ((hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase).depth u)
          (tiePoint (r := r) (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase) T u) (Nat.log 2 h)
          (h - 2 ^ Nat.log 2 h)) :
    HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index lo
      hi tbase g cube ycube V (fun x => algebraMap (ZMod Q) 𝐄 (T x)) := by
  have inputs : 𝐖 + 2 * pointWidth (ℓ₀ + ℓ₁) ν ≤ 2 ^ wVars := by
    rw [← pointBlock_eq]
    exact hidden.inputs
  have withCubes := (hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base
      index V).extended_of_cleared (3 + 1) wVars (fun x => algebraMap (ZMod Q) 𝐄 (T x))
    (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
    (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V) cleared
    (fun t i _ => AccRegister.towerCubes_new_held (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
      (stepRead X h8 Z cap pq base 2)
      (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
      (RegisterClear G Ms lays words Z S hold Ds V) Fq2.root
      (fun k => towerKnown G Ms lays words Z S hold Ds a V (kindAt k.val)) (3 + 1) wVars
      (fun x => algebraMap (ZMod Q) 𝐄 (T x))
      (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
      (cubeCells cube)
      (fun k => towerWeights G Ms lays words Z S hold Ds a fbase V ycube (kindAt k.val)) i
      (fun t => cubes t i) (fun k => towers k i) t)
  intro j
  exact (hiddenTies G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index lo hi
      tbase V).extended_of_cleared (3 + 1) wVars (fun x => algebraMap (ZMod Q) 𝐄 (T x))
    ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        V).weights
      (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
      (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V))
    (tieCells G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V) withCubes
    (fun t i _ => ties_cleared (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)
      ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        V).extended (3 + 1)) (3 + 3) (3 + 1) wVars T
      ((hiddenCubes G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).weights
        (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V)
        (cubedCells G Ms lays words Z S hold Ds a fbase cube ycube V))
      (tieCells G Ms lays words Z S hold cap pq Ds a fbase lo hi tbase g V)
      (by unfold tieCells; rw [Fin.append_left]; rfl)
      (by unfold tieCells; rw [Fin.append_left]; rfl)
      (fun u _ => by
        unfold hiddenTrees
        simp only
        split_ifs
        · exact le_max_left _ _
        · exact le_max_right _ _)
      (fun u small h node b =>
        Nat.lt_of_lt_of_le (hiddenTrees_node_inside _ _ _ lo hi tbase u h small node b)
          trees.cells)
      (fun u _ s addr cells b =>
        Nat.lt_of_lt_of_le (hiddenTrees_coord_inside _ _ _ lo hi tbase u s addr cells b) inputs)
      held t i) j

/-! ## The honest table -/

variable (cap pq) in
/-- **What the cell map needs**, for a lane of at most `rows` rows: the positions' cells, the
first table's cells and the step slots end by `tbase`, the trees' cells end by `cubeBase`,
and the cubes of values of `ℤ_q` and the two kinds' cubes over `F_{q^4}` from `cubeBase` are
cells of the table. -/
structure CellMap (a wVars fbase pbase base lo hi tbase rows cubeBase : ℕ) : Prop where
  positions : pbase + 2 * pq ≤ tbase
  first : fbase + firstWidth ℓz a ≤ tbase
  slots : base + 2 * (cap + 1) * 2 ^ ℓz ≤ tbase
  trees : tbase + 4 * (8 * 2 ^ (max lo hi + 1)) ≤ cubeBase
  cubes : cubeBase + Register.cubeCount (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows +
    4 * sevenths ((𝐗).cs .light) + 4 * sevenths ((𝐗).cs .refresh) ≤ 2 ^ wVars

variable (cap pq Ds hq hT hT2) in
/-- **The honest table of the register**, written on a table `W` that clears the batch that
reads no point: the cubes of values of `ℤ_q` from `cubeBase`, then the light kind's and the
refresh kind's cubes over `F_{q^4}`, and the eight trees of the points from `tbase`. -/
noncomputable def hiddenTable [CloseMode Z.acc]
    (a wVars fbase pbase base index lo hi tbase rows cubeBase : ℕ)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q) :
    ℕ → ZMod Q :=
  treeTable (r := r) (hiddenTrees 𝐖 (ℓ₀ + ℓ₁) ν lo hi tbase)
    (towerTable (RowUsed ((𝐗).cs .refresh) 3)
      (towerBase G Ms lays words Z cap rows cubeBase .refresh) (2 ^ (ℓ₀ + ℓ₁))
      (towerValue G Ms lays words Z first .refresh)
      (towerTable (RowUsed ((𝐗).cs .light) 3)
        (towerBase G Ms lays words Z cap rows cubeBase .light) (2 ^ (ℓ₀ + ℓ₁))
        (towerValue G Ms lays words Z first .light)
        (Register.cubeTable (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
          (stepRead X h8 Z cap pq base 2)
          (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
          (RegisterClear G Ms lays words Z S hold Ds V) rows cubeBase wVars W)))

/-- **The honest table is the table it is written on below the trees' cells.** -/
theorem hiddenTable_below [CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase rows cubeBase : ℕ}
    (map : CellMap G Ms lays words Z cap pq a wVars fbase pbase base lo hi tbase rows cubeBase)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz)) (W : ℕ → ZMod Q)
    {x : ℕ} (below : x < tbase) :
    hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index lo hi
      tbase rows cubeBase V first W x = W x := by
  have trees := map.trees
  unfold hiddenTable
  rw [treeTable_outside _ _ (Or.inl below),
    towerTable_outside _ _ _ _ _ (Or.inl (by simp only [towerBase]; omega)),
    towerTable_outside _ _ _ _ _ (Or.inl (by simp only [towerBase]; omega)),
    Register.cubeTable_outside _ _ _ _ _ _ _ _ _ _ (Or.inl (by omega))]

/-- **The honest table of the register clears the register's batch.** Take a table `W` of
cells of `ℤ_q` that has the first table, clears the batch that reads no point, and whose
lane has at most `rows` rows and columns that end by `tbase`. On a cell map (`CellMap`), the
table `hiddenTable` clears the batch of 17 members, with the cube lanes' weights on the cells
`Register.cubeCell` and the tower members' on `hiddenCube`. -/
theorem hidden_written [CloseMode Z.acc]
    {a wVars fbase pbase base index lo hi tbase rows cubeBase : ℕ}
    (hidden : HiddenSizes G Ms lays words Z S hold cap pq hT hT2 a wVars fbase pbase base index)
    (trees : TreeSizes (ℓ₀ + ℓ₁) ν wVars index lo hi tbase)
    (map : CellMap G Ms lays words Z cap pq a wVars fbase pbase base lo hi tbase rows cubeBase)
    (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64) (hQ : Z.acc.arity ^ Z.accHeight < Q)
    (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight) (g : Fq4 Q r)
    (V : (𝐑).CompactView Ds (Slots ℕ) 𝐄)
    (first : CircuitKind → Option (AccEntry r Z.acc.digest (ℓ₀ + ℓ₁) ν ℓz))
    (present : ∀ kind, (V.accs kind).isSome = (first kind).isSome)
    (hosted : ∀ kind, (V.accs kind).isSome → kindIndex kind < a)
    (own : 𝐇 + hiddenWidth Z cap pq hT hT2 (𝐑).scheme.key
      (accPublic G Ms lays words Z S hold pq Ds hq V) ≤ tbase)
    (short : (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase
        V).rows.length ≤ rows)
    (W : ℕ → ZMod Q) (fixed : ∀ x, accTable a fbase first W x = W x)
    (cleared : ∀ j,
      (∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).n,
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).lane j)
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (W x))
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0) ∧
      ∀ i < 2 ^ (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
          V).n,
        (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).residual
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).ccs j)
          ((hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
            V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (W x))
            (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V))
          i = 0) :
    HiddenCleared G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index lo
      hi tbase g
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase))
      (hiddenCube G Ms lays words Z cap rows cubeBase) V
      (fun x => algebraMap (ZMod Q) 𝐄
        (hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index
            lo hi
      tbase rows cubeBase V first W x)) := by
  have wide : 𝐖 ≤ tbase := (Nat.le_add_right _ _).trans ((Nat.le_add_right _ _).trans own)
  have treeEnd := map.trees
  have cubeEnd := map.cubes
  have countL : Nat.count (RowUsed ((𝐗).cs .light) 3) (2 ^ (ℓ₀ + ℓ₁)) =
      sevenths ((𝐗).cs .light) := rfl
  have countR : Nat.count (RowUsed ((𝐗).cs .refresh) 3) (2 ^ (ℓ₀ + ℓ₁)) =
      sevenths ((𝐗).cs .refresh) := rfl
  have baseL : towerBase G Ms lays words Z cap rows cubeBase .light = cubeBase +
      Register.cubeCount (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows := rfl
  have baseR : towerBase G Ms lays words Z cap rows cubeBase .refresh = cubeBase +
      Register.cubeCount (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows +
        4 * sevenths ((𝐗).cs .light) := rfl
  have depends := hiddenLane_depends G Ms lays words Z S hold (hT := hT) (hT2 := hT2)
    (pbase := pbase) hX hν hQ hleaves V hosted hidden.digest own map.positions map.first
  have unread : ∀ kind, ∀ s < cap + 1, ∀ c x, stepRead X h8 Z cap pq base 2 kind s c = some x →
      x < cubeBase ∨ cubeBase +
        Register.cubeCount (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows ≤ x :=
    fun kind s real c x reads => by
      have slots := map.slots
      rcases accStepRead_within Z base kind real c reads with low | ⟨_, upto⟩ <;> omega
  have below : ∀ x, x < tbase →
      hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index lo hi
      tbase rows cubeBase V first W x = W x :=
    fun x low => hiddenTable_below G Ms lays words Z S hold map V first W low
  have cols : (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        V).columns wVars
        (fun x => algebraMap (ZMod Q) 𝐄
          (hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base
              index lo hi
      tbase rows cubeBase V first W x))
        (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V) =
      (hiddenBatch G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base index
        V).columns wVars (fun x => algebraMap (ZMod Q) 𝐄 (W x))
        (hiddenWeights G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase base g V) :=
    DirectBatch.columns_congr _ wVars _ _ _ fun x differs j e i => by
      refine hiddenWeights_free G Ms lays words Z S hold g V hosted depends map.slots map.first
        wide ?_ j e i
      by_contra low
      exact differs (congrArg _ (below x (Nat.not_le.mp low)))
  have fixedT : accTable a fbase first
      (hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index lo
          hi
      tbase rows cubeBase V first W) =
      hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index lo hi
      tbase rows cubeBase V first W :=
    funext fun x => by
      have firstEnd := map.first
      unfold accTable
      split_ifs with inside
      · rw [below x (by omega), ← fixed x]
        exact (ite_eq_left inside).symm
      · rfl
  have towers : ∀ kind i, TowerHeld G Ms lays words Z S hold a wVars fbase V
      (hiddenCube G Ms lays words Z cap rows cubeBase)
      (fun x => algebraMap (ZMod Q) 𝐄
        (hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index
            lo hi
      tbase rows cubeBase V first W x)) kind i := fun kind i => by
    refine tower_written G Ms lays words Z S hold hidden.first V first present rows cubeBase _
      fixedT kind ?_ (fun p small marked => ?_) i
    · cases kind
      · rw [baseL]
        omega
      · rw [baseR]
        omega
    · cases kind
      · refine (cellK_congr fun b => ?_).trans (towerTable_cell (RowUsed ((𝐗).cs .light) 3)
          (towerBase G Ms lays words Z cap rows cubeBase .light) (2 ^ (ℓ₀ + ℓ₁))
          (towerValue G Ms lays words Z first .light)
          (Register.cubeTable (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
            (stepRead X h8 Z cap pq base 2)
            (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
            (RegisterClear G Ms lays words Z S hold Ds V) rows cubeBase wVars W) marked small)
        have range := towerCell_range (RowUsed ((𝐗).cs .light) 3)
          (towerBase G Ms lays words Z cap rows cubeBase .light) marked small b
        unfold hiddenTable
        rw [treeTable_outside _ _ (Or.inr (by
            change tbase + 4 * (8 * 2 ^ (max lo hi + 1)) ≤ _
            omega)),
          towerTable_outside _ _ _ _ _ (Or.inl (by omega))]
      · refine (cellK_congr fun b => ?_).trans (towerTable_cell (RowUsed ((𝐗).cs .refresh) 3)
          (towerBase G Ms lays words Z cap rows cubeBase .refresh) (2 ^ (ℓ₀ + ℓ₁))
          (towerValue G Ms lays words Z first .refresh)
          (towerTable (RowUsed ((𝐗).cs .light) 3)
            (towerBase G Ms lays words Z cap rows cubeBase .light) (2 ^ (ℓ₀ + ℓ₁))
            (towerValue G Ms lays words Z first .light)
            (Register.cubeTable (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
            (stepRead X h8 Z cap pq base 2)
            (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
            (RegisterClear G Ms lays words Z S hold Ds V) rows cubeBase wVars W)) marked small)
        have range := towerCell_range (RowUsed ((𝐗).cs .refresh) 3)
          (towerBase G Ms lays words Z cap rows cubeBase .refresh) marked small b
        unfold hiddenTable
        rw [treeTable_outside _ _ (Or.inr (by
            change tbase + 4 * (8 * 2 ^ (max lo hi + 1)) ≤ _
            omega))]
  refine hidden_extended G Ms lays words Z S hold hidden trees g _ _ V _
    (by rw [cols]; exact cleared) (fun t i => ?_) (fun k i => towers (kindAt k.val) i) (fun u
        tree h node => ?_)
  · rw [cols]
    have same := cubeSum_congr_free wVars
      (fun z => algebraMap (ZMod Q) 𝐄
        (hiddenTable G Ms lays words Z S hold cap pq Ds hq hT hT2 a wVars fbase pbase base index
            lo hi
      tbase rows cubeBase V first W z))
      (fun z => algebraMap (ZMod Q) 𝐄
        (Register.cubeTable (fun kind => (𝐗).cs kind) (fun _ => cap + 1)
          (stepRead X h8 Z cap pq base 2)
          (hiddenLane G Ms lays words Z S hold cap pq Ds hq hT hT2 a fbase pbase V) index
          (RegisterClear G Ms lays words Z S hold Ds V) rows cubeBase wVars W z))
      (cubeAt (Register.cubeCell (fun kind => (𝐗).cs kind) (fun _ => cap + 1) rows cubeBase)
        t i)
      (fun z differs => ite_eq_right fun cell => differs (by
        have range := Register.cubeCell_range _ _ cell
        refine congrArg _ ?_
        unfold hiddenTable
        rw [treeTable_outside _ _ (Or.inr (by
            change tbase + 4 * (8 * 2 ^ (max lo hi + 1)) ≤ z
            omega)),
          towerTable_outside _ _ _ _ _ (Or.inl (by omega)),
          towerTable_outside _ _ _ _ _ (Or.inl (by omega))]))
    exact (same.trans (Register.cubeTable_cubes (E := 𝐄) _ _ _ _ index _ short (fun _ => rfl)
        depends (treeEnd.trans' (Nat.le_add_right _ _)) wVars (by omega) unread W t i)).trans
      (congrArg (· ^ 3) ((congrFun (congrFun (Register.cubeTable_columns (E := 𝐄) _ _ _ _ index
        _ (fun _ => rfl) depends (treeEnd.trans' (Nat.le_add_right _ _)) wVars unread W)
        (t, some 3)) i).trans (AccRegister.cube_column _ _ _ _
          (hiddenJoint G Ms lays words Z S hold cap pq Ds hq a fbase g V) index _ t wVars _
          i).symm))
  · exact treeTable_held _ _ (fun u _ s addr cells b => Or.inl (by
      have inside := hiddenTrees_coord_inside _ _ _ lo hi tbase u s addr cells b
      have apart := hidden.apart
      have firstEnd := map.first
      rw [pointBlock_eq] at apart
      change addr b < tbase
      omega)) u tree h node

end ProtogaLattice.Exec.Circuit.TwoSlotStep
