import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneChecks
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneFit
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccTable

/-!
# The closing lane with each accumulator's points on columns

Decision record: `paper/decisions/DR-051-final-proof-size-reduction.md`, section 10. The
closing lane of DR-045 hashes each accumulator's instance, and it takes the instance's `α`,
`τ` and `η` as constants of its forms: its rows are a function of the two points. A verifier
that does not read the points cannot form those rows. Here the lane's inputs `α` and `τ` are
columns, next to the lane's other input columns, and `η` stays a constant. The rows are then a
function of `η`, the statement, the depths and the positions alone.

`CloseIn.Opens` reads the inputs' values and not their forms, so the lane with the points on
columns checks what the lane of DR-045 checks at the points that the columns hold.

* `pointBlock`, `alphaColumn`, `tauColumn`: **the columns of the points**, the `2 · pointBlock`
  columns from the lane's input width.
* `hiddenKindInputs`, `hiddenInputs`, `hiddenInputs_depends`: **the lane's inputs.**
* `ClosePublic.revealed`: the public inputs with the points that the columns hold.
* `hiddenRegisterFC`, `HiddenRegisterOpens`, `hiddenRegisterFC_check`: the lane and what it
  checks.
* `hiddenRegisterOpens_iff`: **the lane checks `CloseCellsOpen` at the revealed public
  inputs.**
* `hiddenRows`, `hiddenRows_sound`, `hiddenRows_length`: **the rows**, their binding and their
  number, which is the number of the lane of DR-045.
* `hiddenRows_blind`: **the rows do not depend on the points.**
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.HashTree
open ProtogaLattice.Exec.IVC.DirectFresh FormalCircuit

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-! ## The columns of the points -/

/-- The cells of one accumulator's two points: four for each coordinate. -/
def pointBlock (m' ν : ℕ) : ℕ :=
  4 * ν + 4 * m'

/-- **The column of coordinate `b` of element `i` of a kind's `α`.** -/
def alphaColumn (base m' ν : ℕ) (kind : CircuitKind) (i : ℕ) (b : Fin 4) : ℕ :=
  base + (kindIndex kind * pointBlock m' ν + (4 * i + b.val))

/-- **The column of coordinate `b` of element `i` of a kind's `τ`.** -/
def tauColumn (base m' ν : ℕ) (kind : CircuitKind) (i : ℕ) (b : Fin 4) : ℕ :=
  base + (kindIndex kind * pointBlock m' ν + (4 * ν + (4 * i + b.val)))

theorem alphaColumn_lt (base m' ν : ℕ) (kind : CircuitKind) (i : Fin ν) (b : Fin 4) :
    alphaColumn base m' ν kind i.val b < base + 2 * pointBlock m' ν := by
  have := i.isLt
  have := b.isLt
  have := kindIndex_lt_two kind
  have block : (kindIndex kind + 1) * pointBlock m' ν ≤ 2 * pointBlock m' ν :=
    Nat.mul_le_mul_right _ (by omega)
  unfold alphaColumn
  unfold pointBlock at block ⊢
  rw [Nat.add_mul] at block
  omega

theorem tauColumn_lt (base m' ν : ℕ) (kind : CircuitKind) (i : Fin m') (b : Fin 4) :
    tauColumn base m' ν kind i.val b < base + 2 * pointBlock m' ν := by
  have := i.isLt
  have := b.isLt
  have := kindIndex_lt_two kind
  have block : (kindIndex kind + 1) * pointBlock m' ν ≤ 2 * pointBlock m' ν :=
    Nat.mul_le_mul_right _ (by omega)
  unfold tauColumn
  unfold pointBlock at block ⊢
  rw [Nat.add_mul] at block
  omega

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  (cap pq : ℕ)

local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
local notation "𝐈" => closeInputs (cap := cap) (h := Z.accHeight) (tq := pq) (stepShape X h8)
  Z.acc

local notation "𝐇" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq +
  2 * pointBlock (ℓ₀ + ℓ₁) ν

/-! ## The inputs -/

variable (X h8) in
/-- **A kind's inputs with its accumulator's points on columns.** A kind with an accumulator
reads `α` and `τ` from the points' columns and has `η` as a constant. A kind with none has the
zero points and the zero `η`, as in `closeKindInputs`. -/
def hiddenKindInputs (kind : CircuitKind) (shown : Option (Fq4 Q r))
    (places : Fin pq → Fin ν → Bool) :
    CloseKindIn Z.acc cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν Z.accHeight pq where
  live j := Lin.var (𝐂.live kind j)
  pubs j c := Lin.var (𝐂.pub kind j c)
  inst := ⟨fun i => Lin.var (𝐂.root kind i),
    ⟨fun i => shown.elim (KLin.const (0 : Fq4 Q r)) fun _ =>
        kVar (alphaColumn 𝐖 (ℓ₀ + ℓ₁) ν kind i.val),
      kVar (𝐂.mu kind),
      fun i => shown.elim (KLin.const (0 : Fq4 Q r)) fun _ =>
        kVar (tauColumn 𝐖 (ℓ₀ + ℓ₁) ν kind i.val),
      fun j => kVar (𝐂.x kind j), KLin.const (shown.getD 0)⟩⟩
  draws k := Lin.ofConst (Fin.ofNat Q (binEquiv ν (places k)).val)
  leaves k i := Lin.var (𝐂.leaf kind k i)
  kids k l j c := Lin.var (closeKidColumn 𝐁 Z.acc cap Z.accHeight pq kind k l j c)

/-- **The lane's inputs with the points on columns**: the inputs of DR-045's lane with each
kind's inputs replaced. Of the accumulators' instances they read `η` alone. -/
def hiddenInputs (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) :
    CloseIn 𝐁 Z.acc cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν Z.accHeight pq :=
  { 𝐈 key P with
    kinds := ⟨hiddenKindInputs X h8 Z cap pq .light ((P.shown .light).map (·.2.2))
        (P.places .light),
      hiddenKindInputs X h8 Z cap pq .refresh ((P.shown .refresh).map (·.2.2))
        (P.places .refresh)⟩ }

theorem hiddenKindInputs_depends (kind : CircuitKind) (shown : Option (Fq4 Q r))
    (places : Fin pq → Fin ν → Bool) :
    (hiddenKindInputs X h8 Z cap pq kind shown places).DependsBelow Z.acc
      (𝐇) := by
  have old := closeKindInputs_depends (cap := cap) (h := Z.accHeight) 𝐁 Z.acc kind
    (none : Option ((Fin ν → Fq4 Q r) × (Fin (ℓ₀ + ℓ₁) → Fq4 Q r) × Fq4 Q r)) places
  have wide : 𝐖 ≤ 𝐇 := Nat.le_add_right _ _
  refine ⟨fun j => (old.live j).mono wide, fun j c => (old.pubs j c).mono wide,
    ⟨fun i => (old.inst.1 i).mono wide, fun i => ?_, old.inst.2.2.1.mono wide, fun i => ?_,
      fun j => (old.inst.2.2.2.2.1 j).mono wide, kConst_depends _ _⟩,
    fun k => (old.draws k).mono wide, fun k i => (old.leaves k i).mono wide,
    fun k l j c => (old.kids k l j c).mono wide⟩
  · rcases shown with _ | η
    · exact kConst_depends _ _
    · exact kVar_depends fun b => alphaColumn_lt _ _ _ kind i b
  · rcases shown with _ | η
    · exact kConst_depends _ _
    · exact kVar_depends fun b => tauColumn_lt _ _ _ kind i b

/-- **Every input depends only on the input columns with the points.** -/
theorem hiddenInputs_depends (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) :
    (hiddenInputs Z cap pq key P).DependsBelow 𝐁 (𝐇) := by
  have old := closeInputs_depends (cap := cap) (h := Z.accHeight) 𝐁 Z.acc key P
  have wide : 𝐖 ≤ 𝐇 := Nat.le_add_right _ _
  refine ⟨fun j => (old.hash j).mono wide, fun k j => (old.keys k j).mono wide,
    old.iter.mono wide, fun j => (old.z0 j).mono wide, fun j => (old.zi j).mono wide,
    old.prev.mono wide, fun k => (old.depths k).mono wide, fun k => (old.accs k).mono wide,
    fun k j => (old.sides k j).mono wide, fun k => ?_⟩
  cases k <;> exact hiddenKindInputs_depends Z cap pq _ _ _

/-! ## The revealed public inputs -/

variable (X h8) in
/-- **The public inputs with the points that the columns hold**: each accumulator's `α` and
`τ` are read from the points' columns of `env`, and `η` is kept. -/
def ClosePublic.revealed (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q) :
    ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq :=
  { P with
    shown := fun kind => (P.shown kind).map fun s =>
      (fun i => CloseCells.kAt env (alphaColumn 𝐖 (ℓ₀ + ℓ₁) ν kind i.val),
        fun i => CloseCells.kAt env (tauColumn 𝐖 (ℓ₀ + ℓ₁) ν kind i.val), s.2.2) }

/-- A kind's instance on the hidden inputs is the instance at the revealed public inputs. -/
theorem hiddenKind_read (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q)
    (kind : CircuitKind) :
    (hiddenKindInputs X h8 Z cap pq kind ((P.shown kind).map (·.2.2)) (P.places kind)).inst.read
        env =
      closeInstance X h8 Z cap pq ((ClosePublic.revealed X h8 Z cap pq P env).shown kind) env
        kind := by
  have shown : (ClosePublic.revealed X h8 Z cap pq P env).shown kind =
      (P.shown kind).map fun s =>
        (fun i => CloseCells.kAt env (alphaColumn 𝐖 (ℓ₀ + ℓ₁) ν kind i.val),
          fun i => CloseCells.kAt env (tauColumn 𝐖 (ℓ₀ + ℓ₁) ν kind i.val), s.2.2) := rfl
  rw [shown]
  unfold AccInstForms.read AccClaimForms.read closeInstance hiddenKindInputs
  rcases P.shown kind with _ | s
  · simp only [Option.map_none, Option.elim_none, Option.getD_none, kConst_eval, kVar_eval,
      Lin.zval, Lin.eval_var]
    rfl
  · simp only [Option.map_some, Option.elim_some, Option.getD_some, kConst_eval, kVar_eval,
      Lin.zval, Lin.eval_var]
    rfl

/-! ## The lane -/

variable (hT : 0 < Z.acc.arity) (hT2 : 2 * Z.acc.arity ≤ Q)

/-- **The closing lane of the register with the points on columns**: `closeLaneFC` on
`hiddenInputs`, the two rows of a kind with no accumulator, and the rows of the last step. -/
def hiddenRegisterFC [mode : CloseMode Z.acc] (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) : FormalCircuit Q Unit :=
  ((closeLaneFC 𝐁 𝐓 Z.acc hT hT2 (hiddenInputs Z cap pq key P)).andThen fun _ =>
    (condEqCircuit (Lin.ofConst (closeAbsent 𝐁 P .light))
      (sideFlag (hiddenInputs Z cap pq key P).sides.light) (Lin.ofConst 0)).andThen fun _ =>
    condEqCircuit (Lin.ofConst (closeAbsent 𝐁 P .refresh))
      (sideFlag (hiddenInputs Z cap pq key P).sides.refresh) (Lin.ofConst 0)).andThen fun _ =>
  closeLastFC (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc

/-- **What the lane with the points on columns checks**: `CloseIn.Opens` of its inputs, the
flag `0` of a kind with no accumulator among the public inputs, and `CloseLastOpens`. -/
def HiddenRegisterOpens [mode : CloseMode Z.acc] (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (env : Env Q) : Prop :=
  ((hiddenInputs Z cap pq key P).Opens 𝐓 env ∧
      ∀ kind, P.shown kind = none → sideFlag (𝐂.sideAt env kind) = 0) ∧
    CloseLastOpens (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc env

/-- **The lane holds exactly of `HiddenRegisterOpens`**, from the first column past its inputs
and the points. -/
theorem hiddenRegisterFC_check [CloseMode Z.acc] (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) :
    Check (hiddenRegisterFC Z cap pq hT hT2 key P) (𝐇)
      (HiddenRegisterOpens Z cap pq key P) := by
  have depends := hiddenInputs_depends Z cap pq key P
  have wide : 𝐖 ≤ 𝐇 := Nat.le_add_right _ _
  have flag : ∀ kind, (sideFlag ((hiddenInputs Z cap pq key P).sides.get kind)).DependsBelow
      (𝐇) := fun kind => depends.sides kind _
  have shown := CheckIf.seq (closeLaneFC_check (X := 𝐁) 𝐓 hT hT2 hX hν hQ hleaves depends)
    (CheckIf.seq
      (check_condEq (Lin.dependsBelow_ofConst (closeAbsent 𝐁 P .light) _) (flag .light)
        (Lin.dependsBelow_ofConst 0 _))
      (check_condEq (Lin.dependsBelow_ofConst (closeAbsent 𝐁 P .refresh) _) (flag .refresh)
        (Lin.dependsBelow_ofConst 0 _)))
  have last := closeLastFC_check (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc
  have lastWide : Check (closeLastFC (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc) 𝐇
      (CloseLastOpens (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc) :=
    ⟨fun m hm => last.assume m (wide.trans hm), last.sound,
      fun m env hm => last.pre m env (wide.trans hm),
      fun env env' agree => last.stable env env' fun i hi => agree i (lt_of_lt_of_le hi wide)⟩
  have checked := CheckIf.seq shown lastWide
  have both : ∀ env : Env Q, HiddenRegisterOpens Z cap pq key P env ↔
      ((hiddenInputs Z cap pq key P).Opens 𝐓 env ∧
        ((Lin.ofConst (closeAbsent 𝐁 P .light)).eval env = 0 ∨
          (sideFlag ((𝐈 key P).sides.get .light)).eval env = (Lin.ofConst 0).eval env) ∧
        ((Lin.ofConst (closeAbsent 𝐁 P .refresh)).eval env = 0 ∨
          (sideFlag ((𝐈 key P).sides.get .refresh)).eval env = (Lin.ofConst 0).eval env)) ∧
      CloseLastOpens (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc env := by
    intro env
    rw [closePresence_iff, closePresence_iff]
    exact and_congr_left fun _ => and_congr_right fun _ =>
      ⟨fun all => ⟨all .light, all .refresh⟩,
        fun two kind => by cases kind <;> [exact two.1; exact two.2]⟩
  exact ⟨checked.assume, fun m env _ spec => (both env).mpr (checked.sound m env trivial spec),
    fun m env hm _ opens => checked.pre m env hm trivial ((both env).mp opens),
    fun env env' agree _ opens =>
      (both env').mpr (checked.stable env env' agree trivial ((both env).mp opens))⟩

/-- **The lane with the points on columns checks `CloseCellsOpen` at the revealed public
inputs**, for a step count and depths below `q`: what the lane of DR-045 checks at the points
that the columns hold. -/
theorem hiddenRegisterOpens_iff [CloseMode Z.acc] (hX : X.sponge = Duplex.v1)
    (hc : TowerCoords Z) (hQ : Z.acc.arity ^ Z.accHeight < Q)
    (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (hsteps : P.steps < Q)
    (hdepths : ∀ slot, P.depths.get slot < Q) (env : Env Q) :
    HiddenRegisterOpens Z cap pq 𝐑.scheme.key P env ↔
      CloseCellsOpen G Ms lays words Z S hold cap pq (ClosePublic.revealed X h8 Z cap pq P env)
        env := by
  have state : (hiddenInputs Z cap pq 𝐑.scheme.key P).StateOpens 𝐓 env ↔ _ :=
    closeState_iff G Ms lays words Z S hold cap pq hX P hsteps hdepths env
  have kinds : ∀ kind,
      (hiddenKindInputs X h8 Z cap pq kind ((P.shown kind).map (·.2.2)) (P.places kind)).Opens 𝐓
          Z.acc ((𝐈 𝐑.scheme.key P).sides.get kind) env ↔
        ((∀ j, 𝐂.liveAt env kind j = 0 ∨ 𝐂.liveAt env kind j = 1) ∧
          chainDigest 𝐑.pendHash (𝐂.pendingAt env kind) = sidePend (𝐂.sideAt env kind)) ∧
        (∀ digest, haccVal (𝐂.sideAt env kind) = some digest →
          𝐑.accHash kind (closeInstance X h8 Z cap pq
            ((ClosePublic.revealed X h8 Z cap pq P env).shown kind) env kind) = digest) ∧
        ∀ k, CloseMode.Hashed Z.acc (Z.acc.VerifiesOn (Duplex.poseidonZ Q) (𝐂.rootAt env kind)
          (𝐂.leafAt env kind k) (closePath X h8 Z cap pq env kind k (P.places kind k))) := by
    intro kind
    unfold CloseKindIn.Opens
    rw [closeInputs_sides Z cap pq 𝐑.scheme.key P env kind]
    refine and_congr ?_ (and_congr ?_ ?_)
    · have live : (fun j => ((hiddenKindInputs X h8 Z cap pq kind ((P.shown kind).map (·.2.2))
          (P.places kind)).live j).eval env) = fun j => env (𝐂.live kind j) :=
        funext fun j => Lin.eval_var _ _
      have pubs : (fun j c => ((hiddenKindInputs X h8 Z cap pq kind
          ((P.shown kind).map (·.2.2)) (P.places kind)).pubs j c).eval env) =
          fun j c => env (𝐂.pub kind j c) :=
        funext fun j => funext fun c => Lin.eval_var _ _
      rw [live, pubs]
      exact closePend_iff G Ms lays words Z S hold cap pq hX env kind
    · rw [accOpens_iff_accHash G Ms lays words Z S hold hX hc kind,
        hiddenKind_read Z cap pq P env kind]
    · exact closePaths_iff Z cap pq hQ hleaves
        (none : Option ((Fin ν → Fq4 Q r) × (Fin (ℓ₀ + ℓ₁) → Fq4 Q r) × Fq4 Q r))
        (P.places kind) env kind
  have absent : ∀ kind, (ClosePublic.revealed X h8 Z cap pq P env).shown kind = none ↔
      P.shown kind = none := fun kind => Option.map_eq_none_iff
  unfold HiddenRegisterOpens CloseIn.Opens CloseCellsOpen
  rw [state]
  constructor
  · rintro ⟨⟨⟨state, light, refresh⟩, flags⟩, last⟩
    refine ⟨state, fun kind => ?_, last⟩
    have opens := (kinds kind).mp (by cases kind <;> [exact light; exact refresh])
    exact ⟨opens.1, opens.2.1, fun none => flags kind ((absent kind).mp none), opens.2.2⟩
  · rintro ⟨state, all, last⟩
    exact ⟨⟨⟨state, (kinds .light).mpr ⟨(all .light).1, (all .light).2.1, (all .light).2.2.2⟩,
      (kinds .refresh).mpr ⟨(all .refresh).1, (all .refresh).2.1, (all .refresh).2.2.2⟩⟩,
      fun kind none => (all kind).2.2.1 ((absent kind).mpr none)⟩, last⟩

/-! ## The rows -/

/-- **The lane's rows** at the public inputs `P`, from the first column past the inputs and
the points. -/
def hiddenRows [mode : CloseMode Z.acc] (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) : List (Row Q) :=
  rows ((hiddenRegisterFC Z cap pq hT hT2 key P).main.ops (𝐇))

/-- **The rows give `CloseCellsOpen` at the revealed public inputs.** -/
theorem hiddenRows_sound [CloseMode Z.acc] (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z)
    (hν : ν ≤ 64) (hQ : Z.acc.arity ^ Z.accHeight < Q)
    (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (hsteps : P.steps < Q)
    (hdepths : ∀ slot, P.depths.get slot < Q) {env : Env Q}
    (holds : RowsHold env (hiddenRows Z cap pq hT hT2 𝐑.scheme.key P)) :
    CloseCellsOpen G Ms lays words Z S hold cap pq (ClosePublic.revealed X h8 Z cap pq P env)
      env :=
  (hiddenRegisterOpens_iff G Ms lays words Z S hold cap pq hX hc hQ hleaves P hsteps hdepths
    env).mp ((hiddenRegisterFC_check Z cap pq hT hT2 hX hν hQ hleaves 𝐑.scheme.key P).rows_sound
      holds)

/-- **The lane has the rows of the lane of DR-045**: the closing lane's and eleven more. -/
theorem hiddenRows_length [CloseMode Z.acc] (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) :
    (hiddenRows Z cap pq hT hT2 key P).length =
      closeLaneHeight Z.acc 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t 𝐁.zw 𝐁.w cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν
        Z.accHeight pq + 11 := by
  have shown : ((closeLaneFC 𝐁 𝐓 Z.acc hT hT2 (hiddenInputs Z cap pq key P)).andThen fun _ =>
      (condEqCircuit (Lin.ofConst (closeAbsent 𝐁 P .light))
        (sideFlag (hiddenInputs Z cap pq key P).sides.light) (Lin.ofConst 0)).andThen fun _ =>
      condEqCircuit (Lin.ofConst (closeAbsent 𝐁 P .refresh))
        (sideFlag (hiddenInputs Z cap pq key P).sides.refresh) (Lin.ofConst 0)).Sized
      (closeLaneWidth Z.acc 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t 𝐁.zw 𝐁.w cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν
        Z.accHeight pq + (0 + 0))
      (closeLaneHeight Z.acc 64 κ ℓ₀ ℓ₁ 4 ℓ₂ t 𝐁.zw 𝐁.w cap (4 + 4) (ℓ₀ + ℓ₁) (4 + 4) ν
        Z.accHeight pq + (1 + 1)) := by
    refine (closeLaneFC_sized 𝐁 𝐓 Z.acc hT hT2 _).andThen fun _ => ?_
    exact (condEqCircuit_sized _ _ _).andThen fun _ => condEqCircuit_sized _ _ _
  have last : (closeLastFC (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc).Sized
      (0 + (4 * 0 + 4 * 0)) (1 + (4 * 1 + 4 * 1)) := by
    unfold closeLastFC
    refine (eqCircuit_sized _ _).andThen fun _ => ?_
    exact (eachFC_sized _ fun _ => condEqCircuit_sized _ _ _).andThen fun _ =>
      eachFC_sized _ fun _ => condEqCircuit_sized _ _ _
  have sized : (hiddenRegisterFC Z cap pq hT hT2 key P).Sized _ _ := shown.andThen fun _ => last
  exact (sized.rows _).trans (by omega)

/-- **The rows do not depend on the points.** Two public inputs with the same statement,
depths, positions and, for each kind, the same `η` or no accumulator in both, have the same
rows. -/
theorem hiddenRows_blind [CloseMode Z.acc] (key : Slots (Fin 4 → Fin Q))
    (P P' : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν pq) (steps : P.steps = P'.steps)
    (z0 : P.z0 = P'.z0) (zn : P.zn = P'.zn) (depths : P.depths = P'.depths)
    (places : P.places = P'.places)
    (shown : ∀ kind, (P.shown kind).map (·.2.2) = (P'.shown kind).map (·.2.2)) :
    hiddenRows Z cap pq hT hT2 key P = hiddenRows Z cap pq hT hT2 key P' := by
  have inputs : hiddenInputs Z cap pq key P = hiddenInputs Z cap pq key P' := by
    unfold hiddenInputs closeInputs
    rw [steps, z0, zn, depths, places, shown .light, shown .refresh]
  have absent : ∀ kind, closeAbsent 𝐁 P kind = closeAbsent 𝐁 P' kind := fun kind => by
    have some := congrArg Option.isSome (shown kind)
    rw [Option.isSome_map, Option.isSome_map] at some
    unfold closeAbsent
    rw [some]
  unfold hiddenRows hiddenRegisterFC
  rw [inputs, absent .light, absent .refresh]

end ProtogaLattice.Exec.Circuit.TwoSlotStep
