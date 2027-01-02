import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.CloseLaneInterface
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.RowLane
import ProtogaLattice.Proofs.FPrime.TwoSlot.CloseLaneSize

/-!
# The closing lane's rows as a lane of the direct close's batch

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, sections 3 and 9. The
closing lane `closeLaneFC` on inputs that the register fixes: a public input is a constant of
the lane's forms, and every other input is a column, which the register reads from a cell of
the packed table. Two rows are added to the lane: a kind with no accumulator among the public
inputs has the flag `0` in its side state. Without them the lane accepts a side state with an
accumulator digest that the statement does not open.

The rows are never listed. Their meaning comes from `closeLaneFC_check`, and their binding to
the batch from `RowLane.member_cleared_iff`, which holds of any list of rows.

* `closeAccWidth`, `closeSideBase`, `closeKindBlock`, `closeKindBase`, `closeInputWidth`,
  `closeCells`: **the lane's columns**: the state hash, the bit of the kind that ran last, both
  running accumulators, both side states, for each kind its places, its accumulator's root,
  `µ` and `x`, and each query's leaf and path, then the light kind's bit of the last step and
  each kind's cells of the last public input.
* `kVar`, `closeKindInputs`, `closeInputs`, `closeInputs_depends`: **the lane's inputs**, with
  the public inputs as constants.
* `closeAbsent`, `closeShownFC`, `CloseShownOpens`, `closeShownFC_check`: the lane with the
  two rows, and what it checks.
* `closeLastFC`, `CloseLastOpens`, `closeLastFC_check`: **the rows of the last step.** The
  kind that ran last has the bit `1` of the last step and the other kind `0`, and the output
  half of the last public input in the cells of the kind that ran last is the state hash.
* `closeRegisterFC`, `CloseRegisterOpens`, `closeRegisterFC_check`: **the lane of the
  register**, and what it checks.
* `closeRows`, `closeLane`, `closeWidth`: **the lane of the batch.**
* `closeRows_sound`, `closeLane_binds`: **binding.** When the lane's residuals vanish on the
  packed table, `CloseIn.Opens` holds of the values in the lane's cells at the public inputs.
* `closeLane_complete`: **completeness.** From a table whose cells open, the table with the
  prover's assignment on the lane's own cells makes every residual vanish.
* `closeCells_below`, `closeIdleZero_of_inputs`: the cells that the shared step lanes read are
  input columns, so the prover's assignment keeps the zeros of the places with no step.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.RoK ProtogaLattice.RoK.HashTree
open ProtogaLattice.Exec.IVC.DirectFresh

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

/-! ## The columns -/

section Columns

variable (r κ ℓ₀ ℓ₁ ℓ₂ t : ℕ) (T : SpongeTree (ZMod Q) 4) (hw cap h tq : ℕ)

/-- The columns of one running accumulator. -/
def closeAccWidth : ℕ :=
  (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).width

/-- The first column of the light kind's side state: past the hash of `hw` elements, the bit
and both running accumulators. -/
def closeSideBase : ℕ :=
  hw + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t

/-- A kind's columns: `cap` bits, `cap` public inputs of 8 elements, the accumulator's root,
`µ` and `x` on four coordinates each, and for each query a leaf and the children of each node
of its path. -/
def closeKindBlock : ℕ :=
  cap + cap * 8 + T.digest + 4 + 8 * 4 + tq * T.width + tq * (h * (T.arity * T.digest))

/-- The first column of a kind's block. -/
def closeKindBase (kind : CircuitKind) : ℕ :=
  closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 +
    match kind with
    | .light => 0
    | .refresh => closeKindBlock T cap h tq

/-- The first column of the last step: the light kind's bit, then each kind's cells of the last
public input, 8 a kind. -/
def closeLastBase : ℕ :=
  closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq + closeKindBlock T cap h tq

/-- **The number of the lane's input columns.** The lane's own columns start here. -/
def closeInputWidth : ℕ :=
  closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq + 17

end Columns

theorem index_lt {j m c k : ℕ} (hj : j < m) (hc : c < k) : j * k + c < m * k :=
  calc j * k + c < j * k + k := by omega
    _ = (j + 1) * k := by ring
    _ ≤ m * k := Nat.mul_le_mul_right _ hj

/-- The element of `K` on four columns. -/
def kVar (c : Fin 4 → ℕ) : KLin Q :=
  ⟨⟨Lin.var (c 0), Lin.var (c 1)⟩, ⟨Lin.var (c 2), Lin.var (c 3)⟩⟩

theorem kVar_eval {r : ℕ} (c : Fin 4 → ℕ) (env : Env Q) :
    ((kVar c).eval env : Fq4 Q r) = CloseCells.kAt env c := by
  simp only [kVar, KLin.eval, ELin.eval, Lin.eval_var, CloseCells.kAt]

theorem kVar_depends {c : Fin 4 → ℕ} {n : ℕ} (hc : ∀ i, c i < n) : (kVar c).DependsBelow n :=
  ⟨⟨Lin.dependsBelow_var (hc 0), Lin.dependsBelow_var (hc 1)⟩,
    ⟨Lin.dependsBelow_var (hc 2), Lin.dependsBelow_var (hc 3)⟩⟩

theorem kConst_depends {r : ℕ} (c : Fq4 Q r) (n : ℕ) : (KLin.const c).DependsBelow n :=
  ⟨⟨Lin.dependsBelow_ofConst _ _, Lin.dependsBelow_ofConst _ _⟩,
    ⟨Lin.dependsBelow_ofConst _ _, Lin.dependsBelow_ofConst _ _⟩⟩

theorem kConst_eval {r : ℕ} (c : Fq4 Q r) (env : Env Q) :
    ((KLin.const c).eval env : Fq4 Q r) = c := by
  simp only [KLin.const, KLin.eval, ELin.eval, Lin.eval_ofConst]

variable {r : ℕ} [Fact (NonSquare Q r)] {M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ}
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (C : RConsts)
  (T : SpongeTree (ZMod Q) 4) (cap m' ν h tq : ℕ)

/-- **The closing lane's columns that other lanes read**, and the range of its own. -/
def closeCells (own : ℕ) : CloseCells cap tq T.digest T.width where
  hash j := j
  side kind j := closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t X.w +
    (match kind with
      | .light => 0
      | .refresh => 13) + j
  live kind j := closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + j
  pub kind j c := closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + (j * 8 + c)
  root kind i := closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + i
  mu kind i := closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + T.digest + i
  x kind j i := closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + T.digest + 4 +
    (j * 4 + i)
  leaf kind k i := closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + T.digest +
    4 + 8 * 4 + (k * T.width + i)
  last kind :=
    match kind with
    | .light => closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq
    | .refresh => X.w
  lastPub kind c := closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq + 1 +
    (match kind with
      | .light => 0
      | .refresh => 8) + c
  inputs := closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq
  width := own

/-- The column of a child's element on a query's path. -/
def closeKidColumn (kind : CircuitKind) (k : Fin tq) (l : Fin h) (j : Fin T.arity)
    (c : Fin T.digest) : ℕ :=
  closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + T.digest + 4 + 8 * 4 +
    tq * T.width + (k * (h * (T.arity * T.digest)) + (l * (T.arity * T.digest) +
      (j * T.digest + c)))

variable {cap m' ν h tq}

/-- **A kind's inputs.** The places, the accumulator's root, `µ` and `x`, the leaves and the
paths are columns. `α`, `τ` and `η` are the public inputs' when the statement has the kind's
accumulator, and zero otherwise. Each query's squeezed element is its drawn position. -/
def closeKindInputs (kind : CircuitKind)
    (shown : Option ((Fin ν → Fq4 Q r) × (Fin m' → Fq4 Q r) × Fq4 Q r))
    (places : Fin tq → Fin ν → Bool) : CloseKindIn T cap (4 + 4) m' (4 + 4) ν h tq where
  live j := Lin.var ((closeCells X T cap h tq 0).live kind j)
  pubs j c := Lin.var ((closeCells X T cap h tq 0).pub kind j c)
  inst := ⟨fun i => Lin.var ((closeCells X T cap h tq 0).root kind i),
    ⟨fun i => KLin.const ((shown.getD (0, 0, 0)).1 i), kVar ((closeCells X T cap h tq 0).mu kind),
      fun i => KLin.const ((shown.getD (0, 0, 0)).2.1 i),
      fun j => kVar ((closeCells X T cap h tq 0).x kind j),
      KLin.const (shown.getD (0, 0, 0)).2.2⟩⟩
  draws k := Lin.ofConst (Fin.ofNat Q (binEquiv ν (places k)).val)
  leaves k i := Lin.var ((closeCells X T cap h tq 0).leaf kind k i)
  kids k l j c := Lin.var (closeKidColumn X T cap h tq kind k l j c)

/-- **The closing lane's inputs** for the key `key` and the public inputs `P`. The key, the
step count, `z_0`, `z_n` and both depths are constants. The state hash, the bit of the kind
that ran last, both running accumulators, both side states and each kind's inputs are
columns. -/
def closeInputs (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) :
    CloseIn X T cap (4 + 4) m' (4 + 4) ν h tq where
  hash j := Lin.var j
  keys := ⟨fun j => Lin.ofConst (key.light j), fun j => Lin.ofConst (key.refresh j)⟩
  iter := Lin.ofConst (Fin.ofNat Q P.steps)
  z0 j := Lin.ofConst (P.z0 j)
  zi j := Lin.ofConst (P.zn j)
  prev := Lin.var X.w
  depths := ⟨Lin.ofConst (Fin.ofNat Q P.depths.light), Lin.ofConst (Fin.ofNat Q P.depths.refresh)⟩
  accs := ⟨(laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).forms (X.w + 1),
    (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).forms (X.w + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t)⟩
  sides := ⟨fun j => Lin.var ((closeCells X T cap h tq 0).side .light j),
    fun j => Lin.var ((closeCells X T cap h tq 0).side .refresh j)⟩
  kinds := ⟨closeKindInputs X T .light (P.shown .light) (P.places .light),
    closeKindInputs X T .refresh (P.shown .refresh) (P.places .refresh)⟩

omit [Fact (NonSquare Q r)] in
theorem closeKindBase_le (kind : CircuitKind) :
    closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + closeKindBlock T cap h tq ≤
      closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq := by
  unfold closeKindBase closeInputWidth closeLastBase
  cases kind <;> simp only <;> omega

omit [Fact (NonSquare Q r)] in
theorem closeKindInputs_depends (kind : CircuitKind)
    (shown : Option ((Fin ν → Fq4 Q r) × (Fin m' → Fq4 Q r) × Fq4 Q r))
    (places : Fin tq → Fin ν → Bool) :
    (closeKindInputs (cap := cap) (h := h) X T kind shown places).DependsBelow T
      (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq) := by
  have base := closeKindBase_le (cap := cap) (h := h) (tq := tq) X T kind
  unfold closeKindBlock at base
  refine ⟨fun j => Lin.dependsBelow_var ?_, fun j c => Lin.dependsBelow_var ?_,
    ⟨fun i => Lin.dependsBelow_var ?_, fun i => kConst_depends _ _,
      kVar_depends fun i => ?_, fun i => kConst_depends _ _,
      fun j => kVar_depends fun i => ?_, kConst_depends _ _⟩,
    fun k => Lin.dependsBelow_ofConst _ _, fun k i => Lin.dependsBelow_var ?_,
    fun k l j c => Lin.dependsBelow_var ?_⟩
  · show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + j.val < _
    have := j.isLt
    omega
  · show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + (j.val * 8 + c.val) < _
    have := index_lt j.isLt c.isLt
    omega
  · show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + i.val < _
    have := i.isLt
    omega
  · show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + T.digest + i.val < _
    have := i.isLt
    omega
  · show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + T.digest + 4 +
      (j.val * 4 + i.val) < _
    have := index_lt j.isLt i.isLt
    omega
  · show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + T.digest + 4 + 8 * 4 +
      (k.val * T.width + i.val) < _
    have := index_lt k.isLt i.isLt
    omega
  · show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + cap * 8 + T.digest + 4 + 8 * 4 +
      tq * T.width + (k.val * (h * (T.arity * T.digest)) + (l.val * (T.arity * T.digest) +
        (j.val * T.digest + c.val))) < _
    have inner := index_lt j.isLt c.isLt
    have middle := index_lt l.isLt inner
    have outer := index_lt k.isLt middle
    omega

omit [Fact (NonSquare Q r)] in
/-- **Every input depends only on the input columns.** -/
theorem closeInputs_depends (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) :
    (closeInputs (cap := cap) (h := h) X T key P).DependsBelow X
      (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq) := by
  have wide : closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t X.w + 26 ≤
      closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq := by
    unfold closeInputWidth closeLastBase
    omega
  have first := (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).depends (X.w + 1)
  have second := (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).depends (X.w + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t)
  refine ⟨fun j => Lin.dependsBelow_var ?_, fun k j => ?_, Lin.dependsBelow_ofConst _ _,
    fun j => Lin.dependsBelow_ofConst _ _, fun j => Lin.dependsBelow_ofConst _ _,
    Lin.dependsBelow_var ?_, fun k => ?_, fun k => ?_, fun k j => ?_, fun k => ?_⟩
  · have := j.isLt
    unfold closeSideBase at wide
    omega
  · cases k <;> exact Lin.dependsBelow_ofConst _ _
  · unfold closeSideBase at wide
    omega
  · cases k <;> exact Lin.dependsBelow_ofConst _ _
  · cases k
    · refine LaneAccDepends.mono first ?_
      unfold closeSideBase closeAccWidth at wide
      omega
    · refine LaneAccDepends.mono second ?_
      unfold closeSideBase closeAccWidth at wide
      unfold closeAccWidth
      omega
  · have := j.isLt
    cases k
    · refine Lin.dependsBelow_var ?_
      show closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t X.w + 0 + j.val < _
      omega
    · refine Lin.dependsBelow_var ?_
      show closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t X.w + 13 + j.val < _
      omega
  · cases k <;> exact closeKindInputs_depends X T _ _ _

/-! ## The rows of a kind with no accumulator -/

/-- `1` for a kind with no accumulator among the public inputs, and `0` otherwise. -/
def closeAbsent (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) (kind : CircuitKind) : Fin Q :=
  if (P.shown kind).isSome then 0 else 1

variable (hT : 0 < T.arity) (hT2 : 2 * T.arity ≤ Q)

/-- **The closing lane with the two rows**: `closeLaneFC` on `closeInputs`, then for each kind
the row that a kind with no accumulator among the public inputs has the flag `0`. -/
def closeShownFC [mode : CloseMode T]
    (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) :
    FormalCircuit Q Unit :=
  (closeLaneFC X C T hT hT2 (closeInputs (cap := cap) (h := h) X T key P)).andThen fun _ =>
  (condEqCircuit (Lin.ofConst (closeAbsent X P .light))
    (sideFlag (closeInputs (cap := cap) (h := h) X T key P).sides.light)
    (Lin.ofConst 0)).andThen fun _ =>
  condEqCircuit (Lin.ofConst (closeAbsent X P .refresh))
    (sideFlag (closeInputs (cap := cap) (h := h) X T key P).sides.refresh) (Lin.ofConst 0)

/-- **What the closing lane with the two rows checks**: `CloseIn.Opens` of its inputs, and a
kind with no accumulator among the public inputs has the flag `0` in its side state. -/
def CloseShownOpens [mode : CloseMode T]
    (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq)
    (env : Env Q) : Prop :=
  (closeInputs (cap := cap) (h := h) X T key P).Opens C env ∧
    ∀ kind, P.shown kind = none →
      sideFlag ((closeCells X T cap h tq 0).sideAt env kind) = 0

omit [Fact (NonSquare Q r)] in
theorem closeAbsent_iff (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) (kind : CircuitKind) (a : Fin Q) :
    (closeAbsent X P kind = 0 ∨ a = 0) ↔ (P.shown kind = none → a = 0) := by
  unfold closeAbsent
  rcases P.shown kind with _ | shown
  · exact ⟨fun present _ => present.resolve_left one_ne_zero_Q, fun zero => Or.inr (zero rfl)⟩
  · exact ⟨fun _ absent => (by cases absent), fun _ => Or.inl rfl⟩

omit [Fact (NonSquare Q r)] in
/-- A side state's place on the lane's columns. -/
theorem closeInputs_side (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq)
    (kind : CircuitKind) (j : Fin 13) (env : Env Q) :
    ((closeInputs (cap := cap) (h := h) X T key P).sides.get kind j).eval env =
      (closeCells X T cap h tq 0).sideAt env kind j := by
  cases kind <;> exact Lin.eval_var _ _

omit [Fact (NonSquare Q r)] in
theorem closePresence_iff (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq)
    (kind : CircuitKind) (env : Env Q) :
    ((Lin.ofConst (closeAbsent X P kind)).eval env = 0 ∨
        (sideFlag ((closeInputs (cap := cap) (h := h) X T key P).sides.get kind)).eval env =
          (Lin.ofConst 0).eval env) ↔
      (P.shown kind = none → sideFlag ((closeCells X T cap h tq 0).sideAt env kind) = 0) := by
  rw [Lin.eval_ofConst, Lin.eval_ofConst, ← closeAbsent_iff]
  exact or_congr_right (by
    show ((closeInputs (cap := cap) (h := h) X T key P).sides.get kind _).eval env = 0 ↔ _
    rw [closeInputs_side]
    rfl)

omit [Fact (NonSquare Q r)] in
/-- **The closing lane with the two rows holds exactly of `CloseShownOpens`**, from the first
column past its inputs. -/
theorem closeShownFC_check [CloseMode T]
    (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hleaves : 2 ^ ν ≤ T.arity ^ h) (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) :
    Check (closeShownFC (cap := cap) (h := h) X C T hT hT2 key P)
      (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq)
      (CloseShownOpens (cap := cap) (h := h) X C T key P) := by
  have depends := closeInputs_depends (cap := cap) (h := h) X T key P
  have flag : ∀ kind, (sideFlag ((closeInputs (cap := cap) (h := h) X T key P).sides.get
      kind)).DependsBelow (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq) :=
    fun kind => depends.sides kind _
  have checked := CheckIf.seq (closeLaneFC_check C hT hT2 hX hν hQ hleaves depends)
    (CheckIf.seq
      (check_condEq (Lin.dependsBelow_ofConst (closeAbsent X P .light) _) (flag .light)
        (Lin.dependsBelow_ofConst 0 _))
      (check_condEq (Lin.dependsBelow_ofConst (closeAbsent X P .refresh) _) (flag .refresh)
        (Lin.dependsBelow_ofConst 0 _)))
  have both : ∀ env : Env Q, CloseShownOpens (cap := cap) (h := h) X C T key P env ↔
      (closeInputs (cap := cap) (h := h) X T key P).Opens C env ∧
        ((Lin.ofConst (closeAbsent X P .light)).eval env = 0 ∨
          (sideFlag ((closeInputs (cap := cap) (h := h) X T key P).sides.get .light)).eval env =
            (Lin.ofConst 0).eval env) ∧
        ((Lin.ofConst (closeAbsent X P .refresh)).eval env = 0 ∨
          (sideFlag ((closeInputs (cap := cap) (h := h) X T key P).sides.get .refresh)).eval env =
            (Lin.ofConst 0).eval env) := by
    intro env
    rw [closePresence_iff, closePresence_iff]
    exact and_congr_right fun _ =>
      ⟨fun all => ⟨all .light, all .refresh⟩, fun two kind => by cases kind <;> [exact two.1; exact two.2]⟩
  exact ⟨checked.assume, fun m env _ spec => (both env).mpr (checked.sound m env trivial spec),
    fun m env hm _ opens => checked.pre m env hm trivial ((both env).mp opens),
    fun env env' agree _ opens =>
      (both env').mpr (checked.stable env env' agree trivial ((both env).mp opens))⟩

/-! ## The last step's rows -/

/-- **The rows of the last step**: the light kind's bit of the last step and the bit of the
kind that ran last sum to `1`, and for each kind with the bit `1` the output half of the last
public input in that kind's cells is the state hash. -/
def closeLastFC : FormalCircuit Q Unit :=
  (eqCircuit (Lin.var ((closeCells X T cap h tq 0).last .light) + Lin.var X.w)
    (Lin.ofConst 1)).andThen fun _ =>
  (eachFC fun j : Fin 4 => condEqCircuit (Lin.var ((closeCells X T cap h tq 0).last .light))
    (Lin.var ((closeCells X T cap h tq 0).lastPub .light (Fin.natAdd 4 j)))
    (Lin.var ((closeCells X T cap h tq 0).hash j))).andThen fun _ =>
  eachFC fun j : Fin 4 => condEqCircuit (Lin.var ((closeCells X T cap h tq 0).last .refresh))
    (Lin.var ((closeCells X T cap h tq 0).lastPub .refresh (Fin.natAdd 4 j)))
    (Lin.var ((closeCells X T cap h tq 0).hash j))

/-- **What the rows of the last step check.** -/
def CloseLastOpens (env : Env Q) : Prop :=
  env ((closeCells X T cap h tq 0).last .light) + env X.w = 1 ∧
    ∀ kind, ∀ j : Fin 4, (closeCells X T cap h tq 0).lastAt env kind = 0 ∨
      env ((closeCells X T cap h tq 0).lastPub kind (Fin.natAdd 4 j)) =
        (closeCells X T cap h tq 0).hashAt env j

omit [Fact (NonSquare Q r)] in
/-- The `live`, `pub`, `last`, `lastPub` and `hash` columns are input columns. -/
theorem closeCells_below (kind : CircuitKind) :
    (∀ j, (closeCells X T cap h tq 0).live kind j <
        closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq) ∧
      (∀ j c, (closeCells X T cap h tq 0).pub kind j c <
        closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq) ∧
      (closeCells X T cap h tq 0).last kind < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq ∧
      (∀ c, (closeCells X T cap h tq 0).lastPub kind c <
        closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq) ∧
      ∀ j, (closeCells X T cap h tq 0).hash j < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq := by
  have base := closeKindBase_le (cap := cap) (h := h) (tq := tq) X T kind
  have wide : closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq + 17 =
      closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq := rfl
  have side : X.w + 1 ≤ closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq := by
    unfold closeLastBase closeSideBase
    omega
  unfold closeKindBlock at base
  refine ⟨fun j => ?_, fun j c => ?_, ?_, fun c => ?_, fun j => ?_⟩
  · show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + j.val < _
    have := j.isLt
    omega
  · show closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq kind + cap + (j.val * 8 + c.val) < _
    have := index_lt j.isLt c.isLt
    omega
  · cases kind
    · show closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq < _
      omega
    · show X.w < _
      omega
  · have := c.isLt
    cases kind
    · show closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq + 1 + 0 + c.val < _
      omega
    · show closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq + 1 + 8 + c.val < _
      omega
  · have := j.isLt
    show j.val < _
    omega

omit [Fact (NonSquare Q r)] in
/-- **The rows of the last step hold exactly of `CloseLastOpens`.** -/
theorem closeLastFC_check :
    Check (closeLastFC (cap := cap) (h := h) (tq := tq) X T)
      (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq)
      (CloseLastOpens (cap := cap) (h := h) (tq := tq) X T) := by
  have below := closeCells_below (cap := cap) (h := h) (tq := tq) X T
  have prev : X.w < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq := (below .refresh).2.2.1
  have checked := CheckIf.seq
    (check_eq ((Lin.dependsBelow_var (below .light).2.2.1).add (Lin.dependsBelow_var prev))
      (Lin.dependsBelow_ofConst 1 _))
    (CheckIf.seq
      (CheckIf.each fun j : Fin 4 => check_condEq (Lin.dependsBelow_var (below .light).2.2.1)
        (Lin.dependsBelow_var ((below .light).2.2.2.1 (Fin.natAdd 4 j)))
        (Lin.dependsBelow_var ((below .light).2.2.2.2 j)))
      (CheckIf.each fun j : Fin 4 => check_condEq (Lin.dependsBelow_var (below .refresh).2.2.1)
        (Lin.dependsBelow_var ((below .refresh).2.2.2.1 (Fin.natAdd 4 j)))
        (Lin.dependsBelow_var ((below .refresh).2.2.2.2 j))))
  have both : ∀ env : Env Q, CloseLastOpens (cap := cap) (h := h) (tq := tq) X T env ↔
      (Lin.var ((closeCells X T cap h tq 0).last .light) + Lin.var X.w).eval env =
          (Lin.ofConst 1).eval env ∧
        (∀ j : Fin 4, (Lin.var ((closeCells X T cap h tq 0).last .light)).eval env = 0 ∨
          (Lin.var ((closeCells X T cap h tq 0).lastPub .light (Fin.natAdd 4 j))).eval env =
            (Lin.var ((closeCells X T cap h tq 0).hash j)).eval env) ∧
        ∀ j : Fin 4, (Lin.var ((closeCells X T cap h tq 0).last .refresh)).eval env = 0 ∨
          (Lin.var ((closeCells X T cap h tq 0).lastPub .refresh (Fin.natAdd 4 j))).eval env =
            (Lin.var ((closeCells X T cap h tq 0).hash j)).eval env := by
    intro env
    simp only [Lin.eval_add, Lin.eval_var, Lin.eval_ofConst]
    exact and_congr_right fun _ =>
      ⟨fun all => ⟨all .light, all .refresh⟩,
        fun two kind => by cases kind <;> [exact two.1; exact two.2]⟩
  exact ⟨checked.assume, fun m env _ spec => (both env).mpr (checked.sound m env trivial spec),
    fun m env hm _ opens => checked.pre m env hm trivial ((both env).mp opens),
    fun env env' agree _ opens =>
      (both env').mpr (checked.stable env env' agree trivial ((both env).mp opens))⟩

/-! ## The lane of the register -/

/-- **The closing lane of the register**: the closing lane with the two rows of a kind with no
accumulator, then the rows of the last step. -/
def closeRegisterFC [mode : CloseMode T]
    (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) :
    FormalCircuit Q Unit :=
  (closeShownFC (cap := cap) (h := h) X C T hT hT2 key P).andThen fun _ =>
    closeLastFC (cap := cap) (h := h) (tq := tq) X T

/-- **What the closing lane of the register checks**: `CloseShownOpens` and `CloseLastOpens`. -/
def CloseRegisterOpens [mode : CloseMode T]
    (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq)
    (env : Env Q) : Prop :=
  CloseShownOpens (cap := cap) (h := h) X C T key P env ∧
    CloseLastOpens (cap := cap) (h := h) (tq := tq) X T env

omit [Fact (NonSquare Q r)] in
/-- **The closing lane of the register holds exactly of `CloseRegisterOpens`**, from the first
column past its inputs. -/
theorem closeRegisterFC_check [CloseMode T]
    (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hleaves : 2 ^ ν ≤ T.arity ^ h) (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) :
    Check (closeRegisterFC (cap := cap) (h := h) X C T hT hT2 key P)
      (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq)
      (CloseRegisterOpens (cap := cap) (h := h) X C T key P) :=
  CheckIf.seq (closeShownFC_check X C T hT hT2 hX hν hQ hleaves key P)
    (closeLastFC_check X T)

/-! ## The lane of the batch -/

/-- **The closing lane's rows** at the public inputs `P`, from the first column past the
inputs. -/
def closeRows [mode : CloseMode T]
    (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) :
    List (Row Q) :=
  rows ((closeRegisterFC (cap := cap) (h := h) X C T hT hT2 key P).main.ops
    (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq))

/-- The number of the lane's own columns. -/
def closeWidth [mode : CloseMode T]
    (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) : ℕ :=
  width ((closeRegisterFC (cap := cap) (h := h) X C T hT hT2 key P).main.ops
    (closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq))

/-- **The closing lane as a lane of the batch**: its rows, with column `c` in the cell
`addr c` of the packed table. -/
def closeLane [mode : CloseMode T]
    (key : Slots (Fin 4 → Fin Q)) (P : ClosePublic (Fq4 Q r) X.zw m' ν tq)
    (addr : ℕ → ℕ) : RowLane Q :=
  ⟨closeRows (cap := cap) (h := h) X C T hT hT2 key P, addr⟩

omit [Fact (NonSquare Q r)] in
/-- **The rows give what the lane checks.** -/
theorem closeRows_sound [CloseMode T]
    (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hleaves : 2 ^ ν ≤ T.arity ^ h) (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) {env : Env Q}
    (hold : RowsHold env (closeRows (cap := cap) (h := h) X C T hT hT2 key P)) :
    CloseRegisterOpens (cap := cap) (h := h) X C T key P env :=
  (closeRegisterFC_check X C T hT hT2 hX hν hQ hleaves key P).rows_sound hold

omit [Fact (NonSquare Q r)] in
/-- **Binding.** The closing lane is the member `j` of a direct batch: the member's polynomial
is the row polynomial, and its known parts and weights are the lane's at the public inputs.
When the member's residuals vanish on the packed table `W`, the values in the lane's cells
open: `CloseIn.Opens` holds of the table's assignment, and a kind with no accumulator among the
public inputs has the flag `0`. -/
theorem closeLane_binds [CloseMode T] {E : Type} [Field E] [Algebra (ZMod Q) E] {k eqs : ℕ}
    (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hleaves : 2 ^ ν ≤ T.arity ^ h) (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) (addr : ℕ → ℕ) (B : DirectBatch E k eqs)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) (j : Fin B.members) (slot : Fin 4 → Fin eqs)
    (ccs : B.ccs j = rowGateAt j slot)
    (known : ∀ e i, B.known (j, some (slot e)) i =
      (closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).known e i)
    (weights : ∀ e i x, A (B.run j) (slot e) i x =
      (closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).weights e i x)
    (fits : (closeRows (cap := cap) (h := h) X C T hT hT2 key P).length ≤ 2 ^ B.n) (w : ℕ)
    (W : ℕ → ZMod Q)
    (clear : ∀ i < 2 ^ B.n, B.residual (B.ccs j)
      (B.columns w (fun x => algebraMap (ZMod Q) E (W x)) A) i = 0) :
    CloseRegisterOpens (cap := cap) (h := h) X C T key P
      ((closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).env w W) :=
  closeRows_sound X C T hT hT2 hX hν hQ hleaves key P
    (((closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).member_cleared_iff B A j slot
      ccs known weights fits w W).mp clear)

omit [Fact (NonSquare Q r)] in
/-- **Completeness.** The lane's columns have distinct cells inside the table, and the values
in the cells of the input columns open. Then some table makes every residual of the member
vanish, agrees with the first on every cell that is not one of the lane's own columns', and
holds the same values on the input columns. -/
theorem closeLane_complete [CloseMode T] {E : Type} [Field E] [Algebra (ZMod Q) E] {k eqs : ℕ}
    (hX : X.sponge = Duplex.v1) (hν : ν ≤ 64) (hQ : T.arity ^ h < Q)
    (hleaves : 2 ^ ν ≤ T.arity ^ h) (key : Slots (Fin 4 → Fin Q))
    (P : ClosePublic (Fq4 Q r) X.zw m' ν tq) (addr : ℕ → ℕ) (B : DirectBatch E k eqs)
    (A : Fin k → Fin eqs → ℕ → ℕ → E) (j : Fin B.members) (slot : Fin 4 → Fin eqs)
    (ccs : B.ccs j = rowGateAt j slot)
    (known : ∀ e i, B.known (j, some (slot e)) i =
      (closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).known e i)
    (weights : ∀ e i x, A (B.run j) (slot e) i x =
      (closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).weights e i x)
    (fits : (closeRows (cap := cap) (h := h) X C T hT hT2 key P).length ≤ 2 ^ B.n) {w : ℕ}
    (distinct : ∀ a < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq +
        closeWidth (cap := cap) (h := h) X C T hT hT2 key P,
      ∀ b < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq +
        closeWidth (cap := cap) (h := h) X C T hT hT2 key P, addr a = addr b → a = b)
    (inside : ∀ a < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq +
      closeWidth (cap := cap) (h := h) X C T hT hT2 key P, addr a < 2 ^ w)
    (W : ℕ → ZMod Q)
    (opens : CloseRegisterOpens (cap := cap) (h := h) X C T key P
      ((closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).env w W)) :
    ∃ W' : ℕ → ZMod Q,
      (∀ x, (∀ a, closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq ≤ a →
        a < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq +
          closeWidth (cap := cap) (h := h) X C T hT hT2 key P → addr a ≠ x) → W' x = W x) ∧
      (∀ a < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq,
        (closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).env w W' a =
          (closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).env w W a) ∧
      ∀ i < 2 ^ B.n, B.residual (B.ccs j)
        (B.columns w (fun x => algebraMap (ZMod Q) E (W' x)) A) i = 0 := by
  have checked := closeRegisterFC_check (cap := cap) X C T hT hT2 hX hν hQ hleaves key P
  obtain ⟨W', outside, inputs, hold⟩ := rowLane_honest_table
    (closeRegisterFC (cap := cap) (h := h) X C T hT hT2 key P) _ (checked.assume _ le_rfl) addr
    distinct inside W (checked.pre _ _ le_rfl trivial opens)
  exact ⟨W', outside, inputs,
    ((closeLane (cap := cap) (h := h) X C T hT hT2 key P addr).member_cleared_iff B A j slot
      ccs known weights fits w W').mpr hold⟩

omit [Fact (NonSquare Q r)] in
/-- **The prover's assignment keeps the zeros of the places with no step.** An assignment that
agrees on the input columns with one whose places with no step hold zeros has them too, so the
table of `closeLane_complete` does. -/
theorem closeIdleZero_of_inputs {env env' : Env Q}
    (agree : ∀ a < closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T X.w cap h tq, env' a = env a)
    (zero : (closeCells X T cap h tq 0).IdleZero env) :
    (closeCells X T cap h tq 0).IdleZero env' :=
  CloseCells.idleZero_of_agree _ env
    (fun kind j => agree _ ((closeCells_below X T kind).1 j))
    (fun kind j c => agree _ ((closeCells_below X T kind).2.1 j c))
    (fun kind => agree _ (closeCells_below X T kind).2.2.1)
    (fun kind c => agree _ ((closeCells_below X T kind).2.2.2.1 c)) zero

end ProtogaLattice.Exec.Circuit.TwoSlotStep
