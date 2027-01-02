import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.AccHonestCells
import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HonestClaim

/-!
# The honest prover's table of the register past the first refresh, cell by cell

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 12.

The table `accHonestTable` holds the cells of `accEnv` below the step slots and each step's
witness in its slot. A table that agrees with it on the closing lane's input columns, the
positions' cells and the step slots holds the parts of the claim (`AccReads`), and decodes to
the claim's main table with each step's witness as its slot reads it.

* `accHonestTable`: **the packed table of a claim with hash accumulators.**
* `AccReads`: **what a table holds of a claim's parts**, cell by cell, with each kind's
  accumulator columns and each query's position.
* `accHonest_reads`: a table that agrees with `accHonestTable` there has `AccReads`.
* `accReads_running`, `accReads_body`: **the table decodes to the claim's main table.**
* `accReads_slots`: **each slot holds a satisfied step or zeros.**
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
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  {cap pq : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r
local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight pq 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq

/-! ## The packed table -/

variable (cap pq) in
/-- **The packed table of a claim with hash accumulators**: below `base` the cells of `accEnv`,
with each query's position's number in its cell from `pbase`, and from `base` each step's
witness in its slot, the two kinds' slots alternating. -/
def accHonestTable (base pbase : ℕ) (hash : Fin 4 → Fin Q) (prev : CircuitKind)
    (accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64)) (side : RState Q)
    (pending : CircuitKind → List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)))
    (last : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q))
    (cells : CircuitKind → KindCells Z.acc Z.accHeight pq)
    (places : CircuitKind → Fin pq → Fin ν → Bool) : ℕ → ZMod Q :=
  honestTable true cap base
    (accEnv r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq hash prev accs side
      (fun kind => (pending kind).map Prod.fst) last.1 cells
      (posFill pq fun kind => at1 fun k : Fin pq => Fin.ofNat Q (binEquiv ν (places kind k)).val)
      pbase)
    prev (fun kind => (pending kind).map Prod.snd) last.2

/-! ## What a table holds of a claim's parts -/

variable (X h8 cap pq) in
/-- **What a table of `2^wVars` cells holds of the parts of a claim with hash accumulators**:
the parts of `HonestReads` on the lane with `pq` queries a kind, each kind's accumulator
columns `cells`, each query's position's number in its cell from `pbase`, and each step's
witness on its slot's block, the two kinds' slots alternating from `base`. -/
structure AccReads (wVars base pbase : ℕ) (W : ℕ → ZMod Q) (hash : Fin 4 → Fin Q)
    (prev : CircuitKind) (accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64))
    (side : RState Q)
    (pending : CircuitKind → List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)))
    (last : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q))
    (cells : CircuitKind → KindCells Z.acc Z.accHeight pq)
    (places : CircuitKind → Fin pq → Fin ν → Bool) : Prop where
  hashed : ∀ j, tableEnv wVars W (𝐂.hash j) = hash j
  bit : tableEnv wVars W 𝐁.w = LaneTwoSlotIVC.kindElem prev
  acc : ∀ kind, ∀ j < closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t,
    tableEnv wVars W (𝐁.w + 1 + (match kind with
      | .light => 0
      | .refresh => closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t) + j) =
      (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).coord (accs.get kind) j
  sides : ∀ kind j, tableEnv wVars W (𝐂.side kind j) = sideVals side kind j
  live : ∀ kind j, tableEnv wVars W (𝐂.live kind j) =
    if j.val < (pending kind).length then 1 else 0
  pub : ∀ kind j c, tableEnv wVars W (𝐂.pub kind j c) =
    if at_ : j.val < (pending kind).length then ofZ ((pending kind)[j.val].1 c) else 0
  lastBit : ∀ kind, tableEnv wVars W (𝐂.last kind) = if kind = prev then 1 else 0
  lastPub : ∀ kind c, tableEnv wVars W (𝐂.lastPub kind c) =
    if kind = prev then ofZ (last.1 c) else 0
  cell : ∀ c < 𝐖, W c = toZ (tableEnv wVars W c)
  block : ∀ kind, ∀ s < cap + 1, ∀ c, W (slotBlock ℓz base 2 kind s c) =
    stepWitCell cap prev (fun kind => (pending kind).map Prod.snd) last.2 kind s c
  root : ∀ kind i, tableEnv wVars W (𝐂.root kind i) = ofZ ((cells kind).root i)
  mu : ∀ kind b, tableEnv wVars W (𝐂.mu kind b) = (cells kind).mu b
  x : ∀ kind j b, tableEnv wVars W (𝐂.x kind j b) = (cells kind).x j b
  leaf : ∀ kind k i, tableEnv wVars W (𝐂.leaf kind k i) = ofZ ((cells kind).leaf k i)
  kid : ∀ kind k l j c,
    tableEnv wVars W (closeKidColumn 𝐁 Z.acc cap Z.accHeight pq kind k l j c) =
      ofZ ((cells kind).kid k l j c)
  position : ∀ kind (k : Fin pq), tableEnv wVars W (posCell pq pbase kind k.val) =
    Fin.ofNat Q (binEquiv ν (places kind k)).val

/-- **A table that agrees with `accHonestTable` on the closing lane's input columns and from
the positions' cells to the first table holds the claim's parts.** -/
theorem accHonest_reads {wVars base pbase fbase : ℕ} {W : ℕ → ZMod Q}
    (hash : Fin 4 → Fin Q) (prev : CircuitKind)
    (accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64)) (side : RState Q)
    (pending : CircuitKind → List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)))
    (last : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q))
    (cells : CircuitKind → KindCells Z.acc Z.accHeight pq)
    (places : CircuitKind → Fin pq → Fin ν → Bool)
    (inputs : 𝐖 ≤ pbase) (queries : pbase + 2 * pq ≤ base) (room : base ≤ 2 ^ wVars)
    (blocks : base + 2 * (cap + 1) * 2 ^ ℓz ≤ fbase)
    (agrees : ∀ x, x < 𝐖 ∨ (pbase ≤ x ∧ x < fbase) → W x =
      accHonestTable Z cap pq base pbase hash prev accs side pending last cells places x) :
    AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells places := by
  have wide : 4 ≤ 𝐁.w := le_rfl
  have blockLe := closeKindBlock_places Z.acc cap Z.accHeight pq
  have sides := closeSideBase_lt r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq
  have width : 𝐖 = closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 +
      closeKindBlock Z.acc cap Z.accHeight pq + closeKindBlock Z.acc cap Z.accHeight pq + 17 :=
    rfl
  have lastBase : closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq =
      closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 + closeKindBlock Z.acc cap Z.accHeight pq +
        closeKindBlock Z.acc cap Z.accHeight pq := rfl
  have env : ∀ c < 𝐖, tableEnv wVars W c =
      accEnv r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq hash prev accs side
        (fun kind => (pending kind).map Prod.fst) last.1 cells
        (posFill pq fun kind => at1 fun k : Fin pq =>
          Fin.ofNat Q (binEquiv ν (places kind k)).val) pbase c := by
    intro c input
    unfold tableEnv
    rw [ite_eq_left (by omega), agrees c (Or.inl input)]
    unfold accHonestTable
    rw [honestTable_low _ _ _ _ _ _ (by omega), ofZ_toZ]
  have old : ∀ c, c < 𝐖 →
      (c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 + cap + cap * 8 ∨
        (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 + closeKindBlock Z.acc cap Z.accHeight pq ≤ c ∧
          c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 + closeKindBlock Z.acc cap Z.accHeight pq +
            cap + cap * 8) ∨
        closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 + closeKindBlock Z.acc cap Z.accHeight pq +
          closeKindBlock Z.acc cap Z.accHeight pq ≤ c) →
      tableEnv wVars W c =
        honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq hash prev accs side
          (fun kind => (pending kind).map Prod.fst) last.1 c :=
    fun c input region => (env c input).trans
      (accEnv_base (by omega) (by omega) (by omega))
  have kinds : ∀ kind c,
      closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind ≤ c →
      c < closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind + cap + cap * 8 →
      c < 𝐖 ∧ (c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 + cap + cap * 8 ∨
        (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 + closeKindBlock Z.acc cap Z.accHeight pq ≤ c ∧
          c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 + closeKindBlock Z.acc cap Z.accHeight pq +
            cap + cap * 8) ∨
        closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 + closeKindBlock Z.acc cap Z.accHeight pq +
          closeKindBlock Z.acc cap Z.accHeight pq ≤ c) := by
    intro kind c lo hi
    unfold closeKindBase at lo hi
    cases kind <;> dsimp only at lo hi <;> omega
  have inKind : ∀ kind c,
      c < closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind + cap + cap * 8 +
        Z.acc.digest + 4 + 8 * 4 + pq * Z.acc.width +
        pq * (Z.accHeight * (Z.acc.arity * Z.acc.digest)) → c < 𝐖 := by
    intro kind c inside
    have block : closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind +
        closeKindBlock Z.acc cap Z.accHeight pq ≤ 𝐖 :=
      closeKindBase_le (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc kind
    unfold closeKindBlock at block
    exact Nat.lt_of_lt_of_le (by omega) block
  refine ⟨fun j => ?_, ?_, fun kind j inside => ?_, fun kind j => ?_, fun kind j => ?_,
    fun kind j c => ?_, fun kind => ?_, fun kind c => ?_, fun c input => ?_,
    fun kind s real c => ?_, fun kind i => ?_, fun kind b => ?_, fun kind j b => ?_,
    fun kind k i => ?_, fun kind k l j c => ?_, fun kind k => ?_⟩
  · have small := j.isLt
    exact (old j.val (by omega) (Or.inl (by omega))).trans (honestEnv_hash j)
  · exact (old 4 (by omega) (Or.inl (by omega))).trans (honestEnv_bit wide)
  · cases kind
    · exact (old (4 + 1 + 0 + j) (by omega) (Or.inl (by omega))).trans
        (honestEnv_acc wide .light inside)
    · exact (old (4 + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t + j) (by omega) (Or.inl (by omega))).trans
        (honestEnv_acc wide .refresh inside)
  · have place := j.isLt
    cases kind
    · exact (old (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 0 + j.val) (by omega)
        (Or.inl (by omega))).trans (honestEnv_side wide .light j)
    · exact (old (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 13 + j.val) (by omega)
        (Or.inl (by omega))).trans (honestEnv_side wide .refresh j)
  · have place := j.isLt
    have at_ := kinds kind
      (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind + j.val) (by omega) (by omega)
    refine ((old _ at_.1 at_.2).trans (honestEnv_live wide kind j)).trans ?_
    rw [List.length_map]
  · have place := index_lt j.isLt c.isLt
    have at_ := kinds kind (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind + cap +
      (j.val * 8 + c.val)) (by omega) (by omega)
    refine ((old _ at_.1 at_.2).trans (honestEnv_pub wide kind j c)).trans ?_
    simp only [List.length_map, List.getElem_map]
  · cases kind
    · refine ((old (closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq) (by omega)
        (Or.inr (Or.inr (by omega)))).trans honestEnv_last).trans ?_
      exact if_congr eq_comm rfl rfl
    · refine ((old 4 (by omega) (Or.inl (by omega))).trans (honestEnv_bit wide)).trans ?_
      cases prev
      · exact kindElem_light.trans (ite_eq_right (by simp)).symm
      · exact kindElem_refresh.trans (ite_eq_left rfl).symm
  · have column := c.isLt
    cases kind
    · exact ((old (closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq + 1 + 0 + c.val)
        (by omega) (Or.inr (Or.inr (by omega)))).trans
          (honestEnv_lastPub wide .light c)).trans (if_congr eq_comm rfl rfl)
    · exact ((old (closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq + 1 + 8 + c.val)
        (by omega) (Or.inr (Or.inr (by omega)))).trans
          (honestEnv_lastPub wide .refresh c)).trans (if_congr eq_comm rfl rfl)
  · unfold tableEnv
    rw [ite_eq_left (by omega), toZ_ofZ]
  · refine (agrees _ (Or.inr ⟨le_trans (by omega : pbase ≤ base) (Nat.le_add_right _ _),
      Nat.lt_of_lt_of_le (slotBlock_below (by norm_num) kind real c) blocks⟩)).trans ?_
    exact honestTable_block true cap base _ prev _ last.2 kind (Or.inl rfl) s c
  · have place := i.isLt
    exact (env (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind + cap + cap * 8 +
      i.val) (inKind kind _ (by omega))).trans (accEnv_root inputs kind i)
  · have place := b.isLt
    exact (env (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind + cap + cap * 8 +
      Z.acc.digest + b.val) (inKind kind _ (by omega))).trans (accEnv_mu inputs kind b)
  · have place := index_lt j.isLt b.isLt
    exact (env (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind + cap + cap * 8 +
      Z.acc.digest + 4 + (j.val * 4 + b.val)) (inKind kind _ (by omega))).trans
        (accEnv_x inputs kind j b)
  · have place := index_lt k.isLt i.isLt
    exact (env (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind + cap + cap * 8 +
      Z.acc.digest + 4 + 8 * 4 + (k.val * Z.acc.width + i.val))
        (inKind kind _ (by omega))).trans (accEnv_leaf inputs kind k i)
  · have place := index_lt k.isLt (index_lt l.isLt (index_lt j.isLt c.isLt))
    exact (env (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight pq kind + cap + cap * 8 +
      Z.acc.digest + 4 + 8 * 4 + pq * Z.acc.width +
        (k.val * (Z.accHeight * (Z.acc.arity * Z.acc.digest)) +
          (l.val * (Z.acc.arity * Z.acc.digest) + (j.val * Z.acc.digest + c.val))))
        (inKind kind _ (by omega))).trans (accEnv_kid inputs kind k l j c)
  · have small : kindIndex kind * pq + k.val < 2 * pq := by
      have query := k.isLt
      cases kind <;> simp only [kindIndex] <;> omega
    unfold tableEnv posCell
    rw [ite_eq_left (by omega), agrees _ (Or.inr ⟨by omega, by omega⟩)]
    unfold accHonestTable
    rw [honestTable_low _ _ _ _ _ _ (by omega), ofZ_toZ, accEnv_pos, posFill_at _ kind k.isLt,
      at1_val]

/-! ## What a slot reads -/

/-- A slot whose gate holds `1`, whose routed cells hold `x` and whose block holds `w` reads
the witness `routedWit x w`, on the lane with `pq` queries a kind. -/
theorem slotWit_routedAt {base stride : ℕ} {kind : CircuitKind} {s : ℕ} {W : ℕ → ZMod Q}
    {x : Fin (4 + 4) → ZMod Q} {w : Fin (2 ^ ℓz) → ZMod Q}
    (gate : (stepGate X h8 Z cap pq kind s).elim 1 W = 1)
    (pub : ∀ a, W (stepCell X h8 Z cap pq kind s a) = x a)
    (block : ∀ c, W (slotBlock ℓz base stride kind s c) = w c) :
    slotWit W (stepRead X h8 Z cap pq base stride kind) s = routedWit (4 + 4) x w := by
  funext c
  unfold slotWit slotVal stepRead readAt routedWit
  by_cases zero : c.val = 0
  · rw [dite_eq_left zero, dite_eq_left zero]
    exact gate
  · rw [dite_eq_right zero, dite_eq_right zero]
    by_cases routed : c.val ≤ 4 + 4
    · rw [dite_eq_left routed, dite_eq_left routed]
      exact pub _
    · rw [dite_eq_right routed, dite_eq_right routed]
      exact block c

/-- A slot whose gate, routed cells and block hold zeros reads zeros alone, on the lane with
`pq` queries a kind. -/
theorem slotVal_idleAt {base stride : ℕ} {kind : CircuitKind} {s : ℕ} {W : ℕ → ZMod Q}
    (gate : (stepGate X h8 Z cap pq kind s).elim 1 W = 0)
    (pub : ∀ a, W (stepCell X h8 Z cap pq kind s a) = 0)
    (block : ∀ c, W (slotBlock ℓz base stride kind s c) = 0) (c : Fin (2 ^ ℓz)) :
    slotVal W (stepRead X h8 Z cap pq base stride kind) s c = 0 := by
  unfold slotVal stepRead readAt
  by_cases zero : c.val = 0
  · rw [dite_eq_left zero]
    exact gate
  · rw [dite_eq_right zero]
    by_cases routed : c.val ≤ 4 + 4
    · rw [dite_eq_left routed]
      exact pub _
    · rw [dite_eq_right routed]
      exact block c

section Reads

variable {wVars base pbase : ℕ} {W : ℕ → ZMod Q} {hash : Fin 4 → Fin Q}
  {prev : CircuitKind} {accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64)}
  {side : RState Q}
  {pending : CircuitKind → List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q))}
  {last : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)}
  {cells : CircuitKind → KindCells Z.acc Z.accHeight pq}
  {places : CircuitKind → Fin pq → Fin ν → Bool}

/-- The cell of a pending place's bit. -/
theorem AccReads.liveCell
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind) (j : Fin cap) :
    W (𝐂.live kind j) = if j.val < (pending kind).length then 1 else 0 := by
  rw [reads.cell _ ((closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc
    kind).1 j), reads.live]
  split_ifs
  · exact toZ_one
  · exact toZ_zero

/-- The cell of a pending place's routed input. -/
theorem AccReads.pubCell
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind) (j : Fin cap) (c : Fin (4 + 4)) :
    W (𝐂.pub kind j c) =
      if at_ : j.val < (pending kind).length then (pending kind)[j.val].1 c else 0 := by
  rw [reads.cell _ ((closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc
    kind).2.1 j c), reads.pub]
  split_ifs
  · exact toZ_ofZ _
  · exact toZ_zero

/-- The cell of a kind's bit of the last step. -/
theorem AccReads.lastCell
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind) : W (𝐂.last kind) = if kind = prev then 1 else 0 := by
  rw [reads.cell _ (closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc
    kind).2.2.1, reads.lastBit]
  split_ifs
  · exact toZ_one
  · exact toZ_zero

/-- The cell of the last routed input in a kind's cells. -/
theorem AccReads.lastPubCell
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (kind : CircuitKind) (c : Fin (4 + 4)) :
    W (𝐂.lastPub kind c) = if kind = prev then last.1 c else 0 := by
  rw [reads.cell _ ((closeCells_below (cap := cap) (h := Z.accHeight) (tq := pq) 𝐁 Z.acc
    kind).2.2.2.1 c), reads.lastPub]
  split_ifs
  · exact toZ_ofZ _
  · exact toZ_zero

/-- **The slot of a pending step**: its gate holds `1`, its routed cells hold the step's routed
input, and it reads the step's witness as a slot reads it. -/
theorem AccReads.pendingSlot
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (short : ∀ kind, (pending kind).length ≤ cap) {kind : CircuitKind} {s : ℕ}
    (at_ : s < (pending kind).length) :
    (stepGate X h8 Z cap pq kind s).elim 1 W = 1 ∧
      (∀ a, W (stepCell X h8 Z cap pq kind s a) = (pending kind)[s].1 a) ∧
      slotWit W (stepRead X h8 Z cap pq base 2 kind) s =
        routedWit (4 + 4) (pending kind)[s].1 (pending kind)[s].2 := by
  have place : s < cap := Nat.lt_of_lt_of_le at_ (short kind)
  have gate : (stepGate X h8 Z cap pq kind s).elim 1 W = 1 := by
    change W (if h : s < cap then 𝐂.live kind ⟨s, h⟩ else 𝐂.last kind) = 1
    rw [dite_eq_left place, reads.liveCell Z kind ⟨s, place⟩, ite_eq_left at_]
  have pub : ∀ a, W (stepCell X h8 Z cap pq kind s a) = (pending kind)[s].1 a := by
    intro a
    unfold stepCell
    rw [dite_eq_left place, reads.pubCell Z kind ⟨s, place⟩ a, dite_eq_left at_]
  refine ⟨gate, pub, slotWit_routedAt Z gate pub fun c => ?_⟩
  rw [reads.block kind s (Nat.lt_succ_of_lt place) c]
  unfold stepWitCell
  rw [dite_eq_left (by rwa [List.length_map]), List.getElem_map]

/-- **The slot of the last step**, the place `cap` of the kind that ran last: its gate holds
`1`, its routed cells hold the last routed input, and it reads the last witness as a slot
reads it. -/
theorem AccReads.lastSlot
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (short : ∀ kind, (pending kind).length ≤ cap) :
    (stepGate X h8 Z cap pq prev cap).elim 1 W = 1 ∧
      (∀ a, W (stepCell X h8 Z cap pq prev cap a) = last.1 a) ∧
      slotWit W (stepRead X h8 Z cap pq base 2 prev) cap =
        routedWit (4 + 4) last.1 last.2 := by
  have gate : (stepGate X h8 Z cap pq prev cap).elim 1 W = 1 := by
    change W (if h : cap < cap then 𝐂.live prev ⟨cap, h⟩ else 𝐂.last prev) = 1
    rw [dite_eq_right (lt_irrefl cap), reads.lastCell Z prev, ite_eq_left rfl]
  have pub : ∀ a, W (stepCell X h8 Z cap pq prev cap a) = last.1 a := by
    intro a
    unfold stepCell
    rw [dite_eq_right (lt_irrefl cap), reads.lastPubCell Z prev a, ite_eq_left rfl]
  refine ⟨gate, pub, slotWit_routedAt Z gate pub fun c => ?_⟩
  rw [reads.block prev cap (Nat.lt_succ_self cap) c]
  unfold stepWitCell
  rw [dite_eq_right (by rw [List.length_map]; exact Nat.not_lt.mpr (short prev)),
    ite_eq_left ⟨rfl, rfl⟩]

/-! ## The table decodes to the claim -/

/-- **The running instance on the table's columns is the claim's.** -/
theorem accReads_running {U : (𝐑).types.Running}
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash U.1.schedule.previous U.1.slots
      U.2 pending last cells places) :
    closeRunning G Ms lays words Z S hold cap pq U.1.schedule.depths (tableEnv wVars W) = U := by
  have prev : kindOf (tableEnv wVars W 𝐁.w) = U.1.schedule.previous := by
    rw [reads.bit, kindOf_kindElem]
  have light : laneAccEval r ((laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).forms (𝐁.w + 1))
      (tableEnv wVars W) = U.1.slots.light :=
    (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).eval_forms _ _ _ fun j inside => reads.acc .light j inside
  have refresh : laneAccEval r ((laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).forms
      (𝐁.w + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t)) (tableEnv wVars W) = U.1.slots.refresh :=
    (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).eval_forms _ _ _ fun j inside => reads.acc .refresh j inside
  have side : sideState (𝐂.sideAt (tableEnv wVars W) .light)
      (𝐂.sideAt (tableEnv wVars W) .refresh) = U.2 := by
    rw [show 𝐂.sideAt (tableEnv wVars W) .light = sideVals U.2 .light from
        funext (reads.sides .light),
      show 𝐂.sideAt (tableEnv wVars W) .refresh = sideVals U.2 .refresh from
        funext (reads.sides .refresh)]
    exact sideState_sideVals U.2
  unfold closeRunning
  rw [prev, light, refresh, side]

/-- **The table decodes to the claim's main table**, with each step's witness as its slot
reads it and any paths and symbols. -/
theorem accReads_body {U : (𝐑).types.Running}
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash U.1.schedule.previous U.1.slots
      U.2 pending last cells places)
    (short : ∀ kind, (pending kind).length ≤ cap)
    (paths : ∀ kind, Fin (Ds kind).queries →
      List (Step ((𝐑).steps kind).acc.Digest ((𝐑).steps kind).acc.arity))
    (symbols : ∀ kind, Fin (Ds kind).queries → Fq4 Q r) :
    registerBody G Ms lays words Z S hold cap pq Ds base 2 U.1.schedule.depths
        (tableEnv wVars W) W paths symbols =
      ⟨U, fun kind => (pending kind).map routedStep, routedStep last, paths, symbols⟩ := by
  have steps : registerPending X h8 Z cap pq base 2 (tableEnv wVars W) W =
      fun kind => (pending kind).map routedStep := by
    funext kind
    refine filter_prefix (fun j => 𝐂.liveAt (tableEnv wVars W) kind j)
      (fun j : Fin cap => (𝐂.pubAt (tableEnv wVars W) kind j,
        slotWit W (stepRead X h8 Z cap pq base 2 kind) j.val))
      ((pending kind).map routedStep) (by rw [List.length_map]; exact short kind)
      (fun j => by rw [List.length_map]; exact reads.live kind j) fun j at_ => ?_
    rw [List.length_map] at at_
    rw [List.getElem_map]
    refine Prod.ext (funext fun c => ?_) (reads.pendingSlot Z short at_).2.2
    change toZ (tableEnv wVars W (𝐂.pub kind j c)) = _
    rw [reads.pub, dite_eq_left at_, toZ_ofZ]
    rfl
  have final : registerLast X h8 Z cap pq base 2 (tableEnv wVars W) W = routedStep last := by
    unfold registerLast
    rw [reads.bit, kindOf_kindElem]
    refine Prod.ext (funext fun c => ?_) (reads.lastSlot Z short).2.2
    change toZ (tableEnv wVars W (𝐂.lastPub U.1.schedule.previous c)) = _
    rw [reads.lastPub, ite_eq_left rfl, toZ_ofZ]
    rfl
  unfold registerBody
  rw [accReads_running G Ms lays words Z S hold reads, steps, final]
  rfl

/-- **Each slot holds a satisfied step or zeros** on a table that holds the parts of a claim
whose uncertified steps satisfy their kinds' systems. -/
theorem accReads_slots
    (reads : AccReads X h8 Z cap pq wVars base pbase W hash prev accs side pending last cells
      places) (short : ∀ kind, (pending kind).length ≤ cap)
    (sat : ∀ kind, ∀ e ∈ pending kind ++ (if kind = prev then [last] else []),
      ((𝐗).cs kind).toSystem.Sat e.1 e.2)
    (kind : CircuitKind) (s : ℕ) (real : s < cap + 1) :
    ((stepGate X h8 Z cap pq kind s).elim 1 W = 1 ∧
        ((𝐗).cs kind).toSystem.Sat (fun a => W (stepCell X h8 Z cap pq kind s a))
          (slotWit W (stepRead X h8 Z cap pq base 2 kind) s)) ∨
      ∀ c, slotVal W (stepRead X h8 Z cap pq base 2 kind) s c = 0 := by
  have within : s ≤ cap := Nat.lt_succ_iff.mp real
  by_cases at_ : s < (pending kind).length
  · obtain ⟨gate, pub, wit⟩ := reads.pendingSlot Z short at_
    refine Or.inl ⟨gate, ?_⟩
    exact (congrArg₂ (fun x w => ((𝐗).cs kind).toSystem.Sat x w) (funext pub) wit).mpr
      ((sat_routedWit ((𝐗).cs kind) _ _).mpr
        (sat kind _ (List.mem_append_left _ (List.getElem_mem at_))))
  · by_cases final : s = cap ∧ kind = prev
    · obtain ⟨rfl, rfl⟩ := final
      obtain ⟨gate, pub, wit⟩ := reads.lastSlot Z short
      refine Or.inl ⟨gate, ?_⟩
      refine (congrArg₂ (fun x w => ((𝐗).cs kind).toSystem.Sat x w) (funext pub) wit).mpr
        ((sat_routedWit ((𝐗).cs kind) _ _).mpr (sat kind _ (List.mem_append_right _ ?_)))
      rw [ite_eq_left rfl]
      exact List.mem_singleton.mpr rfl
    · have blocks : ∀ c, W (slotBlock ℓz base 2 kind s c) = 0 := fun c => by
        rw [reads.block kind s real c]
        unfold stepWitCell
        rw [dite_eq_right (by rwa [List.length_map]), ite_eq_right final]
      by_cases place : s < cap
      · refine Or.inr (slotVal_idleAt Z ?_ (fun a => ?_) blocks)
        · change W (if h : s < cap then 𝐂.live kind ⟨s, h⟩ else 𝐂.last kind) = 0
          rw [dite_eq_left place, reads.liveCell Z kind ⟨s, place⟩, ite_eq_right at_]
        · unfold stepCell
          rw [dite_eq_left place, reads.pubCell Z kind ⟨s, place⟩ a, dite_eq_right at_]
      · have other : ¬ kind = prev := fun same => final ⟨Nat.le_antisymm within
          (Nat.not_lt.mp place), same⟩
        refine Or.inr (slotVal_idleAt Z ?_ (fun a => ?_) blocks)
        · change W (if h : s < cap then 𝐂.live kind ⟨s, h⟩ else 𝐂.last kind) = 0
          rw [dite_eq_right place, reads.lastCell Z kind, ite_eq_right other]
        · unfold stepCell
          rw [dite_eq_right place, reads.lastPubCell Z kind a, ite_eq_right other]

end Reads

end ProtogaLattice.Exec.Circuit.TwoSlotStep
