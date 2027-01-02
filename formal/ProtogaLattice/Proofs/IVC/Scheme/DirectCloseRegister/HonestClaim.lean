import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.HonestCells
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepComplete

/-!
# The honest prover of the register: an accepted clear claim clears the register

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.

`registerSetup_clears` takes a table whose closing-lane input cells open and whose slots hold
satisfied steps or zeros. Here the table `honestTable` of a clear claim with no hash
accumulator is shown to be such a table when the clear final verifier accepts the claim, and to
decode to the claim with each step's witness as its slot reads it (`routedClaim`).

* `HonestReads`: **what a table holds of a claim's parts**, cell by cell.
* `slotBlock_hosted`, `honestTable_reads`: a table that agrees with `honestTable` on the
  closing lane's input columns and on the `cap + 1` slots from `base` has `HonestReads`.
* `honest_running`, `honest_body`: **the table decodes to the claim's main table.**
* `honest_opens`, `honest_lightOnly`, `honest_slots`: **the hypotheses of `register_clears`.**
* `routedClaim`, `routedClaim_accepts`: a claim with each witness as its slot reads it, which
  the clear final verifier accepts when it accepts the claim.
* `routedClaim_eq`: a claim whose witnesses are as their slots read them is its routed claim.
* `ClaimFits`: what a register asks of a claim: at most `cap` pending steps a kind, and in the
  register of the light kind alone a last step of the light kind and no pending step of the
  refresh kind.
* `registerSetup_honest_table`: **the honest table clears the batch** at each draw, and every
  table that agrees with it on the closing lane's input columns and on the hosted slots has
  the same clear claim.
* `registerSetup_honest_clears`: **the honest main message clears the batch** at each draw.
* `registerSetup_complete`: **completeness.** The game of `registerSetup` accepts, with
  probability 1, a claim with no hash accumulator that the clear final verifier accepts and
  that fits the register, on a transcript whose clear claim is `routedClaim` of it.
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

/-- **Places that hold a list on their first places hold that list**: with the bit `1` and the
list's member on each of the first places, and the bit `0` after, the values of the places
with the bit `1` are the list. -/
theorem filter_prefix {α : Type} {cap : ℕ} (live : Fin cap → Fin Q) (val : Fin cap → α)
    (l : List α) (short : l.length ≤ cap)
    (lives : ∀ j : Fin cap, live j = if j.val < l.length then 1 else 0)
    (vals : ∀ j : Fin cap, ∀ at_ : j.val < l.length, val j = l[j.val]) :
    ((List.ofFn fun j => (live j, val j)).filter fun place => place.1 = 1).map (·.2) = l := by
  have split : (List.ofFn fun j => (live j, val j)) =
      l.map (fun x => ((1 : Fin Q), x)) ++
        (List.ofFn fun j : Fin (cap - l.length) =>
          ((0 : Fin Q), val ⟨l.length + j.val, by omega⟩)) := by
    refine List.ext_getElem (by simp; omega) fun i h₁ h₂ => ?_
    rw [List.length_ofFn] at h₁
    rw [List.getElem_ofFn]
    by_cases hi : i < l.length
    · rw [List.getElem_append_left (by rwa [List.length_map]), List.getElem_map,
        lives ⟨i, h₁⟩, vals ⟨i, h₁⟩ hi, ite_eq_left hi]
    · rw [List.getElem_append_right (by rw [List.length_map]; omega), List.getElem_ofFn,
        lives ⟨i, h₁⟩, ite_eq_right hi]
      simp only [List.length_map]
      congr 3
      omega
  rw [split, List.filter_append, List.map_append,
    List.filter_eq_self.mpr (by
      intro place member
      obtain ⟨x, -, rfl⟩ := List.mem_map.mp member
      exact decide_eq_true rfl),
    List.filter_eq_nil_iff.mpr (by
      intro place member
      obtain ⟨j, rfl⟩ := List.mem_ofFn.mp member
      rw [decide_eq_true_eq]
      exact fun e => one_ne_zero_Q e.symm),
    List.map_nil, List.append_nil, List.map_map]
  exact List.map_id _

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  {X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t} {h8 : 4 + 4 < 2 ^ ℓz}
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)
  {cap : ℕ} {Ds : CircuitKind → SpotDecider (ZMod Q) 4}

local notation "𝐑" => rVariant X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words Z S hold
local notation "𝐗" => rStepIVC X h8 G (rConsts X (CompiledStep.accLen Z)) Ms lays words
local notation "𝐄" => Fq2 Q r
local notation "𝐓" => rConsts X (CompiledStep.accLen Z)
local notation "𝐁" => stepShape X h8
local notation "𝐂" => closeCells (stepShape X h8) Z.acc cap Z.accHeight 0 0
local notation "𝐖" => closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight 0

/-! ## What a table holds of a claim's parts -/

variable (X h8 cap) in
/-- **What a table of `2^wVars` cells holds of a claim's parts**: the hash, the bit of the kind
`prev` that ran last, both running accumulators `accs` on their coordinates, the side state
`side`, each kind's pending steps `pending` on its first places and zeros after, the last step
`last` in the place `cap` of the kind that ran last, and each step's witness on its slot's
block, for the `cap + 1` slots that the register hosts. -/
structure HonestReads (wVars base : ℕ) (both : Bool) (W : ℕ → ZMod Q) (hash : Fin 4 → Fin Q)
    (prev : CircuitKind) (accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64))
    (side : RState Q)
    (pending : CircuitKind → List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)))
    (last : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)) : Prop where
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
  block : ∀ kind, both = true ∨ kind = .light → ∀ s, s ≤ cap → ∀ c,
    W (slotBlock ℓz base (registerStride both) kind s c) =
      stepWitCell cap prev (fun kind => (pending kind).map Prod.snd) last.2 kind s c

/-- The side states' columns end within the lane's input columns. -/
theorem closeSideBase_lt (r κ ℓ₀ ℓ₁ ℓ₂ t : ℕ) (T : SpongeTree (ZMod Q) 4) (hw cap h tq : ℕ) :
    closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 ≤ closeInputWidth r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq ∧
      hw + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t =
        closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw := by
  unfold closeInputWidth closeLastBase closeSideBase
  omega

/-- **A hosted slot's block is inside the `cap + 1` slots from `base`.** -/
theorem slotBlock_hosted (ℓz base : ℕ) {both : Bool} {kind : CircuitKind}
    (slots : both = true ∨ kind = .light) {cap s : ℕ} (hosted : s ≤ cap) (c : Fin (2 ^ ℓz)) :
    base ≤ slotBlock ℓz base (registerStride both) kind s c ∧
      slotBlock ℓz base (registerStride both) kind s c <
        base + registerStride both * (cap + 1) * 2 ^ ℓz := by
  have column := c.isLt
  have positive : 0 < registerStride both := by cases both <;> decide
  have paired : kind = .refresh → registerStride both = 2 := fun refresh => by
    rcases slots with rfl | light
    · rfl
    · rw [light] at refresh
      cases refresh
  have next : registerStride both * s * 2 ^ ℓz + registerStride both * 2 ^ ℓz ≤
      registerStride both * (cap + 1) * 2 ^ ℓz := by
    rw [← Nat.add_mul, ← Nat.mul_succ]
    exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Nat.succ_le_succ hosted))
  have one : 2 ^ ℓz ≤ registerStride both * 2 ^ ℓz := Nat.le_mul_of_pos_left _ positive
  unfold slotBlock
  cases kind
  · simp only [Nat.add_zero]
    omega
  · simp only [paired rfl, Nat.add_mul] at next ⊢
    omega

/-- **A table that agrees with `honestTable` on the closing lane's input columns and on the
`cap + 1` slots from `base` holds the claim's parts.** -/
theorem honestTable_reads {wVars base : ℕ} {both : Bool} {W : ℕ → ZMod Q}
    (hash : Fin 4 → Fin Q) (prev : CircuitKind)
    (accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64)) (side : RState Q)
    (pending : CircuitKind → List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)))
    (last : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q))
    (inputs : 𝐖 ≤ base) (fits : base ≤ 2 ^ wVars)
    (agrees : ∀ x, x < 𝐖 ∨ base ≤ x ∧ x < base + registerStride both * (cap + 1) * 2 ^ ℓz →
      W x = honestTable both cap base
      (honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 𝐁.w cap Z.accHeight 0 hash prev accs side
        (fun kind => (pending kind).map Prod.fst) last.1)
      prev (fun kind => (pending kind).map Prod.snd) last.2 x) :
    HonestReads X h8 Z cap wVars base both W hash prev accs side pending last := by
  have wide : 4 ≤ 𝐁.w := le_rfl
  have env : ∀ c < 𝐖, tableEnv wVars W c =
      honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 𝐁.w cap Z.accHeight 0 hash prev accs side
        (fun kind => (pending kind).map Prod.fst) last.1 c := by
    intro c input
    unfold tableEnv
    rw [ite_eq_left (by omega), agrees c (Or.inl input),
      honestTable_low _ _ _ _ _ _ (by omega), ofZ_toZ]
  have below := fun kind =>
    closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc kind
  have sides : closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + 26 ≤ 𝐖 ∧
      4 + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t =
        closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 := closeSideBase_lt r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 4 cap Z.accHeight 0
  refine ⟨fun j => (env _ ((below .light).2.2.2.2 j)).trans (honestEnv_hash j),
    (env _ (below .refresh).2.2.1).trans (honestEnv_bit wide), fun kind j inside => ?_,
    fun kind j => ?_, fun kind j => ?_, fun kind j c => ?_, fun kind => ?_, fun kind c => ?_,
    fun c input => ?_, fun kind slots s hosted c => ?_⟩
  · refine (env _ ?_).trans (honestEnv_acc wide kind inside)
    change 4 + 1 + _ + j < 𝐖
    cases kind <;> dsimp only <;> omega
  · refine (env _ ?_).trans (honestEnv_side wide kind j)
    have place := j.isLt
    change closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t 4 + _ + j.val < 𝐖
    cases kind <;> dsimp only <;> omega
  · refine ((env _ ((below kind).1 j)).trans (honestEnv_live wide kind j)).trans ?_
    rw [List.length_map]
  · refine ((env _ ((below kind).2.1 j c)).trans (honestEnv_pub wide kind j c)).trans ?_
    simp only [List.length_map, List.getElem_map]
  · cases kind
    · refine ((env _ (below .light).2.2.1).trans (honestEnv_last)).trans ?_
      exact if_congr eq_comm rfl rfl
    · refine ((env _ (below .refresh).2.2.1).trans (honestEnv_bit wide)).trans ?_
      cases prev
      · exact kindElem_light.trans (ite_eq_right (by simp)).symm
      · exact kindElem_refresh.trans (ite_eq_left rfl).symm
  · refine ((env _ ((below kind).2.2.2.1 c)).trans (honestEnv_lastPub wide kind c)).trans ?_
    exact if_congr eq_comm rfl rfl
  · rw [env c input, agrees c (Or.inl input), honestTable_low _ _ _ _ _ _ (by omega)]
  · exact (agrees _ (Or.inr (slotBlock_hosted ℓz base slots hosted c))).trans
      (honestTable_block both cap base _ prev _ last.2 kind slots s c)

/-! ## What a slot reads -/

/-- A slot whose gate holds `1`, whose routed cells hold `x` and whose block holds `w` reads
the witness `routedWit x w`. -/
theorem slotWit_routed {base stride : ℕ} {kind : CircuitKind} {s : ℕ} {W : ℕ → ZMod Q}
    {x : Fin (4 + 4) → ZMod Q} {w : Fin (2 ^ ℓz) → ZMod Q}
    (gate : (stepGate X h8 Z cap 0 kind s).elim 1 W = 1)
    (pub : ∀ a, W (stepCell X h8 Z cap 0 kind s a) = x a)
    (block : ∀ c, W (slotBlock ℓz base stride kind s c) = w c) :
    slotWit W (stepRead X h8 Z cap 0 base stride kind) s = routedWit (4 + 4) x w := by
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

/-- A slot whose gate, routed cells and block hold zeros reads zeros alone. -/
theorem slotVal_idle {base stride : ℕ} {kind : CircuitKind} {s : ℕ} {W : ℕ → ZMod Q}
    (gate : (stepGate X h8 Z cap 0 kind s).elim 1 W = 0)
    (pub : ∀ a, W (stepCell X h8 Z cap 0 kind s a) = 0)
    (block : ∀ c, W (slotBlock ℓz base stride kind s c) = 0) (c : Fin (2 ^ ℓz)) :
    slotVal W (stepRead X h8 Z cap 0 base stride kind) s c = 0 := by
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

variable {wVars base : ℕ} {both : Bool} {W : ℕ → ZMod Q} {hash : Fin 4 → Fin Q}
  {prev : CircuitKind} {accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64)}
  {side : RState Q}
  {pending : CircuitKind → List ((Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q))}
  {last : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q)}

/-- The cell of a pending place's bit. -/
theorem HonestReads.liveCell
    (reads : HonestReads X h8 Z cap wVars base both W hash prev accs side pending last)
    (kind : CircuitKind) (j : Fin cap) :
    W (𝐂.live kind j) = if j.val < (pending kind).length then 1 else 0 := by
  rw [reads.cell _ ((closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc
    kind).1 j), reads.live]
  split_ifs
  · exact toZ_one
  · exact toZ_zero

/-- The cell of a pending place's routed input. -/
theorem HonestReads.pubCell
    (reads : HonestReads X h8 Z cap wVars base both W hash prev accs side pending last)
    (kind : CircuitKind) (j : Fin cap) (c : Fin (4 + 4)) :
    W (𝐂.pub kind j c) =
      if at_ : j.val < (pending kind).length then (pending kind)[j.val].1 c else 0 := by
  rw [reads.cell _ ((closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc
    kind).2.1 j c), reads.pub]
  split_ifs
  · exact toZ_ofZ _
  · exact toZ_zero

/-- The cell of a kind's bit of the last step. -/
theorem HonestReads.lastCell
    (reads : HonestReads X h8 Z cap wVars base both W hash prev accs side pending last)
    (kind : CircuitKind) : W (𝐂.last kind) = if kind = prev then 1 else 0 := by
  rw [reads.cell _ (closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc
    kind).2.2.1, reads.lastBit]
  split_ifs
  · exact toZ_one
  · exact toZ_zero

/-- The cell of the last routed input in a kind's cells. -/
theorem HonestReads.lastPubCell
    (reads : HonestReads X h8 Z cap wVars base both W hash prev accs side pending last)
    (kind : CircuitKind) (c : Fin (4 + 4)) :
    W (𝐂.lastPub kind c) = if kind = prev then last.1 c else 0 := by
  rw [reads.cell _ ((closeCells_below (cap := cap) (h := Z.accHeight) (tq := 0) 𝐁 Z.acc
    kind).2.2.2.1 c), reads.lastPub]
  split_ifs
  · exact toZ_ofZ _
  · exact toZ_zero

/-- **The slot of a pending step**: its gate holds `1`, its routed cells hold the step's routed
input, and it reads the step's witness as a slot reads it. -/
theorem HonestReads.pendingSlot
    (reads : HonestReads X h8 Z cap wVars base both W hash prev accs side pending last)
    (short : ∀ kind, (pending kind).length ≤ cap) {kind : CircuitKind}
    (slots : both = true ∨ kind = .light) {s : ℕ} (at_ : s < (pending kind).length) :
    (stepGate X h8 Z cap 0 kind s).elim 1 W = 1 ∧
      (∀ a, W (stepCell X h8 Z cap 0 kind s a) = (pending kind)[s].1 a) ∧
      slotWit W (stepRead X h8 Z cap 0 base (registerStride both) kind) s =
        routedWit (4 + 4) (pending kind)[s].1 (pending kind)[s].2 := by
  have place : s < cap := Nat.lt_of_lt_of_le at_ (short kind)
  have gate : (stepGate X h8 Z cap 0 kind s).elim 1 W = 1 := by
    change W (if h : s < cap then 𝐂.live kind ⟨s, h⟩ else 𝐂.last kind) = 1
    rw [dite_eq_left place, reads.liveCell Z kind ⟨s, place⟩, ite_eq_left at_]
  have pub : ∀ a, W (stepCell X h8 Z cap 0 kind s a) = (pending kind)[s].1 a := by
    intro a
    unfold stepCell
    rw [dite_eq_left place, reads.pubCell Z kind ⟨s, place⟩ a, dite_eq_left at_]
  refine ⟨gate, pub, slotWit_routed Z gate pub fun c => ?_⟩
  rw [reads.block kind slots s place.le c]
  unfold stepWitCell
  rw [dite_eq_left (by rwa [List.length_map]), List.getElem_map]

/-- **The slot of the last step**, the place `cap` of the kind that ran last: its gate holds
`1`, its routed cells hold the last routed input, and it reads the last witness as a slot
reads it. -/
theorem HonestReads.lastSlot
    (reads : HonestReads X h8 Z cap wVars base both W hash prev accs side pending last)
    (short : ∀ kind, (pending kind).length ≤ cap) (slots : both = true ∨ prev = .light) :
    (stepGate X h8 Z cap 0 prev cap).elim 1 W = 1 ∧
      (∀ a, W (stepCell X h8 Z cap 0 prev cap a) = last.1 a) ∧
      slotWit W (stepRead X h8 Z cap 0 base (registerStride both) prev) cap =
        routedWit (4 + 4) last.1 last.2 := by
  have gate : (stepGate X h8 Z cap 0 prev cap).elim 1 W = 1 := by
    change W (if h : cap < cap then 𝐂.live prev ⟨cap, h⟩ else 𝐂.last prev) = 1
    rw [dite_eq_right (lt_irrefl cap), reads.lastCell Z prev, ite_eq_left rfl]
  have pub : ∀ a, W (stepCell X h8 Z cap 0 prev cap a) = last.1 a := by
    intro a
    unfold stepCell
    rw [dite_eq_right (lt_irrefl cap), reads.lastPubCell Z prev a, ite_eq_left rfl]
  refine ⟨gate, pub, slotWit_routed Z gate pub fun c => ?_⟩
  rw [reads.block prev slots cap le_rfl c]
  unfold stepWitCell
  rw [dite_eq_right (by rw [List.length_map]; exact Nat.not_lt.mpr (short prev)),
    ite_eq_left ⟨rfl, rfl⟩]

/-! ## The table decodes to the claim -/

/-- **The running instance on the table's columns is the claim's.** -/
theorem honest_running {U : (𝐑).types.Running}
    (reads : HonestReads X h8 Z cap wVars base both W hash U.1.schedule.previous U.1.slots
      U.2 pending last) :
    closeRunning G Ms lays words Z S hold cap 0 U.1.schedule.depths (tableEnv wVars W) = U := by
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
reads it. A kind with no slot has no pending step, and the kind that ran last has slots. -/
theorem honest_body {U : (𝐑).types.Running}
    (reads : HonestReads X h8 Z cap wVars base both W hash U.1.schedule.previous U.1.slots
      U.2 pending last)
    (short : ∀ kind, (pending kind).length ≤ cap)
    (slots : ∀ kind, both = true ∨ kind = .light ∨ pending kind = [])
    (ran : both = true ∨ U.1.schedule.previous = .light)
    (paths : ∀ kind, Fin (Ds kind).queries →
      List (Step ((𝐑).steps kind).acc.Digest ((𝐑).steps kind).acc.arity))
    (symbols : ∀ kind, Fin (Ds kind).queries → Fq4 Q r) :
    registerBody G Ms lays words Z S hold cap 0 Ds base (registerStride both)
        U.1.schedule.depths (tableEnv wVars W) W paths symbols =
      ⟨U, fun kind => (pending kind).map routedStep, routedStep last, paths, symbols⟩ := by
  have steps : registerPending X h8 Z cap 0 base (registerStride both) (tableEnv wVars W) W =
      fun kind => (pending kind).map routedStep := by
    funext kind
    refine filter_prefix (fun j => 𝐂.liveAt (tableEnv wVars W) kind j)
      (fun j : Fin cap => (𝐂.pubAt (tableEnv wVars W) kind j,
        slotWit W (stepRead X h8 Z cap 0 base (registerStride both) kind) j.val))
      ((pending kind).map routedStep) (by rw [List.length_map]; exact short kind)
      (fun j => by rw [List.length_map]; exact reads.live kind j) fun j at_ => ?_
    rw [List.length_map] at at_
    have has : both = true ∨ kind = .light := by
      rcases slots kind with h | h | h
      · exact Or.inl h
      · exact Or.inr h
      · rw [h] at at_
        exact absurd at_ (Nat.not_lt_zero _)
    rw [List.getElem_map]
    refine Prod.ext (funext fun c => ?_) (reads.pendingSlot Z short has at_).2.2
    change toZ (tableEnv wVars W (𝐂.pub kind j c)) = _
    rw [reads.pub, dite_eq_left at_, toZ_ofZ]
    rfl
  have final : registerLast X h8 Z cap 0 base (registerStride both) (tableEnv wVars W) W =
      routedStep last := by
    unfold registerLast
    rw [reads.bit, kindOf_kindElem]
    refine Prod.ext (funext fun c => ?_) (reads.lastSlot Z short ran).2.2
    change toZ (tableEnv wVars W (𝐂.lastPub U.1.schedule.previous c)) = _
    rw [reads.lastPub, ite_eq_left rfl, toZ_ofZ]
    rfl
  unfold registerBody
  rw [honest_running G Ms lays words Z S hold reads, steps, final]
  rfl

/-! ## The hypotheses of `register_clears` -/

/-- **The closing lane's input cells open** on a table that holds the parts of a claim whose
last routed input carries the state hash, whose pending routed inputs open the pending digests
and whose side state has no accumulator digest. -/
theorem honest_opens {n : ℕ} {z0 zn : (𝐑).types.State} {U : (𝐑).types.Running}
    (reads : HonestReads X h8 Z cap wVars base both W
      ((𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn, U⟩) U.1.schedule.previous U.1.slots U.2
      pending last)
    (short : ∀ kind, (pending kind).length ≤ cap)
    (out : (𝐑).state.outOf last.1 = (𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn, U⟩)
    (opened : ∀ kind,
      chainDigest (𝐑).pendHash ((pending kind).map Prod.fst) = U.2.pend.get kind)
    (absent : ∀ kind, U.2.hacc.get kind = none)
    (places : CircuitKind → Fin 0 → Fin ν → Bool) :
    CloseCellsOpen G Ms lays words Z S hold cap 0
      ⟨n, z0, zn, U.1.schedule.depths, fun _ => none, places⟩ (tableEnv wVars W) := by
  have running := honest_running G Ms lays words Z S hold reads
  have sides : ∀ kind, 𝐂.sideAt (tableEnv wVars W) kind = sideVals U.2 kind :=
    fun kind => funext (reads.sides kind)
  have pendings : ∀ kind,
      𝐂.pendingAt (tableEnv wVars W) kind = (pending kind).map Prod.fst := fun kind =>
    𝐂.pendingAt_prefix (tableEnv wVars W) kind _ (by rw [List.length_map]; exact short kind)
      (fun j => by rw [List.length_map]; exact reads.live kind j) fun j at_ => by
        rw [List.length_map] at at_
        rw [List.getElem_map]
        funext c
        change toZ (tableEnv wVars W (𝐂.pub kind j c)) = _
        rw [reads.pub, dite_eq_left at_, toZ_ofZ]
  refine ⟨⟨?_, ?_, ?_, ?_⟩, fun kind => ⟨⟨fun j => ?_, ?_⟩, fun digest held => ?_, fun _ => ?_,
    fun k => k.elim0⟩, ?_, fun kind j => ?_⟩
  · rw [sides]
    exact sideWf_sideVals U.2 .light
  · rw [sides]
    exact sideWf_sideVals U.2 .refresh
  · rw [reads.bit]
    exact kindElem_bit _
  · change (𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn,
      closeRunning G Ms lays words Z S hold cap 0 U.1.schedule.depths (tableEnv wVars W)⟩ = _
    rw [running]
    exact (funext reads.hashed).symm
  · change tableEnv wVars W (𝐂.live kind j) = 0 ∨ tableEnv wVars W (𝐂.live kind j) = 1
    rw [reads.live]
    split_ifs
    · exact Or.inr rfl
    · exact Or.inl rfl
  · rw [pendings, sides, sidePend_sideVals]
    exact opened kind
  · rw [sides] at held
    have none : haccVal (sideVals U.2 kind) = none :=
      ite_eq_left (sideFlag_sideVals_none (absent kind))
    exact absurd (none.symm.trans held) (by simp)
  · rw [sides]
    exact sideFlag_sideVals_none (absent kind)
  · rw [reads.lastBit, reads.bit]
    cases U.1.schedule.previous
    · rw [ite_eq_left rfl, kindElem_light, add_zero]
    · rw [ite_eq_right (by simp), kindElem_refresh, zero_add]
  · by_cases same : kind = U.1.schedule.previous
    · refine Or.inr ?_
      change tableEnv wVars W (𝐂.lastPub kind (Fin.natAdd 4 j)) = tableEnv wVars W (𝐂.hash j)
      rw [reads.lastPub, ite_eq_left same, reads.hashed]
      exact congrFun out j
    · exact Or.inl ((reads.lastBit kind).trans (ite_eq_right same))

/-- **The rows of the register of the light kind alone hold** on a table that holds the parts
of a claim whose last step is of the light kind and that has no pending step of the refresh
kind. -/
theorem honest_lightOnly
    (reads : HonestReads X h8 Z cap wVars base both W hash prev accs side pending last)
    (light : prev = .light) (none : pending .refresh = []) :
    RowsHold (tableEnv wVars W) (lightOnlyRows X h8 Z cap) := by
  intro row member
  rcases List.mem_cons.mp member with rfl | later
  · refine zeroRow_holds_iff.mpr (reads.bit.trans ?_)
    rw [light]
    exact kindElem_light
  · obtain ⟨j, rfl⟩ := List.mem_ofFn.mp later
    refine zeroRow_holds_iff.mpr ((reads.live .refresh j).trans (ite_eq_right ?_))
    rw [none]
    exact Nat.not_lt_zero _

/-- **Each slot holds a satisfied step or zeros** on a table that holds the parts of a claim
whose uncertified steps satisfy their kinds' systems. -/
theorem honest_slots
    (reads : HonestReads X h8 Z cap wVars base both W hash prev accs side pending last)
    (short : ∀ kind, (pending kind).length ≤ cap)
    (sat : ∀ kind, ∀ e ∈ pending kind ++ (if kind = prev then [last] else []),
      ((𝐗).cs kind).toSystem.Sat e.1 e.2)
    (kind : CircuitKind) (s : ℕ) (real : s < registerCount cap both kind) :
    ((stepGate X h8 Z cap 0 kind s).elim 1 W = 1 ∧
        ((𝐗).cs kind).toSystem.Sat (fun a => W (stepCell X h8 Z cap 0 kind s a))
          (slotWit W (stepRead X h8 Z cap 0 base (registerStride both) kind) s)) ∨
      ∀ c, slotVal W (stepRead X h8 Z cap 0 base (registerStride both) kind) s c = 0 := by
  have slots : both = true ∨ kind = .light := by
    cases kind
    · exact Or.inr rfl
    · cases both
      · exact absurd real (Nat.not_lt_zero _)
      · exact Or.inl rfl
  have within : s ≤ cap := by
    cases kind
    · exact Nat.lt_succ_iff.mp real
    · cases both
      · exact absurd real (Nat.not_lt_zero _)
      · exact Nat.lt_succ_iff.mp real
  by_cases at_ : s < (pending kind).length
  · obtain ⟨gate, pub, wit⟩ := reads.pendingSlot Z short slots at_
    refine Or.inl ⟨gate, ?_⟩
    exact (congrArg₂ (fun x w => ((𝐗).cs kind).toSystem.Sat x w) (funext pub) wit).mpr
      ((sat_routedWit ((𝐗).cs kind) _ _).mpr
        (sat kind _ (List.mem_append_left _ (List.getElem_mem at_))))
  · by_cases final : s = cap ∧ kind = prev
    · obtain ⟨rfl, rfl⟩ := final
      obtain ⟨gate, pub, wit⟩ := reads.lastSlot Z short slots
      refine Or.inl ⟨gate, ?_⟩
      refine (congrArg₂ (fun x w => ((𝐗).cs kind).toSystem.Sat x w) (funext pub) wit).mpr
        ((sat_routedWit ((𝐗).cs kind) _ _).mpr (sat kind _ (List.mem_append_right _ ?_)))
      rw [ite_eq_left rfl]
      exact List.mem_singleton.mpr rfl
    · have blocks : ∀ c, W (slotBlock ℓz base (registerStride both) kind s c) = 0 := fun c => by
        rw [reads.block kind slots s within c]
        unfold stepWitCell
        rw [dite_eq_right (by rwa [List.length_map]), ite_eq_right final]
      by_cases place : s < cap
      · refine Or.inr (slotVal_idle Z ?_ (fun a => ?_) blocks)
        · change W (if h : s < cap then 𝐂.live kind ⟨s, h⟩ else 𝐂.last kind) = 0
          rw [dite_eq_left place, reads.liveCell Z kind ⟨s, place⟩, ite_eq_right at_]
        · unfold stepCell
          rw [dite_eq_left place, reads.pubCell Z kind ⟨s, place⟩ a, dite_eq_right at_]
      · have other : ¬ kind = prev := fun same => final ⟨Nat.le_antisymm within
          (Nat.not_lt.mp place), same⟩
        refine Or.inr (slotVal_idle Z ?_ (fun a => ?_) blocks)
        · change W (if h : s < cap then 𝐂.live kind ⟨s, h⟩ else 𝐂.last kind) = 0
          rw [dite_eq_right place, reads.lastCell Z kind, ite_eq_right other]
        · unfold stepCell
          rw [dite_eq_right place, reads.lastPubCell Z kind a, ite_eq_right other]

end Reads

/-! ## The claim with each witness as its slot reads it -/

/-- **A claim with each step's witness as its slot reads it**: `1` at the constant column and
the step's public input at the public columns. A step circuit's system reads neither of a
witness, so nothing that the clear final verifier checks changes (`routedClaim_accepts`). -/
def routedClaim (claim : (𝐑).DirectCloseClaim Ds) : (𝐑).DirectCloseClaim Ds :=
  ⟨claim.steps, claim.z0, claim.zn, claim.proof.map fun p =>
    ⟨p.running, ⟨fun kind => (p.close.pending kind).map routedStep, routedStep p.close.last,
      p.close.acc⟩⟩⟩

/-- **The clear final verifier accepts the claim with each witness as its slot reads it** when
it accepts the claim. -/
theorem routedClaim_accepts (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem) {rt : ℕ}
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4) (claim : (𝐑).DirectCloseClaim Ds)
    (accepts : (𝐑).DirectCloseAccepts Ds O claim) :
    (𝐑).DirectCloseAccepts Ds O (routedClaim G Ms lays words Z S hold claim) := by
  rw [directCloseAccepts_iff] at accepts ⊢
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | p
  · exact accepts
  · obtain ⟨⟨below, positive, out, top, opens, sat⟩, rest⟩ := accepts
    obtain ⟨spot, short⟩ := rest p rfl
    refine ⟨⟨below, positive, out, top, ⟨fun kind => ?_, opens.acc⟩, fun kind e member => ?_⟩,
      fun p' held => ?_⟩
    · refine Eq.trans (congrArg (chainDigest (𝐑).pendHash) ?_) (opens.pending kind)
      exact (List.map_map (f := routedStep) (g := Prod.fst) (l := p.close.pending kind)).trans
        (List.map_congr_left fun _ _ => rfl)
    · have routed : ∀ e₀ : (Fin (4 + 4) → ZMod Q) × (Fin (2 ^ ℓz) → ZMod Q),
          (S kind).Sat e₀.1 e₀.2 → (S kind).Sat (routedStep e₀).1 (routedStep e₀).2 := by
        intro e₀ holds
        rw [hS] at holds ⊢
        exact (sat_routedWit ((𝐗).cs kind) _ _).mpr holds
      rcases List.mem_append.mp member with pending | last
      · obtain ⟨e₀, inside, rfl⟩ := List.mem_map.mp pending
        exact routed e₀ (sat kind e₀ (List.mem_append_left _ inside))
      · have last' : e ∈ (if kind = p.running.1.schedule.previous then
            [routedStep p.close.last] else []) := last
        split_ifs at last' with same
        · obtain rfl := List.mem_singleton.mp last'
          refine routed _ (sat kind _ (List.mem_append_right _ ?_))
          change p.close.last ∈ (if kind = p.running.1.schedule.previous then
            [p.close.last] else [])
          rw [ite_eq_left same]
          exact List.mem_singleton.mpr rfl
        · exact absurd last' List.not_mem_nil
    · obtain rfl := Option.some.inj held
      exact ⟨spot, fun kind => by
        change ((p.close.pending kind).map routedStep).length ≤ _
        rw [List.length_map]
        exact short kind⟩

/-! ## Completeness -/

/-- **A claim whose witnesses are as their slots read them is its own routed claim.** -/
theorem routedClaim_eq (claim : (𝐑).DirectCloseClaim Ds)
    (fixed : ∀ p, claim.proof = some p →
      (∀ kind, (p.close.pending kind).map routedStep = p.close.pending kind) ∧
        routedStep p.close.last = p.close.last) :
    routedClaim G Ms lays words Z S hold claim = claim := by
  obtain ⟨n, z0, zn, proof⟩ := claim
  rcases proof with _ | ⟨U, ⟨pending, last, acc⟩⟩
  · rfl
  · obtain ⟨same, lastSame⟩ := fixed _ rfl
    change (⟨n, z0, zn, some ⟨U, ⟨fun kind => (pending kind).map routedStep, routedStep last,
      acc⟩⟩⟩ : (𝐑).DirectCloseClaim Ds) = _
    rw [funext same, lastSame]

variable [DecidableEq (Fq4 Q r)]

/-- **What a register asks of a claim with a final proof**: no hash accumulator, at most `cap`
pending steps a kind, and in the register of the light kind alone a last step of the light
kind and no pending step of the refresh kind. -/
def ClaimFits (cap : ℕ) (both : Bool) (claim : (𝐑).DirectCloseClaim Ds) : Prop :=
  ∀ p, claim.proof = some p →
    (∀ kind, p.close.acc kind = none) ∧ (∀ kind, (p.close.pending kind).length ≤ cap) ∧
      (both = false →
        p.running.1.schedule.previous = .light ∧ p.close.pending .refresh = [])

variable {hT : 0 < Z.acc.arity} {hT2 : 2 * Z.acc.arity ≤ Q} {both : Bool}

omit [DecidableEq (Fq4 Q r)] in
/-- **The honest prover's table, and what may change in it.** Take a claim with a final proof
and no hash accumulator that the clear final verifier accepts on `O` and that fits the register
(`ClaimFits`), where the closing lane's columns end before the step slots and no term of a
kind's CCS is empty. Then at each draw of the positions and the consistency point there are
both depths and a table of cells of `ℤ_q` that clears the batch at every batching challenge.
Every table that agrees with it on the closing lane's input columns and on the `cap + 1` slots
from `base` has a transcript whose clear claim is the claim with each step's witness as its
slot reads it. -/
theorem registerSetup_honest_table {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
      𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P ≤ base)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds O claim)
    (fits : ClaimFits G Ms lays words Z S hold cap both claim) :
    let setup := registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS
      long g evaluates coords coord faithful two O
    ∀ (x : SpotCoins Ds) (point : Fin ℓz → 𝐄), ∃ (depths : Slots ℕ) (W : ℕ → ZMod Q),
      (∀ batch, setup.Clears ((𝐑).placesAt Ds x.lists) (claim.steps, claim.z0, claim.zn) point
        (depths, W) batch) ∧
      ∀ W' : ℕ → ZMod Q,
        (∀ c, c < 𝐖 ∨ base ≤ c ∧ c < base + registerStride both * (cap + 1) * 2 ^ ℓz →
          W' c = W c) →
        ∀ batch, (setup.transcript (claim.steps, claim.z0, claim.zn) point (depths, W')
          batch).claim = routedClaim G Ms lays words Z S hold claim := by
  obtain ⟨n, z0, zn, held⟩ := claim
  obtain rfl : held = some p := proof
  obtain ⟨U, ⟨pending, last, acc⟩⟩ := p
  obtain ⟨absent, short, light⟩ := fits _ rfl
  obtain rfl : acc = fun _ => none := funext absent
  obtain ⟨⟨below, positive, out, within, opens, sat⟩, -⟩ :=
    ((𝐑).directCloseAccepts_iff O _).mp accepts
  have inputs : 𝐖 ≤ base := (Nat.le_add_right _ _).trans
    (own ⟨n, z0, zn, U.1.schedule.depths, fun _ => none, fun _ k => k.elim0⟩)
  have room : base ≤ 2 ^ wVars := (Nat.le_add_right _ _).trans sizes.blocks
  have noDigest : ∀ kind, U.2.hacc.get kind = none := fun kind => by
    rcases digest : U.2.hacc.get kind with _ | d
    · rfl
    · obtain ⟨a, W, some, -⟩ := opens.acc kind d digest
      cases some
  have readsOf : ∀ W' : ℕ → ZMod Q, (∀ x,
      x < 𝐖 ∨ base ≤ x ∧ x < base + registerStride both * (cap + 1) * 2 ^ ℓz →
      W' x = honestTable both cap base
        (honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t Z.acc 𝐁.w cap Z.accHeight 0
          ((𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn, U⟩) U.1.schedule.previous U.1.slots U.2
          (fun kind => (pending kind).map Prod.fst) last.1)
        U.1.schedule.previous (fun kind => (pending kind).map Prod.snd) last.2 x) →
      HonestReads X h8 Z cap wVars base both W'
        ((𝐑).scheme.hash ⟨(𝐑).scheme.key, n, z0, zn, U⟩) U.1.schedule.previous U.1.slots U.2
        pending last :=
    fun W' same => honestTable_reads Z _ _ _ _ pending last inputs room same
  have reads := readsOf _ fun _ _ => rfl
  have sats : ∀ kind, ∀ e ∈ pending kind ++
      (if kind = U.1.schedule.previous then [last] else []),
      ((𝐗).cs kind).toSystem.Sat e.1 e.2 := fun kind e member => by
    have holds : (S kind).Sat e.1 e.2 := sat kind e member
    rw [hS] at holds
    exact holds
  have slots : ∀ kind, both = true ∨ kind = .light ∨ pending kind = [] := fun kind => by
    cases both
    · cases kind
      · exact Or.inr (Or.inl rfl)
      · exact Or.inr (Or.inr (light rfl).2)
    · exact Or.inl rfl
  have ran : both = true ∨ U.1.schedule.previous = .light := by
    cases both
    · exact Or.inr (light rfl).1
    · exact Or.inl rfl
  intro setup x point
  obtain ⟨W', same, cleared⟩ := registerSetup_clears G Ms lays words Z S hold sizes hX hc hν
    hQ hleaves hS long g evaluates coords coord faithful two O ((𝐑).placesAt Ds x.lists)
    (n, z0, zn) point U.1.schedule.depths 0 ⟨positive, below, within⟩ (own _) terms _
    (honest_opens G Ms lays words Z S hold reads short out opens.pending noDigest _)
    (fun single => honest_lightOnly Z reads (light single).1 (light single).2)
    (honest_slots G Ms lays words Z reads short sats)
  refine ⟨U.1.schedule.depths, W', cleared, fun W'' agrees batch => ?_⟩
  have body := honest_body G Ms lays words Z S hold (Ds := Ds)
    (readsOf W'' fun c place => (agrees c place).trans (same c (place.imp id And.left)))
    short slots ran (fun _ _ => []) fun _ _ => 0
  change (⟨⟨n, z0, zn, fun _ => none⟩, point,
    registerBody G Ms lays words Z S hold cap 0 Ds base (registerStride both)
      U.1.schedule.depths (tableEnv wVars W'') W'' (fun _ _ => []) fun _ _ => 0, batch⟩ :
    (𝐑).CloseTranscript Ds 𝐄).claim = _
  rw [body]
  rfl

omit [DecidableEq (Fq4 Q r)] in
/-- **The honest prover's main message clears the register.** Take a claim with a final proof
and no hash accumulator that the clear final verifier accepts on `O` and that fits the register
(`ClaimFits`), where the closing lane's columns end before the step slots and no term of a
kind's CCS is empty. Then at each draw of the positions and the consistency point the prover
of `registerSetup` has a main message, both depths and a table of cells of `ℤ_q`, that clears
the batch at every batching challenge, with a transcript that has true bundled claims and
whose clear claim is the claim with each step's witness as its slot reads it. -/
theorem registerSetup_honest_clears {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
      𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P ≤ base)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds O claim)
    (fits : ClaimFits G Ms lays words Z S hold cap both claim) :
    let setup := registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS
      long g evaluates coords coord faithful two O
    ∀ (x : SpotCoins Ds) (point : Fin ℓz → 𝐄), ∃ m, ∀ batch,
      setup.Clears ((𝐑).placesAt Ds x.lists) (claim.steps, claim.z0, claim.zn) point m batch ∧
        Bundled (setup.transcript (claim.steps, claim.z0, claim.zn) point m
          batch) ∧
        (setup.transcript (claim.steps, claim.z0, claim.zn) point m batch).claim =
          routedClaim G Ms lays words Z S hold claim := by
  intro setup x point
  obtain ⟨depths, W, cleared, claimOf⟩ := registerSetup_honest_table G Ms lays words Z S hold
    sizes hX hc hν hQ hleaves hS long g evaluates coords coord faithful two O own terms claim
    proof accepts fits x point
  refine ⟨(depths, W), fun batch => ⟨cleared batch, ?_, claimOf W (fun _ _ => rfl) batch⟩⟩
  intro kind a w c h
  cases h

/-- **Completeness of the game on the constructed setup.** Take a claim with a final proof and
no hash accumulator that the clear final verifier accepts on `O` and that fits the register
(`ClaimFits`), where the closing lane's columns end before the step slots and no term of a
kind's CCS is empty. Then the game of `registerSetup` accepts with probability 1, under the
strategy `ensuring`, and the clear claim of the accepted transcript is the claim with each
step's witness as its slot reads it.

The prover's first message is the claim's statement. Its main message is the claim's depths
and the table `honestTable` of the claim's parts, completed on the closing lane's own columns
(`registerSetup_clears`). -/
theorem registerSetup_complete {rt wVars base index : ℕ}
    (sizes : RegisterSizes G Ms lays words Z S hold cap hT hT2 both wVars base index)
    (hX : X.sponge = Duplex.v1) (hc : TowerCoords Z) (hν : ν ≤ 64)
    (hQ : Z.acc.arity ^ Z.accHeight < Q) (hleaves : 2 ^ ν ≤ Z.acc.arity ^ Z.accHeight)
    (hS : ∀ kind, S kind = ((𝐗).cs kind).toSystem)
    (long : ∀ kind, ((𝐗).cs kind).longest ≤ 7) (g : Fq4 Q r)
    (evaluates : ∀ kind, EvaluatesOn g ((𝐑).steps kind).step.code) (coords : ℕ)
    (coord : Fin coords → Fq4 Q r →ₗ[𝐄] 𝐄)
    (faithful : ∀ x : Fq4 Q r, (∀ i, coord i x = 0) → x = 0) (two : (2 : 𝐄) ≠ 0)
    (O : RoK.Block (ZMod Q) rt 4 → RoK.Block (ZMod Q) rt 4)
    (own : ∀ P : ClosePublic (Fq4 Q r) 𝐁.zw (ℓ₀ + ℓ₁) ν 0,
      𝐖 + closeWidth (cap := cap) (h := Z.accHeight) 𝐁 𝐓 Z.acc hT hT2 (𝐑).scheme.key P ≤ base)
    (terms : ∀ kind, ∀ T ∈ ((𝐗).cs kind).terms, T.2 ≠ [])
    (claim : (𝐑).DirectCloseClaim Ds) {p : DirectCloseProof (𝐑).types (𝐑).shape
      (SpotOpenings (𝐑).steps Ds)} (proof : claim.proof = some p)
    (accepts : (𝐑).DirectCloseAccepts Ds O claim)
    (fits : ClaimFits G Ms lays words Z S hold cap both claim) :
    prob (ensuring fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold claim)
        (registerSetup G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long g
          evaluates coords coord faithful two O).game
        (fun res => ∃ T, res = some T ∧
          T.close.claim = routedClaim G Ms lays words Z S hold claim) = 1 :=
  DirectCloseCoin.game_complete_prob _
    (registerSetup_lossless G Ms lays words Z S hold (Ds := Ds) sizes hX hc hν hQ hleaves hS long
      g evaluates coords coord faithful two O)
    (claim.steps, claim.z0, claim.zn) (fun T => T.claim = _)
    (registerSetup_honest_clears G Ms lays words Z S hold sizes hX hc hν hQ hleaves hS long g
      evaluates coords coord faithful two O own terms claim proof accepts fits)

end ProtogaLattice.Exec.Circuit.TwoSlotStep
