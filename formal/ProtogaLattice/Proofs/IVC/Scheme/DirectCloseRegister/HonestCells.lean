import ProtogaLattice.Proofs.IVC.Scheme.DirectCloseRegister.SetupClears

/-!
# The honest prover's cells of the register: the table of a clear claim

Decision record: `paper/decisions/DR-045-direct-close-compression.md`, section 11.

`register_clears` takes a table whose closing-lane input cells open and whose step slots hold
satisfied steps or zeros. This file builds that table from the parts of a clear claim with no
hash accumulator: a statement's hash, the last running instance, each kind's pending steps and
the last step.

A slot of a shared step lane reads its constant column at its gate and its public columns at
the closing lane's cells, so the witness that the register decodes holds `1` and the public
input there. A step circuit's system reads neither of a witness (`FqCCS.colVar`), so the
decoded step satisfies the system exactly when the claim's step does (`sat_routedWit`).

* `routedWit`, `routedStep`, `sat_routedWit`: **a step's witness as its slot reads it.**
* `honestEnv`: **the closing lane's input columns of a claim**, one range of columns a part.
* `honestEnv_hash`, `honestEnv_bit`, `honestEnv_acc`, `honestEnv_side`, `honestEnv_live`,
  `honestEnv_pub`, `honestEnv_last`, `honestEnv_lastPub`: what each cell holds.
* `stepWitCell`, `slotFill`, `honestTable`: **the packed table**: the lane's input columns below
  `base` and the steps' witnesses in their slots from `base`.
* `honestTable_block`: what a cell of a slot's block holds.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open MvPolynomial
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

/-! ## A step's witness as its slot reads it -/

section Routed

variable {R : Type} [One R] {M : ℕ}

/-- **A witness as a slot of a shared step lane reads it**: `1` at the constant column, the
public input `x` at the public columns `1, …, pub`, and the witness `w` at every other. -/
def routedWit (pub : ℕ) (x : Fin pub → R) (w : Fin M → R) : Fin M → R :=
  fun c =>
    if zero : c.val = 0 then 1
    else if h : c.val ≤ pub then x ⟨c.val - 1, by omega⟩
    else w c

/-- A step with its witness as its slot reads it. -/
def routedStep {pub : ℕ} (e : (Fin pub → R) × (Fin M → R)) : (Fin pub → R) × (Fin M → R) :=
  (e.1, routedWit pub e.1 e.2)

theorem routedStep_fst {pub : ℕ} (e : (Fin pub → R) × (Fin M → R)) : (routedStep e).1 = e.1 :=
  rfl

end Routed

/-- **A step circuit's system reads no routed column of a witness**: a public input and a
witness satisfy the system of a CCS exactly when the public input and the witness as a slot
reads it do. -/
theorem sat_routedWit {q n M s : ℕ} [NeZero q] [Fact q.Prime] (C : FqCCS q (2 ^ n) M s)
    (x : Fin (C.w + C.w) → ZMod q) (w : Fin M → ZMod q) :
    C.toSystem.Sat x (routedWit (C.w + C.w) x w) ↔ C.toSystem.Sat x w := by
  have col : ∀ c, aeval (Sum.elim x (routedWit (C.w + C.w) x w)) (C.colVar c) =
      aeval (Sum.elim x w) (C.colVar c) := by
    intro c
    unfold FqCCS.colVar
    by_cases h0 : c.val = 0
    · rw [ite_eq_left h0, map_one, map_one]
    · rw [ite_eq_right h0]
      by_cases hp : 0 < c.val ∧ c.val ≤ C.w + C.w
      · rw [dite_eq_left hp, aeval_X, aeval_X]
        rfl
      · rw [dite_eq_right hp, aeval_X, aeval_X, Sum.elim_inr, Sum.elim_inr]
        unfold routedWit
        rw [dite_eq_right h0, dite_eq_right (by omega)]
  have lin : ∀ l i, aeval (Sum.elim x (routedWit (C.w + C.w) x w)) (C.linPoly l i) =
      aeval (Sum.elim x w) (C.linPoly l i) := fun l i => by
    rw [aeval_linPoly, aeval_linPoly]
    exact Finset.sum_congr rfl fun c _ => by rw [col]
  refine forall_congr' fun i => ?_
  unfold EquationSystem.rowVal FqCCS.toSystem FqCCS.rowPoly
  simp only [map_list_sum, List.map_map, Function.comp_def, map_mul, map_list_prod, lin,
    aeval_C]

/-! ## The closing lane's input columns of a claim -/

section Cells

/-- A hash's element on its column. -/
def hashCell (hash : Fin 4 → Fin Q) (y : ℕ) : Fin Q :=
  if h : y < 4 then hash ⟨y, h⟩ else 0

/-- A place of a kind's side state on its column. -/
def sideCell (side : RState Q) (kind : CircuitKind) (y : ℕ) : Fin Q :=
  if h : y < 13 then sideVals side kind ⟨y, h⟩ else 0

/-- The bit of a proposition. -/
def bitCell (p : Prop) [Decidable p] : Fin Q :=
  if p then 1 else 0

/-- A pending place's bit: `1` on the places that hold a step. -/
def liveCell (count y : ℕ) : Fin Q :=
  bitCell (y < count)

/-- A pending place's public input on its 8 columns, zero on a place with no step. -/
def pubCell (pubs : List (Fin (4 + 4) → ZMod Q)) (y : ℕ) : Fin Q :=
  if h : y / 8 < pubs.length then ofZ (pubs[y / 8] ⟨y % 8, Nat.mod_lt _ (by norm_num)⟩) else 0

/-- The last public input in a kind's 8 columns, zero for the kind that did not run last. -/
def lastCell (ran : Prop) [Decidable ran] (last : Fin (4 + 4) → ZMod Q) (y : ℕ) : Fin Q :=
  if h : y < 8 then (if ran then ofZ (last ⟨y, h⟩) else 0) else 0

variable (r κ ℓ₀ ℓ₁ ℓ₂ t : ℕ) (T : SpongeTree (ZMod Q) 4) (hw cap h tq : ℕ)
  (hash : Fin 4 → Fin Q) (prev : CircuitKind)
  (accs : Slots (LaneAccC (RqC Q 64) (Fq2 Q r) κ ℓ₀ ℓ₁ 4 ℓ₂ t 64)) (side : RState Q)
  (pubs : CircuitKind → List (Fin (4 + 4) → ZMod Q)) (last : Fin (4 + 4) → ZMod Q)

/-- **The closing lane's input columns of a claim**: the hash, the bit of the kind `prev` that
ran last, both running accumulators on their coordinates, both kinds' side states, each kind's
pending public inputs `pubs` on its first places with the bit `1` and zeros after, the light
kind's bit of the last step, and the last public input in the cells of the kind that ran
last. Every other column is zero. -/
def honestEnv : Env Q := fun c =>
  if c < 4 then hashCell hash c
  else if c < hw then 0
  else if c < hw + 1 then LaneTwoSlotIVC.kindElem prev
  else if c < hw + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t then
    (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).coord accs.light (c - (hw + 1))
  else if c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw then
    (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).coord accs.refresh
      (c - (hw + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t))
  else if c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 13 then
    sideCell side .light (c - closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw)
  else if c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 then
    sideCell side .refresh (c - (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 13))
  else if c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + cap then
    liveCell (pubs .light).length (c - (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26))
  else if c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + cap + cap * 8 then
    pubCell (pubs .light) (c - (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + cap))
  else if c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq then 0
  else if c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq + cap then
    liveCell (pubs .refresh).length
      (c - (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq))
  else if c < closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq + cap + cap * 8
      then
    pubCell (pubs .refresh)
      (c - (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq + cap))
  else if c < closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq then 0
  else if c < closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq + 1 then bitCell (prev = .light)
  else if c < closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq + 9 then
    lastCell (prev = .light) last (c - (closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq + 1))
  else if c < closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq + 17 then
    lastCell (prev = .refresh) last (c - (closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq + 9))
  else 0

/-- A kind's block holds its bits and its public inputs. -/
theorem closeKindBlock_places : cap + cap * 8 ≤ closeKindBlock T cap h tq := by
  unfold closeKindBlock
  omega

variable {r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last}

theorem honestEnv_hash (j : Fin 4) :
    honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last j.val = hash j := by
  unfold honestEnv
  rw [ite_eq_left j.isLt]
  exact dite_eq_left j.isLt

theorem honestEnv_bit (wide : 4 ≤ hw) :
    honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last hw =
      LaneTwoSlotIVC.kindElem prev := by
  unfold honestEnv
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]

theorem honestEnv_acc (wide : 4 ≤ hw) (kind : CircuitKind) {j : ℕ}
    (inside : j < closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t) :
    honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last
        (hw + 1 + (match kind with
          | .light => 0
          | .refresh => closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t) + j) =
      (laneAccSlot r κ ℓ₀ ℓ₁ 4 ℓ₂ t).coord (accs.get kind) j := by
  unfold honestEnv closeSideBase
  cases kind <;> dsimp only
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
    exact congrArg _ (by omega)
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_left (by omega)]
    exact congrArg _ (by omega)

theorem honestEnv_side (wide : 4 ≤ hw) (kind : CircuitKind) (j : Fin 13) :
    honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last
        (closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + (match kind with
          | .light => 0
          | .refresh => 13) + j.val) = sideVals side kind j := by
  have place := j.isLt
  unfold honestEnv
  have low : 5 ≤ closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw ∧
      hw + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t ≤ closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw := by
    unfold closeSideBase
    omega
  cases kind <;> dsimp only
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_left (by omega)]
    unfold sideCell
    rw [dite_eq_left (by omega)]
    exact congrArg _ (Fin.ext (by simp))
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
    unfold sideCell
    rw [dite_eq_left (by omega)]
    exact congrArg _ (Fin.ext (by simp only; omega))

theorem honestEnv_live (wide : 4 ≤ hw) (kind : CircuitKind) (j : Fin cap) :
    honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last
        (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + j.val) =
      if j.val < (pubs kind).length then 1 else 0 := by
  have place := j.isLt
  have block := closeKindBlock_places T cap h tq
  unfold honestEnv closeKindBase
  have low : 5 ≤ closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw ∧
      hw + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t ≤ closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw := by
    unfold closeSideBase
    omega
  cases kind <;> dsimp only
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
    unfold liveCell bitCell
    exact if_congr (by simp) rfl rfl
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
    unfold liveCell bitCell
    exact if_congr (by simp) rfl rfl

theorem honestEnv_pub (wide : 4 ≤ hw) (kind : CircuitKind) (j : Fin cap) (c : Fin (4 + 4)) :
    honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last
        (closeKindBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq kind + cap + (j.val * 8 + c.val)) =
      if at_ : j.val < (pubs kind).length then ofZ ((pubs kind)[j.val] c) else 0 := by
  have place := j.isLt
  have column := c.isLt
  have block := closeKindBlock_places T cap h tq
  have inside : j.val * 8 + c.val < cap * 8 := index_lt place column
  have div : (j.val * 8 + c.val) / 8 = j.val := by omega
  have mod : (j.val * 8 + c.val) % 8 = c.val := by omega
  have value : pubCell (pubs kind) (j.val * 8 + c.val) =
      if at_ : j.val < (pubs kind).length then ofZ ((pubs kind)[j.val] c) else 0 := by
    have same : ∀ (a : ℕ) (inside : a < (pubs kind).length), a = j.val →
        ∀ at_ : j.val < (pubs kind).length, (pubs kind)[a] = (pubs kind)[j.val] := by
      rintro a inside rfl at_
      rfl
    unfold pubCell
    by_cases at_ : j.val < (pubs kind).length
    · rw [dite_eq_left at_, dite_eq_left (by rw [div]; exact at_), same _ _ div at_]
      exact congrArg _ (congrArg _ (Fin.ext mod))
    · rw [dite_eq_right at_, dite_eq_right (by rw [div]; exact at_)]
  unfold honestEnv closeKindBase
  have low : 5 ≤ closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw ∧
      hw + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t ≤ closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw := by
    unfold closeSideBase
    omega
  cases kind <;> dsimp only
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_left (by omega), ← value]
    exact congrArg _ (by omega)
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), ← value]
    exact congrArg _ (by omega)

theorem closeLastBase_low :
    closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw + 26 + closeKindBlock T cap h tq + cap + cap * 8 ≤
        closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq ∧
      hw + 1 + closeAccWidth r κ ℓ₀ ℓ₁ ℓ₂ t ≤ closeSideBase r κ ℓ₀ ℓ₁ ℓ₂ t hw := by
  have block := closeKindBlock_places T cap h tq
  unfold closeLastBase closeSideBase
  omega

theorem honestEnv_last :
    honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last
        (closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq) = if prev = .light then 1 else 0 := by
  have low := closeLastBase_low (r := r) (κ := κ) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓ₂ := ℓ₂) (t := t)
    (T := T) (hw := hw) (cap := cap) (h := h) (tq := tq)
  have block := closeKindBlock_places T cap h tq
  unfold honestEnv
  rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
    ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
    ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
    ite_eq_right (by omega), ite_eq_left (by omega)]
  rfl

theorem honestEnv_lastPub (wide : 4 ≤ hw) (kind : CircuitKind) (c : Fin (4 + 4)) :
    honestEnv r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq hash prev accs side pubs last
        (closeLastBase r κ ℓ₀ ℓ₁ ℓ₂ t T hw cap h tq + 1 + (match kind with
          | .light => 0
          | .refresh => 8) + c.val) = if prev = kind then ofZ (last c) else 0 := by
  have low := closeLastBase_low (r := r) (κ := κ) (ℓ₀ := ℓ₀) (ℓ₁ := ℓ₁) (ℓ₂ := ℓ₂) (t := t)
    (T := T) (hw := hw) (cap := cap) (h := h) (tq := tq)
  have block := closeKindBlock_places T cap h tq
  have column := c.isLt
  unfold honestEnv
  cases kind <;> dsimp only
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
    unfold lastCell
    rw [dite_eq_left (by omega)]
    exact if_congr Iff.rfl (congrArg _ (congrArg last (Fin.ext (by simp only; omega)))) rfl
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega)]
    unfold lastCell
    rw [dite_eq_left (by omega)]
    exact if_congr Iff.rfl (congrArg _ (congrArg last (Fin.ext (by simp only; omega)))) rfl

end Cells

/-! ## The packed table -/

section Table

variable {ℓz : ℕ}

/-- **A step's witness on a slot's block**: the witness of the pending step in place `s`, the
last step's witness in the place `cap` of the kind that ran last, and zero in every other
place. -/
def stepWitCell (cap : ℕ) (prev : CircuitKind)
    (wits : CircuitKind → List (Fin (2 ^ ℓz) → ZMod Q)) (last : Fin (2 ^ ℓz) → ZMod Q)
    (kind : CircuitKind) (s : ℕ) (c : Fin (2 ^ ℓz)) : ZMod Q :=
  if at_ : s < (wits kind).length then (wits kind)[s] c
  else if s = cap ∧ kind = prev then last c
  else 0

/-- **The cells from `base` on**: cell `y` past `base` is column `y mod 2^ℓz` of block
`y / 2^ℓz`. In the register of both kinds the blocks alternate between the light kind and the
refresh kind, and in the register of the light kind alone every block is the light kind's. -/
def slotFill (both : Bool) (cap : ℕ) (prev : CircuitKind)
    (wits : CircuitKind → List (Fin (2 ^ ℓz) → ZMod Q)) (last : Fin (2 ^ ℓz) → ZMod Q)
    (y : ℕ) : ZMod Q :=
  stepWitCell cap prev wits last
    (if both then (if y / 2 ^ ℓz % 2 = 0 then .light else .refresh) else .light)
    (if both then y / 2 ^ ℓz / 2 else y / 2 ^ ℓz) ⟨y % 2 ^ ℓz, Nat.mod_lt _ (by positivity)⟩

/-- **The packed table of a claim**: the closing lane's input columns `env` below `base`, and
the steps' witnesses in their slots from `base`. -/
def honestTable (both : Bool) (cap base : ℕ) (env : Env Q) (prev : CircuitKind)
    (wits : CircuitKind → List (Fin (2 ^ ℓz) → ZMod Q)) (last : Fin (2 ^ ℓz) → ZMod Q) :
    ℕ → ZMod Q :=
  fun x => if x < base then toZ (env x) else slotFill both cap prev wits last (x - base)

theorem honestTable_low (both : Bool) (cap : ℕ) {base : ℕ} (env : Env Q) (prev : CircuitKind)
    (wits : CircuitKind → List (Fin (2 ^ ℓz) → ZMod Q)) (last : Fin (2 ^ ℓz) → ZMod Q) {x : ℕ}
    (low : x < base) : honestTable both cap base env prev wits last x = toZ (env x) :=
  ite_eq_left low

/-- **A cell of a slot's block holds the step's witness there**, for a kind that has slots. -/
theorem honestTable_block (both : Bool) (cap base : ℕ) (env : Env Q) (prev : CircuitKind)
    (wits : CircuitKind → List (Fin (2 ^ ℓz) → ZMod Q)) (last : Fin (2 ^ ℓz) → ZMod Q)
    (kind : CircuitKind) (slots : both = true ∨ kind = .light) (s : ℕ) (c : Fin (2 ^ ℓz)) :
    honestTable both cap base env prev wits last
        (slotBlock ℓz base (registerStride both) kind s c) =
      stepWitCell cap prev wits last kind s c := by
  have column := c.isLt
  have pos : 0 < 2 ^ ℓz := by positivity
  unfold honestTable slotBlock
  rw [ite_eq_right (by omega), Nat.add_sub_cancel_left]
  unfold slotFill
  have div : ∀ b : ℕ, (b * 2 ^ ℓz + c.val) / 2 ^ ℓz = b := fun b => by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt column, zero_add]
  have mod : ∀ b : ℕ, (b * 2 ^ ℓz + c.val) % 2 ^ ℓz = c.val := fun b => by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt column]
  simp only [div, mod]
  cases both
  · obtain rfl : kind = .light := slots.resolve_left (by simp)
    simp [registerStride]
  · cases kind
    · simp [registerStride]
    · have odd : (2 * s + (2 - 1)) % 2 ≠ 0 := by omega
      have half : (2 * s + (2 - 1)) / 2 = s := by omega
      simp [registerStride, half]

end Table

end ProtogaLattice.Exec.Circuit.TwoSlotStep
