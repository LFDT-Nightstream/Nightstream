import ProtogaLattice.Implementation.Folding.Lane.Computation.RunSpec
import ProtogaLattice.Implementation.Folding.TwoSlot.Capture
import ProtogaLattice.Proofs.Folding.TwoSlot.Lane

/-!
# The honest two-slot run over the executable lane step

Each slot holds a lane accumulator with its opening. A light fold applies `laneHonestStep` to the
selected slot. A refresh first resets the selected slot with `DigitReset.nextAcc` and the rebased
opening, then applies the same step. After any number of valid inputs at a cap of at most 64, the
lane decision accepts each slot at `limit` of its depth.
-/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Params ProtogaLattice.Math
  ProtogaLattice.Relations ProtogaLattice.Protocols
open scoped Matrix
set_option maxRecDepth 6000

abbrev LaneSlot (r κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) := LaneRunState v1Modulus r 64 κ ℓ₀ ℓ₁ s ℓ₂ t (2 ^ ℓ₁)

structure LaneCursor (r κ ℓ₀ ℓ₁ s ℓ₂ t : ℕ) where
  schedule : Schedule
  slots : Slots (LaneSlot r κ ℓ₀ ℓ₁ s ℓ₂ t)

structure LaneInput (width ℓ₁ : ℕ) where
  state : Fin (width + width) → Fin v1Modulus
  fresh : Fin (2 ^ ℓ₁) → Word
  coins : Block 10

variable {κ ℓ₀ ℓ₁ ℓz s ℓ₂ t M r : ℕ} [Fact (NonSquare v1Modulus r)]

def laneStart : LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t := ⟨base, ⟨laneInitState, laneInitState⟩⟩

variable (xof : LaneHash v1Modulus r 64 κ ℓ₀ ℓ₁ s ℓ₂ t)
  (cs : FqCCS v1Modulus (2 ^ (ℓ₀ + ℓ₁)) (2 ^ ℓz) s)
  (lay : LaneLayoutC ℓz (2 ^ ℓ₁) 64)
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool))
  (A : Matrix (Fin κ) (Fin (2 ^ ℓ₁)) Word) (pp : List UInt8)

noncomputable def laneReset (slot : LaneSlot r κ ℓ₀ ℓ₁ s ℓ₂ t) (coins : Block 10) :
    LaneSlot r κ ℓ₀ ℓ₁ s ℓ₂ t :=
  let parent : Block (2 ^ ℓ₁) := Vector.ofFn slot.w
  ⟨DigitReset.nextAcc lay idx bits cs A slot.acc (columns parent) (spec coins),
    fun j => (rebase coins parent)[j], 0⟩

noncomputable def laneSeed (cap : ℕ) (c : LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t) (coins : Block 10) :
    LaneSlot r κ ℓ₀ ℓ₁ s ℓ₂ t :=
  match c.schedule.kind cap with
  | .light => c.slots.get c.schedule.previous
  | .refresh => laneReset cs lay idx bits A (c.slots.get c.schedule.previous) coins

noncomputable def laneNext (cap : ℕ) (c : LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t)
    (input : LaneInput cs.w ℓ₁) : LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t :=
  ⟨c.schedule.advance cap, c.slots.replace c.schedule.previous
    (laneHonestStep xof cs 2 lay idx bits A pp (laneSeed cs lay idx bits A cap c input.coins)
      input.state input.fresh).2.2⟩

noncomputable def laneRun (cap : ℕ) :
    LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t → List (LaneInput cs.w ℓ₁) → LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t
  | c, [] => c
  | c, input :: rest => laneRun cap (laneNext xof cs lay idx bits A pp cap c input) rest

structure LaneInput.Valid (input : LaneInput cs.w ℓ₁) : Prop where
  fresh : ∀ j, (input.fresh j).infNorm ≤ 1
  satisfied : cs.satC (pubZC lay cs input.state input.fresh) = true
  coins : (Mode.refresh input.coins).valid = true

structure LaneInvariant (cap : ℕ) (c : LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t) : Prop where
  within : c.schedule.within cap
  decided : ∀ i, laneDecide lay idx bits cs A (limit (c.schedule.depths.get i))
    (c.slots.get i).acc (c.slots.get i).w = true

theorem lane_start_invariant (cap : ℕ) :
    LaneInvariant cs lay idx bits A cap (laneStart : LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t) := by
  refine ⟨all_depths_bounded cap 0, fun i => ?_⟩
  have zero := laneInitAcc_valid (r := r) (ℓ₂ := ℓ₂) (t := t) lay idx bits cs A
  have h : (laneStart : LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t).slots.get i = laneInitState := by
    cases i <;> rfl
  rw [h, laneDecide_iff]
  exact LaneAccRel.mono zero (Nat.zero_le _)

include xof pp in
theorem honest_fold_decides (wide : 64 ≤ M) (slot : LaneSlot r κ ℓ₀ ℓ₁ s ℓ₂ t)
    (input : LaneInput cs.w ℓ₁) (valid : input.Valid cs lay) {bound : ℕ}
    (before : laneDecide lay idx bits cs A bound slot.acc slot.w = true) :
    let next := (laneHonestStep xof cs 2 lay idx bits A pp slot input.state input.fresh).2.2
    laneDecide lay idx bits cs A (bound + 128) next.acc next.w = true := by
  intro next
  have h := (laneHonestStep_complete (by decide : v1Modulus ≤ 2 ^ 64) (by decide : 5 ≤ v1Modulus)
    wide (by decide : 1 ≤ 2) nega64ChallengeSet (fun x hx => hx) xof cs lay idx bits A pp
    (slot.index + 1) slot input.state input.fresh
    ((laneDecide_iff lay idx bits cs A bound _ _).mp before) valid.fresh valid.satisfied
    (Nat.lt_succ_self _)).2.1
  rw [laneDecide_iff]
  simpa only [nega64ChallengeSet_T, Nat.mul_one] using h

include xof pp in
theorem lane_invariant_next {cap : ℕ} (fits : cap ≤ 64) (wide : 64 ≤ M)
    {c : LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t} (inv : LaneInvariant cs lay idx bits A cap c)
    (input : LaneInput cs.w ℓ₁) (valid : input.Valid cs lay) :
    LaneInvariant cs lay idx bits A cap (laneNext xof cs lay idx bits A pp cap c input) := by
  refine ⟨c.schedule.bounded cap inv.within, fun i => ?_⟩
  by_cases h : i = c.schedule.previous
  · subst i
    have selected := inv.decided c.schedule.previous
    simp only [laneNext, Slots.selected, Schedule.advance, laneSeed]
    cases e : c.schedule.kind cap with
    | light =>
      have folded := honest_fold_decides xof cs lay idx bits A pp wide _ input valid selected
      simpa only [limit, Schedule.activeDepth, Nat.succ_mul, Nat.add_assoc] using folded
    | refresh =>
      have depth := (inv.within c.schedule.previous).trans fits
      have parent := (laneDecide_iff lay idx bits cs A 29524 _ _).mpr (LaneAccRel.mono
        ((laneDecide_iff lay idx bits cs A _ _ _).mp selected) (by unfold limit; omega))
      have reset := rebase_decides lay idx bits cs A (c.slots.get c.schedule.previous).acc
        (Vector.ofFn (c.slots.get c.schedule.previous).w) input.coins valid.coins
        (by simpa only [Fin.getElem_fin, Vector.getElem_ofFn] using parent)
      exact honest_fold_decides xof cs lay idx bits A pp wide
        (laneReset cs lay idx bits A (c.slots.get c.schedule.previous) input.coins) input valid reset
  · simp only [laneNext, Slots.inactive _ _ _ _ h, Schedule.unchanged _ _ _ h]
    exact inv.decided i

include xof pp in
theorem lane_run_invariant {cap : ℕ} (fits : cap ≤ 64) (wide : 64 ≤ M)
    (inputs : List (LaneInput cs.w ℓ₁)) (valid : ∀ input ∈ inputs, input.Valid cs lay)
    (c : LaneCursor r κ ℓ₀ ℓ₁ s ℓ₂ t) (start : ℕ) (schedule : c.schedule = afterFolds cap start)
    (inv : LaneInvariant cs lay idx bits A cap c) :
    let last := laneRun xof cs lay idx bits A pp cap c inputs
    last.schedule = afterFolds cap (start + inputs.length) ∧
      LaneInvariant cs lay idx bits A cap last := by
  induction inputs generalizing c start with
  | nil => exact ⟨schedule, inv⟩
  | cons input rest ih =>
    have here := valid input (List.mem_cons_self ..)
    rw [List.length_cons, ← Nat.add_assoc, Nat.add_right_comm]
    exact ih (fun x hx => valid x (List.mem_cons_of_mem _ hx)) _ (start + 1)
      (by simp only [laneNext, schedule, afterFolds])
      (lane_invariant_next xof cs lay idx bits A pp fits wide inv input here)

include xof pp in
/-- From the zero accumulators, after any list of valid inputs at a cap of at most 64, the
schedule is the one after that many folds, both depths are within the cap, and the lane decision
accepts each slot at `limit` of its depth. A further valid input, not yet folded, is in the
fresh lane relation at bound one for its commitment and public state. -/
theorem lane_run_decides {cap : ℕ} (fits : cap ≤ 64) (wide : 64 ≤ M)
    (inputs : List (LaneInput cs.w ℓ₁)) (valid : ∀ input ∈ inputs, input.Valid cs lay)
    (pending : LaneInput cs.w ℓ₁) (ready : pending.Valid cs lay) :
    let last := laneRun xof cs lay idx bits A pp cap laneStart inputs
    last.schedule = afterFolds cap inputs.length ∧ last.schedule.within cap ∧
      (∀ i, laneDecide lay idx bits cs A (limit (last.schedule.depths.get i))
        (last.slots.get i).acc (last.slots.get i).w = true) ∧
      CCSFreshRelLane (negaCoeffRep v1Modulus 64) (negaNorm v1Modulus 64) (A.map RqC.toRq)
        (lay.span.toLayout v1Modulus) cs.toSpec cs.pubSet (cs.pubVals pending.state) 1
        (fun i => RqC.toRq ((A *ᵥ pending.fresh) i)) fun j => RqC.toRq (pending.fresh j) := by
  obtain ⟨schedule, inv⟩ := lane_run_invariant xof cs lay idx bits A pp fits wide inputs valid
    laneStart 0 rfl (lane_start_invariant cs lay idx bits A cap)
  exact ⟨by simpa using schedule, inv.within, inv.decided,
    freshRelLane_of_honest (b := 2) lay cs A pending.state ready.fresh ready.satisfied⟩

end ProtogaLattice.Exec.TwoSlot
