import ProtogaLattice.Proofs.Folding.TwoSlot.Lane
import ProtogaLattice.Implementation.Folding.TwoSlot.History

/-! # Recording post-fold openings and recovering every honest input -/

namespace ProtogaLattice.Exec.TwoSlot
open ProtogaLattice.Protocols.TwoSlot
open ProtogaLattice.Exec ProtogaLattice.Params
open ProtogaLattice.Math ProtogaLattice.Protocols
set_option maxRecDepth 6000

variable {m κ : ℕ}

structure Input (m : ℕ) where
  fresh : Block m
  challenge : Word
  coins : Block 10

structure Input.Valid (x : Input m) : Prop where
  fresh : bounded x.fresh 1 = true
  short : x.challenge.isChallenge = true
  nonzero : x.challenge ≠ 0
  coins : (Mode.refresh x.coins).valid = true

def Input.mode (x : Input m) (s : Cursor m) (cap : ℕ) : Mode :=
  match s.schedule.kind cap with
  | .light => .light
  | .refresh => .refresh x.coins

def Input.out (x : Input m) (s : Cursor m) (cap : ℕ) : Block m :=
  combine ((x.mode s cap).seed s.parent) x.challenge x.fresh

def Input.publish (x : Input m) (A : Key κ m) (s : Cursor m) (cap : ℕ) (out : Block m) :
    Frame κ := ⟨s.schedule.previous, x.mode s cap, x.challenge, commit A x.fresh, commit A out⟩

structure Capture (κ m : ℕ) where
  frames : List (Frame κ)
  mixed : List (Block m)
  last : Terminal κ

def record (A : Key κ m) (cap : ℕ) : Cursor m → List (Input m) → Capture κ m
  | s, [] => ⟨[], [], endpoint A s⟩
  | s, x :: xs =>
    let out := x.out s cap
    let frame := x.publish A s cap out
    let rest := record A cap (s.next cap out) xs
    ⟨frame :: rest.frames, out :: rest.mixed, rest.last⟩

def limit (depth : ℕ) := 1408 + depth * 128

structure Invariant (s : Cursor m) (cap : ℕ) : Prop where
  within : s.schedule.within cap
  bound : ∀ i, bounded (s.slots.get i) (limit (s.schedule.depths.get i)) = true

theorem invariant_initial (cap m : ℕ) : Invariant (initial m) cap := by
  refine ⟨all_depths_bounded cap 0, fun i => ?_⟩
  rw [bounded_iff, Protocols.DigitReset.N.vecNorm_le_iff]
  intro j
  have z : spec ((initial m).slots.get i) j = 0 := by
    cases i <;> simp [Slots.get, initial, spec, RqC.toRq_zero]
  rw [z, Protocols.DigitReset.N.norm_zero]
  exact Nat.zero_le _

theorem Invariant.in_range {s : Cursor m} {cap : ℕ} (inv : Invariant s cap) (fits : cap ≤ 64)
    (i : CircuitKind) : bounded (s.slots.get i) 29524 = true := by
  rw [bounded_iff]
  have d := (inv.within i).trans fits
  refine ((bounded_iff _).mp (inv.bound i)).trans ?_
  unfold limit
  omega

theorem combine_bound {seed fresh : Block m} {c : Word} {b : ℕ}
    (baseBound : Protocols.DigitReset.N.vecNorm (spec seed) ≤ b) (small : bounded fresh 1 = true)
    (short : c.isChallenge = true) :
    Protocols.DigitReset.N.vecNorm (spec (combine seed c fresh)) ≤ b + 128 := by
  have hc : RqC.toRq c ∈ nega64ChallengeSet.C := by
    rw [nega64ChallengeSet_C, ← RqC.isChallenge_iff_mem (by decide : 5 ≤ v1Modulus)]
    exact short
  rw [spec_combine]
  refine (vecNorm_add_le ..).trans (Nat.add_le_add baseBound ?_)
  refine (Protocols.DigitReset.N.vecNorm_smul_le _ _).trans ?_
  exact (Nat.mul_le_mul (nega64ChallengeSet.opNorm_le _ hc)
    ((bounded_iff _).mp small)).trans (by rw [nega64ChallengeSet_T, Nat.mul_one])

theorem invariant_next {s : Cursor m} {cap : ℕ} (inv : Invariant s cap) (fits : cap ≤ 64)
    (x : Input m) (valid : x.Valid) : Invariant (s.next cap (x.out s cap)) cap := by
  refine ⟨s.schedule.bounded cap inv.within, fun i => ?_⟩
  by_cases h : i = s.schedule.previous
  · subst i
    simp only [Cursor.next, Slots.selected, bounded_iff, Input.out, Input.mode, Schedule.advance]
    cases e : s.schedule.kind cap with
    | light =>
      have h := combine_bound ((bounded_iff _).mp (inv.bound s.schedule.previous))
        valid.fresh valid.short
      simpa only [Mode.seed, Cursor.parent, Schedule.activeDepth, limit, Nat.succ_mul,
        Nat.add_assoc] using h
    | refresh =>
      have hd := split s.parent (inv.in_range fits s.schedule.previous)
      have hs := Protocols.DigitReset.short_seed hd (valid_coins x.coins valid.coins)
      rw [← spec_rebase] at hs
      exact combine_bound hs valid.fresh valid.short
  · simp only [Cursor.next, Slots.inactive _ _ _ _ h, Schedule.unchanged _ _ _ h]
    exact inv.bound i

theorem record_history (A : Key κ m) (s : Cursor m) {cap : ℕ} (fits : cap ≤ 64)
    (inv : Invariant s cap) (xs : List (Input m)) (valid : ∀ x ∈ xs, x.Valid) :
    let t := record A cap s xs
    History A cap t.last s t.frames t.mixed (xs.map Input.fresh) := by
  induction xs generalizing s with
  | nil => exact .done rfl
  | cons x xs ih =>
    have hx := valid x (List.mem_cons_self ..)
    have next := invariant_next inv fits x hx
    have step : Step A cap s (x.publish A s cap (x.out s cap)) (x.out s cap) x.fresh := by
      refine ⟨rfl, ?_, ?_, ?_, rfl⟩
      · simp only [Input.publish, Input.mode]
        cases s.schedule.kind cap <;> rfl
      · have mode : (x.mode s cap).valid = true := by
          unfold Input.mode
          cases s.schedule.kind cap
          · rfl
          · exact hx.coins
        have parent : bounded s.parent 29524 = true := inv.in_range fits s.schedule.previous
        simp [Frame.inputs, Input.publish, mode, hx.nonzero, hx.short, parent]
      · have bound : bounded (x.out s cap) 29524 = true := by
          simpa only [Cursor.next, Slots.selected] using next.in_range fits s.schedule.previous
        simp [Frame.outputs, Input.publish, bound, hx.fresh]
    exact .more step (ih _ next (fun y hy => valid y (List.mem_cons_of_mem _ hy)))

theorem roundtrip (A : Key κ m) {cap : ℕ} (fits : cap ≤ 64)
    (xs : List (Input m)) (valid : ∀ x ∈ xs, x.Valid) :
    let t := record A cap (initial m) xs
    extract A cap t.last t.frames t.mixed = some (xs.map Input.fresh) :=
  (extract_iff ..).mpr (record_history A _ fits (invariant_initial _ _) xs valid)

theorem record_lengths (A : Key κ m) (cap : ℕ) (s : Cursor m) (xs : List (Input m)) :
    let t := record A cap s xs
    t.frames.length = xs.length ∧ t.mixed.length = xs.length := by
  induction xs generalizing s with
  | nil => exact ⟨rfl, rfl⟩
  | cons x xs ih =>
    simp only [record, List.length_cons, Nat.succ.injEq]
    exact ih _

end ProtogaLattice.Exec.TwoSlot
