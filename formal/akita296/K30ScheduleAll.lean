import K30ScheduleV27
import K30ScheduleV28
import K30ScheduleV29W28
import K30ScheduleV29W29
import K30ScheduleV30W29
import K30ScheduleV30W30
import ProtogaLattice.Implementation.Compression.Akita.StageThree.Slot

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace NightstreamFPrime.Spec.Compression.Akita.K30Schedule

open ProtogaLattice.Exec.IVC.Lane

inductive Registered
  | v27 | v28 | v29w28 | v29w29 | v30w29 | v30w30
  deriving DecidableEq, Repr

namespace Registered

def all : List Registered := [.v27, .v28, .v29w28, .v29w29, .v30w29, .v30w30]

def wVars : Registered → ℕ
  | .v27 => 26
  | .v28 => 27
  | .v29w28 => 28
  | .v29w29 | .v30w29 => 29
  | .v30w30 => 30

def vVars : Registered → ℕ
  | .v27 => 27
  | .v28 => 28
  | .v29w28 | .v29w29 => 29
  | .v30w29 | .v30w30 => 30

def ofWidths (w v : ℕ) : Option Registered :=
  all.find? fun r => (r.wVars, r.vVars) == (w, v)

theorem catalog : all.map (fun r => (r.wVars, r.vVars)) = CompressedSchedule.rows := rfl

theorem ofWidths_iff (r : Registered) (w v : ℕ) :
    ofWidths w v = some r ↔ (r.wVars, r.vVars) = (w, v) := by
  constructor
  · intro found
    unfold ofWidths at found
    have h := List.find?_some found
    exact beq_iff_eq.mp h
  · intro h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj h
    cases r <;> rfl

theorem registered_iff (w v : ℕ) :
    (w, v) ∈ CompressedSchedule.rows ↔ ∃ r, ofWidths w v = some r := by
  rw [← catalog, List.mem_map]
  constructor
  · rintro ⟨r, _, widths⟩
    exact ⟨r, (ofWidths_iff r w v).mpr widths⟩
  · rintro ⟨r, found⟩
    exact ⟨r, by cases r <;> decide, (ofWidths_iff r w v).mp found⟩

def root : Registered → Batch (Fin 3)
  | .v27 => K30V27.root
  | .v28 => K30V28.root
  | .v29w28 => K30V29W28.root
  | .v29w29 => K30V29W29.root
  | .v30w29 => K30V30W29.root
  | .v30w30 => K30V30W30.root

def level₁ : Registered → Batch (Fin 2)
  | .v27 => K30V27.level₁
  | .v28 => K30V28.level₁
  | .v29w28 => K30V29W28.level₁
  | .v29w29 => K30V29W29.level₁
  | .v30w29 => K30V30W29.level₁
  | .v30w30 => K30V30W30.level₁

def slot : Registered → AkitaStageThree.Slot
  | .v27 => .v27
  | .v28 => .v28
  | .v29w28 | .v29w29 => .v29
  | .v30w29 | .v30w30 => .v30

def setupVars (r : Registered) : ℕ := r.slot.rounds

def setupBlock : Registered → ℕ
  | .v30w30 => 8
  | _ => 7

def schedule : Registered → Row
  | .v27 => K30V27.schedule
  | .v28 => K30V28.schedule
  | .v29w28 => K30V29W28.schedule
  | .v29w29 => K30V29W29.schedule
  | .v30w29 => K30V30W29.schedule
  | .v30w30 => K30V30W30.schedule

def loops : Registered → ℕ
  | .v27 => 1802
  | .v28 => 1678
  | .v29w28 => 1593
  | .v29w29 => 1603
  | .v30w29 => 2540
  | .v30w30 => 2570

def tree : Registered → ℕ
  | .v27 => 1007717588140032
  | .v28 => 724616620277760
  | .v29w28 => 1059112599552000
  | .v29w29 => 1127498746429440
  | .v30w29 => 3758027792449536
  | .v30w30 => 2259141348556800

theorem ceilings (r : Registered) : r.loops ≤ 2570 ∧ r.tree ≤ 3758027792449536 := by
  cases r <;> decide

def profile (s : Shape) (bound : ℕ) : CompressedProfile.Profile :=
  ⟨Nat.clog 2 (s.blocks * s.blockLength * s.innerDegree),
   ⟨s.blocks * s.blockLength, s.blockLength, s.blocks, s.slices⟩,
   Nat.log 2 s.sourceBase, s.sourceDigits,
   ⟨s.innerDegree, s.innerRank, s.blockLength * s.sourceDigits, bound⟩,
   ⟨s.outerDegree, s.outerRank, s.sliceLength * s.innerRank * s.ratio * s.openingDigits,
     s.certifiedBase - 1⟩⟩

def innerRadius (r : Registered) (g : Fin 3) : ℕ :=
  if r = .v29w28 ∧ g = 1 then K30V29W28.witnessBound
  else (r.root.fold g).innerBound (r.root.shape g)

def rootProfile (r : Registered) (g : Fin 3) := profile (r.root.shape g) (r.innerRadius g)

theorem radius (r : Registered) (g : Fin 3) :
    (r.root.fold g).innerBound (r.root.shape g) ≤ r.innerRadius g := by
  unfold innerRadius
  split
  · next h =>
      obtain ⟨rfl, rfl⟩ := h
      exact K30V29W28.witnessCovered
  · exact le_rfl

theorem profiles (r : Registered) :
    r.rootProfile 0 = CompressedProfile.key30 ∧
    CompressedProfile.catalog.lookup (r.wVars, r.vVars) =
      some (r.rootProfile 1, r.rootProfile 2) := by
  cases r <;> exact ⟨rfl, rfl⟩

theorem setup (r : Registered) :
    AkitaStageThree.schedule.lookup (r.wVars, r.vVars) = some (r.slot, 2 ^ r.setupBlock) ∧
    r.root.Blocked r.setupBlock ∧
    profile (r.level₁.shape 0) ((r.level₁.fold 0).innerBound (r.level₁.shape 0)) = r.slot.profile ∧
    (r.level₁.shape 0).blocks * (r.level₁.shape 0).blockLength *
      (r.level₁.shape 0).innerDegree = 2 ^ r.setupVars := by
  cases r <;> exact ⟨rfl, by decide, rfl, rfl⟩

theorem widths (r : Registered) (g : Fin 3) :
    (r.root.shape g).blocks * (r.root.shape g).blockLength * (r.root.shape g).innerDegree =
      2 ^ ![30, r.wVars, r.vVars] g ∧ (r.root.fold g).challengeMass = 31 := by
  cases r <;> fin_cases g <;> decide

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Schedule.Registered.catalog
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Schedule.Registered.ofWidths_iff
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Schedule.Registered.registered_iff
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Schedule.Registered.ceilings
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Schedule.Registered.radius
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Schedule.Registered.profiles
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Schedule.Registered.setup
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.K30Schedule.Registered.widths

end Registered

end NightstreamFPrime.Spec.Compression.Akita.K30Schedule
