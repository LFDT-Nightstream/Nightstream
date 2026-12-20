import K30JointDeployment

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 900000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Joint.Deployment

open Exec Exec.IVC Exec.IVC.Lane CompressedSchedule
open NightstreamFPrime.Spec.Compression.Akita
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic
local notation "E" => Fq2 Memory.fieldModulus 2

variable (d : Deployment)

theorem folded_row (folded : ∃ c, 0 < d.prior c) : d.row = .v29w28 := by
  apply d.selected.unique
  let ns := List.ofFn d.steps
  have size : ns.length = 3 := List.length_ofFn
  have hi : (longRuns ns).length ≤ 3 := (List.length_filter_le _ _).trans_eq size
  obtain ⟨c, pos⟩ := folded
  have lo : 0 < (longRuns ns).length := by
    apply List.length_pos_of_mem (a := d.steps c)
    exact List.mem_filter.mpr ⟨List.mem_ofFn.mpr ⟨c, rfl⟩,
      decide_eq_true (show 2 ≤ d.prior c + 1 by omega)⟩
  have cap : ∀ n ∈ longRuns ns, n ≤ 64 := by
    intro n h
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp (List.mem_filter.mp h).1
    exact (d.legal i).2
  have endRange := end_bound (longRuns ns) cap ((ns.length + (longRuns ns).length) * 2^25)
  have w : 2^27 < (dimensions ns).1 ∧ (dimensions ns).1 ≤ 2^28 := by
    simp only [dimensions]
    omega
  have v : (dimensions ns).2 ≤ 2^29 := by
    simp only [dimensions]
    omega
  change pick ns = some (28, 29)
  have nonempty : ns.isEmpty = false := rfl
  have small : 2^26 < (dimensions ns).1 := lt_trans (by decide : 2^26 < 2^27) w.1
  norm_num [pick, nonempty, size, rows, List.find?_cons] at w v small ⊢
  simp [not_le.mpr small, not_le.mpr w.1, w.2, v]

theorem unfolded_row (single : ∀ c, d.prior c = 0) : d.row = .v28 := by
  apply d.selected.unique
  have steps : d.steps = fun _ => 1 := funext fun c => by simp [Deployment.steps, single]
  rw [steps]
  rfl

theorem folded_setup (folded : ∃ c, 0 < d.prior c) :
    (d.row.wVars, d.row.vVars) = (28, 29) ∧
    AkitaStageThree.schedule.lookup (d.row.wVars, d.row.vVars) = some (.v29, 128) ∧
    d.row.slot = .v29 ∧ d.row.setupVars = 23 ∧ d.row.slot.naturalLength = 2^23 ∧
    d.row.rootProfile 0 = CompressedProfile.key30 ∧
    CompressedProfile.catalog.lookup (28, 29) = some (d.row.rootProfile 1, d.row.rootProfile 2) := by
  rw [d.folded_row folded]
  exact ⟨rfl, rfl, rfl, rfl, rfl, K30Schedule.Registered.profiles .v29w28⟩

theorem folded_widths (folded : ∃ c, 0 < d.prior c) (g : Fin 3) :
    (d.row.root.shape g).blocks * (d.row.root.shape g).blockLength *
      (d.row.root.shape g).innerDegree = 2 ^ ![30, 28, 29] g ∧
      (d.row.root.fold g).challengeMass = 31 := by
  rw [d.folded_row folded]
  exact K30Schedule.Registered.widths _ g

theorem folded_cost (folded : ∃ c, 0 < d.prior c) :
    2 + d.row.loops = 1595 ∧ 4 * d.row.tree = 4236450398208000 ∧
    4 * d.row.tree + (queries + 1) * (4 * d.row.tree - 1) = 8884488898403497934847 ∧
    4 * d.row.tree ≤ maxTree ∧ maxTree = 15032111169798144 ∧
    proverCalls queries = 31524652068186854785023 := by
  rw [d.folded_row folded]
  decide

variable {Wire : Type} (dec : Decoder d.lane d.row Wire) (s : Supply) (m : Manifest d.lane d.row)

theorem commitment_slots (p : Path E Wire maxStages) :
    let bound := ((dec.format s).track m).bound p
    bound 0 = (dec.data (p.wire 0)).commit 0 ∧
    bound 1 = (dec.data (p.wire 0)).commit 1 ∧
    bound 2 = (dec.data (p.wire 82)).commit 2 :=
  ⟨rfl, rfl, rfl⟩

theorem folded_timing (folded : ∃ c, 0 < d.prior c) :
    let track := (dec.format s).track m
    track.front.finish = 82 ∧ track.root = 137 ∧ stages d.row = 570 ∧
      track.root + stages d.row = 707 ∧ 707 ≤ maxStages := by
  dsimp only
  refine ⟨rfl, ?_⟩
  rw [dec.start s m, d.folded_row folded]
  decide

theorem folded_tower (folded : ∃ c, 0 < d.prior c) :
    Readers.registered d.row s 137 (dec.format s).tower = (dec.format s).tower := by
  have pinned := dec.pinned s d.plan
  rw [(d.folded_timing dec s d.plan folded).2.1] at pinned
  exact pinned

end ProtogaLattice.Akita.K30.Joint.Deployment

#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_row
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.unfolded_row
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_setup
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_widths
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_cost
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.commitment_slots
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_timing
#audit_axioms ProtogaLattice.Akita.K30.Joint.Deployment.folded_tower
