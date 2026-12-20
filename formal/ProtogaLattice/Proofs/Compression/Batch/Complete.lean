import ProtogaLattice.Proofs.Compression.Batch.Satisfied
import ProtogaLattice.Proofs.Compression.Batch.Security
import ProtogaLattice.Proofs.Compression.Batch.Producer

/-! # A certificate for every valid run of a registered block -/

namespace ProtogaLattice.RoK.Batch.Profile

open Math Protocols Protocols.IVC Exec Exec.IVC Exec.Circuit Exec.IVC.Lane Gates
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
attribute [local irreducible] LaneIVC.stateHash LaneIVC.ppElems LaneIVC.fold
  Params.nega64ChallengeSet negaChallenges Duplex.hash LaneIVC.pp laneChallenges
set_option maxRecDepth 4096

noncomputable section

variable {e k : ℕ} (P : Profile e k)

def layout (c : Fin k) : (P.lane c).Layout :=
  v1LaneLayout P.h8 ScheduledFile.pinnedSeed (P.app c) (P.spans c)

abbrev Programs := (c : Fin k) → Run (P.lane c)

variable (runs : P.Programs)

def paths : P.Paths := fun c => (runs c).path (P.lane c) (P.layout c)
def tables : Tables k := fun j => (runs j.1).cells (P.lane j.1) (P.layout j.1) j.2

def request (c : Fin k) : CompressedPrefix.Statement :=
  ⟨(runs c).last.val+1,(runs c).initial,(runs c).state (P.lane c) ((runs c).last.val+1)⟩

theorem endpoints : P.statement (P.paths runs) = P.request runs := by
  funext c
  simp only [statement,request,paths,Trace.count,Trace.start,Trace.finish,Run.path]
  rw [Run.stage_state]
  rfl

variable (spans : ∀ c, (P.app c).FitsSpans (P.spans c))
  (valid : ∀ c, (runs c).Valid (P.lane c))

include spans in
theorem writes (c : Fin k) : (P.lane c).FPrimeComplete (P.layout c) :=
  (laneFprime_v1_encodes P.h8 ScheduledFile.pinnedSeed (P.app c) (P.spans c)
    (P.fits c) (spans c)).2.2

include spans valid in
theorem satisfied (a : P.Index) : P.equations (P.paths runs) (P.tables runs) a = 0 := by
  obtain ⟨c,i,j⟩ := a
  let X := P.lane c
  let L := P.layout c
  let H := P.paths runs c
  let r := runs c
  have complete := P.writes spans c
  have ok := valid c
  change laneEq (P.base c) P.h8 H (r.cells X L) (i,j) = 0
  by_cases hi : i ≤ r.last
  · have h : i ≤ H.last := hi
    simp only [laneEq,ite_eq_left h]
    rcases j with (j|j)|j
    · exact (fresh_iff (n := 6) (l := 19) X _ _ rfl).mpr
        (r.fresh X L rfl rfl complete ok i hi) j
    · have room := ((v1LaneFits_iff P.h8 ScheduledFile.pinnedSeed (P.app c)
        (P.spans c)).mp (P.fits c)).2.1
      have tr := r.transition X L rfl rfl complete ok i hi
      have written := r.written X L rfl rfl complete ok i hi
      dsimp only at written
      rw [written]
      exact writes_link (P.base c) P.h8 rfl (by decide) (by decide) (by decide)
        rfl room complete H i _ tr j
    · exact r.running_zero X L rfl rfl complete ok i hi j
  · have h : ¬i ≤ H.last := hi
    have off : r.cells X L i = 0 := ite_eq_right hi
    simp only [laneEq,ite_eq_right h,off,padding_zero]

def assignment : Assignment P.pre P.equations where
  x := P.paths runs
  W := P.tables runs
  valid c := (runs c).checked (P.lane c) (P.layout c) rfl rfl (P.writes spans c) (valid c)
  constraints := P.satisfied runs spans valid
  short j := (runs j.1).short (P.lane j.1) (P.layout j.1) rfl rfl
    (P.writes spans j.1) (valid j.1) j.2

end

end ProtogaLattice.RoK.Batch.Profile
