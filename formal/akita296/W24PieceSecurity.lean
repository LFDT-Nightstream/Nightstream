import W24BatchApplication
import W24PieceEvidence
import W24FixedGame
import W24Security
import W24Work

/-! DR-034 and DR-035. One Akita Theorem 10.45 extraction covers all five pieces. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2

open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate (linked512 weights)
open ProtogaLattice.Exec.IVC.CompactLane (compactScheme)
open Starstream.AtSetup (matrixSuccess game falseAcceptance miss)
open Starstream.Work (budget)
open W24 (SetupVector Index)
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

theorem schedule (r : Registered) : Batches.Schedule r.batches :=
  ⟨rfl, rfl, by change 8 ≤ 32; decide, by change 4 + 1 ≤ 32; decide,
    by change 1 ≤ 8; decide, by change 21 + 8 + 1 ≤ 32; decide⟩

instance : Starstream.SystemRows Registered where
  model r := Batches.application r.batches linked512.group (weights r.geom r.profile linked512)
    r.profile.wVars (schedule r) r.width r.degrees linked512.routes
  cleared r := r.ClearedRows
  certified _ _ h := h

abbrev Report (r : Registered) := Packet r.C (Inputs r.C)

def LaneWin (r : Registered) (packet : Report r) : Prop :=
  LaneHit r.C (fun c => (compactScheme (lanes r.C c)).hash) packet

instance : Starstream.Execution Registered where
  runs r w := History r.C r.m (r.evidence w)
  Report := Report
  observe r w := reports r.C r.m (r.evidence w)
  hit r packet := LaneWin r packet ∨ MemoryHits r.C r.m packet
  account r := r.history_or_hit

theorem history_iff (r : Registered) :
    Starstream.TrueStatement r ↔ ∃ w, r.ClearedRows w ∧
      ∃ ws : Witnesses r.C, (∀ c, r.evidence w c = .inl (ws c)) ∧ Runs r.C r.m ws := Iff.rfl

variable {Id Seed : Type} (registry : Id → Registered)

def lane (p : Starstream.Packet registry) : Prop := LaneWin (registry p.1) p.2
def state (p : Starstream.Packet registry) : Prop :=
  let r := registry p.1
  StateWin r.C r.m p.2
def chain (p : Starstream.Packet registry) : Prop :=
  let r := registry p.1
  ChainWin r.C r.m p.2
def eta (p : Starstream.Packet registry) : Prop :=
  let r := registry p.1
  RoundWin r.C r.m p.2

theorem primitive_cases (p : Starstream.Packet registry) (hit : Starstream.HasHit registry p) :
    lane registry p ∨ state registry p ∨ chain registry p ∨ eta registry p := by
  obtain ⟨_, _, _, h⟩ := hit
  exact Or.imp id (memoryHits_iff (registry p.1).C (registry p.1).m p.2).mp h

def tests : Starstream.Tests registry where
  lane := lane registry
  state := state registry
  chain := chain registry
  eta := eta registry
  cover := primitive_cases registry

variable (program : Starstream.Program Id Seed) (s : SetupVector)
  (stream : W24.Lazy.StreamFees) (fees : W24.SolverFees)
  [Finite Id] [Fintype Seed] [Nonempty Seed]

theorem ten_bit (work : Starstream.Work.Registration program)
    (msis : ∀ i : Index, matrixSuccess registry program (budget stream) fees s i ≤ 1 / 2 ^ 18)
    (laneHash : game registry program (budget stream) s (lane registry) ≤ 1 / 2 ^ 13)
    (stateHash : game registry program (budget stream) s (state registry) ≤ 1 / 2 ^ 13)
    (chainHash : game registry program (budget stream) s (chain registry) ≤ 1 / 2 ^ 13)
    (round : game registry program (budget stream) s (eta registry) ≤ 1 / 2 ^ 13) :
    falseAcceptance registry program s ≤ miss registry program s ∧
    miss registry program s ≤ 189 / 2 ^ 18 ∧
    falseAcceptance registry program s < 1 / 2 ^ 10 :=
  Starstream.close_ten _ _ (Starstream.AtSetup.false_le_miss registry program s)
    (Starstream.AtSetup.bounded_loss registry program (budget stream) fees s
      (tests registry) (work.limited s) msis laneHash stateHash chainHash round)

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.schedule
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.history_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.primitive_cases
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.ten_bit

end
end ProtogaLattice.Akita.Fresh24.Pieces.V2
