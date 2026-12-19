import W24Execution
import ProtogaLattice.Spec.Security.StateHash.Domains

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.Fresh24.Starstream.LaneHash

open NightstreamFPrime.Spec.Compression.Akita (Table)
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open ProtogaLattice.Exec.IVC.HeterogeneousFresh
open ProtogaLattice.Exec.IVC.AdaptiveFoldGame (SpongePair spongePair spongePair_width spongePair_wins)
open ProtogaLattice.Protocols.IVC (HashInput)
open Fin.CommRing
open scoped Matrix

attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

variable (st : Statement) (c : Fin 3)

abbrev LaneReport := Application.Report (lanes st.registered.frame c).types Memory.Digest
  (Fin (st.registered.frame.run c).app.width → Memory.F) (Fin 42 → Memory.F)

def instanceOf : IVC.AdaptiveFoldGame.Application :=
  let lane := st.registered.frame.run c
  ⟨_, lane.colFits, lane.block, lane.spans, lane.laneFits⟩

/-- A lane report ranges over unrestricted natural counters. The state
fields use the DR-008 field encoding, which needs canonical counters. -/
def Bounded : LaneReport st c → Prop
  | .lane x y => x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus
  | .memory .. => True

def lanePair : LaneReport st c → Option SpongePair
  | .lane x y => some (spongePair (lanes st.registered.frame c) x y)
  | .memory .. => none

def LaneWin (r : LaneReport st c) : Prop :=
  ∃ pair, lanePair st c r = some pair ∧ pair.AtDomainWidth ∧ pair.Wins

theorem laneHit (r : LaneReport st c) (safe : Bounded st c r)
    (hit : Application.LaneHit (memory st c) r) : LaneWin st c r := by
  cases r with
  | memory => exact False.elim hit
  | lane x y =>
    refine ⟨spongePair (lanes st.registered.frame c) x y, rfl,
      spongePair_width st.registered.frame.seed (instanceOf st c) x y, ?_⟩
    exact spongePair_wins (lanes st.registered.frame c) rfl rfl rfl rfl x y
      safe.1 safe.2 hit.1 hit.2

theorem counterBound {w : Table} (cleared : Early.ClearedRows st.registered w) :
    Bounded st c (reports st w c) := by
  let r := st.registered
  let witness := r.profile.directW w c (r.header c).state
  let X := lanes r.frame c
  let u : X.types.Fresh := (X.key *ᵥ witness, (r.header c).state)
  have fresh : ((instanceOf st c).relation r.frame.seed).fresh u witness := cleared.fresh c
  have cap := IVC.AdaptiveFoldGame.freshCounter (instanceOf st c) r.frame.seed fresh
  unfold reports evidence IVC.DirectFresh.DirectProfile.evidence oneStepEvidence
  dsimp only
  split
  · exact trivial
  · exact ⟨cap, (by decide : 1 < Params.v1Modulus)⟩

theorem laneOfReports {w : Table} (cleared : Early.ClearedRows st.registered w)
    (hit : Application.LaneHit (memory st c) (reports st w c)) :
    LaneWin st c (reports st w c) :=
  laneHit st c _ (counterBound st c cleared) hit

#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.LaneHash.laneHit
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.LaneHash.counterBound
#audit_axioms ProtogaLattice.Akita.Fresh24.Starstream.LaneHash.laneOfReports
end
end ProtogaLattice.Akita.Fresh24.Starstream.LaneHash
