import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Clip
import ProtogaLattice.Implementation.Folding.Lane.Prover.Snapshot.Read

/-!
# Agreement of the full honest prover body on normalized snapshots
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverSnapshot

open FoldProverInput VerifierCompact

attribute [local instance] Circuit.fact_nonSquare_v1

open scoped Matrix

def render (pp : List UInt8) (seed : Fin 32 → UInt8) (i : ℕ) (a : Acc) (x : VerifierCompact.State) (running fresh : Opening)
    (P : StackClaimsProverC Q 2 64 6 25 3 10 1) : List UInt8 :=
  let key := deriveKey Q 64 17 (2^19) (List.ofFn seed)
  let st : LaneStatement Q 2 64 17 6 19 4 3 1 4 := ⟨pp,i,a,key *ᵥ fresh,x⟩
  let proof := laneFsProof hash 2 7 idx selectors st P
  let coins := laneChallenges hash st proof
  encodeStackProof proof ++ laneAccBytes (laneOut idx selectors st coins proof) ++ RqC.encodeVec (running + coins.c • fresh)

theorem rendered (p : ProverInput) (i : ℕ) :
    IndexSemantics.body p.setup.lane (IndexSemantics.setIndex p.setup.lane p.state i) =
    render p.setup.lane.pp p.setup.seed i p.state.run.acc (publicState p) p.state.run.w p.state.w
      (FoldProverSetup.claims (FoldProverContext.circuit p.setup) p.setup.app.spans (publicState p) p.state.run.acc p.state.run.w p.state.w) := by
  rw [IndexSemantics.body_eq _ (by decide)]
  change render _ _ _ _ _ _ _ (IndexSemantics.claims p.setup.lane p.state) = _
  exact congrArg (render p.setup.lane.pp p.setup.seed i p.state.run.acc (publicState p) p.state.run.w p.state.w)
    (FoldProverSetup.claims_original p.setup p.state.fresh.2 p.state.run.acc p.state.run.w p.state.w)

theorem body_congr (a b : ProverInput) (h : Agrees a b) :
    IndexSemantics.body a.setup.lane a.state = IndexSemantics.body b.setup.lane b.state := by
  rw [← IndexSemantics.body_index a.setup.lane (by decide) a.state b.state.run.index h.index.symm]
  have bform := rendered b b.state.run.index
  change IndexSemantics.body b.setup.lane b.state = _ at bform
  rw [rendered,bform]
  rw [h.seed,h.digest,h.accumulator,h.runningOpening,h.state,h.freshOpening,h.circuit,h.layout]

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverSnapshot
