import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.ClaimsBody
import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Encoding

/-!
# The tagged clear update at the final fold
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateFoldOutput

open Circuit Protocols.IVC CompilerModel FoldProverSnapshot FoldProverInput.IndexSemantics

attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] LaneIVC.fold laneAccBytes encodeStackProof RqC.encodeVec encodeFn

def clear (p : ProverInput) : List UInt8 :=
  let out := p.setup.lane.fold p.state
  1 :: p.setup.lane.clearProofBytes ⟨p.state.run.acc,p.state.fresh,out.1,out.2.w⟩

theorem components (a b : ProverInput) (agree : Agrees a b) :
    let x := a.setup.lane.fold a.state
    let y := b.setup.lane.fold b.state
    encodeStackProof x.1 = encodeStackProof y.1 ∧ RqC.encodeVec x.2.w = RqC.encodeVec y.2.w := by
  let x := a.setup.lane.fold a.state
  let y := b.setup.lane.fold b.state
  have same := body_congr a b agree
  simp only [body,List.append_assoc] at same
  have parts := VerifierCompact.split_fixed ((message_length a.setup x.1).trans (message_length b.setup y.1).symm) same
  have size : (laneAccBytes x.2.acc).length = (laneAccBytes y.2.acc).length := by rw [accumulator_size,accumulator_size]
  exact ⟨parts.1,(VerifierCompact.split_fixed size parts.2).2⟩

theorem clear_eq (a b : ProverInput) (agree : Agrees a b)
    (commitment : (a.state.fresh.1 : Fin 17 → RqC Params.v1Modulus 64) = b.state.fresh.1) :
    clear a = clear b := by
  let words (p : ProverInput) := encodeFn (fun x : Fin Params.v1Modulus => wordBytes 8 x.val) 8 (publicState p)
  have src (p : ProverInput) : clear p = 1 :: (laneAccBytes p.state.run.acc ++ RqC.encodeVec p.state.fresh.1 ++ words p ++
      encodeStackProof (p.setup.lane.fold p.state).1 ++ RqC.encodeVec (p.setup.lane.fold p.state).2.w) := rfl
  have st : words a = words b := congrArg (encodeFn (fun x : Fin Params.v1Modulus => wordBytes 8 x.val) 8) agree.state
  have both := components a b agree
  rw [src,src,agree.accumulator,commitment,st,both.1,both.2]

end ProtogaLattice.Exec.IVC.LaneCost.UpdateFoldOutput
