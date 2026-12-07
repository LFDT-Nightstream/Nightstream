import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Fresh.Ops
import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Fresh.Prior
import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Layout

/-!
# Public columns and the fresh opening after writing the update
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh

open Protocols.IVC CompilerModel Circuit
attribute [local instance] fact_nonSquare_v1

abbrev Commitment := Fin 17 → RqC Params.v1Modulus 64
abbrev Message := StackProof Params.v1Modulus 2 64 6 19 8 8 6 1
abbrev Opening := Fin (2^19) → RqC Params.v1Modulus 64

structure View where
  key : PublicState
  i : ℕ
  z0 : PublicState
  zi : PublicState
  next : PublicState
  running : VerifierCompact.Acc
  cm : Commitment
  instanceWords : Fin 8 → F
  proof : Message
  outputHash : PublicState
  advice : List F

def view (c : Configuration) (inp : Input c.lane.types) (out : Output c.lane.types) : View :=
  ⟨inp.key,inp.iteration,inp.z0,inp.zi,out.zNext,inp.running,inp.fresh.1,inp.fresh.2,inp.proof,out.x,List.ofFn inp.witness⟩

def slot :=
  (linSlot.vec 4).pair ((linSlot.vec 4).pair ((linSlot.vec 4).pair (linSlot.pair
    ((linSlot.vec 4).pair ((linSlot.vec 4).pair ((linSlot.vec 4).pair
    ((laneAccSlot 2 17 6 19 4 3 1).pair ((rSlot.vec 17).pair
    ((linSlot.vec 8).pair (proofSlot 2 6 19 8 8 6 1))))))))))

def coords (v : View) : Env Params.v1Modulus :=
  slot.coord (hash v.key v.i v.z0 v.zi v.running,v.outputHash,v.key,Fin.ofNat _ v.i,
    v.z0,v.zi,v.next,v.running,v.cm,v.instanceWords,v.proof)

def env (v : View) : Env Params.v1Modulus := fun i =>
  if i<97626 then fill fixedOps (coords v) i else v.advice.getD (4+(i-97626)) 0

attribute [local irreducible] Slot.pair Slot.vec proofSlot laneAccSlot Duplex.hash

theorem fill_eq (c : Configuration) (inp : Input c.lane.types) (out : Output c.lane.types) :
    laneFprimeFill (base c) c.h8 6 v1_hk inp out = fill fixedOps (coords (view c inp out)) := by
  unfold laneFprimeFill
  rw [laneInSlot_width_v1]
  change fill (ops c) _ = _
  rw [fixed_ops]
  apply congrArg (fill fixedOps)
  unfold coords view laneInputVals hash slot laneInSlot LaneIVC.stateHash LaneIVC.stateTag LaneIVC.stateElems Input.prior
  rfl

theorem env_eq (c : Configuration) (inp : Input c.lane.types) (out : Output c.lane.types) :
    laneStepFill (base c) c.h8 6 v1_hk inp out = env (view c inp out) := by
  funext i
  unfold laneStepFill env
  simp only [end_column,fill_eq]
  by_cases head : i<97626
  · simp only [head,ite_true]
  · simp only [head,ite_false]
    change (if h : i-97626<c.block.k then inp.witness ⟨4+(i-97626),by change 4+(i-97626)<4+c.block.k; omega⟩ else 0) =
      (List.ofFn inp.witness).getD (4+(i-97626)) 0
    by_cases col : i-97626<c.block.k
    · rw [dite_eq_left col]
      rw [List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; change 4+(i-97626)<4+c.block.k; omega),List.getElem_ofFn]
    · rw [dite_eq_right col]
      rw [List.getD_eq_default _ _ (by rw [List.length_ofFn]; change 4+c.block.k≤4+(i-97626); omega)]

def publicWrite (c : Configuration) (inp : Input c.lane.types) (out : Output c.lane.types) : Fin 8 → F :=
  c.lane.dk.cs.pubOf ((v1LaneLayout c.h8 c.seed c.block c.spans).write inp out)

def packedWrite (c : Configuration) (inp : Input c.lane.types) (out : Output c.lane.types) : Opening :=
  c.lane.lay.encodeLaneC ((v1LaneLayout c.h8 c.seed c.block c.spans).write inp out)

theorem written (a b : Configuration) (ss : a.spans=b.spans)
    (ia : Input a.lane.types) (oa : Output a.lane.types) (ib : Input b.lane.types) (ob : Output b.lane.types)
    (same : view a ia oa = view b ib ob) :
    publicWrite a ia oa = publicWrite b ib ob ∧ packedWrite a ia oa = packedWrite b ib ob := by
  change Layout.publicState a (laneStepFill (base a) a.h8 6 v1_hk ia oa) = Layout.publicState b (laneStepFill (base b) b.h8 6 v1_hk ib ob) ∧
    a.lane.lay.encodeLaneC (ccsOf (laneStepFill (base a) a.h8 6 v1_hk ia oa)) =
    b.lane.lay.encodeLaneC (ccsOf (laneStepFill (base b) b.h8 6 v1_hk ib ob))
  rw [env_eq,env_eq,same]
  exact ⟨Layout.public_words _ _ _,Layout.write _ _ ss _⟩

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh
