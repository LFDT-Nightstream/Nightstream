import ProtogaLattice.Implementation.IVC.Scheme.Update.Input.Fresh.Fill

/-!
# Agreement of the base and resumed fresh prover states
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh

open Protocols.IVC CompilerModel Circuit
open VerifierCompact (Acc)
attribute [local instance] fact_nonSquare_v1
open scoped Matrix

structure StateData where
  zi : PublicState
  index : ℕ
  acc : Acc
  runningOpening : Opening
  cm : Commitment
  publicWords : Fin 8 → F
  freshOpening : Opening

def stateData (c : Configuration) (ps : c.lane.ProverState) : StateData :=
  ⟨ps.zi,ps.run.index,ps.run.acc,ps.run.w,ps.fresh.1,ps.fresh.2,ps.w⟩

def baseState (u : Update) : u.1.lane.ProverState :=
  let c := u.1
  c.lane.proveStep (v1LaneLayout c.h8 c.seed c.block c.spans) u.2.z0 0 (c.lane.startState u.2.z0) u.2.advice

def resumedState (u : Update) (p : ProofAt u.1) (U : Acc) : u.1.lane.ProverState :=
  let c := u.1
  c.lane.resumeState (v1LaneLayout c.h8 c.seed c.block c.spans) u.2.i u.2.z0 u.2.zi p U u.2.advice

def adviceState (xs : List F) : PublicState := fun j => xs.getD j.val 0

theorem next_state (u : Update) (zi : PublicState) : u.1.lane.F zi u.2.advice = adviceState (List.ofFn u.2.advice) := by
  funext j
  unfold adviceState
  rw [List.getD_eq_getElem _ _ (by rw [List.length_ofFn]; change j.val<4+u.1.block.k; have jlt : j.val<4 := j.isLt; omega),List.getElem_ofFn]
  rfl

def digestKey (pp : List UInt8) : PublicState := fun j => (Duplex.elemsOfBytes (q:=Params.v1Modulus) pp).getD j.val 0

def input (u : Update) (i : ℕ) (zi : PublicState) (d : ProofData) : Input u.1.lane.types :=
  ⟨u.1.lane.ppElems,i,u.2.z0,zi,d.acc,d.fresh,u.2.advice,d.msg⟩

def output (u : Update) (i : ℕ) (zi : PublicState) (U : Acc) : Output u.1.lane.types :=
  let next := u.1.lane.F zi u.2.advice
  ⟨next,U,u.1.lane.stateHash ⟨u.1.lane.ppElems,i+1,u.2.z0,next,U⟩⟩

def stepView (pp : List UInt8) (i : ℕ) (z0 zi : PublicState) (d : ProofData) (U : Acc) (xs : List F) : View :=
  let k := digestKey pp
  let next := adviceState xs
  ⟨k,i,z0,zi,next,d.acc,d.fresh.1,d.fresh.2,d.msg,hash k (i+1) z0 next U,xs⟩

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey LaneLayoutC.encodeLaneC laneFprimeLayout FqCCS.pubOf

theorem hash_normal (c : Configuration) (k : PublicState) (i : ℕ) (z0 zi : PublicState) (acc : Acc) :
    c.lane.stateHash ⟨k,i,z0,zi,acc⟩ = hash k i z0 zi acc := by
  unfold LaneIVC.stateHash LaneIVC.stateTag LaneIVC.stateElems hash
  rfl

theorem view_eq (u : Update) (i : ℕ) (zi : PublicState) (d : ProofData) (U : Acc) :
    view u.1 (input u i zi d) (output u i zi U) = stepView u.1.lane.pp i u.2.z0 zi d U (List.ofFn u.2.advice) := by
  dsimp only [view,input,output,stepView]
  have key : u.1.lane.ppElems = digestKey u.1.lane.pp := rfl
  have hashed := hash_normal u.1 u.1.lane.ppElems (i+1) u.2.z0 (u.1.lane.F zi u.2.advice) U
  rw [hashed,next_state u zi,key]

def commit (seed : List UInt8) (w : Opening) : Commitment := (deriveKey Params.v1Modulus 64 17 (2^19) seed) *ᵥ w

def built (u : Update) (i : ℕ) (zi : PublicState) (d : ProofData) (U : Acc) (rw : Opening) : StateData :=
  let inp := input u i zi d
  let out := output u i zi U
  let w := packedWrite u.1 inp out
  ⟨u.1.lane.F zi u.2.advice,i,U,rw,commit u.1.seed w,publicWrite u.1 inp out,w⟩

theorem built_eq (a b : Update) (dyn : Snapshot.Agrees a b)
    (seed : a.1.seed=b.1.seed) (pp : a.1.lane.pp=b.1.lane.pp) (ss : a.1.spans=b.1.spans)
    (i : ℕ) (zi : PublicState) (d : ProofData) (U : Acc) (rw : Opening) :
    built a i zi d U rw = built b i zi d U rw := by
  have v : view a.1 (input a i zi d) (output a i zi U) = view b.1 (input b i zi d) (output b i zi U) := by
    rw [view_eq,view_eq,pp,dyn.initial,dyn.advice]
  have w := written a.1 b.1 ss _ _ _ _ v
  simp only [built,w.1,w.2,next_state,dyn.advice,seed]

def initialData : ProofData := ⟨laneInitAcc,(0,0),⟨0,0,0,0,0,0,0⟩,0⟩

theorem base_built (u : Update) :
    stateData u.1 (baseState u) = built u 0 u.2.z0 initialData laneInitAcc 0 := by
  dsimp only [stateData,baseState,LaneIVC.proveStep,LaneIVC.startState,ite_true,ite_eq_left rfl,LaneIVC.zeroProof,built,publicWrite,packedWrite,input,output,initialData,commit,LaneIVC.key,laneInitState]
  rfl

theorem resume_built (u : Update) (p : ProofAt u.1) (U : Acc) :
    stateData u.1 (resumedState u p U) = built u u.2.i u.2.zi (toData u.1 p) U p.decider := by
  dsimp only [stateData,resumedState,LaneIVC.resumeState,built,publicWrite,packedWrite,input,output,toData,commit,LaneIVC.key]
  rfl

theorem base_state (a b : Update) (dyn : Snapshot.Agrees a b) (seed : a.1.seed=b.1.seed)
    (pp : a.1.lane.pp=b.1.lane.pp) (ss : a.1.spans=b.1.spans) :
    stateData a.1 (baseState a) = stateData b.1 (baseState b) := by
  rw [base_built,base_built]
  exact (built_eq a b dyn seed pp ss _ _ _ _ _).trans (congrArg (fun zi => built b 0 zi initialData laneInitAcc 0) dyn.initial)

theorem resume_state (a b : Update) (dyn : Snapshot.Agrees a b) (seed : a.1.seed=b.1.seed)
    (pp : a.1.lane.pp=b.1.lane.pp) (ss : a.1.spans=b.1.spans)
    (pa : ProofAt a.1) (pb : ProofAt b.1) (pr : toData a.1 pa = toData b.1 pb) (U : Acc) :
    stateData a.1 (resumedState a pa U) = stateData b.1 (resumedState b pb U) := by
  rw [resume_built,resume_built]
  refine (built_eq a b dyn seed pp ss _ _ _ _ _).trans ?_
  have f := congrArg₂ (fun i zi => built b i zi (toData a.1 pa) U pa.decider) dyn.index dyn.current
  exact f.trans (congrArg (fun d => built b b.2.i b.2.zi d U d.witness) pr)

end ProtogaLattice.Exec.IVC.LaneCost.UpdateInput.Fresh
