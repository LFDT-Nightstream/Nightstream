import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.StateWitness
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.OpeningParts

/-!
# The predecessor proof from recursive CCS columns and the inherited decider witness
-/

namespace ProtogaLattice.Exec.Circuit.FreshSlotFields

local notation "Q" => Params.v1Modulus

def words (env : Env Q) (start n : ℕ) :=
  encodeFn (fun z : Fin Q => wordBytes 8 z.val) n (fun i => env (start+i.val))

variable {α β γ η : Type}

def Encodes (s : Slot α β) (enc : α → List UInt8) :=
  ∀ start env, enc (s.eval (s.forms start) env) = words env start s.width

theorem words_add (env : Env Q) (start n m : ℕ) :
    words env start (n+m) = words env start n ++ words env (start+n) m := by
  unfold words encodeFn
  rw [List.ofFn_add, List.flatten_append]
  simp [Nat.add_assoc]

theorem words_vec (env : Env Q) (start n w : ℕ) :
    words env start (n*w) = (List.ofFn fun i : Fin n => words env (start+w*i.val) w).flatten := by
  unfold words encodeFn
  rw [List.ofFn_mul, List.flatten_flatten]
  simp [Nat.add_assoc,Nat.mul_comm,List.map_ofFn,Function.comp_def]

theorem pair {s : Slot α β} {t : Slot γ η} {f : α → List UInt8} {g : γ → List UInt8}
    (hs : Encodes s f) (ht : Encodes t g) :
    Encodes (s.pair t) (fun x => f x.1 ++ g x.2) := by
  intro start env
  exact (congrArg₂ List.append (hs start env) (ht (start+s.width) env)).trans (words_add ..).symm

theorem vec {s : Slot α β} {f : α → List UInt8} (h : Encodes s f) (n : ℕ) :
    Encodes (s.vec n) (encodeFn f n) := by
  intro start env
  rw [show (s.vec n).width = n*s.width by rfl,words_vec]
  unfold encodeFn
  exact congrArg List.flatten (congrArg List.ofFn (funext fun i => h (start+s.width*i.val) env))

theorem lin : Encodes linSlot (fun z => wordBytes 8 z.val) := by
  intro start env
  change wordBytes 8 ((Lin.var start).eval env).val = _
  simp [Lin.eval_var,words,encodeFn,linSlot,List.ofFn_succ]

theorem ring : Encodes rSlot RqC.encode := by
  intro start env
  unfold words RqC.encode
  apply congrArg (encodeFn _ 64)
  funext i
  change (RqC.ofFn (fun j : Fin 64 => (Lin.var (start+j.val)).eval env)).coeff i = _
  simp [Lin.eval_var,RqC.coeff_ofFn]

theorem extField (r : ℕ) : Encodes (eSlot r) encodeFq2 := by
  intro start env
  change wordBytes 8 ((Lin.var start).eval env).val ++ wordBytes 8 ((Lin.var (start+1)).eval env).val = _
  simp [Lin.eval_var,words,encodeFn,eSlot,List.ofFn_succ]

theorem proof (r lo hi kl kh j t : ℕ) : Encodes (proofSlot r lo hi kl kh j t) encodeStackProof := by
  let e := extField r
  exact pair (vec (vec e kl) lo) (pair (vec (vec e kh) hi) (pair (vec e j) (pair
    (vec e j) (pair (vec ring 2) (pair (vec ring 2) (vec ring t))))))

theorem accumulator (r κ lo hi s l2 t : ℕ) : Encodes (laneAccSlot r κ lo hi s l2 t) laneAccBytes := by
  intro start env
  let e := extField r
  have h := pair (vec ring κ) (pair (vec e (lo+hi)) (pair (vec e l2) (pair e
    (pair (vec (vec e 64) s) (pair (vec ring 2) (pair (vec ring t) (pair ring ring)))))))
  simp only [laneAccBytes,List.append_assoc]
  exact h start env

end ProtogaLattice.Exec.Circuit.FreshSlotFields

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshPriorFields
open Circuit Circuit.FreshSlotFields FreshStateWitness FreshColumnBatch
open Protocols.IVC PhysicalTapeUpdate FoldProjectionMachine
attribute [local instance] fact_nonSquare_v1
variable (a : Application) (seed : List UInt8)

def payload (x : Pair) : List UInt8 :=
  let inp := ((a.relation seed).read x.2).1
  laneAccBytes inp.running ++ (RqC.encodeVec inp.fresh.1 ++
    (encodeFn (fun z => wordBytes 8 z.val) 8 inp.fresh.2 ++ encodeStackProof inp.proof))

theorem clearProof (x : Pair) (decider : (a.lane seed).types.RunningWitness) :
    let inp := ((a.relation seed).read x.2).1
    (a.lane seed).clearProofBytes ⟨inp.running,inp.fresh,inp.proof,decider⟩ =
      payload a seed x ++ RqC.encodeVec decider := by
  simp only [LaneIVC.clearProofBytes,payload,List.append_assoc]
  rfl

theorem payload_words (x : Pair) :
    payload a seed x = words (circuitEnv ((a.lane seed).lay.decodeLaneC x.2)) 25 3818 := by
  let enc := pair (accumulator 2 17 6 19 4 3 1) (pair (vec ring 17) (pair (vec lin 8) (proof 2 6 19 8 8 6 1)))
  exact enc 25 (circuitEnv ((a.lane seed).lay.decodeLaneC x.2))

def pos (i : Fin 3818) : Fin (2^a.logCols) :=
  ⟨34+i.val,by have := FreshStateWitness.room a; have := i.isLt; unfold columnLimit v1LaneFirstColumn at *; omega⟩

theorem computes :
    Nonempty (AffineMachine (fieldControl 3818) 0 (fieldTime 3818) BitByteCall.successfulOpening
      PhysicalBitProgram.raw (fun x => seedBits (payload a seed x))) := by
  let value := fun (x : Pair) (i : Fin 3818) =>
    circuitEnv ((a.lane seed).lay.decodeLaneC x.2) (25+i.val)
  have eqn (x : Pair) : payload a seed x =
      encodeFn (fun z : Fin Params.v1Modulus => wordBytes 8 z.val) 3818 (value x) := payload_words a seed x
  simp_rw [eqn]
  apply field_vector a seed (pos a) value
  intro x i
  change Poseidon2.zAt _ ((25+i.val)+9) = _
  rw [show (25+i.val)+9 = (pos a i).val by change _ = 34+i.val; omega]
  exact dite_eq_left (pos a i).isLt

open PhysicalBitProgram PhysicalOpeningParts PhysicalBitFilter

def predecessor (x : Pair) : FinalProof (a.lane seed).types (a.lane seed).types.RunningWitness :=
  let inp := ((a.relation seed).read x.2).1
  ⟨inp.running,inp.fresh,inp.proof,x.1⟩

noncomputable def prefixCost : Cost := ⟨fieldControl 3818,0,fieldTime 3818⟩
noncomputable def appendCost : Cost := ⟨controlSize (machine .marker appendStep).tm,2,2⟩
noncomputable def predecessorCost : Cost :=
  (prefixCost.both (inherited .input).cost).thenDo appendCost

theorem fromInput {α : Type} (input : Encoding α) (e : Expr) (f : α → List Bool)
    (h : ∀ x, e.eval (input.encode x) = f x) : At e.cost input raw f :=
  e.compileForAtCost input raw f h

theorem append_outputs {α : Type} {input : Encoding α} (p q : Cost) (f g : α → List Bool)
    (left : At p input raw f) (right : At q input raw g) :
    At ((p.both q).thenDo appendCost) input raw (fun x => f x ++ g x) := by
  have flatten : At appendCost raw raw (output appendStep .marker) :=
    affine .marker appendStep raw raw _ (fun _ => rfl)
  have both := At.frame (p:=p) (q:=q) left right
  have joined := At.compose (p:=p.both q) (q:=appendCost) both flatten
  exact At.transport (p:=(p.both q).thenDo appendCost) joined id (fun _ => rfl) (fun x => append_frame (f x) (g x))

theorem predecessor_machine :
    At predecessorCost BitByteCall.successfulOpening raw
      (fun x => seedBits ((a.lane seed).clearProofBytes (predecessor a seed x))) := by
  have eqn (x : Pair) : seedBits ((a.lane seed).clearProofBytes (predecessor a seed x)) =
      seedBits (payload a seed x) ++ vecBytes x.1 := by
    rw [show (a.lane seed).clearProofBytes (predecessor a seed x) = _ from clearProof a seed x x.1]
    exact List.flatMap_append ..
  simp_rw [eqn]
  apply append_outputs prefixCost (inherited .input).cost
  · exact computes a seed
  · apply fromInput
    intro x
    exact (split_success .input (BitByteCall.successfulOpening.encode x) x.1 x.2 rfl).1

theorem prior_fields :
    PhysicalBitProgram.At predecessorCost BitByteCall.successfulOpening PhysicalBitProgram.raw
      (fun x => seedBits ((a.lane seed).clearProofBytes (predecessor a seed x))) ∧
    Nonempty (AffineMachine (fieldControl 3818) 0 (fieldTime 3818) BitByteCall.successfulOpening
      PhysicalBitProgram.raw (fun x => seedBits (payload a seed x))) ∧
    ∀ (x : FreshColumnBatch.Pair) (decider : (a.lane seed).types.RunningWitness),
      let inp := ((a.relation seed).read x.2).1
      (a.lane seed).clearProofBytes ⟨inp.running,inp.fresh,inp.proof,decider⟩ =
        payload a seed x ++ RqC.encodeVec decider :=
  ⟨predecessor_machine a seed, computes a seed, clearProof a seed⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshPriorFields
