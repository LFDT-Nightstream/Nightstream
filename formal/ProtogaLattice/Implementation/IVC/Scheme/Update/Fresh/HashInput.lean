import ProtogaLattice.Implementation.Circuits.Lane.OutputColumns
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.PriorFields
import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.Counter

/-!
# The next recursive hash input from the canonical opening
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshHashInput

open Circuit FreshSlotFields FreshStateWitness FreshColumnBatch Protocols.IVC PhysicalBitProgram PhysicalTapeUpdate
attribute [local instance] fact_nonSquare_v1

variable (a : Application) (seed : List UInt8)
abbrev base := v1LaneBase a.room seed a.block a.spans
abbrev shape := laneFprimeShape (base a seed) a.room
abbrev result := (laneFprimeOn (base a seed) a.room 6 v1_hk).main.output (laneInSlot (shape a seed)).width

theorem location :
    (result a seed).U = (laneAccSlot 2 17 6 19 4 3 1).forms 70298 ∧
      (result a seed).zNext = (laneInputForms (shape a seed)).zNext := by
  let X := shape a seed
  let n := (laneInSlot X).width
  obtain ⟨start,acc,z,total⟩ := FreshOutputFields.output_block X (laneInputForms X) n rfl rfl
  have endAt := v1_laneFirstColumn a.room seed a.block a.spans
  change 9 + (laneFPrimeFC X le_rfl 6 v1_hk (laneInputForms X)).main.next n = 97635 at endAt
  rw [total] at endAt
  have tail : stateHashSize 4 4+(laneDigestSize 64 17 6 19 4 3 1 + stateHashSize 4 4) = 25350 := by decide +kernel
  rw [tail] at endAt
  have eqn : start = 70298 := by omega
  exact ⟨eqn ▸ acc,z⟩

def value (x : Pair) := let io := (a.relation seed).read x.2; io.1.next io.2

attribute [local irreducible] laneFprimeOn laneAccBytes laneAccEval

theorem running_words (x : Pair) :
    laneAccBytes (value a seed x).running =
      words (circuitEnv ((a.lane seed).lay.decodeLaneC x.2)) 70298 1978 := by
  let env := circuitEnv ((a.lane seed).lay.decodeLaneC x.2)
  change laneAccBytes (laneAccEval 2 (result a seed).U env) = _
  exact (congrArg (fun u => laneAccBytes (laneAccEval 2 u env)) (location a seed).1).trans
    (accumulator 2 17 6 19 4 3 1 70298 env)

def spanPos {start n : ℕ} (within : start+n ≤ v1LaneFirstColumn) (i : Fin n) : Fin (2^a.logCols) :=
  ⟨start+i.val,by have := room a; have := i.isLt; unfold columnLimit at *; omega⟩

theorem column_run {start n : ℕ} (within : 9+start+n ≤ v1LaneFirstColumn)
    (bytes : Pair → List UInt8) (reads : ∀ x, bytes x =
      words (circuitEnv ((a.lane seed).lay.decodeLaneC x.2)) start n) :
    Nonempty (AffineMachine (fieldControl n) 0 (fieldTime n) BitByteCall.successfulOpening raw
      (fun x => seedBits (bytes x))) := by
  let v := fun (x : Pair) (i : Fin n) => circuitEnv ((a.lane seed).lay.decodeLaneC x.2) (start+i.val)
  simp_rw [reads]
  apply field_vector a seed (spanPos a within) v
  intro x i
  change Poseidon2.zAt _ ((start+i.val)+9) = _
  rw [show start+i.val+9 = (spanPos a within i).val by change _ = 9+start+i.val; omega]
  exact dite_eq_left (spanPos a within i).isLt

def encodeFour (v : Fin 4 → Fin Params.v1Modulus) := encodeFn (fun z => wordBytes 8 z.val) 4 v

theorem key_words (x : Pair) : encodeFour (value a seed x).key =
    words (circuitEnv ((a.lane seed).lay.decodeLaneC x.2)) 8 4 := by
  apply congrArg (encodeFn _ 4)
  funext i
  change (Lin.var (8+1*i.val)).eval _ = _
  rw [Lin.eval_var,one_mul]
  rfl

theorem initial_words (x : Pair) : encodeFour (value a seed x).z0 =
    words (circuitEnv ((a.lane seed).lay.decodeLaneC x.2)) 13 4 := by
  apply congrArg (encodeFn _ 4)
  funext i
  change (Lin.var (13+1*i.val)).eval _ = _
  rw [Lin.eval_var,one_mul]
  rfl

theorem current_words (x : Pair) : encodeFour (value a seed x).current =
    words (circuitEnv ((a.lane seed).lay.decodeLaneC x.2)) 21 4 := by
  apply congrArg (encodeFn _ 4)
  funext i
  change ((result a seed).zNext i).eval _ = _
  rw [(location a seed).2]
  change (Lin.var (21+1*i.val)).eval _ = _
  rw [Lin.eval_var,one_mul]
  rfl

structure Bound where
  control : ℕ
  time : ℕ
  bits : ℕ

def Bound.frames (l r : Bound) : Bound :=
  ⟨l.control+r.control+62,l.time+r.time+2*4294967305+2*l.bits+2*r.bits+7,2*l.bits+1+r.bits⟩

def Reads (b : Bound) (data : Pair → List Bool) :=
  Nonempty (AffineMachine b.control 0 b.time BitByteCall.successfulOpening raw data) ∧ ∀ x, (data x).length ≤ b.bits

theorem frame_reads {α : Type} (input : Encoding α) (size : ∀ x, (input.encode x).length = 4294967304)
    (l r : Bound) {f g : α → List Bool}
    (p : Nonempty (AffineMachine l.control 0 l.time input raw f) ∧ ∀ x, (f x).length ≤ l.bits)
    (q : Nonempty (AffineMachine r.control 0 r.time input raw g) ∧ ∀ x, (g x).length ≤ r.bits) :
    Nonempty (AffineMachine (l.frames r).control 0 (l.frames r).time input raw (fun x => FoldProjectionMachine.frame (f x) (g x))) ∧
      ∀ x, (FoldProjectionMachine.frame (f x) (g x)).length ≤ (l.frames r).bits := by
  obtain ⟨⟨left⟩,hl⟩ := p
  obtain ⟨⟨right⟩,hr⟩ := q
  constructor
  · refine ⟨⟨PhysicalTapeFanout.machine left.machine right.machine,?_,?_,?_⟩⟩
    · intro k
      rcases k with k | (k | k)
      · exact left.finiteAlphabet k
      · exact right.finiteAlphabet k
      · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
        split <;> infer_instance
    · rw [PhysicalTapeFanout.control]
      exact Nat.add_le_add_right (Nat.add_le_add left.controlBound right.controlBound) _
    · intro x
      obtain ⟨lr⟩ := left.computes x
      obtain ⟨rr⟩ := right.computes x
      obtain ⟨run⟩ := PhysicalTapeFanout.outputs left.machine right.machine lr rr
      change Nonempty (Turing.TM2OutputsInTime (PhysicalTapeFanout.machine left.machine right.machine).tm ((machineInput (input.encode x) []).map id)
        (some ((FoldProjectionMachine.frame (f x) (g x)).map id)) _)
      rw [List.map_id,List.map_id]
      refine ⟨{run with steps_le_m := run.steps_le_m.trans ?_}⟩
      have len : (machineInput (input.encode x) []).length = 4294967305 := by simp [machineInput,size]
      have lcap := hl x
      have rcap := hr x
      change 0*_+l.time+(0*_+r.time)+2*(machineInput _ []).length+2*(f x).length+2*(g x).length+7 ≤ 0*_+(l.frames r).time
      simp only [Bound.frames,Nat.zero_mul,Nat.zero_add,len]
      omega
  · intro x
    rw [FramedMSIS.frame_length]
    exact Nat.add_le_add (Nat.add_le_add_right (Nat.mul_le_mul_left _ (hl x)) 1) (hr x)

noncomputable def vectorBound (n : ℕ) : Bound := ⟨fieldControl n,fieldTime n,64*n⟩
noncomputable def iterBound : Bound := ⟨FreshCounter.nextCost.control,FreshCounter.nextCost.fixed,64⟩
noncomputable def hashBound :=
  ((((vectorBound 1978).frames (vectorBound 4)).frames (vectorBound 4)).frames iterBound).frames (vectorBound 4)

theorem span_reads {start n : ℕ} (within : 9+start+n ≤ v1LaneFirstColumn)
    (bytes : Pair → List UInt8) (reads : ∀ x, bytes x =
      words (circuitEnv ((a.lane seed).lay.decodeLaneC x.2)) start n) :
    Reads (vectorBound n) (fun x => seedBits (bytes x)) := by
  refine ⟨column_run a seed within bytes reads,?_⟩
  intro x
  rw [seedBits_length,reads,words,length_encodeFn _ _ (fun _ => length_wordBytes ..)]
  change n*8*8 ≤ 64*n
  omega

theorem pack {l r : Bound} {f g : Pair → List Bool} (p : Reads l f) (q : Reads r g) :
    Reads (l.frames r) (fun x => FoldProjectionMachine.frame (f x) (g x)) :=
  frame_reads _ input_length l r p q

theorem to_raw {α β : Type} (input : Encoding α) (result : Encoding β) (cost : Cost) (f : α → β)
    (h : At cost input result f) : At cost input raw (fun x => result.encode (f x)) :=
  At.transport (p:=cost) h id (fun _ => rfl) (fun _ => rfl)

theorem reads_counter {cost : Cost} (slope : cost.slope = 0) {f : Pair → ℕ}
    (small : ∀ x, f x < 2^64) (h : At cost BitByteCall.successfulOpening CanonicalStageWire.nat f) :
    Reads ⟨cost.control, cost.fixed, 64⟩ (fun x => CanonicalStageWire.nat.encode (f x)) := by
  constructor
  · have read := to_raw _ _ _ _ h
    change Nonempty (AffineMachine cost.control cost.slope cost.fixed _ _ _) at read
    exact slope ▸ read
  · intro x
    have len := (Nat.digits_length_le_iff (by decide : 1 < 2) _).mpr (small x)
    change (CanonicalStageWire.nat.encode (f x)).length ≤ 64
    rwa [FreshCounter.canonical_bits, ← List.length_map (f := fun b : Bool => cond b 1 0),
      ← Nat.digits_two_eq_bits]

theorem iter_reads : Reads iterBound (fun x => CanonicalStageWire.nat.encode (value a seed x).iteration) :=
  reads_counter (cost := FreshCounter.nextCost) rfl (FreshCounter.small a seed) (FreshCounter.next a seed)

open FoldProjectionMachine (frame)

def encoded (v : HashInput (a.lane seed).types) :=
  frame (frame (frame (frame (seedBits (laneAccBytes v.running)) (seedBits (encodeFour v.current)))
    (seedBits (encodeFour v.z0))) (CanonicalStageWire.nat.encode v.iteration)) (seedBits (encodeFour v.key))

theorem canonical (v : HashInput (a.lane seed).types) : encoded a seed v = (CanonicalStageWire.hashInput a seed).encode v :=
  (CanonicalStageWire.hashInput_encode a seed v).symm

theorem data : Reads hashBound (fun x => encoded a seed (value a seed x)) := by
  have running := span_reads a seed (start:=70298) (n:=1978) (by decide) _ (running_words a seed)
  have current := span_reads a seed (start:=21) (n:=4) (by decide) _ (current_words a seed)
  have initial := span_reads a seed (start:=13) (n:=4) (by decide) _ (initial_words a seed)
  have key := span_reads a seed (start:=8) (n:=4) (by decide) _ (key_words a seed)
  exact pack (pack (pack (pack running current) initial) (iter_reads a seed)) key

theorem encoded_machine {α β : Type} (input : Encoding α) (out : Encoding β) (cost : Bound)
    (bits : α → List Bool) (f : α → β) (h : Nonempty (AffineMachine cost.control 0 cost.time input raw bits))
    (agrees : ∀ x, bits x = out.encode (f x)) :
    Nonempty (AffineMachine cost.control 0 cost.time input out f) :=
  At.transport (p:=⟨cost.control,0,cost.time⟩) (input:=input) (result:=raw) (in':=input) (out':=out)
    (f:=bits) (g:=f) h id (fun _ => rfl) agrees

theorem computes :
    Nonempty (AffineMachine hashBound.control 0 hashBound.time BitByteCall.successfulOpening
      (CanonicalStageWire.hashInput a seed) (value a seed)) :=
  encoded_machine BitByteCall.successfulOpening (CanonicalStageWire.hashInput a seed) hashBound
    (fun x => encoded a seed (value a seed x)) (value a seed) (data a seed).1 (fun x => canonical a seed (value a seed x))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshHashInput
