import ProtogaLattice.Implementation.Machines.Bytecode.BitByteCall

/-!
# Reading a list of recursive field columns from a successful opening
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshColumnBatch

open Protocols.IVC PhysicalTapeUpdate PhysicalBitProgram FoldProjectionMachine Turing
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Pair := WitnessVector (2^19) × WitnessVector (2^19)
variable (a : Application) (seed : List UInt8)

def word (c : Fin a.logCols → Bool) (x : Pair) :=
  List.ofFn fun i : Fin 64 => ((a.lane seed).lay.decodeAt x.2 c).val.testBit i.val

def fields (cs : List (Fin a.logCols → Bool)) (x : Pair) :=
  cs.foldr (fun c rest => frame (word a seed c x) rest) []

theorem input_length (x : Pair) : (BitByteCall.successfulOpening.encode x).length = 4294967304 := by
  change (seedBits (openingBytes (.inl x))).length = _
  rw [seedBits_length,FreshColumnMachine.opening_length x.1 x.2]
  rfl

def perColumn := 4832362774 + 2*(4294967304+1) + 2*64 + 7

def time (n : ℕ) := 4294967306 + perColumn*n + 129*n*(n-1)
theorem time_succ (n : ℕ) : time (n+1) = time n + perColumn + 258*n := by
  cases n with
  | zero => rfl
  | succ n => simp only [time,Nat.add_one_sub_one]; ring

theorem framed_length {ι : Type} (f : ι → List Bool) (size : ∀ i, (f i).length = 64) (cs : List ι) :
    (cs.foldr (fun i rest => frame (f i) rest) []).length = 129*cs.length := by
  induction cs with
  | nil => rfl
  | cons i rest h => simp only [List.foldr_cons,FramedMSIS.frame_length,size,h,List.length_cons]; omega

theorem framed_columns {α ι : Type} (input : Encoding α) (value : ι → α → List Bool) (c₀ : ℕ)
    (inputSize : ∀ x, (input.encode x).length = 4294967304)
    (size : ∀ i x, (value i x).length = 64)
    (each : ∀ i, Nonempty (AffineMachine c₀ 0 4832362774 input raw (value i))) (cs : List ι) :
    Nonempty (AffineMachine (14+cs.length*(c₀+62)) 0 (time cs.length) input raw
      (fun x => cs.foldr (fun i rest => frame (value i x) rest) [])) := by
  induction cs with
  | nil =>
    simp only [List.length_nil,Nat.zero_mul,Nat.add_zero]
    obtain ⟨p⟩ := constant []
    refine ⟨⟨p.machine,p.finiteAlphabet,p.controlBound,?_⟩⟩
    intro x
    have run := p.computes (input.encode x)
    change Nonempty (TM2OutputsInTime _ _ _ (1*(input.encode x).length + 2)) at run
    rw [inputSize] at run
    simp only [Nat.zero_mul,Nat.zero_add]
    rw [show time 0 = 1*4294967304+2 from by decide]
    exact run
  | cons c cs ih =>
    obtain ⟨l⟩ := each c
    obtain ⟨r⟩ := ih
    let tm := PhysicalTapeFanout.machine l.machine r.machine
    refine ⟨⟨tm,?_,?_,?_⟩⟩
    · intro k
      rcases k with k | (k | k)
      · exact l.finiteAlphabet k
      · exact r.finiteAlphabet k
      · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
        split <;> infer_instance
    · apply (PhysicalTapeFanout.control l.machine r.machine).le.trans
      exact (Nat.add_le_add_right (Nat.add_le_add l.controlBound r.controlBound) 62).trans (by
        simp only [List.length_cons,Nat.add_mul,Nat.one_mul]; omega)
    · intro x
      let tail : List Bool := cs.foldr (fun i rest => frame (value i x) rest) []
      obtain ⟨left⟩ := l.computes x
      obtain ⟨right⟩ := r.computes x
      have run := PhysicalTapeFanout.outputs l.machine r.machine left right
      change Nonempty (TM2OutputsInTime tm.tm ((machineInput (input.encode x) []).map id)
        (some ((frame (value c x) tail).map id)) _)
      erw [List.map_id,List.map_id]
      change Nonempty (TM2OutputsInTime tm.tm _ (some (frame (value c x) tail))
        (_ + _ + 2*(machineInput (input.encode x) []).length + 2*(value c x).length+2*tail.length+7)) at run
      have inputLen : (machineInput (input.encode x) []).length = 4294967305 := by simp [machineInput,inputSize]
      have tailLen : tail.length = 129*cs.length :=
        framed_length (fun i => value i x) (fun i => size i x) cs
      simp only [inputLen,Nat.zero_mul,Nat.zero_add,tailLen,size] at run
      simp only [Nat.zero_mul,Nat.zero_add,List.length_cons,time_succ]
      unfold perColumn
      convert run using 2; omega

theorem computes (cs : List (Fin a.logCols → Bool)) :
    Nonempty (AffineMachine (14+cs.length*(controlSize FreshDigitArithmetic.program.tm+627252+62))
      0 (time cs.length) BitByteCall.successfulOpening raw (fields a seed cs)) :=
  framed_columns BitByteCall.successfulOpening (word a seed) _ input_length (fun _ _ => List.length_ofFn)
    (fun c => BitByteCall.column a c seed) cs

def valueAt : ℕ → List Bool → Fin Params.v1Modulus
  | 0, bs => Fin.ofNat _ (BitVec.ofBoolListLE (Split.fst bs)).toNat
  | i+1, bs => valueAt i (Split.snd bs)

theorem word_value (c : Fin a.logCols → Bool) (x : Pair) :
    (BitVec.ofBoolListLE (word a seed c x)).toNat = ((a.lane seed).lay.decodeAt x.2 c).val := by
  apply Nat.eq_of_testBit_eq
  intro j
  rw [BitVec.testBit_toNat,BitVec.getLsbD_ofBoolListLE,List.getD_eq_getElem?_getD]
  by_cases h : j < 64
  · simp only [word,List.getElem?_ofFn,dite_eq_left h,Option.getD_some]
  · have small := ((a.lane seed).lay.decodeAt x.2 c).isLt.trans_le (by decide : Params.v1Modulus ≤ 2^64)
    have top : 2^64 ≤ 2^j := Nat.pow_le_pow_right (by decide) (by omega)
    simp only [word,List.getElem?_ofFn,dite_eq_right h,Option.getD_none,Nat.testBit_lt_two_pow (small.trans_le top)]

theorem field_at (cs : List (Fin a.logCols → Bool)) (x : Pair) (j : Fin cs.length) :
    valueAt j.val (fields a seed cs x) = (a.lane seed).lay.decodeAt x.2 cs[j] := by
  induction cs with
  | nil => exact Fin.elim0 j
  | cons c cs ih =>
    refine Fin.cases ?_ (fun i => ?_) j
    · change Fin.ofNat _ (BitVec.ofBoolListLE (Split.fst (frame (word a seed c x) _))).toNat = _
      rw [Split.fst_frame,word_value]
      exact Fin.ext (Nat.mod_eq_of_lt ((a.lane seed).lay.decodeAt x.2 c).isLt)
    · change valueAt i.val (Split.snd (frame _ (fields a seed cs x))) = _
      rw [Split.snd_frame]
      exact ih i

def columns := List.ofFn (binEquiv a.logCols).symm

def assignment (bits : List Bool) (j : Fin (2^a.logCols)) := valueAt j.val bits

theorem relation (x : Pair) :
    (v1LaneLayout a.room seed a.block a.spans).read (assignment a (fields a seed (columns a) x)) =
      (a.relation seed).read x.2 := by
  apply congrArg (v1LaneLayout a.room seed a.block a.spans).read
  funext j
  have room : j.val < (columns a).length := by simp [columns]
  have h := field_at a seed (columns a) x ⟨j.val,room⟩
  change valueAt j.val _ = (a.lane seed).lay.decodeAt x.2 ((columns a)[j.val]'room) at h
  rw [show (columns a)[j.val] = (binEquiv a.logCols).symm j from List.getElem_ofFn _] at h
  exact h

theorem all_columns :
    Nonempty (AffineMachine (14+2^a.logCols*(controlSize FreshDigitArithmetic.program.tm+627252+62))
      0 (time (2^a.logCols)) BitByteCall.successfulOpening raw (fields a seed (columns a))) ∧
    ∀ x, (fields a seed (columns a) x).length = 129*2^a.logCols ∧
      (v1LaneLayout a.room seed a.block a.spans).read (assignment a (fields a seed (columns a) x)) =
        (a.relation seed).read x.2 := by
  have count : (columns a).length = 2^a.logCols := List.length_ofFn
  exact ⟨count ▸ computes a seed (columns a), fun x =>
    ⟨count ▸ framed_length (fun i => word a seed i x) (fun _ => List.length_ofFn) (columns a), relation a seed x⟩⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshColumnBatch
