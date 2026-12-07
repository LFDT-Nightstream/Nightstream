import ProtogaLattice.Implementation.IVC.Scheme.Update.Fresh.ColumnBatch

/-!
# Canonical state and application witness fields in the recursive successor
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshStateWitness

open Protocols.IVC Circuit PhysicalTapeUpdate PhysicalBitProgram FoldProjectionMachine FreshColumnBatch Turing
attribute [local instance] fact_nonSquare_v1

def unframeStep (payload b : Bool) : Bool × Option Bool :=
  if payload then (false,some b) else (b,none)

theorem unframe_word (bs tail : List Bool) :
    PhysicalBitFilter.output unframeStep false (frame bs tail) =
      bs ++ PhysicalBitFilter.output unframeStep false tail := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    change b :: PhysicalBitFilter.output unframeStep false (frame bs tail) = _
    rw [ih]; rfl

theorem unframe_fields {ι : Type} (word : ι → List Bool) (cs : List ι) :
    PhysicalBitFilter.output unframeStep false (cs.foldr (fun c rest => frame (word c) rest) []) =
      cs.flatMap word := by
  induction cs with
  | nil => rfl
  | cons i cs ih => rw [List.foldr_cons,List.flatMap_cons,unframe_word,ih]

variable (a : Application) (seed : List UInt8)

def columnLimit := v1LaneFirstColumn + a.block.k

theorem room : columnLimit a ≤ 2^a.logCols := by
  have h := a.fits.2.1
  rw [v1_laneFirstColumn] at h
  exact h

def statePos (i : Fin 4) : Fin (2^a.logCols) :=
  ⟨26+i.val,by have := room a; have := i.isLt; unfold columnLimit v1LaneFirstColumn at *; omega⟩

def witnessPos (i : Fin (4+a.block.k)) : Fin (2^a.logCols) :=
  ⟨if i.val < 4 then 30+i.val else v1LaneFirstColumn+(i.val-4),by
    have := room a; have := i.isLt; split <;> unfold columnLimit v1LaneFirstColumn at * <;> omega⟩

def column (j : Fin (2^a.logCols)) := (binEquiv a.logCols).symm j

theorem state_read (x : Pair) (i : Fin 4) :
    ((a.relation seed).read x.2).1.zi i = (a.lane seed).lay.decodeAt x.2 (column a (statePos a i)) := by
  let base := v1LaneBase a.room seed a.block a.spans
  let env := circuitEnv ((a.lane seed).lay.decodeLaneC x.2)
  change ((laneInputForms (laneFprimeShape base a.room)).zi i).eval env = _
  apply (laneZi_eval base a.room env i).trans
  change Poseidon2.zAt _ ((17+i.val)+9) = _
  rw [show (17+i.val)+9 = (statePos a i).val by change _ = 26+i.val; omega]
  exact dite_eq_left (statePos a i).isLt

theorem witness_read (x : Pair) (i : Fin (4+a.block.k)) :
    ((a.relation seed).read x.2).1.witness i = (a.lane seed).lay.decodeAt x.2 (column a (witnessPos a i)) := by
  let base := v1LaneBase a.room seed a.block a.spans
  let stop := laneFprimeEnd base a.room 6 v1_hk
  change Poseidon2.zAt _ (blockColumn 4 17 stop (1+4+i.val)+9) = _
  have pos : blockColumn 4 17 stop (1+4+i.val)+9 = (witnessPos a i).val := by
    have h : 1+4+4+stop = v1LaneFirstColumn := v1_laneFirstColumn a.room seed a.block a.spans
    change blockColumn 4 17 stop (1+4+i.val)+9 = if i.val < 4 then _ else _
    unfold blockColumn
    split <;> split <;> omega
  rw [pos]
  exact dite_eq_left (witnessPos a i).isLt

theorem encoded_word (v : ℕ) :
    seedBits (wordBytes 8 v) = List.ofFn (fun i : Fin 64 => v.testBit i.val) := by
  let byte (i : Fin 8) := UInt8.ofNat (v / 256^i.val)
  have bytes : List.ofFn byte = wordBytes 8 v := by
    apply List.ext_getElem?
    intro k
    by_cases h : k < 8
    · rw [List.getElem?_ofFn,dite_eq_left h,getElem?_wordBytes v h]
    · rw [List.getElem?_eq_none (by simp only [List.length_ofFn]; omega),
        List.getElem?_eq_none (by rw [length_wordBytes]; omega)]
  rw [← bytes]
  change List.flatMap _ (List.ofFn byte) = _
  rw [List.flatMap_def,List.map_ofFn]
  simp only [Function.comp_def]
  apply List.ext_getElem?
  intro k
  by_cases h : k < 64
  · let j : Fin 8 := ⟨k/8,by omega⟩
    have e := getElem?_flatten_ofFn (fun i : Fin 8 => List.ofFn fun t : Fin 8 => (byte i).toBitVec.getLsbD t.val)
      (fun _ => List.length_ofFn) j (Nat.mod_lt k (by decide : 0 < 8))
    have pos : j.val*8+k%8 = k := by dsimp [j]; omega
    rw [pos,List.getElem?_ofFn,dite_eq_left (Nat.mod_lt k (by decide : 0<8))] at e
    rw [e,List.getElem?_ofFn,dite_eq_left h]
    change some ((BitVec.ofNat 8 (v / 256^(k/8))).getLsbD (k%8)) = _
    rw [BitVec.getLsbD_ofNat,decide_eq_true (Nat.mod_lt _ (by decide : 0 < 8)),Bool.true_and,
      show (256:ℕ)^(k/8) = 2^(8*(k/8)) by rw [pow_mul]; rfl,Nat.testBit_div_two_pow,Nat.mod_add_div]
  · rw [List.getElem?_eq_none (by rw [length_flatten_ofFn _ (fun _ => List.length_ofFn)]; omega),
      List.getElem?_eq_none (by rw [List.length_ofFn]; omega)]

def fieldTime (n : ℕ) := time n + 4*(129*n) + 6
noncomputable def fieldControl (n : ℕ) :=
  14+n*(controlSize FreshDigitArithmetic.program.tm+627252+62) +
    controlSize (PhysicalBitFilter.machine false unframeStep).tm + 43

theorem field_vector {n : ℕ} (pos : Fin n → Fin (2^a.logCols)) (v : Pair → Fin n → Fin Params.v1Modulus)
    (reads : ∀ x i, v x i = (a.lane seed).lay.decodeAt x.2 (column a (pos i))) :
    Nonempty (AffineMachine (fieldControl n) 0 (fieldTime n) BitByteCall.successfulOpening raw
      (fun x => seedBits (encodeFn (fun z : Fin Params.v1Modulus => wordBytes 8 z.val) n (v x)))) := by
  let cs := List.ofFn (fun i => column a (pos i))
  obtain ⟨p⟩ := FreshColumnBatch.computes a seed cs
  obtain ⟨q⟩ := PhysicalBitFilter.affine false unframeStep raw raw _ (fun _ => rfl)
  let tm := PhysicalTapeSequence.machine p.machine q.machine
  refine ⟨⟨tm,?_,?_,?_⟩⟩
  · intro k
    rcases k with k | (k | k)
    · exact p.finiteAlphabet k
    · exact q.finiteAlphabet k
    · change Finite (if (k : ℕ) < 2 then Option Bool else Bool)
      split <;> infer_instance
  · apply (PhysicalTapeSequence.control p.machine q.machine).le.trans
    have count : cs.length = n := List.length_ofFn
    have hp := p.controlBound.trans (congrArg (fun k => 14+k*(controlSize FreshDigitArithmetic.program.tm+627252+62)) count).le
    exact Nat.add_le_add_right (Nat.add_le_add hp q.controlBound) _
  · intro x
    obtain ⟨first⟩ := p.computes x
    obtain ⟨last⟩ := q.computes (fields a seed cs x)
    have run := PhysicalTapeSequence.outputs p.machine q.machine first last
    have data : PhysicalBitFilter.output unframeStep false (fields a seed cs x) =
        seedBits (encodeFn (fun z : Fin Params.v1Modulus => wordBytes 8 z.val) n (v x)) := by
      rw [fields,unframe_fields]
      simp only [cs,List.flatMap_def,List.map_ofFn,Function.comp_def,seedBits,encodeFn,List.map_flatten,
        List.flatten_flatten]
      apply congrArg List.flatten
      apply congrArg List.ofFn
      funext i
      change word a seed (column a (pos i)) x = seedBits (wordBytes 8 (v x i).val)
      rw [encoded_word,reads]; rfl
    have length := framed_length (fun c => word a seed c x) (fun _ => List.length_ofFn) cs
    change (fields a seed cs x).length = _ at length
    rw [show cs.length = n from List.length_ofFn] at length
    change Nonempty (TM2OutputsInTime tm.tm _ (some ((PhysicalBitFilter.output unframeStep false
      (fields a seed cs x)).map q.machine.outputAlphabet.symm)) _) at run
    erw [data] at run
    have bound := show 0*(BitByteCall.successfulOpening.encode x).length+time cs.length +
        (2*(fields a seed cs x).length+2) + 2*(fields a seed cs x).length+4 = 0*(BitByteCall.successfulOpening.encode x).length+fieldTime n by
      rw [show cs.length = n from List.length_ofFn,length,fieldTime]
      omega
    exact bound ▸ run

theorem history_fields :
    Nonempty (AffineMachine (fieldControl 4) 0 (fieldTime 4) BitByteCall.successfulOpening
      (CanonicalStageWire.state a seed) (fun x => ((a.relation seed).read x.2).1.zi)) ∧
    Nonempty (AffineMachine (fieldControl (4+a.block.k)) 0 (fieldTime (4+a.block.k))
      BitByteCall.successfulOpening (CanonicalStageWire.witness a seed)
      (fun x => ((a.relation seed).read x.2).1.witness)) := by
  constructor
  · obtain ⟨m⟩ := field_vector a seed (statePos a) _ (state_read a seed)
    exact ⟨⟨m.machine,m.finiteAlphabet,m.controlBound,m.computes⟩⟩
  · obtain ⟨m⟩ := field_vector a seed (witnessPos a) _ (witness_read a seed)
    exact ⟨⟨m.machine,m.finiteAlphabet,m.controlBound,m.computes⟩⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FreshStateWitness
