import ProtogaLattice.Proofs.IVC.Scheme.Update.SharedRecursiveUpdate

/-! # Shared F′ field readers for applications selected after setup

DR-033 places the application spans after the fixed F′ prefix. -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveUpdateFields
open Circuit FreshColumnBatch FreshColumnRead
attribute [local instance] fact_nonSquare_v1
variable (a b : Application) (s t : List UInt8) (x : Pair)

def position (a : Application) (n : ℕ) (h : n < v1LaneFirstColumn) : Fin (2^a.logCols) :=
  ⟨n,(h.trans_le (Nat.le_add_right ..)).trans_le (FreshStateWitness.room a)⟩

def readDigits (width : ℕ) (bits : List Bool) : Fin Params.v1Modulus :=
  sumFin fun i : Fin width => Fin.ofNat _ (3 ^ i.val) *
    FreshCoefficientRead.digit ((bits.drop (64*i.val)).take 64)

theorem head_value (n : ℕ) (pos : 0 < n) (inside : n < v1LaneFirstColumn) :
    (a.lane s).lay.decodeLaneC x.2 (position a n inside) =
    (b.lane t).lay.decodeLaneC x.2 (position b n inside) := by
  let col (v : Application) := (binEquiv v.logCols).symm (position v n inside)
  have nonzero (v : Application) : col v ≠ (fun _ => false) := by
    intro h
    have z := (binEquiv_eq_zero_iff _ _).mpr h
    exact (Nat.ne_of_gt pos) (by simpa only [col,Equiv.apply_symm_apply,position] using z)
  have place (v : Application) : spanPlace 41 v1LaneFirstColumn v.spans (binEquiv _ (col v)) =
      (41*(n-1),41) := by simp only [col,Equiv.apply_symm_apply,position,spanPlace,ite_eq_right (Nat.ne_of_gt pos),ite_eq_left inside]
  have decode (v : Application) (seed : List UInt8) :
      (v.lane seed).lay.decodeLaneC x.2 (position v n inside) =
      value v (col v) (packed v (col v) (.inl x)) := (assignment v _ seed x.1 x.2).symm
  have raw (v : Application) : value v (col v) (packed v (col v) (.inl x)) =
      readDigits ((layout v).span.width (col v)) (packed v (col v) (.inl x)) := by
    unfold value
    rw [ite_eq_right (nonzero v)]
    rfl
  rw [decode,decode,raw,raw]
  simp only [packed,start,FreshColumnRead.width,layout,spanLayoutC_width_apply,spanWidth,place]

theorem words (start count : ℕ) (bound : 9+start+count ≤ v1LaneFirstColumn) :
    FreshSlotFields.words (circuitEnv ((a.lane s).lay.decodeLaneC x.2)) start count =
    FreshSlotFields.words (circuitEnv ((b.lane t).lay.decodeLaneC x.2)) start count := by
  apply congrArg (encodeFn (fun z : Fin Params.v1Modulus => wordBytes 8 z.val) count)
  funext i
  let n := start+i.val+9
  have inside : n < v1LaneFirstColumn := by have := i.isLt; dsimp [n]; omega
  have room (v : Application) : n < 2^v.logCols := (position v n inside).isLt
  change Poseidon2.zAt _ n = Poseidon2.zAt _ n
  rw [Poseidon2.zAt,Poseidon2.zAt,dite_eq_left (room a),dite_eq_left (room b)]
  exact head_value a b s t x n (by dsimp [n]; omega) inside

theorem iteration : FreshCounter.counter a s x = FreshCounter.counter b t x := by
  rw [FreshCounter.counter_read,FreshCounter.counter_read]
  exact congrArg Fin.val (head_value a b s t x 21 (by decide) (by decide))

theorem hashInput : FreshHashInput.encoded a s (FreshHashInput.value a s x) =
    FreshHashInput.encoded b t (FreshHashInput.value b t x) := by
  have iter (v : Application) (u : List UInt8) :
      (FreshHashInput.value v u x).iteration = FreshCounter.counter v u x + 1 := rfl
  simp only [FreshHashInput.encoded,FreshHashInput.running_words,FreshHashInput.key_words,
    FreshHashInput.initial_words,FreshHashInput.current_words,iter,iteration a b s t x,
    words a b s t x 70298 1978 (by decide),words a b s t x 8 4 (by decide),
    words a b s t x 13 4 (by decide),words a b s t x 21 4 (by decide)]

theorem predecessor : (a.lane s).clearProofBytes (FreshPriorFields.predecessor a s x) =
    (b.lane t).clearProofBytes (FreshPriorFields.predecessor b t x) := by
  apply (FreshPriorFields.clearProof a s x x.1).trans
  apply Eq.trans _ (FreshPriorFields.clearProof b t x x.1).symm
  rw [FreshPriorFields.payload_words,FreshPriorFields.payload_words,words a b s t x 25 3818 (by decide)]

theorem state (i : Fin 4) : ((a.relation s).read x.2).1.zi i = ((b.relation t).read x.2).1.zi i := by
  rw [FreshStateWitness.state_read a s x i,FreshStateWitness.state_read b t x i]
  exact head_value a b s t x (26+i.val) (by omega) (by have := i.isLt; unfold v1LaneFirstColumn; omega)

def reference : Application :=
  let h8 : 4+4 < 2^17 := by decide
  ⟨17,h8,chainApp.block,chainApp.block.fields,laneFprimeOn_v1_fits h8 le_rfl⟩

theorem shared_hash : ∃ bits : Pair → List Bool, FreshHashInput.Reads FreshHashInput.hashBound bits ∧
    ∀ (v : Application) (u : List UInt8) (p : Pair),
      bits p = (CanonicalStageWire.hashInput v u).encode (FreshHashInput.value v u p) := by
  refine ⟨_,FreshHashInput.data reference [],?_⟩
  intro v u p
  exact (hashInput reference v [] u p).trans (FreshHashInput.canonical v u _)

theorem shared_predecessor : ∃ bits : Pair → List Bool,
    PhysicalBitProgram.At FreshPriorFields.predecessorCost BitByteCall.successfulOpening PhysicalBitProgram.raw bits ∧
    ∀ (v : Application) (u : List UInt8) (p : Pair),
      bits p = seedBits ((v.lane u).clearProofBytes (FreshPriorFields.predecessor v u p)) := by
  exact ⟨_,FreshPriorFields.predecessor_machine reference [],fun v u p => congrArg seedBits (predecessor reference v [] u p)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveUpdateFields
