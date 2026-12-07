import ProtogaLattice.Implementation.Folding.Lane.Prover.Snapshot.Encoding

/-!
# Recovering the bounded data that determine an honest fold
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.FoldProverSnapshot

open CompilerModel CompilerCCS FoldProverInput VerifierCompact

def fields (p : ProverInput) := fieldWords p.state.zi ++ fieldWords p.state.fresh.2

theorem field_count (p : ProverInput) : (fields p).length = 12 := by
  simp only [fields,fieldWords,List.length_append,List.length_map,List.length_ofFn]; rfl

abbrev Opening := Fin (2^19) → RqC Q 64

def publicState (p : ProverInput) : VerifierCompact.State :=
  fun i => p.state.fresh.2 ⟨i.val, by change i.val < 4+4; exact i.isLt⟩

structure Agrees (a b : ProverInput) : Prop where
  seed : a.setup.seed = b.setup.seed
  digest : a.setup.lane.pp = b.setup.lane.pp
  index : wordBytes 8 a.state.run.index = wordBytes 8 b.state.run.index
  accumulator : (a.state.run.acc : Acc) = b.state.run.acc
  runningOpening : (a.state.run.w : Opening) = b.state.run.w
  state : publicState a = publicState b
  freshOpening : (a.state.w : Opening) = b.state.w
  circuit : FoldProverContext.circuit a.setup = FoldProverContext.circuit b.setup
  layout : a.setup.app.spans = b.setup.app.spans

set_option maxHeartbeats 1500000 in
set_option maxRecDepth 10000 in
theorem readback (a b : ProverInput) (same : bytes a = bytes b) : Agrees a b := by
  unfold bytes at same
  have seedLen : (List.ofFn a.setup.seed).length = (List.ofFn b.setup.seed).length := by simp
  have seeds := split_fixed seedLen same
  have digests := split_fixed ((VerifierWireSize.digest_length a.setup).trans (VerifierWireSize.digest_length b.setup).symm) seeds.2
  have indices := split_fixed ((length_wordBytes 8 _).trans (length_wordBytes 8 _).symm) digests.2
  have tail := indices.2
  simp only [indexTail,List.append_assoc] at tail
  have words := split_bits ((field_count a).trans (field_count b).symm) tail
  have stateSize (p : ProverInput) : (fieldWords p.state.zi).length = 4 := by simp only [fieldWords,List.length_map,List.length_ofFn]; rfl
  have states := split_fixed ((stateSize a).trans (stateSize b).symm) words.1
  have accSize (p : ProverInput) : (laneAccBytes p.state.run.acc).length = 15824 := by rw [accumulator_size]
  have acc := split_fixed ((accSize a).trans (accSize b).symm) words.2
  have length (n : ℕ) (x y : Fin n → RqC Q 64) : (RqC.encodeVec x).length = (RqC.encodeVec y).length := by simp only [RqC.length_encodeVec]
  have op := split_fixed (length _ a.state.run.w b.state.run.w) acc.2
  have cm := split_fixed (length _ a.state.fresh.1 b.state.fresh.1) op.2
  have fr := split_fixed (length _ a.state.w b.state.w) cm.2
  have setup := FoldProverContext.readback a.setup b.setup fr.2
  exact ⟨List.ofFn_injective seeds.1,digests.1,indices.1,acc_injective acc.1,ring_vec_injective _ op.1,
    @fieldWords_injective 8 (publicState a) (publicState b) states.2,ring_vec_injective _ fr.1,setup.1,setup.2⟩

end ProtogaLattice.Exec.IVC.LaneCost.FoldProverSnapshot
