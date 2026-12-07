import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.Descriptor

/-! # Encoding the kind-14 key-request header -/

namespace ProtogaLattice.Exec.IVC.CheckpointParameterExponent
open Protocols.IVC AdaptiveFoldGame PhysicalBitProgram Kind14Arguments
open Circuit (v1LaneFirstColumn)

noncomputable def compareLowBits (bound : ℕ) : ℕ → Expr
  | 0 => .const [true]
  | i+1 =>
    let bit := PhysicalOpeningParts.drop i .input
    if bound.testBit i then .choice bit (compareLowBits bound i) (.const [true])
    else .choice bit (.const [false]) (compareLowBits bound i)

theorem bit_at_offset (n i : ℕ) : (n.bits.drop i).headD false = n.testBit i := by
  rw [Nat.testBit_eq_inth,List.getI_eq_getElem?_getD,List.headD_eq_head?_getD,List.head?_drop]
  rfl

theorem mod_next_power (n i : ℕ) : n % 2^(i+1) = n % 2^i + (if n.testBit i then 2^i else 0) := by
  have h := Nat.mod_lt (n / 2^i) (by decide : 0 < 2)
  rw [Nat.mod_pow_succ,Nat.testBit_eq_decide_div_mod_eq]
  rcases (show n / 2^i % 2 = 0 ∨ n / 2^i % 2 = 1 by omega) with eqn|eqn <;> simp [eqn]

theorem compare_low_bits (n bound i : ℕ) :
    (compareLowBits bound i).eval n.bits = [decide (n % 2^i ≤ bound % 2^i)] := by
  induction i with
  | zero => simp [compareLowBits,Expr.eval,Nat.mod_one]
  | succ i ih =>
    have hn := Nat.mod_lt n (Nat.two_pow_pos i)
    have hb := Nat.mod_lt bound (Nat.two_pow_pos i)
    rw [compareLowBits,mod_next_power n,mod_next_power bound]
    cases b : bound.testBit i <;> cases a : n.testBit i <;>
      simp only [a,Bool.false_eq_true,ite_false,ite_true,Expr.eval.eq_6,PhysicalOpeningParts.drop,
        Expr.eval.eq_12,Expr.eval.eq_1,bit_at_offset,Expr.eval.eq_5,ih,Nat.add_zero]
    · simp [show ¬ n % 2^i + 2^i ≤ bound % 2^i by omega]
    · simp [show n % 2^i ≤ bound % 2^i + 2^i by omega]
    · simp

noncomputable def choose (start : ℕ) : ℕ → Expr
  | 0 => .const (seedBits (CompilerModel.bits [start]))
  | fuel+1 => .choice (compareLowBits (2^start - v1LaneFirstColumn) 25) (.const (seedBits (CompilerModel.bits [start])))
      (choose (start+1) fuel)

theorem choose_exponent (k goal start fuel : ℕ) (fit : k < 2^25)
    (range : 17 ≤ start ∧ start+fuel ≤ 25) (between : start ≤ goal ∧ goal ≤ start+fuel)
    (spec : ∀ i, start ≤ i → i ≤ start+fuel → (goal ≤ i ↔ v1LaneFirstColumn+k ≤ 2^i)) :
    (choose start fuel).eval k.bits = seedBits (CompilerModel.bits [goal]) := by
  induction fuel generalizing start with
  | zero =>
    obtain rfl : goal = start := by omega
    rfl
  | succ fuel ih =>
    have head : v1LaneFirstColumn ≤ 2^start :=
      (by decide : v1LaneFirstColumn ≤ 2^17).trans (Nat.pow_le_pow_right (by decide) range.1)
    have powle : 2^start ≤ 2^25 := Nat.pow_le_pow_right (by decide) (by omega)
    have threshold : 2^start-v1LaneFirstColumn < 2^25 := by unfold v1LaneFirstColumn; omega
    rw [choose,Expr.eval.eq_6,compare_low_bits,Nat.mod_eq_of_lt fit,Nat.mod_eq_of_lt threshold,List.headD_cons]
    by_cases stop : k ≤ 2^start-v1LaneFirstColumn
    · have eqn : goal = start := by have h := (spec start le_rfl (by omega)).mpr (by omega); omega
      simp [stop,eqn,Expr.eval]
    · have more : start < goal := by
        by_contra! early
        have h := (spec start le_rfl (by omega)).mp early
        omega
      simpa only [stop,decide_false,Bool.false_eq_true,ite_false] using
        ih (start+1) ⟨by omega,by omega⟩ ⟨by omega,by omega⟩ (fun i lo hi => spec i (by omega) (by omega))

noncomputable def header := PhysicalOpeningParts.append
  (.seq Expr.input.snd.snd (choose 17 8)) CheckpointParameterDescriptor.dimensions

theorem header_words (bs : List Bool) (s : Kind14History.Submission) (valid : decode bs = some s) :
    header.eval bs = seedBits (CompilerModel.bits [s.app.logCols,s.app.block.k,s.app.block.rows.length]) := by
  rw [header,PhysicalOpeningParts.append_eval,Expr.eval.eq_13,CheckpointParameterDescriptor.dimension_words bs s valid]
  obtain ⟨v,rfl,ok⟩ := (decode_iff bs s).mp valid
  have k : Expr.input.snd.snd.eval (encoding.encode v) = CanonicalStageWire.nat.encode v.block.k := by
    change Split.snd (Split.snd (FoldProjectionMachine.frame _ (FoldProjectionMachine.frame _ _))) = _
    rw [Split.snd_frame,Split.snd_frame]
  obtain ⟨fit,_,lo,hi⟩ := CheckpointParameterDescriptor.bounds v s ok
  obtain ⟨_,_,expo,_,_⟩ := (check_iff v s).mp ok
  rw [k,FreshCounter.canonical_bits,choose_exponent v.block.k s.app.logCols 17 8 fit (by decide) ⟨lo,hi⟩]
  · exact (List.flatMap_append ..).symm.trans (congrArg seedBits (List.flatMap_append ..).symm)
  · intro i start _
    rw [expo,Arguments.exponent,max_le_iff,Nat.clog_le_iff_le_pow (by decide : 1 < 2)]
    simp [start]

end ProtogaLattice.Exec.IVC.CheckpointParameterExponent
