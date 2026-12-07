import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.ReplyScan

/-! # Byte-machine cost of constructing a complete programmed DR-011 reply -/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine

open IdealDR011 Protocols.IVC BytePipeline ByteProgram
open KeyOracleRawMachine (serialize)
open KeyOracleReplyGate (enabled)

abbrev Input := Stream × Coefficients

private def word (w : IdealDR011.Word) : KeyOracleReplyStep.Word := ⟨wordBytes 8 w.val,length_wordBytes ..⟩
private def raw (p : Input) := List.ofFn fun i => word (p.1 i)
private def coeff (p : Input) := List.ofFn fun i => word (IdealDR011.liftCoeff (p.2 i))
private def pool (p : Input) := (KeyOracleReply.coefficients p.2).flatten

private theorem raw_blocks (p : Input) : (raw p).map Subtype.val = KeyOracleReply.blocks p.1 := by
  simp only [raw,KeyOracleReply.blocks,List.ofFn_eq_map,List.map_map]; rfl

private theorem coeff_blocks (p : Input) : (coeff p).map Subtype.val = KeyOracleReply.coefficients p.2 := by
  rw [coeff,List.map_ofFn]; rfl

private theorem raw_tape (p : Input) : (raw p).flatMap Subtype.val = serialize p.1 := by
  simp only [raw,serialize,words,List.ofFn_eq_map,List.flatMap_map]; rfl

private theorem coeff_tape (p : Input) : (coeff p).flatMap Subtype.val = pool p := by
  rw [List.flatMap_def,coeff_blocks]; rfl

private theorem pool_size (p : Input) : (pool p).length = 512 := by
  rw [← coeff_tape,SeededKeyMatrix.uniform_length _ _ 8 (fun w => w.property)]
  change (List.ofFn _).length*8 = 512
  rw [List.length_ofFn]

private theorem raw_size (p : Input) : (serialize p.1).length = 672 := by
  rw [← raw_tape,SeededKeyMatrix.uniform_length _ _ 8 (fun w => w.property)]
  change (List.ofFn _).length*8 = 672
  rw [List.length_ofFn]

def input (p : Input) := serialize p.1 ++ pool p

private def tagged (p : Input) := enabled p.1 :: input p
private abbrev enough (p : Input) : Prop := 64 ≤ (accepted (rejected p.1)).length
private instance (p : Input) : Decidable (enough p) := inferInstanceAs (Decidable (64 ≤ _))

private def queue (p : Input) : KeyOracleReplyStep.Queue :=
  ⟨if enough p then 64 else 0,pool p,pool_size p⟩

private def setup := Expr.unary (fun b => if b=1 then 64 else 0) (.reg 0) ::
  window 1185 673 512 (by decide) ++ window 1185 1 672 (by decide)

private theorem prepare : Feasible 316000 1 tagged (fun p => (queue p).bytes ++ (raw p).flatMap Subtype.val) := by
  have size (p : Input) : (tagged p).length = 1185 := by simp [tagged,input,raw_size,pool_size]
  have bound : controlSize (machine setup) ≤ 316000 := by
    rw [control_size]; simp only [setup,List.map_cons,List.map_append,List.sum_cons,List.sum_append,window_nodes]; decide
  have correct (p : Input) : setup.map (eval (registers (tagged p) (size p))) = (queue p).bytes ++ (raw p).flatMap Subtype.val := by
    have tail : ((tagged p).drop 673).take 512 = pool p := by
      simp only [tagged,List.drop_succ_cons,input]
      rw [List.drop_left' (raw_size p),List.take_of_length_le (pool_size p).le]
    have head : ((tagged p).drop 1).take 672 = serialize p.1 := List.take_left' (raw_size p)
    have gate : registers (tagged p) (size p) 0 = enabled p.1 := rfl
    simp only [setup,List.map_cons,List.map_append,eval,window_bytes,registers_bytes,tail,head,gate,raw_tape]
    change (if enabled p.1 = 1 then 64 else 0) :: _ = _
    by_cases h : 64 ≤ (accepted (rejected p.1)).length <;> simp [enabled,KeyOracleAddress.flag,queue,enough,h,KeyOracleReplyStep.Queue.bytes]
  simpa only [List.append_nil] using feasible setup bound tagged (fun _ => []) _ size correct

private theorem output (p : Input) : KeyOracleReplyScan.run (queue p) (raw p) =
    serialize (KeyOracleSimulator.replaceWords p.1 p.2) := by
  rw [← KeyOracleReply.programmed]
  have len : (KeyOracleReply.coefficients p.2).length = 64 := List.length_ofFn
  have mask : ((KeyOracleReply.blocks p.1).filter (fun b => wordValue b < Params.v1Modulus)).length =
      (accepted (rejected p.1)).length := by
    rw [KeyOracleReply.blocks,List.filter_map,List.length_map,accepted]
    apply congrArg List.length
    apply List.filter_congr
    intro i _
    simp [KeyOracleReply.encodeWord,rejected]
    rw [wordValue_wordBytes,Nat.mod_eq_of_lt (show (p.1 i).val < 256^8 from (p.1 i).isLt)]
  rw [KeyOracleReply.response,len,mask]
  by_cases h : enough p
  · rw [ite_eq_left h,KeyOracleReplyScan.run_fill (raw p) (coeff p) _ (by simp [queue,h,coeff]) (by rw [coeff_tape]; exact List.prefix_refl _),
      raw_blocks,coeff_blocks]
  · rw [ite_eq_right h,KeyOracleReplyScan.run_fill (raw p) [] _ (by simp [queue,h]) (by simp)]
    have no (xs : List KeyOracleReply.Block) : KeyOracleReply.fill xs [] = xs := by cases xs <;> rfl
    rw [List.map_nil,no,raw_blocks]

theorem feasible_reply : Feasible 24535168 679 input
    (fun p => serialize (KeyOracleSimulator.replaceWords p.1 p.2)) := by
  have gate := KeyOracleReplyGate.test (fun p : Input => p.1) pool
  have scan := KeyOracleReplyScan.scan 84 queue raw (fun _ => List.length_ofFn)
  have run := (gate.thenRun prepare).thenRun scan
  simp only [output] at run
  exact run

theorem programmed_machine : computesWithin 24535168 input
    (fun p => serialize (KeyOracleSimulator.replaceWords p.1 p.2)) (fun _ => 679) :=
  ByteProgram.realizes feasible_reply

end ProtogaLattice.Exec.IVC.LaneCost.KeyOracleReplyMachine
