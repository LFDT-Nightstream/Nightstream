import ProtogaLattice.Proofs.History.Checkpoint.Replay.Witness.Frame
import ProtogaLattice.Proofs.History.Checkpoint.Reference.ParameterRequest
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Address

/-! # Range checks for the little-endian words in a collision witness -/

namespace ProtogaLattice.Exec.IVC.CheckpointWitnessRange
open AdaptiveFoldGame Protocols.IVC LaneCost BytePipeline

abbrev Word := Fin (256 ^ 8)
def bytes (w : Word) := wordBytes 8 w.val
def stream (ws : List Word) := ws.flatMap bytes
def valid (w : Word) := decide (w.val < Params.v1Modulus)

private def program : List (ByteProgram.Expr 8) :=
  [.unary (fun b => CompilerAig.ascii (b == 1))
    (KeyOracleAddress.boundTest (ByteProgram.window 8 0 8 (by decide)) Params.v1Modulus)]

private theorem word_time : Feasible (controlSize (ByteProgram.machine program)) 1 bytes
    (fun w => [CompilerAig.ascii (valid w)]) := by
  have h := ByteProgram.feasible program le_rfl bytes (fun _ => []) (fun w => [CompilerAig.ascii (valid w)])
    (fun w => length_wordBytes 8 w.val) (fun w => by
      simp only [program,List.map_cons,List.map_nil,ByteProgram.eval,KeyOracleAddress.boundTest_eval,
        ByteProgram.window_bytes,ByteProgram.registers_bytes,List.drop_zero,bytes,
        List.take_of_length_le (length_wordBytes 8 w.val).le,wordValue_wordBytes,Nat.mod_eq_of_lt w.isLt]
      cases cmp : decide (w.val < Params.v1Modulus) <;> simp [KeyOracleAddress.flag,valid,cmp])
  simpa only [List.append_nil] using h

theorem flags : PhysicalPolynomial.Computes (fun ws => seedBits (stream ws)) (List.map valid) := by
  apply PhysicalPolynomial.from_bytes
  obtain ⟨a,_,run⟩ := word_time
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨BlockMap.program a.program 8 1⟩,Polynomial.X+2,fun ws => ?_⟩
  have results : ws.flatMap (fun w => [CompilerAig.ascii (valid w)]) = (ws.map valid).map CompilerAig.ascii := by
    induction ws with
    | nil => rfl
    | cons w ws ih => simpa only [List.flatMap_cons,List.map_cons,List.singleton_append] using congrArg (List.cons (CompilerAig.ascii (valid w))) ih
  have h := BlockMap.map_time a.program 8 1 1 bytes (fun w => [CompilerAig.ascii (valid w)])
    (fun w => length_wordBytes 8 w.val) (fun _ => rfl) (by decide) run ws
  refine (congrArg (fun out : List UInt8 => Nonempty (Turing.TM2OutputsInTime (BlockMap.program a.program 8 1).tm (stream ws) (some out) ((Polynomial.X + 2 : Polynomial ℕ).eval (stream ws).length))) results).mp ?_
  obtain ⟨r⟩ := h
  refine ⟨{r with steps_le_m := r.steps_le_m.trans ?_}⟩
  simp only [Polynomial.eval_add,Polynomial.eval_X,Polynomial.eval_ofNat,stream,
    SeededKeyMatrix.uniform_length ws bytes 8 (fun w => length_wordBytes 8 w.val)]
  rw [results,List.length_map,List.length_map]
  omega

private def invalidStep (_ : Unit) (b : Bool) : Unit × Option Bool := ((),if b then none else some false)

private theorem invalid_output (xs : List Bool) : PhysicalBitFilter.output invalidStep () xs = [] ↔ xs.all id := by
  induction xs with
  | nil => simp [PhysicalBitFilter.output]
  | cons b xs ih => cases b <;> simp [invalidStep,PhysicalBitFilter.output,ih]

noncomputable def allFlags : PhysicalBitProgram.Expr :=
  .equal (.charged _ 2 2 _ (PhysicalBitFilter.affine () invalidStep PhysicalBitProgram.raw PhysicalBitProgram.raw _
    (fun _ => rfl)) .input) (.const [])

theorem all_valid : PhysicalPolynomial.Computes (fun ws => seedBits (stream ws)) (fun ws => [ws.all valid]) := by
  have finish (ws : List Word) : allFlags.eval (ws.map valid) = [ws.all valid] := by
    change [decide (PhysicalBitFilter.output invalidStep () (ws.map valid) = [])] = _
    congr 1
    apply Bool.eq_iff_iff.mpr
    rw [decide_eq_true_iff,invalid_output,List.all_map]
    rfl
  exact flags.follow ((funext finish) ▸ PhysicalPolynomial.affine allFlags.compileAtCost (List.map valid))

def rangeValid (bits : List Bool) : Bool :=
  (readOctets bits).any fun data => (Duplex.elemsOfBytes (q := 256^8) data).all valid

theorem range_stream (ws : List Word) : rangeValid (seedBits (stream ws)) = ws.all valid := by
  rw [rangeValid,readOctets_seedBits]
  change (Duplex.elemsOfBytes (Duplex.bytesOfElems ws)).all valid = _
  rw [Circuit.elemsOfBytes_bytesOfElems (by decide : 256^8 ≤ 2^64)]

theorem range_encoding (xs : List (Fin Params.v1Modulus)) :
    rangeValid (seedBits (Duplex.bytesOfElems xs)) = true := by
  let widen (x : Fin Params.v1Modulus) : Word := ⟨x.val,x.isLt.trans_le (by decide)⟩
  have eqn : stream (xs.map widen) = Duplex.bytesOfElems xs := by simp [stream,List.flatMap_map,bytes,Duplex.bytesOfElems,widen]
  rw [← eqn,range_stream,List.all_eq_true]
  intro w hw
  obtain ⟨x,_,rfl⟩ := List.mem_map.mp hw
  exact decide_eq_true x.isLt

private theorem bytes_stream (n : ℕ) (xs : List UInt8) (len : xs.length = 8*n) :
    ∃ ws, stream ws = xs := by
  induction n generalizing xs with
  | zero =>
    have empty : xs = [] := List.length_eq_zero_iff.mp (by omega)
    exact ⟨[],empty.symm⟩
  | succ n ih =>
    have headLen : (xs.take 8).length = 8 := by rw [List.length_take]; omega
    let w : Word := ⟨wordValue (xs.take 8),by have bound := wordValue_lt (xs.take 8); rwa [headLen] at bound⟩
    have headEq : bytes w = xs.take 8 := by
      change wordBytes 8 (wordValue (xs.take 8)) = _
      simpa only [headLen] using wordBytes_wordValue (xs.take 8)
    obtain ⟨ws,tailEq⟩ := ih (xs.drop 8) (by rw [List.length_drop]; omega)
    exact ⟨w :: ws,by change bytes w ++ stream ws = _; rw [headEq,tailEq,List.take_append_drop]⟩

theorem aligned_stream (tape : List Bool) (aligned : tape.length % 64 = 0) :
    ∃ ws, seedBits (stream ws) = tape := by
  obtain ⟨xs,read⟩ := KeyedAccumulatorBreak.readOctets_exists tape (by omega)
  have bits := seedBits_readOctets read
  have len := congrArg List.length bits
  rw [seedBits_length] at len
  obtain ⟨ws,eqn⟩ := bytes_stream (xs.length / 8) xs (by omega)
  exact ⟨ws,eqn ▸ bits⟩

private theorem check_aligned {α : Type} {src payload : α → List Bool}
    (emit : PhysicalPolynomial.Computes src payload) (whole : ∀ a, (payload a).length % 64 = 0) :
    PhysicalPolynomial.Computes src (fun a => [rangeValid (payload a)]) := by
  choose ws eqn using fun a => aligned_stream (payload a) (whole a)
  have check := all_valid.on ws
  change PhysicalPolynomial.Computes (fun a => seedBits (stream (ws a))) (fun a => [(ws a).all valid]) at check
  simp_rw [← range_stream,eqn] at check
  exact emit.follow check

open CheckpointWitnessFrame PhysicalBitProgram FoldProjectionMachine

def readCanonical (tape : List Bool) :=
  (readAligned tape).filter fun p => rangeValid p.2.1 && rangeValid p.2.2

theorem parser_time : PhysicalPolynomial.Computes id (fun tape => output (readCanonical tape)) := by
  let out tape := output (readAligned tape)
  have parsed : PhysicalPolynomial.Computes id out := PhysicalPolynomial.affine word_machine id
  have whole (tape : List Bool) : (Split.fst (out tape)).length % 64 = 0 ∧
      (Split.fst (Split.snd (out tape))).length % 64 = 0 := by
    cases h : readAligned tape with
    | none => simp only [out,h,output]; decide
    | some p =>
      have good := (Option.filter_eq_some_iff.mp h).2
      simpa [out,h,output,aligned] using Bool.and_eq_true_iff.mp good
  have left := check_aligned (payload := fun tape => Split.fst (out tape))
    (parsed.follow (PhysicalPolynomial.affine Expr.input.fst.compileAtCost out)) (fun tape => (whole tape).1)
  have right := check_aligned (payload := fun tape => Split.fst (Split.snd (out tape)))
    (parsed.follow (PhysicalPolynomial.affine Expr.input.snd.fst.compileAtCost out)) (fun tape => (whole tape).2)
  let joined tape := frame [rangeValid (Split.fst (out tape))]
    (frame [rangeValid (Split.fst (Split.snd (out tape)))] (out tape))
  let select := Expr.choice Expr.input.fst (.choice Expr.input.snd.fst Expr.input.snd.snd (.const [])) (.const [])
  have form (tape : List Bool) : select.eval (joined tape) = output (readCanonical tape) := by
    cases h : readAligned tape with
    | none => simp [select,joined,out,h,output,readCanonical,Expr.eval]
    | some p =>
      obtain ⟨b,l,r⟩ := p
      simp only [select,joined,Expr.eval,out,h,output,Split.fst_frame,Split.snd_frame,List.headD_cons,
        readCanonical,Option.filter_some]
      cases rangeValid l <;> cases rangeValid r <;> rfl
  exact (left.frame (right.frame parsed)).follow ((funext form) ▸ PhysicalPolynomial.affine select.compileAtCost joined)

theorem encoding_of_range (tape : List Bool) (whole : tape.length % 64 = 0) (validTape : rangeValid tape) :
    ∃ xs : List (Fin Params.v1Modulus), seedBits (Duplex.bytesOfElems xs) = tape := by
  obtain ⟨ws,rfl⟩ := aligned_stream tape whole
  rw [range_stream,List.all_eq_true] at validTape
  suffices ∀ (words : List Word), (∀ w ∈ words, valid w = true) →
      ∃ xs : List (Fin Params.v1Modulus), Duplex.bytesOfElems xs = stream words by
    obtain ⟨xs,h⟩ := this ws validTape
    exact ⟨xs,congrArg seedBits h⟩
  intro words
  induction words with
  | nil => exact fun _ => ⟨[],rfl⟩
  | cons w words ih =>
    intro ok
    obtain ⟨xs,eqn⟩ := ih (fun v hv => ok v (List.mem_cons_of_mem _ hv))
    let x : Fin Params.v1Modulus := ⟨w.val,of_decide_eq_true (ok w List.mem_cons_self)⟩
    exact ⟨x::xs,by change bytes w ++ Duplex.bytesOfElems xs = bytes w ++ stream words; rw [eqn]⟩

open CheckpointWitnessFrame in
theorem canonical_parts {tape : List Bool} {p : Parts} (h : readCanonical tape = some p) :
    wire p = tape ∧ ∃ x y : List (Fin Params.v1Modulus),
      seedBits (Duplex.bytesOfElems x) = p.2.1 ∧ seedBits (Duplex.bytesOfElems y) = p.2.2 := by
  obtain ⟨alignedParts,inRange⟩ := Option.filter_eq_some_iff.mp h
  obtain ⟨parsed,whole⟩ := Option.filter_eq_some_iff.mp alignedParts
  obtain ⟨lx,ly⟩ := Bool.and_eq_true_iff.mp whole
  obtain ⟨rx,ry⟩ := Bool.and_eq_true_iff.mp inRange
  obtain ⟨x,hx⟩ := encoding_of_range _ (of_decide_eq_true lx) rx
  obtain ⟨y,hy⟩ := encoding_of_range _ (of_decide_eq_true ly) ry
  exact ⟨(read_iff ..).mp parsed,x,y,hx,hy⟩

end ProtogaLattice.Exec.IVC.CheckpointWitnessRange
