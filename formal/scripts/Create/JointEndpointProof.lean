import scripts.Create.JointTemplate
import ProtogaLattice.Implementation.Nebula.Circuit.JointCommitted
import ProtogaLattice.Implementation.Nebula.Circuit.JointHistory
import tests.Meta.AxiomAudit

namespace CreateHistory.JointCircuit.Endpoint

open ProtogaLattice.Exec Circuit Memory
open ProtogaLattice.Protocols.Memory Unified
open JointProgram

variable {p : Geometry} (prog : Joint.Program) (rom : Joint.Rom p)

def layout (p : Geometry) (mode : Mode) (bits : ℕ) : Layout :=
  ⟨mode,p.romSize,p.ramSize,p.bOps,prog.width,prog.inputWidth,bits⟩

def words (z : Memory.Env) (xs : Array Linear) : List F :=
  xs.toList.map fun f => f.eval z

theorem words_append (z : Memory.Env) (xs ys : Array Linear) :
    words z (xs ++ ys) = words z xs ++ words z ys := by
  simp [words]

theorem header (z : Memory.Env) (mode : Mode) (bits : ℕ) :
    let l := layout prog p mode bits
    let data : Vector ℕ l.rom := Vector.ofFn fun i => (rom i).val
    words z (concrete l data).header = Joint.Committed.header prog rom := by
  simp [words,concrete,layout,Joint.Committed.header,Joint.programDigest,
    Lin.eval_ofConst,Function.comp_def,Domain.tag]

theorem specialized_header (z : Memory.Env) (mode : Mode) (bits : ℕ) :
    let l := layout prog p mode bits
    let data : Vector ℕ l.rom := Vector.ofFn fun i => (rom i).val
    words z (specialize (prepare l) data).header = Joint.Committed.header prog rom := by
  intro l data
  rw [specialize_eq]
  exact header prog rom z mode bits

theorem full_root (s : Fin prog.width → F) (m : Machine) (same : Joint.Matches rom m) :
    List.ofFn (Joint.boundary p prog.inputWidth (s,image p m)) =
      Joint.digest Domain.boundary.tag
        (Joint.Committed.header prog rom ++ Joint.Committed.ramWords p (image p m) ++ List.ofFn s) := by
  let cells := List.ofFn (image p m)
  have len : cells.length = p.romSize + p.ramSize := List.length_ofFn
  have first : (cells.take p.romSize).length = p.romSize := by simp [len]
  have last : (cells.drop p.romSize).length = p.ramSize := by simp [len]
  have fixed : Joint.digest Domain.rom.tag ((cells.take p.romSize).map natWord) =
      Joint.programDigest rom := same.digest_eq
  change List.ofFn (fun i : Fin 4 => (Joint.root p.bOps prog.inputWidth (cells.take p.romSize)
    (cells.drop p.romSize) (List.ofFn s)).getD i.val 0) = _
  rw [Joint.root,first,last,List.length_ofFn,Joint.Committed.header,← fixed,
    WholeRun.RunHonest.ofFn_getD _ 0 (Joint.digest_length _ _)]
  rfl

theorem digest_words (tag : ℕ) (xs : List F) :
    List.ofFn (Joint.Endpoints.hash tag xs) = Joint.digest tag xs :=
  WholeRun.RunHonest.ofFn_getD _ 0 (Joint.digest_length _ _)

def root (mode : Mode) (s : Fin prog.width → F) (m : Machine) : Joint.Endpoints.Root :=
  match mode with
  | .committedBoundary => Joint.Committed.commit prog rom (s,image p m)
  | .boundary | .history => Joint.boundary p prog.inputWidth (s,image p m)

def Hashes (z : Memory.Env) (domain : Domain) (xs out : Array Linear) : Prop :=
  words z out = Joint.digest domain.tag (words z xs)

theorem boundary_iff (z : Memory.Env) (mode : Mode) (bits : ℕ)
    (s : Fin prog.width → F) (m : Machine) (same : Joint.Matches rom m)
    (ram state payload out : Array Linear)
    (mem : words z ram = Joint.Committed.ramWords p (image p m))
    (app : words z state = List.ofFn s)
    (inner : if mode == .committedBoundary then Hashes z .ram ram payload else payload = ram) :
    let l := layout prog p mode bits
    let data : Vector ℕ l.rom := Vector.ofFn fun i => (rom i).val
    Hashes z mode.boundaryDomain
      (boundaryWords (specialize (prepare l) data).header payload state) out ↔
    words z out = List.ofFn (root prog rom mode s m) := by
  intro l data
  rw [Hashes,boundaryWords,words_append,words_append,specialized_header prog rom z mode bits,app]
  cases mode with
  | boundary | history =>
    change payload = ram at inner
    rw [inner,mem,root,full_root prog rom s m same]
    rfl
  | committedBoundary =>
    change words z payload = Joint.digest Domain.ram.tag (words z ram) at inner
    rw [inner,mem,root,Joint.Committed.commit,Joint.Committed.opening,digest_words,
      Joint.Committed.commitment,digest_words]
    rfl

def columns (start n : ℕ) : Array Linear :=
  (Array.range n).map fun i => Lin.var (start+i)

theorem words_columns (z : Memory.Env) (start n : ℕ) :
    words z (columns start n) = List.ofFn fun i : Fin n => z (start + i.val) := by
  apply List.ext_getElem (by simp [words,columns])
  intro i hi hj
  simp [words,columns,Lin.eval_var]

theorem history_iff (z : Memory.Env) (txCol : ℕ) (initial terminal out : Array Linear)
    (a b : Joint.Endpoints.Root) (first : words z initial = List.ofFn a)
    (last : words z terminal = List.ofFn b) :
    Hashes z .history (historyWords (columns 1 4) (columns txCol Mode.history.txWords)
      initial terminal) out ↔
    words z out = List.ofFn (Joint.History.advance (fun i => z (1+i.val))
      (fun i => z (txCol+i.val)) a b) := by
  rw [Hashes,historyWords,words_append,words_append,words_append,words_columns,words_columns,
    first,last,Joint.History.advance,digest_words]
  rfl

def outputRows (start : ℕ) (out : Array Linear) (width : out.size = 4) : List Gate :=
  List.ofFn fun i : Fin 4 =>
    Row.output (Lin.var (start + i.val)) (out[i.val]'(by rw [width]; exact i.isLt))

theorem output_iff (z : Memory.Env) (start : ℕ) (out : Array Linear) (width : out.size = 4)
    (expected : Joint.Endpoints.Root) (value : words z out = List.ofFn expected) :
    RowsHold z (outputRows start out width) ↔
      (fun i : Fin 4 => z (start+i.val)) = expected := by
  rw [RowsHold,outputRows,List.forall_mem_ofFn_iff,funext_iff]
  refine forall_congr' fun i => ?_
  have entry := congrArg (fun xs : List F => xs.getD i.val 0) value
  have lt : i.val < out.size := by rw [width]; exact i.isLt
  rw [List.getD_eq_getElem _ _ (by simp [words,lt]), List.getD_eq_getElem _ _ (by simp)] at entry
  simp only [words,List.getElem_map,Array.getElem_toList,List.getElem_ofFn] at entry
  rw [Row.output_holds,Lin.eval_var,entry]

theorem boundary_rows_iff (z : Memory.Env) (mode : Mode) (bits start : ℕ)
    (s : Fin prog.width → F) (m : Machine) (same : Joint.Matches rom m)
    (ram state payload out : Array Linear)
    (mem : words z ram = Joint.Committed.ramWords p (image p m))
    (app : words z state = List.ofFn s)
    (inner : if mode == .committedBoundary then Hashes z .ram ram payload else payload = ram)
    (width : out.size = 4)
    (outer : Hashes z mode.boundaryDomain
      (boundaryWords (concrete (layout prog p mode bits)
        (Vector.ofFn fun i => (rom i).val)).header payload state) out) :
    RowsHold z (outputRows start out width) ↔
      (fun i : Fin 4 => z (start+i.val)) = root prog rom mode s m := by
  apply output_iff
  apply (boundary_iff prog rom z mode bits s m same ram state payload out mem app inner).mp
  rw [specialize_eq]
  exact outer

theorem history_rows_iff (z : Memory.Env) (txCol : ℕ) (initial terminal out : Array Linear)
    (a b : Joint.Endpoints.Root) (first : words z initial = List.ofFn a)
    (last : words z terminal = List.ofFn b) (width : out.size = 4)
    (step : Hashes z .history (historyWords (columns 1 4) (columns txCol Mode.history.txWords)
      initial terminal) out) :
    RowsHold z (outputRows 5 out width) ↔
      (fun i : Fin 4 => z (5+i.val)) =
        Joint.History.advance (fun i => z (1+i.val)) (fun i => z (txCol+i.val)) a b :=
  output_iff _ _ _ _ _ ((history_iff z txCol initial terminal out a b first last).mp step)

theorem invocation_iff (z : Memory.Env) (bits switches : ℕ) (before after : Machine)
    (fixed : Joint.Matches rom before) (preserved : Joint.Matches rom after)
    (ram lastRam appOut initial terminal out : Array Linear) (s : Fin prog.width → F)
    (firstImage : words z ram = Joint.Committed.ramWords p (image p before))
    (lastImage : words z lastRam = Joint.Committed.ramWords p (image p after))
    (app : words z appOut = List.ofFn s) (width : out.size = 4) :
    let l := layout prog p .history bits
    let h := (concrete l (Vector.ofFn fun i => (rom i).val)).header
    let txCol := l.switchCol + switches
    Hashes z .boundary (boundaryWords h ram (columns l.stateCol l.width)) initial →
    Hashes z .boundary (boundaryWords h lastRam appOut) terminal →
    Hashes z .history (historyWords (columns 1 4) (columns txCol l.mode.txWords) initial terminal) out →
    (RowsHold z (outputRows 5 out width) ↔
      (fun i : Fin 4 => z (5+i.val)) =
        Joint.History.advance (fun i => z (1+i.val)) (fun i => z (txCol+i.val))
          (Joint.boundary p prog.inputWidth ((fun i : Fin prog.width => z (l.stateCol+i.val)),image p before))
          (Joint.boundary p prog.inputWidth (s,image p after))) := by
  intro l h txCol first last step
  let prior := fun i : Fin prog.width => z (l.stateCol+i.val)
  have start : words z initial =
      List.ofFn (Joint.boundary p prog.inputWidth (prior,image p before)) := by
    apply (boundary_iff prog rom z .history bits prior before fixed ram
      (columns l.stateCol l.width) ram initial firstImage (words_columns _ _ _) rfl).mp
    rw [specialize_eq]
    exact first
  have finish : words z terminal = List.ofFn (Joint.boundary p prog.inputWidth (s,image p after)) := by
    apply (boundary_iff prog rom z .history bits s after preserved lastRam appOut lastRam
      terminal lastImage app rfl).mp
    rw [specialize_eq]
    exact last
  exact history_rows_iff z txCol initial terminal out _ _ start finish width step

end CreateHistory.JointCircuit.Endpoint

#audit_axioms CreateHistory.JointCircuit.Endpoint.words_append
#audit_axioms CreateHistory.JointCircuit.Endpoint.header
#audit_axioms CreateHistory.JointCircuit.Endpoint.specialized_header
#audit_axioms CreateHistory.JointCircuit.Endpoint.full_root
#audit_axioms CreateHistory.JointCircuit.Endpoint.digest_words
#audit_axioms CreateHistory.JointCircuit.Endpoint.boundary_iff
#audit_axioms CreateHistory.JointCircuit.Endpoint.words_columns
#audit_axioms CreateHistory.JointCircuit.Endpoint.history_iff
#audit_axioms CreateHistory.JointCircuit.Endpoint.output_iff
#audit_axioms CreateHistory.JointCircuit.Endpoint.boundary_rows_iff
#audit_axioms CreateHistory.JointCircuit.Endpoint.history_rows_iff
#audit_axioms CreateHistory.JointCircuit.Endpoint.invocation_iff
