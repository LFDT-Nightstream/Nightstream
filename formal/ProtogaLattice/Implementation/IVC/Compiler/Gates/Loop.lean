import ProtogaLattice.Implementation.IVC.Compiler.Gates.Step
import ProtogaLattice.Proofs.Compiler.Trace.Payload

/-!
# Sequential source-gate evaluation on the serialized wire table
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.GateLoop

open Turing Protocols.IVC BytePipeline ByteSubroutine LaneBlockCompiler
open CellReader (Byte digits)
open MatrixReader (word word_length)

inductive Work | gates | tmp | value deriving DecidableEq
instance : Fintype Work := ⟨{.gates,.tmp,.value},by intro i; cases i <;> decide⟩
inductive Phase | split | source | next | tag (binary : Bool) | field (last : Bool) | enter | result | old | append | restore
  deriving DecidableEq, Fintype

abbrev Stack (P : Compiled) := P.K ⊕ Work
abbrev Label (P : Compiled) := P.L ⊕ Phase
abbrev Reg (P : Compiled) := P.V ⊕ Option Byte

def call (P : Compiled) : Call P.K P.L P.V (Stack P) (Label P) (Reg P) where
  stack := .inl
  localStack := Sum.elim some (fun _ => none)
  local_iff := by intro j k; cases j <;> simp
  label := .inl
  resume := .inr .result
  state := .inl
  localState := Sum.elim id (fun _ => P.body.init)
  local_state := fun _ => rfl

def byte {P : Compiled} : Reg P → Option Byte := Sum.elim (fun _ => none) id

def jump {P : Compiled} (l : Phase) : Code (Stack P) (Label P) (Reg P) := .load (fun _ => .inr none) (.goto fun _ => .inr l)

def pop {P : Compiled} (k : Stack P) (q : Code (Stack P) (Label P) (Reg P)) : Code (Stack P) (Label P) (Reg P) :=
  .pop k (fun _ b => .inr b) q

def push {P : Compiled} (k : Stack P) (q : Code (Stack P) (Label P) (Reg P)) : Code (Stack P) (Label P) (Reg P) :=
  .push k (fun v => (byte v).getD 0) q

def transfer {P : Compiled} (fromStack toStack : Stack P) (again : Phase) (done : Code (Stack P) (Label P) (Reg P)) :=
  pop fromStack (.branch (fun v => (byte v).isSome) (push toStack (jump again)) done)

def program (P : Compiled) : BytePipeline.Program (Stack P) (Label P) (Reg P) where
  io := .inl P.body.io
  main := .inr .split
  init := .inr none
  code
    | .inl l => (call P).code (P.body.code l)
    | .inr .split => pop (.inl P.body.io) (.branch (fun v => byte v == some 255) (jump .source) (push (.inr .tmp) (jump .split)))
    | .inr .source => transfer (.inr .tmp) (.inr .gates) .source (jump .next)
    | .inr .next => pop (.inr .gates) (.branch (fun v => (byte v).isSome)
      (push (.inr .tmp) (.branch (fun v => byte v == some 48) (jump (.tag false)) (jump (.tag true)))) (.load (fun _ => .inr none) .halt))
    | .inr (.tag bin) => pop (.inr .gates) (push (.inr .tmp)
      (.branch (fun v => byte v == some 44) (jump (.field (!bin))) (jump (.tag bin))))
    | .inr (.field last) => pop (.inr .gates) (push (.inr .tmp)
      (.branch (fun v => byte v == some 44) (jump (if last then .enter else .field true)) (jump (.field last))))
    | .inr .enter => transfer (.inr .tmp) (.inl P.body.io) .enter
      (.load (fun _ => .inl P.body.init) (.goto fun _ => .inl P.body.main))
    | .inr .result => pop (.inl P.body.io) (push (.inr .value)
      (.branch (fun v => byte v == some 44) (jump .old) (jump .result)))
    | .inr .old => transfer (.inl P.body.io) (.inr .tmp) .old (jump .append)
    | .inr .append => transfer (.inr .value) (.inl P.body.io) .append (jump .restore)
    | .inr .restore => transfer (.inr .tmp) (.inl P.body.io) .restore (jump .next)

variable (P : Compiled)

def mem (xs gs tmp value : List Byte) : Stack P → List Byte
  | .inl k => if k=P.body.io then xs else []
  | .inr .gates => gs | .inr .tmp => tmp | .inr .value => value

def cfg (l : Phase) (xs gs tmp value : List Byte) (v : Reg P := .inr none) : (program P).tm.Cfg :=
  ⟨some (.inr l),v,mem P xs gs tmp value⟩

abbrev Steps (n : ℕ) (a b : (program P).tm.Cfg) := (flip bind (program P).tm.step)^[n] (some a) = some b
def Within (n : ℕ) (a b : (program P).tm.Cfg) : Prop := ∃ m ≤ n, Steps P m a b

theorem cons {a b c : (program P).tm.Cfg} {n : ℕ} (h : (program P).tm.step a = some b) (j : Steps P n b c) : Steps P (n+1) a c := by
  unfold Steps at *
  rw [Function.iterate_succ_apply]
  change (flip bind (program P).tm.step)^[n] ((program P).tm.step a) = _
  rwa [h]

theorem exact_bound {a b : (program P).tm.Cfg} {n : ℕ} (h : Steps P n a b) : Within P n a b := ⟨n,le_rfl,h⟩

theorem add {a b c : (program P).tm.Cfg} {m n : ℕ} (h : Within P m a b) (j : Within P n b c) :
    Within P (m+n) a c := by
  obtain ⟨i,hi,hi'⟩ := h
  obtain ⟨j,hj,hj'⟩ := j
  refine ⟨i+j,by omega,?_⟩
  unfold Steps at *
  rw [Nat.add_comm,Function.iterate_add_apply,hi',hj']

macro "loop_step" : tactic => `(tactic|
  (simp [FinTM2.step,TM2.step,TM2.stepAux,BytePipeline.Program.tm,program,cfg,mem,transfer,pop,push,byte,jump,
      Function.update,haltList, *]
   <;> congr 2 <;> funext k <;> cases k with
   | inl k => by_cases h : k=P.body.io <;> simp [Function.update,mem,h]
   | inr k => cases k <;> rfl))

theorem split (src tail tmp : List Byte) (safe : 255 ∉ src) :
    Steps P (src.length+1) (cfg P .split (src ++ 255::tail) [] tmp []) (cfg P .source tail [] (src.reverse ++ tmp) []) := by
  induction src generalizing tmp with
  | nil => apply cons P (j := (rfl : Steps P 0 _ _)); loop_step
  | cons x xs ih =>
    have ne : x≠255 := by aesop
    have safe' : 255 ∉ xs := by aesop
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons P (j := ih (x::tmp) safe'); loop_step

theorem source (tmp gs xs : List Byte) :
    Steps P (tmp.length+1) (cfg P .source xs gs tmp []) (cfg P .next xs (tmp.reverse ++ gs) [] []) := by
  induction tmp generalizing gs with
  | nil => apply cons P (j := (rfl : Steps P 0 _ _)); loop_step
  | cons x tmp ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons P (j := ih (x::gs)); loop_step

theorem end_loop (xs : List Byte) :
    Steps P 1 (cfg P .next xs [] [] []) (haltList (program P).tm xs) := by
  apply cons P (j := (rfl : Steps P 0 _ _))
  simp [FinTM2.step,TM2.step,TM2.stepAux,BytePipeline.Program.tm,program,cfg,mem,pop,byte,haltList]
  congr 2; funext k; cases k with
  | inl k => by_cases h : k=P.body.io <;> simp [mem,Function.update,h]; rfl
  | inr k => cases k <;> rfl

def opcode : Gate → ℕ | .constant _ => 0 | .add _ _ => 1 | .mul _ _ => 2

theorem header (op : Gate) (ws gs : List Byte) :
    let n := opcode op
    let bin := match op with | .constant _ => false | _ => true
    Steps P (word n).length (cfg P .next ws (word n ++ gs) [] [])
      (cfg P (.field (!bin)) ws gs (word n).reverse []) := by
  have first (b : Bool) (tail : List Byte) :
      (program P).tm.step (cfg P .next ws ((if b then 49 else 48)::tail) [] []) =
        some (cfg P (.tag b) ws tail [if b then 49 else 48] []) := by cases b <;> loop_step
  have last (b : Bool) (tmp : List Byte) :
      Steps P 1 (cfg P (.tag b) ws (44::gs) tmp []) (cfg P (.field (!b)) ws gs (44::tmp) []) := by
    apply cons P (j := (rfl : Steps P 0 _ _)); loop_step
  cases op with
  | constant x => simpa [opcode,show word 0=[48,44] from rfl] using cons P (first false _) (last false _)
  | add i j => simpa [opcode,show word 1=[49,44] from rfl] using cons P (first true _) (last true _)
  | mul i j =>
    have middle : (program P).tm.step (cfg P (.tag true) ws (48::44::gs) [49] []) =
        some (cfg P (.tag true) ws (44::gs) [48,49] []) := by loop_step
    simpa [opcode,show word 2=[49,48,44] from rfl] using cons P (first true _) (cons P middle (last true _))

theorem field (last : Bool) (xs ws gs tmp : List Byte) (safe : 44 ∉ xs) :
    Steps P (xs.length+1) (cfg P (.field last) ws (xs++44::gs) tmp [])
      (cfg P (if last then .enter else .field true) ws gs (44::xs.reverse ++ tmp) []) := by
  induction xs generalizing tmp with
  | nil => apply cons P (j := (rfl : Steps P 0 _ _)); loop_step
  | cons x xs ih =>
    have ne : x≠44 := by aesop
    have safe' : 44 ∉ xs := by aesop
    simp only [List.reverse_cons,List.cons_append,List.append_assoc]
    apply cons P (j := ih (x::tmp) safe'); loop_step

theorem word_field (last : Bool) (n : ℕ) (ws gs tmp : List Byte) :
    Steps P (word n).length (cfg P (.field last) ws (word n++gs) tmp [])
      (cfg P (if last then .enter else .field true) ws gs ((word n).reverse ++ tmp) []) := by
  simpa [word,List.reverse_append,List.append_assoc] using field P last (digits n) ws gs tmp (CellReader.comma_not_mem n)

theorem gate_bytes (g : Gate) (ws gs : List Byte) :
    Within P (bits g.words).length (cfg P .next ws (bits g.words ++ gs) [] [])
      (cfg P .enter ws gs (bits g.words).reverse []) := by
  cases g with
  | constant a =>
    have h := header P (.constant a) ws (word a.val ++ gs)
    have f := word_field P true a.val ws gs (word 0).reverse
    have total := add P (exact_bound P h) (exact_bound P f)
    simpa [Gate.words,opcode,ShapeMatrix.bits_cons,show bits []=[] from rfl,List.reverse_append,List.append_assoc] using total
  | add i j =>
    have h := header P (.add i j) ws (word i ++ (word j ++ gs))
    have f := word_field P false i ws (word j ++ gs) (word 1).reverse
    have f' := word_field P true j ws gs ((word i).reverse ++ (word 1).reverse)
    have total := add P (add P (exact_bound P h) (exact_bound P f)) (exact_bound P f')
    simpa [Gate.words,opcode,ShapeMatrix.bits_cons,show bits []=[] from rfl,List.reverse_append,List.append_assoc,Nat.add_assoc] using total
  | mul i j =>
    have h := header P (.mul i j) ws (word i ++ (word j ++ gs))
    have f := word_field P false i ws (word j ++ gs) (word 2).reverse
    have f' := word_field P true j ws gs ((word i).reverse ++ (word 2).reverse)
    have total := add P (add P (exact_bound P h) (exact_bound P f)) (exact_bound P f')
    simpa [Gate.words,opcode,ShapeMatrix.bits_cons,show bits []=[] from rfl,List.reverse_append,List.append_assoc,Nat.add_assoc] using total

def saved (gs : List Byte) : Stack P → List Byte | .inr .gates => gs | _ => []

theorem enter (tmp xs gs : List Byte) :
    Steps P (tmp.length+1) (cfg P .enter xs gs tmp []) ((call P).config (saved P gs) (initList P.body.tm (tmp.reverse ++ xs))) := by
  induction tmp generalizing xs with
  | nil =>
    apply cons P (j := (rfl : Steps P 0 _ _))
    simp [FinTM2.step,TM2.step,TM2.stepAux,BytePipeline.Program.tm,program,cfg,mem,transfer,pop,push,byte,jump,Call.config,call]
    congr 2; funext k; cases k with
    | inl k => by_cases h : k=P.body.io <;> simp [Call.memory,initList,Function.update,mem,h]
    | inr k => cases k <;> rfl
  | cons x tmp ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons P (j := ih (x::xs)); loop_step

theorem exit (out gs : List Byte) : (call P).config (saved P gs) (haltList P.body.tm out) = cfg P .result out gs [] [] (.inl P.body.init) := by
  unfold Call.config cfg haltList
  congr 1; funext k; cases k with
  | inl k => by_cases h : k=P.body.io <;> simp [Call.memory,call,mem,BytePipeline.Program.tm,h]; rfl
  | inr k => cases k <;> rfl

theorem result_word (xs tail gs tmp : List Byte) (v : Reg P) (safe : 44 ∉ xs) :
    Steps P (xs.length+1) (cfg P .result (xs++44::tail) gs [] tmp v) (cfg P .old tail gs [] (44::xs.reverse ++ tmp)) := by
  induction xs generalizing tmp v with
  | nil => apply cons P (j := (rfl : Steps P 0 _ _)); loop_step
  | cons x xs ih =>
    have ne : x≠44 := by aesop
    have safe' : 44 ∉ xs := by aesop
    simp only [List.reverse_cons,List.cons_append,List.append_assoc]
    apply cons P (j := ih (x::tmp) (.inr none) safe'); loop_step

theorem old (xs gs tmp value : List Byte) :
    Steps P (xs.length+1) (cfg P .old xs gs tmp value) (cfg P .append [] gs (xs.reverse ++ tmp) value) := by
  induction xs generalizing tmp with
  | nil => apply cons P (j := (rfl : Steps P 0 _ _)); loop_step
  | cons x xs ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons P (j := ih (x::tmp)); loop_step

theorem append (value xs gs tmp : List Byte) :
    Steps P (value.length+1) (cfg P .append xs gs tmp value) (cfg P .restore (value.reverse ++ xs) gs tmp []) := by
  induction value generalizing xs with
  | nil => apply cons P (j := (rfl : Steps P 0 _ _)); loop_step
  | cons x value ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons P (j := ih (x::xs)); loop_step

theorem restore (tmp xs gs : List Byte) :
    Steps P (tmp.length+1) (cfg P .restore xs gs tmp []) (cfg P .next (tmp.reverse ++ xs) gs [] []) := by
  induction tmp generalizing xs with
  | nil => apply cons P (j := (rfl : Steps P 0 _ _)); loop_step
  | cons x tmp ih =>
    simp only [List.reverse_cons,List.append_assoc,List.singleton_append]
    apply cons P (j := ih (x::xs)); loop_step

def stream (gs : List Gate) := bits (gs.flatMap Gate.words)

def grow (wires : List F) (g : Gate) := wires ++ [GateStep.result g wires]
def evolve (wires : List F) (gs : List Gate) := gs.foldl grow wires

def valid (wires : List F) (gs : List Gate) : Prop :=
  ∀ j : Fin gs.length, ReadsBelow gs[j] (wires.length+j.val)

theorem valid_cons {wires : List F} {g : Gate} {gs : List Gate} (h : valid wires (g::gs)) :
    ReadsBelow g wires.length ∧ valid (grow wires g) gs := by
  refine ⟨by simpa using h ⟨0,by simp⟩,fun j => ?_⟩
  have tail := h j.succ
  simpa [grow,Nat.add_assoc,Nat.add_comm,Nat.add_left_comm] using tail

theorem grow_table (wires : List F) (g : Gate) :
    GateStep.table (grow wires g) = GateStep.table wires ++ word (GateStep.result g wires).val := by
  simp [grow,GateStep.table,ShapeMatrix.bits_append,ShapeMatrix.bits_cons,show bits []=[] from rfl]

theorem stream_cons (g : Gate) (gs : List Gate) : stream (g::gs) = bits g.words ++ stream gs := by
  simp [stream,ShapeMatrix.bits_append]

theorem stream_count (gs : List Gate) : gs.length ≤ (stream gs).length := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    have h := words_le_bits g.words
    have pos : 0 < g.words.length := by cases g <;> simp [Gate.words]
    rw [stream_cons,List.length_append,List.length_cons]; omega

def stage (N : ℕ) := 6*N^2+50*N+840

theorem gate (g : Gate) (wires : List F) (good : ReadsBelow g wires.length) (remaining : List Byte) (N : ℕ)
    (fit : (bits g.words).length+(GateStep.table wires).length ≤ N) :
    Within GateStep.compiled (stage N)
      (cfg GateStep.compiled .next (GateStep.table wires) (bits g.words ++ remaining) [] [])
      (cfg GateStep.compiled .next (GateStep.table (grow wires g)) remaining [] []) := by
  let M := GateStep.compiled
  let src := bits g.words
  let xs := GateStep.table wires
  let z := GateStep.result g wires
  have front := gate_bytes M g xs remaining
  have prep := enter M src.reverse xs remaining
  simp only [List.reverse_reverse,List.length_reverse] at prep
  obtain ⟨r⟩ := GateStep.gate_time g wires good []
  simp only [List.append_nil] at r
  have sub := (call M).run (saved M remaining) M.body.code (program M).code (fun _ => rfl) r.steps r.evals_in_steps
  erw [exit] at sub
  have returnRun := result_word M (digits z.val) xs remaining [] (.inl M.body.init) (CellReader.comma_not_mem _)
  have emit : Steps M (word z.val).length (cfg M .result (word z.val++xs) remaining [] [] (.inl M.body.init))
      (cfg M .old xs remaining [] (word z.val).reverse) := by
    simpa [word,List.reverse_append,List.append_assoc] using returnRun
  have moveOld := old M xs remaining [] (word z.val).reverse
  have moveNew := append M (word z.val).reverse [] remaining xs.reverse
  have finish := restore M xs.reverse (word z.val) remaining
  simp only [List.reverse_reverse,List.append_nil,List.length_reverse] at moveOld moveNew finish
  have executed : Within M (6*(src++xs).length^2+40*(src++xs).length+695)
      ((call M).config (saved M remaining) (initList M.body.tm (src++xs)))
      (cfg M .result (word z.val++xs) remaining [] [] (.inl M.body.init)) := ⟨r.steps,r.steps_le_m,sub⟩
  have issued := add M (add M front (exact_bound M prep)) executed
  have assembled := add M (add M (add M (exact_bound M emit) (exact_bound M moveOld)) (exact_bound M moveNew)) (exact_bound M finish)
  obtain ⟨k,le,ran⟩ := add M issued assembled
  refine ⟨k,?_,?_⟩
  · change src.length+xs.length ≤ N at fit
    have square := Nat.pow_le_pow_left fit 2
    have bound : (word z.val).length ≤ 65 := by rw [word_length]; have := FieldBits.digits_size z; omega
    simp only [List.length_append] at le
    change k ≤ stage N
    dsimp [stage]
    change k ≤ src.length+(src.length+1)+(6*(src.length+xs.length)^2+40*(src.length+xs.length)+695)+
      ((word z.val).length+(xs.length+1)+((word z.val).length+1)+(xs.length+1)) at le
    omega
  · rw [grow_table]; exact ran

theorem loop (gs : List Gate) (wires : List F) (good : valid wires gs) (N : ℕ)
    (fit : (GateStep.table wires).length+(stream gs).length+65*gs.length ≤ N) :
    Within GateStep.compiled (gs.length*stage N+1)
      (cfg GateStep.compiled .next (GateStep.table wires) (stream gs) [] [])
      (haltList (program GateStep.compiled).tm (GateStep.table (evolve wires gs))) := by
  induction gs generalizing wires with
  | nil =>
    simp only [List.length_nil,Nat.zero_mul,Nat.zero_add]
    change Within GateStep.compiled 1 (cfg GateStep.compiled .next (GateStep.table wires) [] [] [])
      (haltList (program GateStep.compiled).tm (GateStep.table wires))
    exact exact_bound GateStep.compiled (end_loop GateStep.compiled (GateStep.table wires))
  | cons g gs ih =>
    obtain ⟨hg,hgs⟩ := valid_cons good
    simp only [stream_cons,List.length_append,List.length_cons,Nat.mul_add,Nat.mul_one] at fit
    have prefixRun := gate g wires hg (stream gs) N (by omega)
    have next := ih (grow wires g) hgs (by
      rw [grow_table,List.length_append]
      have len := FieldBits.digits_size (GateStep.result g wires)
      rw [word_length]; omega)
    obtain ⟨k,le,ran⟩ := add GateStep.compiled prefixRun next
    refine ⟨k,?_,?_⟩
    · simp only [List.length_cons,Nat.add_mul,Nat.one_mul]; omega
    · rw [stream_cons]; exact ran

theorem runGates_evolve (gs : List Gate) (wires : List F) (h : valid wires gs) :
    runGates wires.toArray gs = some (evolve wires gs).toArray := by
  induction gs generalizing wires with
  | nil => rfl
  | cons g gs ih =>
    obtain ⟨hg,hgs⟩ := valid_cons h
    have agree : Agrees wires.toArray (fun i => wires[i]?.getD 0) := by
      intro i hi
      have hi' : i<wires.length := by simpa using hi
      simp [hi']
    have eval := gate_eval agree (by simpa using hg)
    change g.eval wires.toArray = some (GateStep.result g wires) at eval
    have push : wires.toArray.push (GateStep.result g wires) = (grow wires g).toArray := by
      simp [grow]
    simpa only [runGates,List.foldlM_cons,eval,Option.bind_some,Option.pure_def,Option.bind_eq_bind,push,evolve,List.foldl_cons]
      using ih (grow wires g) hgs

def tape (gs : List Gate) (wires : List F) := stream gs ++ 255 :: GateStep.table wires

def budget (n : ℕ) := (n+1)*(stage (67*n)+1)+2*n+4

/-- Evaluate the full, arbitrarily long sequence of well-indexed source gates. The output
contains the initial wires in order followed by each newly computed field result. -/
theorem evaluator_time (gs : List Gate) (wires : List F) (good : valid wires gs) :
    Nonempty (TM2OutputsInTime (program GateStep.compiled).tm (tape gs wires) (some (GateStep.table (evolve wires gs)))
      (budget (tape gs wires).length)) := by
  let M := GateStep.compiled
  let src := stream gs
  let xs := GateStep.table wires
  let N := (tape gs wires).length
  have front := split M src xs [] (TracePayload.separator_absent _)
  have back := source M src.reverse [] xs
  simp only [List.append_nil,List.reverse_reverse,List.length_reverse] at front back
  have length : N=src.length+1+xs.length := by simp only [N,tape,List.length_append,List.length_cons,src,xs]; omega
  have count : gs.length ≤ src.length := stream_count gs
  have rest := loop gs wires good (67*N) (by change xs.length+src.length+65*gs.length ≤ 67*N; omega)
  obtain ⟨k,le,r⟩ := add M (add M (exact_bound M front) (exact_bound M back)) rest
  have init : initList (program M).tm (tape gs wires) = cfg M .split (tape gs wires) [] [] [] := by
    unfold initList cfg
    congr 1; funext i; cases i with
    | inl j => by_cases h : j=M.body.io <;> simp [program,BytePipeline.Program.tm,mem,h]; rfl
    | inr j => cases j <;> rfl
  refine ⟨{steps := k,evals_in_steps := ?_,steps_le_m := ?_}⟩
  · erw [init]; exact r
  · have mul := Nat.mul_le_mul_right (stage (67*N)) (show gs.length≤N+1 by omega)
    change k ≤ budget N
    simp only [budget,Nat.mul_add,Nat.mul_one]
    omega

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.GateLoop
