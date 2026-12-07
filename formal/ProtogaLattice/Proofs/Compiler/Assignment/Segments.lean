import ProtogaLattice.Implementation.IVC.Compiler.Gates.Loop
import ProtogaLattice.Implementation.Machines.Bytecode.ByteSegments

/-!
# Ordering the public state, initial wires, and evaluated wires on the assignment writer tape
-/

namespace ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.AssignmentSegments

open Turing Protocols.IVC ByteSegments
open CellReader (Byte digits)
open MatrixReader (word word_length)

def mask (a b c : Bool) : Mask | .a => a | .b => b | .c => c
def bank (a b c : List Byte) : Buffers | .a => a | .b => b | .c => c

theorem bank_save (a b c : Bool) (s x y z : List Byte) :
    saved (mask a b c) s (bank x y z) = bank (if a then s.reverse++x else x)
      (if b then s.reverse++y else y) (if c then s.reverse++z else z) := by
  funext i; cases i <;> rfl

theorem save_append (m : Mask) (s t : List Byte) (b : Buffers) :
    saved m t (saved m s b) = saved m (s++t) b := by
  funext i; cases h : m i <;> simp [saved,h,List.reverse_append,List.append_assoc]

theorem clear_a (x y z : List Byte) : clear .a (bank x y z) = bank [] y z := by funext i; cases i <;> rfl
theorem clear_b (x y z : List Byte) : clear .b (bank x y z) = bank x [] z := by funext i; cases i <;> rfl
theorem clear_c (x y z : List Byte) : clear .c (bank x y z) = bank x y [] := by funext i; cases i <;> rfl

variable {L : Type} [Fintype L] (start : L) (code : L → Action L)

theorem read_word (l next : L) (m : Mask) (n : ℕ) (tail : List Byte) (b : Buffers) (op : code l = .read .word m next) :
    Steps start code (word n).length (cfg start code (some l) (word n ++ tail) b)
      (cfg start code (some next) tail (saved m (word n) b)) := by
  have r := read start code l next .word m (digits n) tail b op
    (by intro x hx; exact fun eq => CellReader.comma_not_mem n (Option.some.inj eq ▸ hx)) (by intro h; contradiction)
  simpa [Mode.delimiter,boundary,kept,word,List.append_assoc] using r

theorem four_words (ls : Fin 5 → L) (m : Mask) (v : State) (tail : List Byte) (b : Buffers)
    (ops : ∀ i : Fin 4, code (ls i.castSucc) = .read .word m (ls i.succ)) :
    let s := bits (fieldWords v)
    Steps start code s.length (cfg start code (some (ls 0)) (s++tail) b) (cfg start code (some (ls 4)) tail (saved m s b)) := by
  let a := word (v 0).val
  let z := word (v 1).val
  let c := word (v 2).val
  let d := word (v 3).val
  have sa := read_word start code _ _ m (v 0).val (z++(c++(d++tail))) b (ops 0)
  have sz := read_word start code _ _ m (v 1).val (c++(d++tail)) (saved m a b) (ops 1)
  have sc := read_word start code _ _ m (v 2).val (d++tail) (saved m z (saved m a b)) (ops 2)
  have sd := read_word start code _ _ m (v 3).val tail (saved m c (saved m z (saved m a b))) (ops 3)
  have run := trans start code (trans start code (trans start code sa sz) sc) sd
  have eq : bits (fieldWords v) = a++(z++(c++d)) := by
    simp only [fieldWords,List.ofFn_succ,List.ofFn_zero,List.map_cons,List.map_nil,ShapeMatrix.bits_cons,show bits []=[] from rfl,List.append_nil]
    rfl
  rw [eq]
  simp only [save_append,a,z,c,d,List.append_assoc] at run
  simpa only [a,z,c,d,List.length_append,Nat.add_assoc,List.append_assoc,
    show (0 : Fin 4).castSucc=(0 : Fin 5) by decide,show (3 : Fin 4).succ=(4 : Fin 5) by decide] using run

theorem delimited (l next : L) (d : Byte) (m : Mask) (s tail : List Byte) (b : Buffers)
    (op : code l = .read (.untilByte d) m next) (safe : d ∉ s) :
    Steps start code (s.length+1) (cfg start code (some l) (s++d::tail) b) (cfg start code (some next) tail (saved m s b)) := by
  exact read start code l next (.untilByte d) m s tail b op (by
    intro x hx e; exact safe (Option.some.inj e ▸ hx)) (by intro h; contradiction)

theorem take_rest (l next : L) (m : Mask) (s : List Byte) (b : Buffers) (op : code l = .read .rest m next) :
    Steps start code (s.length+1) (cfg start code (some l) s b) (cfg start code (some next) [] (saved m s b)) := by
  have r := read start code l next .rest m s [] b op (by simp [Mode.delimiter]) (by simp)
  simpa [kept,boundary,Mode.delimiter] using r

inductive Prep | gates | x (i : Fin 4) | y (i : Fin 4) | advice | pubOut | wiresOut | gatesOut
  deriving DecidableEq, Fintype

theorem bank_empty : bank [] [] [] = fun _ => [] := by funext i; cases i <;> rfl

def fourth {α : Type} (f : Fin 4 → α) (done : α) (i : Fin 4) := if h : i.val+1<4 then f ⟨i.val+1,h⟩ else done

def prepare : Prep → Action Prep
  | .gates => .read (.untilByte 255) (mask true false false) (.x 0)
  | .x i => .read .word (mask false true true) (fourth .x (.y 0) i)
  | .y i => .read .word (mask false false true) (fourth .y .advice i)
  | .advice => .read .rest (mask false true false) .pubOut
  | .pubOut => .write .c [254] (some .wiresOut)
  | .wiresOut => .write .b [255] (some .gatesOut)
  | .gatesOut => .write .a [] none

def path {α : Type} (f : Fin 4 → α) (done : α) (i : Fin 5) := if h : i.val<4 then f ⟨i.val,h⟩ else done

def prepareProgram := ByteSegments.program .gates prepare

theorem prepare_time (g : List Byte) (x y : State) (w : List Byte) (safe : (255 : Byte) ∉ g) :
    let X := bits (fieldWords x)
    let Y := bits (fieldWords y)
    let tape := g++255::(X++(Y++w))
    Nonempty (TM2OutputsInTime prepareProgram.tm tape (some (g++255::(X++(w++254::(X++Y))))) (3*tape.length+7)) := by
  let X := bits (fieldWords x)
  let Y := bits (fieldWords y)
  have gate := delimited .gates prepare .gates (.x 0) 255 _ g (X++(Y++w)) (bank [] [] []) rfl safe
  have stateX := four_words .gates prepare (path Prep.x (.y 0)) (mask false true true) x (Y++w) (bank g.reverse [] [])
    (by intro i; fin_cases i <;> rfl)
  have stateY := four_words .gates prepare (path Prep.y .advice) (mask false false true) y w (bank g.reverse X.reverse X.reverse)
    (by intro i; fin_cases i <;> rfl)
  have witness := take_rest .gates prepare .advice .pubOut (mask false true false) w
    (bank g.reverse X.reverse (Y.reverse++X.reverse)) rfl
  have pubOut := write .gates prepare .pubOut (some .wiresOut) .c [254] []
    (bank g.reverse (w.reverse++X.reverse) (Y.reverse++X.reverse)) rfl
  have wireOut := write .gates prepare .wiresOut (some .gatesOut) .b [255] (254::(X++Y))
    (bank g.reverse (w.reverse++X.reverse) []) rfl
  have gateOut := write .gates prepare .gatesOut none .a [] (255::(X++(w++254::(X++Y))))
    (bank g.reverse [] []) rfl
  simp only [bank_save,ite_true,Bool.false_eq_true,ite_false,List.append_nil] at gate stateX stateY witness
  simp only [bank,clear_c,clear_b,clear_a,List.reverse_reverse,List.reverse_append,List.append_nil,List.append_assoc,
    List.singleton_append,List.length_append,List.length_reverse,List.nil_append] at pubOut wireOut gateOut
  have inputRun := trans .gates prepare (trans .gates prepare (trans .gates prepare gate stateX) stateY) witness
  have outRun := trans .gates prepare (trans .gates prepare pubOut wireOut) gateOut
  have all := trans .gates prepare inputRun outRun
  refine ⟨{steps := g.length+1+X.length+Y.length+(w.length+1)+(Y.length+X.length+1+(w.length+X.length+1)+(g.length+1)),steps_le_m := ?_,evals_in_steps := ?_}⟩
  · change _ = some (haltList _ _); erw [ByteSegments.init,ByteSegments.halt]
    rw [←bank_empty]; exact all
  · simp only [List.length_append,List.length_cons]
    dsimp only [X,Y]; omega

inductive Output | skip (i : Fin 4) | wires | publicBytes | emitWires | emitSecond | emitFirst
  deriving DecidableEq, Fintype

def assemble : Output → Action Output
  | .skip i => .read .word (mask false false false) (fourth .skip .wires i)
  | .wires => .read (.untilByte 254) (mask true false false) .publicBytes
  | .publicBytes => .read .rest (mask false true true) .emitWires
  | .emitWires => .write .a [] (some .emitSecond)
  | .emitSecond => .write .b (word 1) (some .emitFirst)
  | .emitFirst => .write .c [] none

def outputProgram := ByteSegments.program (.skip 0) assemble

theorem output_time (x : State) (rem pub : List Byte) (safe : (254 : Byte) ∉ rem) :
    let X := bits (fieldWords x)
    let tape := X++(rem++254::pub)
    Nonempty (TM2OutputsInTime outputProgram.tm tape (some (pub++(word 1++(pub++rem)))) (3*tape.length+6)) := by
  let X := bits (fieldWords x)
  let start := Output.skip 0
  have skipX := four_words start assemble (path Output.skip .wires) (mask false false false) x (rem++254::pub) (bank [] [] [])
    (by intro i; fin_cases i <;> rfl)
  have data := delimited start assemble .wires .publicBytes 254 (mask true false false) rem pub (bank [] [] []) rfl safe
  have readPub := take_rest start assemble .publicBytes .emitWires (mask false true true) pub (bank rem.reverse [] []) rfl
  have emitW := write start assemble .emitWires (some .emitSecond) .a [] [] (bank rem.reverse pub.reverse pub.reverse) rfl
  have emitS := write start assemble .emitSecond (some .emitFirst) .b (word 1) rem (bank [] pub.reverse pub.reverse) rfl
  have emitF := write start assemble .emitFirst none .c [] (word 1++(pub++rem)) (bank [] [] pub.reverse) rfl
  simp only [bank_save,ite_true,Bool.false_eq_true,ite_false,List.append_nil] at skipX data readPub
  simp only [bank,clear_c,clear_b,clear_a,List.reverse_reverse,List.append_nil,List.length_reverse,List.nil_append] at emitW emitS emitF
  have inputRun := trans start assemble (trans start assemble skipX data) readPub
  have outRun := trans start assemble (trans start assemble emitW emitS) emitF
  have all := trans start assemble inputRun outRun
  refine ⟨{steps := X.length+(rem.length+1)+(pub.length+1)+(rem.length+1+(pub.length+1)+(pub.length+1)),steps_le_m := ?_,evals_in_steps := ?_}⟩
  · change _ = some (haltList _ _); erw [ByteSegments.init,ByteSegments.halt,←bank_empty]; exact all
  · simp only [List.length_append,List.length_cons]; dsimp only [X]; omega

end ProtogaLattice.Exec.IVC.CompilerModel.CompilerCCS.AssignmentSegments
