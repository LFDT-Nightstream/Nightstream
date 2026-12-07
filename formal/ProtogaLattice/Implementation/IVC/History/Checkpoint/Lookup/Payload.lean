import ProtogaLattice.Proofs.History.Checkpoint.Replay.Raw.Path
import ProtogaLattice.Implementation.IVC.Verifier.Key.Words.Stream

/-! # Machine costs for writing and reading a fixed checkpoint’s raw reply payload -/

namespace ProtogaLattice.Exec.IVC.HistoryRawPayload
open HistoryRawPath HistoryPathFeed AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile LaneCost

abbrev Input := Front × RingTape
abbrev F := Fin Params.v1Modulus
def words (input : Input) : List F :=
  let (front,t) := input
  let (a,b,g,rs) := front.1
  (((List.ofFn a) ++ (List.ofFn b) ++ [g] ++ (List.ofFn rs) ++ List.ofFn front.2).flatMap Circuit.eElems) ++
    List.ofFn (t 0) ++ List.ofFn (t 1) ++ List.ofFn (t 2) ++ List.ofFn (t 3)

theorem encode_field : (encodeFq2 : Fq2 Params.v1Modulus 2 → List UInt8) =
    fun x => Duplex.bytesOfElems (Circuit.eElems x) := funext Circuit.encodeFq2_eq

theorem fields (xs : List (Fq2 Params.v1Modulus 2)) :
    fieldBytes xs = Duplex.bytesOfElems (xs.flatMap Circuit.eElems) := by
  simp only [fieldBytes,encode_field,Duplex.bytesOfElems,List.flatMap_assoc]

theorem flatten (input : Input) : (rows input.1 input.2).flatten = Duplex.bytesOfElems (words input) := by
  obtain ⟨front,t⟩ := input
  simp only [rows,fieldsAndRings,List.flatten_append,List.flatten_cons,List.flatten_nil,List.append_nil,
    words,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,Circuit.bytesOfElems_append,fields,Circuit.encodeFq2_eq,encode]
  simp only [encode_field,Duplex.bytesOfElems,List.map_flatten,List.flatMap_def,List.map_map,Function.comp_def,List.flatten_flatten,List.append_assoc]

theorem count (input : Input) : (words input).length = 140 := by
  have two (xs : List (Fq2 Params.v1Modulus 2)) : (xs.flatMap Circuit.eElems).length = xs.length*2 :=
    SeededKeyMatrix.uniform_length _ _ 2 (fun _ => rfl)
  simp only [words,two,List.length_append,List.length_ofFn,List.length_cons,List.length_nil]

def widths := [400,96,16] ++ List.replicate 25 16 ++ [48,40,40,40,40]
def start (i : Fin 33) := (widths.take i.val).sum
def width (i : Fin 33) := widths[i.val]'(by change i.val < 33; exact i.isLt)

theorem shape (input : Input) : (rows input.1 input.2).map List.length = widths := by
  simp only [rows,fieldsAndRings,List.map_append,List.map_cons,List.map_nil,List.map_map,Function.comp_def,
    fieldLength,List.length_ofFn,length_encodeFq2,encode,Circuit.length_bytesOfElems,List.map_const']
  rfl

theorem row_window (input : Input) (i : Fin 33) :
    (((rows input.1 input.2).flatten).drop (start i)).take (width i) = (rows input.1 input.2).getD i.val [] := by
  let rs := rows input.1 input.2
  have len : rs.length = 33 := by
    calc
      rs.length = widths.length := by simpa only [List.length_map] using congrArg List.length (shape input)
      _ = 33 := by decide
  have h : i.val < rs.length := by rw [len]; exact i.isLt
  have h' : i.val < widths.length := i.isLt
  have cut := List.drop_take_succ_flatten_eq_getElem rs i.val h
  rw [show rs.map List.length = widths from shape input,List.sum_take_succ _ _ h'] at cut
  rw [List.take_drop]
  exact cut.trans (List.getD_eq_getElem _ _ h).symm

theorem fits (i : Fin 33) : start i + width i ≤ 1120 := by
  revert i
  decide

def control (i : Fin 33) := 257+(1120+2)*257+4*1120+2+2*width i

theorem read_row (i : Fin 33) : Protocols.IVC.BytePipeline.Feasible (control i) 1
    (fun x : Input => (rows x.1 x.2).flatten) (fun x => (rows x.1 x.2).getD i.val []) := by
  let src (x : Input) := (rows x.1 x.2).flatten
  let dst (x : Input) := (rows x.1 x.2).getD i.val []
  have len (x : Input) : (src x).length = 1120 := by
    change (rows x.1 x.2).flatten.length = 1120
    rw [flatten,Circuit.length_bytesOfElems,count]
  let es := ByteProgram.window 1120 (start i) (width i) (fits i)
  have c : Protocols.IVC.controlSize (ByteProgram.machine es) ≤ control i := by
    rw [ByteProgram.control_size,show (es.map (fun e => ByteProgram.nodes e + 1)).sum = _ from ByteProgram.window_nodes]
    rfl
  have copy := ByteProgram.feasible es c src (fun _ => []) dst len (fun x => by
    rw [show es = _ from rfl,ByteProgram.window_bytes,ByteProgram.registers_bytes]
    exact row_window x i)
  simpa only [List.append_nil] using copy

theorem serialize : ByteTime.Timed KeyWordStream.control (fun _ : Input => 42146)
    (fun x => KeyWordStream.bits (words x)) (fun x => (rows x.1 x.2).flatten) := by
  obtain ⟨machine,control,run⟩ := KeyWordStream.raw
  refine ⟨machine,control,fun x => ?_⟩
  simpa only [flatten,count] using run (words x)

theorem serialized_row (i : Fin 33) :
    ByteTime.Timed (KeyWordStream.control + control i + 6) (fun _ : Input => 42149)
      (fun x => KeyWordStream.bits (words x)) (fun x => (rows x.1 x.2).getD i.val []) :=
  serialize.thenRun (ByteTime.constant (read_row i))

theorem payload :
    ByteTime.Timed KeyWordStream.control (fun _ : Input => 42146)
      (fun x => KeyWordStream.bits (words x)) (fun x => (rows x.1 x.2).flatten) ∧
    ∀ i : Fin 33, Protocols.IVC.BytePipeline.Feasible (control i) 1
      (fun x : Input => (rows x.1 x.2).flatten) (fun x => (rows x.1 x.2).getD i.val []) :=
  ⟨serialize,read_row⟩

end ProtogaLattice.Exec.IVC.HistoryRawPayload
