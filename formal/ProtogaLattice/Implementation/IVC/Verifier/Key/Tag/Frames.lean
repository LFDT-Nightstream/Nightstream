import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Input
import ProtogaLattice.Implementation.IVC.Verifier.Key.Tag.Keccak

/-!
# The two framed and padded SHAKE256 blocks of the DR-011 parameter-set tag
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyTagFrames

open Protocols.IVC BytePipeline ByteProgram

def header (label : String) := OpKind.absorb.code :: UInt8.ofNat (labelBytes label).length ::
  (labelBytes label ++ wordBytes 8 8)

def startOps : List Op := [⟨.absorb,labelBytes "pgl/domain",labelBytes ppDomainLabel⟩,
  ⟨.absorb,labelBytes "pgl/params",Params.v1.words.flatMap (wordBytes 8)⟩,Duplex.absorbPattern "pp/setup" 10]

def front := frames startOps ++ header "pp/ccs"
def middle := header "pp/layout"
def lastFrame := (Duplex.squeezePattern "pp/digest" kindF 4).frame
def endPad : List UInt8 := [31,0,0,0,128]

def ccs (s : KeyInput) := (ccsWords s.lane.dk.cs).length
def layout (s : KeyInput) := s.lane.layWords.length
def src (s : KeyInput) := wordBytes 8 (ccs s) ++ wordBytes 8 (layout s)
def raw (s : KeyInput) := front ++ wordBytes 8 (ccs s) ++ middle ++ wordBytes 8 (layout s) ++ lastFrame

theorem absorb_frame (label : String) (n : ℕ) : (Duplex.absorbPattern label n).frame = header label ++ wordBytes 8 n := by
  simp only [Duplex.absorbPattern,Op.frame,header,length_wordBytes,List.cons_append,List.append_assoc]

theorem frame_list (s : KeyInput) : frames (⟨.absorb,labelBytes "pgl/domain",labelBytes ppDomainLabel⟩ ::
    ⟨.absorb,labelBytes "pgl/params",s.lane.params.flatMap (wordBytes 8)⟩ :: ppPattern s.lane.dk.cs s.lane.layWords) = raw s := by
  change frames (startOps ++ [Duplex.absorbPattern "pp/ccs" (ccs s),Duplex.absorbPattern "pp/layout" (layout s),
    Duplex.squeezePattern "pp/digest" kindF 4]) = _
  simp only [raw,front,middle,lastFrame,frames,List.map_append,List.flatten_append,List.map_cons,List.map_nil,List.flatten_cons,List.flatten_nil,List.append_nil,absorb_frame,List.append_assoc]

theorem lengths : front.length=208 ∧ middle.length=19 ∧ lastFrame.length=24 := by
  have labels (s : String) : (labelBytes s).length = s.toUTF8.size := by rw [labelBytes,ByteArray.toList,KeccakMachine.byteArray_length]; simp
  have vals : (Params.v1.words.flatMap (wordBytes 8)).length = 96 := SeededKeyMatrix.uniform_length _ _ 8 (fun _ => length_wordBytes ..)
  simp only [front,middle,lastFrame,header,frames,startOps,List.map_cons,List.map_nil,List.flatten_cons,List.flatten_nil,Op.frame,Duplex.absorbPattern,Duplex.squeezePattern,List.length_append,List.length_cons,List.length_nil,length_wordBytes,labels,vals]
  decide

theorem raw_len (s : KeyInput) : (raw s).length=267 := by simp only [raw,List.length_append,lengths.1,lengths.2.1,lengths.2.2,length_wordBytes]

def padded (s : KeyInput) := (raw s).toArray.push 31 ++ Array.replicate 4 (0 : UInt8)

def array (s : KeyInput) := (padded s).modify 271 (· ||| 128)

theorem array_size (s : KeyInput) : (array s).size = 272 := by simp [array,padded,raw_len]

theorem array_bytes (s : KeyInput) : (array s).toList = raw s ++ endPad := by
  apply List.ext_getElem
  · simp [array_size,raw_len,endPad]
  · intro j _ hi
    rw [Array.getElem_toList]
    by_cases h : j<267
    · have hj : j<(raw s).length := by rwa [raw_len]
      simp only [array,padded,Array.getElem_modify,show 271≠j by omega,ite_false,Array.getElem_append,Array.size_push,
        List.size_toArray,raw_len,dite_eq_left (by omega : j<267+1),Array.getElem_push,dite_eq_left h,List.getElem_toArray,
        List.getElem_append_left hj]
    · have hj : (raw s).length ≤ j := by rw [raw_len]; omega
      rw [List.getElem_append_right hj]
      simp only [List.length_append,raw_len,endPad,List.length_cons,List.length_nil] at hi
      interval_cases j <;> simp [array,padded,raw_len,endPad,Array.getElem_modify]

def program : List (Expr 16) := (List.replicate 200 0 ++ front).map Expr.const ++ window 16 0 8 (by decide) ++
  middle.map Expr.const ++ window 16 8 8 (by decide) ++ (lastFrame ++ endPad).map Expr.const

theorem score : controlSize (machine program)=5893 := by
  have fixed (s : List UInt8) : ((s.map (Expr.const (n:=16))).map (fun e => nodes e+1)).sum = 2*s.length := by
    rw [List.map_map]; change (s.map (fun _ => 2)).sum = _; rw [List.map_const',List.sum_replicate_nat,Nat.mul_comm]
  simp only [control_size,program,List.map_append,List.sum_append,fixed,window_nodes,List.length_replicate,
    lengths.1,lengths.2.1,lengths.2.2,endPad,List.length_cons,List.length_nil]

theorem prepare : Feasible 5893 1 src (fun s => List.replicate 200 0 ++ (array s).toList) := by
  have h := feasible program score.le src (fun _ => []) (fun s => List.replicate 200 0 ++ (array s).toList)
    (by intro; simp only [src,List.length_append,length_wordBytes]) (by
      intro s
      have fixed (xs : List UInt8) (r : Fin 16 → UInt8) : (xs.map Expr.const).map (eval r) = xs := by
        rw [List.map_map]; exact List.map_id xs
      have regs : List.ofFn (registers (src s) (by simp [src,length_wordBytes] : (src s).length=16)) = src s := registers_bytes ..
      simp only [program,List.map_append,fixed,window_bytes,regs,List.drop_zero]
      rw [src,List.take_left' (length_wordBytes 8 (ccs s)),List.drop_left' (length_wordBytes 8 (ccs s)),List.take_of_length_le (length_wordBytes 8 (layout s)).le,array_bytes]
      simp only [raw,List.append_assoc])
  simpa only [List.append_nil] using h

end ProtogaLattice.Exec.IVC.LaneCost.KeyTagFrames
