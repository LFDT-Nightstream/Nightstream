import ProtogaLattice.Proofs.IVC.Verifier.Key.Input.Layout

/-!
# The 80-byte setup absorption and the DR-011 public-parameter digest preimage
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyDigestInput

open Protocols.IVC BytePipeline ByteProgram CompilerModel

abbrev Q := Params.v1Modulus

def setup (s : KeyInput) := seedWords (List.ofFn s.seed) ++ [17,2^19]

def words (s : KeyInput) := setup s ++ ccsWords s.lane.dk.cs ++ s.lane.layWords

def encoded (ws : List ℕ) := Duplex.bytesOfElems (ws.map (Fin.ofNat Q))

def tag (s : KeyInput) := Duplex.tag (q := Q) ppDomainLabel s.lane.params (ppPattern s.lane.dk.cs s.lane.layWords)

theorem digest (s : KeyInput) :
    s.lane.pp = Duplex.bytesOfElems (Duplex.hash Duplex.v1 (tag s) ((words s).map (Fin.ofNat Q)) 4) := rfl

theorem wordValue_zero_extend (xs : List UInt8) :
    wordValue (xs ++ List.replicate 4 0) = wordValue xs := by
  induction xs with
  | nil => rfl
  | cons b xs ih => simp only [List.cons_append,wordValue_cons,ih]

theorem word_encode (xs : List UInt8) (len : xs.length=4) :
    wordBytes 8 (Fin.ofNat Q (wordValue xs)).val = xs ++ List.replicate 4 0 := by
  have small := wordValue_lt xs
  rw [len] at small
  have fit : wordValue xs < Q := small.trans_le (by decide)
  have correct := wordBytes_wordValue (xs ++ List.replicate 4 0)
  rw [wordValue_zero_extend,List.length_append,len,List.length_replicate] at correct
  change wordBytes 8 (wordValue xs % Q) = _
  rw [Nat.mod_eq_of_lt fit]; exact correct

def seedColumn (k : Fin 8) : List (Expr 32) :=
  window 32 (4*k.val) 4 (by omega) ++ List.replicate 4 (.const 0)

def setupProgram : List (Expr 32) := (List.finRange 8).flatMap seedColumn ++
  ((wordBytes 8 17 ++ wordBytes 8 (2^19)).map Expr.const)

theorem seed_column (s : KeyInput) (k : Fin 8) :
    (seedColumn k).map (eval (registers (List.ofFn s.seed) List.length_ofFn)) =
      wordBytes 8 (Fin.ofNat Q (wordValue (((List.ofFn s.seed).drop (4*k.val)).take 4))).val := by
  rw [word_encode _ (by simp only [List.length_take,List.length_drop,List.length_ofFn]; omega)]
  simp only [seedColumn,List.map_append,window_bytes,registers_bytes,List.map_replicate,eval]

theorem setup_output (s : KeyInput) :
    setupProgram.map (eval (registers (List.ofFn s.seed) List.length_ofFn)) = encoded (setup s) := by
  have range : (List.finRange 8).map Fin.val = List.range 8 := by decide
  simp only [setupProgram,setup,encoded,Duplex.bytesOfElems,List.map_append,List.flatMap_append,List.map_flatMap]
  apply congrArg₂ List.append
  · rw [seedWords,← range]
    simp only [List.map_map,List.flatMap_map,Function.comp_def,seed_column]
  · rw [List.map_map]; change (wordBytes 8 17 ++ wordBytes 8 (2^19)).map id = _
    rw [List.map_id]; rfl

theorem setup_cost : controlSize (machine setupProgram) = 9285 := by
  have score (ks : List (Fin 8)) : ((ks.flatMap seedColumn).map (fun e => nodes e + 1)).sum = 16*ks.length := by
    induction ks with
    | nil => simp
    | cons k ks ih =>
      simp only [List.flatMap_cons,List.map_append,List.sum_append,seedColumn,window_nodes,List.map_replicate,
        List.sum_replicate_nat,nodes,ih,List.length_cons]; omega
  rw [control_size,setupProgram,List.map_append,List.sum_append,score,List.length_finRange,List.map_map]
  change _ + (_ + ((wordBytes 8 17 ++ wordBytes 8 (2^19)).map (fun _ => 2)).sum) = _
  rw [List.map_const',List.sum_replicate_nat,List.length_append,length_wordBytes,length_wordBytes]

theorem setup_feasible : Feasible 9285 1 (fun s : KeyInput => List.ofFn s.seed) (fun s => encoded (setup s)) := by
  have run := feasible setupProgram setup_cost.le (fun s : KeyInput => List.ofFn s.seed) (fun _ => [])
    (fun s => encoded (setup s)) (fun _ => List.length_ofFn) setup_output
  simpa only [List.append_nil] using run

theorem setup_prefix (s : KeyInput) : (encoded (words s)).take 80 = encoded (setup s) := by
  have h : (encoded (setup s)).length = 80 := by
    rw [encoded,Duplex.bytesOfElems,SeededKeyMatrix.uniform_length _ _ 8 (fun _ => length_wordBytes ..)]
    simp only [List.length_map,setup,List.length_append,seedWords,List.length_range,List.length_cons,List.length_nil]
  change (Duplex.bytesOfElems (((setup s ++ ccsWords s.lane.dk.cs) ++ s.lane.layWords).map (Fin.ofNat Q))).take 80 = _
  rw [List.append_assoc,List.map_append,Duplex.bytesOfElems,List.flatMap_append]
  exact List.take_left' h

theorem setup_machine :
    computesWithin 9285 (fun s : KeyInput => List.ofFn s.seed)
      (fun s => (encoded (words s)).take 80) (fun _ => 1) := by
  simpa only [setup_prefix] using realizes setup_feasible

end ProtogaLattice.Exec.IVC.LaneCost.KeyDigestInput
