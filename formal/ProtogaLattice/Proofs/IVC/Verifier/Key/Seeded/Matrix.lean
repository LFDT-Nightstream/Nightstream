import ProtogaLattice.Proofs.IVC.Verifier.Key.Seeded.Entry
import ProtogaLattice.Implementation.Machines.Bytecode.ByteBlockMap

/-!
# The complete DR-011 commitment matrix in row-major order

One shared copy of the SHAKE128 and sampling program processes every entry. The
fixed address program contains the twelve public index bytes per entry and copies
the supplied 32-byte seed at each address.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.SeededKeyMatrix

open Protocols.IVC BytePipeline ByteProgram Turing

abbrev Index := Fin 17 × Fin (2^19)
abbrev count := 17 * 2^19

def indices : List Index := (List.finRange 17).flatMap fun i =>
  (List.finRange (2^19)).map fun j => (i,j)

theorem uniform_length {α β : Type} (xs : List α) (f : α → List β) (n : ℕ)
    (hf : ∀ x, (f x).length=n) : (xs.flatMap f).length = xs.length*n := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [List.flatMap_cons,List.length_append,hf,ih,List.length_cons,Nat.succ_mul]; omega

theorem indices_length : indices.length = count := by
  rw [indices,uniform_length _ _ (2^19) (fun _ => by rw [List.length_map,List.length_finRange]),List.length_finRange]

def requests (s : KeyInput) := indices.map (fun p => ((s,p) : SeededKeyEntry.Index))

theorem request_count (s : KeyInput) : (requests s).length = count := by
  rw [requests,List.length_map,indices_length]

def indexBytes (p : Index) := wordBytes 4 p.1.val ++ wordBytes 8 p.2.val

theorem index_width (p : Index) : (indexBytes p).length = 12 := by
  simp only [indexBytes,List.length_append,length_wordBytes]

def requestExpr (p : Index) : List (Expr 32) :=
  window 32 0 32 (by decide) ++ (indexBytes p).map Expr.const

def requestProgram := indices.flatMap requestExpr

theorem request_eval (p : Index) (s : KeyInput) :
    (requestExpr p).map (eval (registers (List.ofFn s.seed) List.length_ofFn)) =
      SeededKeyEntry.address (s,p) := by
  rw [requestExpr,List.map_append,window_bytes,registers_bytes,List.drop_zero,
    List.take_of_length_le (by rw [List.length_ofFn]),List.map_map]
  change List.ofFn s.seed ++ ((indexBytes p).map id) = _
  rw [List.map_id,SeededKeyEntry.address,List.append_assoc]
  rfl

theorem request_score (p : Index) : ((requestExpr p).map (fun e => nodes e+1)).sum = 88 := by
  rw [requestExpr,List.map_append,List.sum_append,window_nodes,List.map_map]
  change 2*32 + ((indexBytes p).map fun _ => 2).sum = _
  rw [List.map_const',List.sum_replicate_nat,index_width]

theorem requests_cost : controlSize (machine requestProgram) = 784343973 := by
  have score (ps : List Index) : ((ps.flatMap requestExpr).map (fun e => nodes e+1)).sum = ps.length*88 := by
    induction ps with
    | nil => simp
    | cons x xs ih => simp only [List.flatMap_cons,List.map_append,List.sum_append,request_score,ih,List.length_cons,Nat.succ_mul]; omega
  rw [control_size,requestProgram,score,indices_length]; decide

theorem prepare_addresses :
    Feasible 784343973 1 (fun s : KeyInput => List.ofFn s.seed)
      (fun s => (requests s).flatMap SeededKeyEntry.address) := by
  have run := feasible requestProgram requests_cost.le (fun s : KeyInput => List.ofFn s.seed) (fun _ => [])
    (fun s => (requests s).flatMap SeededKeyEntry.address) (fun _ => List.length_ofFn) (by
      intro s
      simp only [requestProgram,requests,List.map_flatMap,List.flatMap_map,request_eval])
  simpa only [List.append_nil] using run

def matrixBytes (s : KeyInput) := encodeFn RqC.encodeVec 17 s.lane.key

theorem matrix_entries (s : KeyInput) :
    (requests s).flatMap (fun x => RqC.encode (x.1.lane.key x.2.1 x.2.2)) = matrixBytes s := by
  simp only [requests,indices,List.flatMap_map,List.flatMap_assoc]
  simp only [matrixBytes,encodeFn,RqC.encodeVec,List.ofFn_eq_map,List.flatMap_def]

theorem matrix : Feasible 796007126 11613503493 (fun s : KeyInput => List.ofFn s.seed) matrixBytes := by
  have many := BlockMap.feasible (w := 44) (z := 512) SeededKeyEntry.entry
    (fun x => by simp only [SeededKeyEntry.address,List.length_append,List.length_ofFn,length_wordBytes])
    (by decide) (fun x => RqC.length_encode _) requests request_count
  have run := prepare_addresses.thenRun many
  rw [show 784343973 + (11660901 + 4 * 44 + 2 * 512 + 1046) + 6 = 796007126 by decide,
    show 1 + (count * (788 + 3) + count * 512 + 2) + 2 = 11613503493 by decide] at run
  change Feasible _ _ _ (fun s => matrixBytes s)
  simpa only [matrix_entries] using run

theorem prepared_matrix_machine :
    computesWithin 796007126 (fun s : KeyInput => List.ofFn s.seed) (fun s => s.keyBytes.drop (KeySampler.keyStart s))
      (fun _ => 11613503493) := by
  have suffix (s : KeyInput) : s.keyBytes.drop (KeySampler.keyStart s) = matrixBytes s := List.drop_left
  simpa only [suffix] using realizes matrix

end ProtogaLattice.Exec.IVC.LaneCost.SeededKeyMatrix
