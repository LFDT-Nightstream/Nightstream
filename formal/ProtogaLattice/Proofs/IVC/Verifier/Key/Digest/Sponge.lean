import ProtogaLattice.Implementation.Transcript.Keccak.Machine.KeyPadding
import ProtogaLattice.Implementation.Machines.Bytecode.ByteWindow

/-!
# Four-block SHAKE128 for each DR-011 key entry

Between permutations, the byte machine saves 168 rate bytes behind the current
200-byte state. The final copy emits the saved blocks in squeeze order.
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeySponge

open Protocols.IVC BytePipeline ByteProgram KeccakMachine Turing

def saveProgram := window 200 0 200 (by decide) ++ window 200 0 168 (by decide)

def gatherProgram := window 704 536 168 (by decide) ++ window 704 368 168 (by decide) ++
  window 704 200 168 (by decide) ++ window 704 0 168 (by decide)

theorem save_cost : controlSize (machine saveProgram) = 53709 := by
  rw [control_size,saveProgram,List.map_append,List.sum_append,window_nodes,window_nodes]

theorem gather_cost : controlSize (machine gatherProgram) = 185861 := by
  simp only [control_size,gatherProgram,List.map_append,List.sum_append,window_nodes]

theorem rate_len (n : ℕ) (a : Array UInt64) : (Keccak.rateBytes n a).length = n := by
  simp only [Keccak.rateBytes,List.length_map,List.length_range]

theorem take_rate (a : Array UInt64) : (Keccak.rateBytes 200 a).take 168 = Keccak.rateBytes 168 a := by
  rw [Keccak.rateBytes,← List.map_take,List.take_range]; rfl

theorem save {α : Type} (a : α → Array UInt64) (tail : α → List UInt8) :
    Feasible 53709 1 (fun x => Keccak.rateBytes 200 (a x) ++ tail x)
      (fun x => Keccak.rateBytes 200 (a x) ++ (Keccak.rateBytes 168 (a x) ++ tail x)) := by
  have hr := feasible saveProgram save_cost.le (fun x => Keccak.rateBytes 200 (a x)) tail
    (fun x => Keccak.rateBytes 200 (a x) ++ Keccak.rateBytes 168 (a x)) (fun _ => rate_len _ _) (by
      intro x
      simp only [saveProgram,List.map_append,window_bytes,registers_bytes,List.drop_zero,take_rate]
      rw [List.take_of_length_le (by rw [rate_len])])
  simpa only [List.append_assoc] using hr

theorem permute {α : Type} (a : α → Array UInt64) (tail : α → List UInt8) :
    Feasible 2821520 25 (fun x => Keccak.rateBytes 200 (a x) ++ tail x)
      (fun x => Keccak.rateBytes 200 (Keccak.keccakF (a x)) ++ tail x) := by
  let r : Routine := ⟨(⟨io,24,0,permutation.m⟩ : Program (StackId 200) PermLabel UInt8)⟩
  refine ⟨r,permutation_cost,fun x => ⟨{steps := 25, steps_le_m := le_rfl, evals_in_steps := ?_}⟩⟩
  have run := permutation_run 24 (by decide) (a x) (tail x)
  rw [remaining_full] at run
  exact run

theorem gather_blocks (a : Array UInt64) (b c d : List UInt8)
    (hb : b.length = 168) (hc : c.length = 168) (hd : d.length = 168) :
    let xs := Keccak.rateBytes 200 a ++ (d ++ (c ++ b))
    let regs := registers xs (n := 704) (by simp only [xs,List.length_append,rate_len,hb,hc,hd])
    gatherProgram.map (eval regs) = b ++ c ++ d ++ Keccak.rateBytes 168 a := by
  dsimp only
  let u := Keccak.rateBytes 200 a
  have hu : u.length = 200 := rate_len _ _
  have suffix (j : ℕ) : (u ++ (d ++ (c ++ b))).drop (200+j) = (d ++ (c ++ b)).drop j := by
    rw [← hu,List.drop_length_add_append]
  have afterD (j : ℕ) : (d ++ (c ++ b)).drop (168+j) = (c ++ b).drop j := by
    rw [← hd,List.drop_length_add_append]
  have afterC : (c ++ b).drop 168 = b := List.drop_left' hc
  simp only [gatherProgram,List.map_append,window_bytes,registers_bytes]
  change _ ++ _ ++ _ ++ ((u ++ (d ++ (c ++ b))).drop 0).take 168 = _
  rw [show 536=200+336 by decide,suffix,show 336=168+168 by decide,afterD,afterC,
    show 368=200+168 by decide,suffix,List.drop_left' hd,List.take_left' hc,
    List.drop_left' hu,List.take_left' hd,List.take_of_length_le hb.le,List.drop_zero]
  rw [List.take_append_of_le_length (show 168 ≤ u.length by omega),take_rate]

def block (a : Array UInt64) : ℕ → Array UInt64
  | 0 => a
  | i+1 => Keccak.keccakF (block a i)

def history (a : Array UInt64) : ℕ → List UInt8
  | 0 => []
  | i+1 => Keccak.rateBytes 168 (block a i) ++ history a i

theorem save_permute (i : ℕ) :
    Feasible 2875235 28 (fun a => Keccak.rateBytes 200 (block a i) ++ history a i)
      (fun a => Keccak.rateBytes 200 (block a (i+1)) ++ history a (i+1)) := by
  exact (save (fun a => block a i) (fun a => history a i)).thenRun
    (permute (fun a => block a i) (fun a => history a (i+1)))

theorem gather :
    Feasible 185861 1 (fun a => Keccak.rateBytes 200 (block a 3) ++ history a 3) (Keccak.squeeze 168 4) := by
  let src (a : Array UInt64) := Keccak.rateBytes 200 (block a 3) ++ (Keccak.rateBytes 168 (block a 2) ++
    (Keccak.rateBytes 168 (block a 1) ++ Keccak.rateBytes 168 a))
  have hsrc (a : Array UInt64) : Keccak.rateBytes 200 (block a 3) ++ history a 3 = src a := by
    simp only [src,history,block,List.append_nil]
  have len (a : Array UInt64) : (src a).length = 704 := by
    simp only [src,List.length_append,rate_len]
  have hr := feasible gatherProgram gather_cost.le src (fun _ => []) (Keccak.squeeze 168 4) len (by
    intro a
    have g := gather_blocks (block a 3) (Keccak.rateBytes 168 (block a 0))
      (Keccak.rateBytes 168 (block a 1)) (Keccak.rateBytes 168 (block a 2)) (rate_len ..) (rate_len ..) (rate_len ..)
    simpa only [src,Keccak.squeeze,List.append_nil,List.append_assoc,block] using g)
  simpa only [hsrc,List.append_nil] using hr

theorem four_blocks :
    Feasible 8811584 91 (Keccak.rateBytes 200) (Keccak.squeeze 168 4) := by
  have h := (((save_permute 0).thenRun (save_permute 1)).thenRun (save_permute 2)).thenRun gather
  simpa only [history,block,List.append_nil] using h

end ProtogaLattice.Exec.IVC.LaneCost.KeySponge
