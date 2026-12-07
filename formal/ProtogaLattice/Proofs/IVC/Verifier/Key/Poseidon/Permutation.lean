import ProtogaLattice.Implementation.IVC.Verifier.Key.Poseidon.Round
import ProtogaLattice.Proofs.IVC.Verifier.Key.Digest.Input

/-!
# The 30-round Poseidon2 permutation used by the v1 public-parameter digest
-/

namespace ProtogaLattice.Exec.IVC.LaneCost.KeyPoseidon

open CompilerModel KeyFieldProgram KeyPoseidonRound Protocols.IVC BytePipeline

def startExpr := register (external vars)
def roundExpr (n : ℕ) := register (round Poseidon2.v1 n vars)
noncomputable def initCost := controlSize (program startExpr).machine
noncomputable def roundCost (n : ℕ) := controlSize (program (roundExpr n)).machine

theorem initial :
    Feasible initCost 1 (fun p : Lanes × List UInt8 => encode p.1 ++ p.2)
      (fun p => encode (state (Poseidon2.external (List.ofFn p.1))) ++ p.2) := by
  have eqn (r : Lanes) : (fun i => value r (startExpr i)) = state (Poseidon2.external (List.ofFn r)) := by
    funext i; rw [show value r (startExpr i) = _ from eval_get _ _ _,eval_external,eval_vars]; rfl
  simpa only [initCost,eqn] using run startExpr

theorem extern_length (xs : List F) (h : xs.length = 16) : (Poseidon2.external xs).length = 16 := by
  rw [Poseidon2.external]
  rw [SeededKeyMatrix.uniform_length _ _ 4 (fun _ => by simp only [List.length_map,List.length_range])]
  simp only [List.length_map,List.length_range,h]

theorem round_length (xs : List F) (n : ℕ) (h : xs.length = 16) : (Poseidon2.round Poseidon2.v1 n xs).length = 16 := by
  simp only [Poseidon2.round]
  split
  · exact extern_length _ (by simp only [List.length_map,List.length_range,h])
  · simp only [Poseidon2.internal,List.length_map,List.length_range,h]

theorem state_words (xs : List F) (h : xs.length=16) : List.ofFn (state xs) = xs := by
  apply List.ext_getElem
  · simp only [List.length_ofFn,h]
  · intro i _ hi
    simp only [List.getElem_ofFn,state,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,Option.getD_some]

def result (is : List ℕ) (r : Lanes) := is.foldl (fun s i => Poseidon2.round Poseidon2.v1 i s) (Poseidon2.external (List.ofFn r))

theorem result_length (is : List ℕ) (r : Lanes) : (result is r).length=16 := by
  induction is using List.reverseRecOn with
  | nil => exact extern_length _ List.length_ofFn
  | append_singleton is i ih => simpa only [result,List.foldl_append,List.foldl_cons,List.foldl_nil] using round_length _ i ih

noncomputable def cost (is : List ℕ) := initCost + (is.map (fun n => roundCost n+6)).sum

theorem rounds (is : List ℕ) :
    Feasible (cost is) (1+3*is.length) (fun p : Lanes × List UInt8 => encode p.1 ++ p.2)
      (fun p => encode (state (result is p.1)) ++ p.2) := by
  induction is using List.reverseRecOn with
  | nil => simpa only [cost,List.map_nil,List.sum_nil,Nat.add_zero,List.length_nil,Nat.mul_zero,result,List.foldl_nil] using initial
  | append_singleton is i ih =>
    let f (p : Lanes × List UInt8) := (state (result is p.1),p.2)
    have j := (full_round i).reindex f
    have h := ih.thenRun j
    have sz : cost is + roundCost i + 6 = cost (is++[i]) := by
      simp only [cost,List.map_append,List.sum_append,List.map_singleton,List.sum_singleton]; omega
    have tm : 1 + 3*is.length + 1 + 2 = 1+3*(is++[i]).length := by simp; omega
    change Feasible (cost is + roundCost i + 6) (1 + 3*is.length + 1 + 2) _ _ at h
    rw [sz,tm] at h
    have next (p : Lanes × List UInt8) :
        Poseidon2.round Poseidon2.v1 i (List.ofFn (state (result is p.1))) = result (is++[i]) p.1 := by
      rw [state_words _ (result_length ..)]
      simp only [result,List.foldl_append,List.foldl_cons,List.foldl_nil]
    change Feasible _ _ _ (fun p : Lanes × List UInt8 =>
      encode (state (Poseidon2.round Poseidon2.v1 i (List.ofFn (state (result is p.1))))) ++ p.2) at h
    simpa only [next] using h

noncomputable def permutationCost := cost (List.range 30)

theorem permutation :
    Feasible permutationCost 91 (fun p : Lanes × List UInt8 => encode p.1 ++ p.2)
      (fun p => encode (state (Poseidon2.permute Poseidon2.v1 (List.ofFn p.1))) ++ p.2) := by
  have h := rounds (List.range 30)
  rw [List.length_range] at h
  exact h

theorem duplex_lanes (s : Duplex.Block Params.v1Modulus) :
    List.ofFn (state (Duplex.ofBlock s)) = Duplex.ofBlock s := state_words _ List.length_ofFn

theorem block_words (xs : List F) (len : xs.length = 16) : Duplex.ofBlock (Duplex.toBlock xs) = xs := by
  refine Eq.trans ?_ (state_words xs len)
  unfold Duplex.ofBlock
  apply congrArg List.ofFn
  funext i
  split
  · rfl
  · dsimp only [Duplex.toBlock,state]
    rw [show Duplex.rate + (i.val-Duplex.rate) = i.val by omega]

theorem permute_block (s : Duplex.Block Params.v1Modulus) : Duplex.ofBlock (Duplex.v1.permute s) =
      Poseidon2.permute Poseidon2.v1 (Duplex.ofBlock s) := by
    apply block_words
    have l := result_length (List.range 30) (state (Duplex.ofBlock s))
    rw [result,duplex_lanes] at l
    change ((List.range 30).foldl (fun t i => Poseidon2.round Poseidon2.v1 i t) (Poseidon2.external (Duplex.ofBlock s))).length = 16
    exact l
theorem duplex_feasible :
    Feasible permutationCost 91 (fun s : Duplex.Block Params.v1Modulus => encode (state (Duplex.ofBlock s)))
      (fun s => encode (state (Duplex.ofBlock (Duplex.v1.permute s)))) := by
  have r := permutation.reindex (fun s : Duplex.Block Params.v1Modulus => (state (Duplex.ofBlock s),[]))
  simpa only [Function.comp_def,List.append_nil,duplex_lanes,permute_block] using r

theorem duplex_permutation :
    computesWithin permutationCost (fun s : Duplex.Block Params.v1Modulus => encode (state (Duplex.ofBlock s)))
      (fun s => encode (state (Duplex.ofBlock (Duplex.v1.permute s)))) (fun _ => 91) :=
  ByteProgram.realizes duplex_feasible

end ProtogaLattice.Exec.IVC.LaneCost.KeyPoseidon
