import ProtogaLattice.Proofs.History.Checkpoint.Block.Chosen

/-! # Retrying the first challenge in the shared final permutation output -/

namespace ProtogaLattice.Exec.IVC.CheckpointAlphaBlock
open CheckpointFinalBlock CheckpointPermutation CheckpointBlockVisit

def slot (i : Fin 12) : Fin 12 :=
  if h : i.val < 5 then ⟨i.val+5,by omega⟩ else if i.val < 10 then ⟨i.val-5,by omega⟩ else i

theorem slot_twice (i : Fin 12) : slot (slot i) = i := by decide +revert

def exchange : Equiv.Perm Block where
  toFun b := (fun i => b.1 (slot i),b.2)
  invFun b := (fun i => b.1 (slot i),b.2)
  left_inv b := by change (fun i => b.1 (slot (slot i)),b.2) = b; simp only [slot_twice]
  right_inv b := by change (fun i => b.1 (slot (slot i)),b.2) = b; simp only [slot_twice]

theorem exchanged_final (b : Block) : finalWords (exchange b) = alphaWords b := by
  funext i
  change b.1 (slot _) = b.1 _
  apply congrArg b.1
  apply Fin.ext
  simp [slot,show ¬5+i.val < 5 by omega,show 5+i.val < 10 by omega]

theorem exchanged_alpha (b : Block) : alphaWords (exchange b) = finalWords b := by
  funext i
  change b.1 (slot _) = b.1 _
  apply congrArg b.1
  apply Fin.ext
  simp [slot,show i.val < 5 from i.isLt,Nat.add_comm]

abbrev History := List (Block × Block)

def swapLog (h : History) : History := h.map fun e => (e.1,exchange e.2)

theorem swap_agrees (p : Equiv.Perm Block) (h : History) :
    RoK.Agrees (p.trans exchange) (swapLog h) ↔ RoK.Agrees p h := by
  constructor
  · intro hyp e he
    exact exchange.injective (hyp _ (List.mem_map.mpr ⟨e,he,rfl⟩))
  · intro hyp e he
    obtain ⟨f,hf,rfl⟩ := List.mem_map.mp he
    exact congrArg exchange (hyp f hf)

def worldEquiv (h : History) : Completion h ≃ Completion (swapLog h) where
  toFun p := ⟨p.val.trans exchange,(swap_agrees p.val h).mpr p.property⟩
  invFun p := ⟨p.val.trans exchange.symm,by
    apply (swap_agrees _ h).mp
    simpa only [Equiv.trans_assoc,Equiv.symm_trans_self,Equiv.trans_refl] using p.property⟩
  left_inv p := Subtype.ext (by simp [Equiv.trans_assoc])
  right_inv p := Subtype.ext (by simp [Equiv.trans_assoc])

open Finset Fintype
open scoped BigOperators

theorem fresh_swap {x : Block} (h : History) (fresh : x ∉ h.map Prod.fst) :
    x ∉ (swapLog h).map Prod.fst := by simpa [swapLog,List.map_map,Function.comp_def] using fresh

theorem fixed_alpha_retry {x : Block} {h : History} (p₀ : Completion h)
    (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
    (accept : Equiv.Perm Block → Bool) (n : ℕ) :
    let f := fresh_swap h fresh
    let r : (swapLog h).length < Params.v1Modulus^5 := by simpa [swapLog] using room
    let test := fun w : Equiv.Perm Block => accept (w.trans exchange.symm)
    (𝔼 p : Completion h, fixedMiss f r test n (worldEquiv h p)) ≤ loss h.length n ∧
    (𝔼 p : Completion h, fixedRuns f r test n (worldEquiv h p)) ≤ 1 := by
  intro f r test
  have bounds := fixedRetry (worldEquiv h p₀) f r test n
  rw [Fintype.expect_equiv (worldEquiv h) _ _ (fun _ => rfl),
      Fintype.expect_equiv (worldEquiv h) _ _ (fun _ => rfl)]
  simpa only [swapLog,List.length_map] using bounds

open CheckpointBlockChosen CheckpointBlockFamily AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
variable {x : Block} {h : History}

theorem slot_result {α : Type} (p : Completion h) (fresh : x ∉ h.map Prod.fst)
    (room : h.length < Params.v1Modulus^5) (read : World → Option α) (n : ℕ)
    (xs : Retry.Tape (UnusedWords (key x (swapLog h) (worldEquiv h p)) (swapLog h)) n)
    (w : World) (t : α)
    (hit : attempt (worldEquiv h p) (fresh_swap h fresh) (by simpa [swapLog] using room)
      (fun v => read (v.trans exchange.symm)) n xs = some (w,t)) :
    let q := w.trans exchange.symm
    read q = some t ∧ RoK.Agrees q h ∧ finalWords (q x) = finalWords (p.val x) ∧
      CheckpointFinalEntry.decode (alphaWords (q x)) ≠ CheckpointFinalEntry.decode (alphaWords (p.val x)) := by
  intro q
  obtain ⟨got,agree,same,diff⟩ := attempt_result _ _ _ _ _ _ _ _ hit
  have rel : q.trans exchange = w := by simp [q,Equiv.trans_assoc]
  have step : exchange (q x) = w x := Equiv.congr_fun rel x
  exact ⟨got,(swap_agrees q h).mp (rel.symm ▸ agree),
    (exchanged_alpha (q x)).symm.trans ((congrArg alphaWords step).trans (same.trans (exchanged_alpha _))),
    fun eq => diff ((congrArg (fun b => CheckpointFinalEntry.decode (finalWords b)) step).symm.trans
      (by change CheckpointFinalEntry.decode (finalWords (exchange (q x))) = CheckpointFinalEntry.decode (finalWords (exchange (p.val x))); simpa only [exchanged_final] using eq))⟩

end ProtogaLattice.Exec.IVC.CheckpointAlphaBlock
