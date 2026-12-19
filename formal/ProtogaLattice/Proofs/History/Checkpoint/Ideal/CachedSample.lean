import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BlockCache

/-! # Checking proposals by their raw bit path, including packets with no usable output -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

def Within {α : Type} (observed reference : α × ℕ) : Prop :=
  observed.1 = reference.1 ∧ observed.2 ≤ reference.2

namespace Cache
variable {S : Type} {M w : ℕ} (codec : Fin M ≃ S) (fit : M ≤ 2^w) (c : Cache S)

def checkWord (bits : Word w) : Option S × ℕ :=
  let i := bitIndex w bits
  if inRange : i.val < M then
    let found := c.used.read (List.ofFn bits)
    (if found.1.isSome then none else some (codec ⟨i.val,inRange⟩),found.2)
  else (none,0)

def scan : (k : ℕ) → Packet w k → Option S × ℕ
  | 0,_ => (none,0)
  | k+1,(bits,t) =>
    let step := checkWord codec c bits
    match step.1 with
    | some _ => step
    | none =>
      let tail := scan k t
      (tail.1,step.2 + tail.2)

variable [DecidableEq S] {h : Hist S} (ok : Matches codec fit c h)
include ok

theorem check_word (bits : Word w) :
    Within (checkWord codec c bits) ((propose codec h bits).map Subtype.val,w+1) := by
  unfold checkWord propose Within
  dsimp only
  split
  next small =>
    let y := codec ⟨(bitIndex w bits).val,small⟩
    have same : path codec fit y = List.ofFn bits := by
      have back : Fin.castLE fit (codec.symm y) = bitIndex w bits := by
        simp [y]
      simp [path,back]
    rw [← same]
    refine ⟨?_,read_cost codec fit _ _⟩
    by_cases used : y ∈ h.map Prod.snd
    · rw [ite_eq_left ((ok.taken y).mpr used),dite_eq_right (not_not.mpr used)]
      rfl
    · rw [ite_eq_right (mt (ok.taken y).mp used),dite_eq_left used]
      rfl
  next => exact ⟨rfl,Nat.zero_le _⟩

theorem scan_le (k : ℕ) (t : Packet w k) :
    Within (scan codec c k t) ((sample codec h k t).map Subtype.val,k*(w+1)) := by
  induction k with
  | zero => exact ⟨rfl,Nat.zero_le _⟩
  | succ k ih =>
    obtain ⟨bits,t⟩ := t
    obtain ⟨eq,le⟩ := check_word codec fit c ok bits
    change (checkWord codec c bits).1 = (propose codec h bits).map Subtype.val at eq
    change (checkWord codec c bits).2 ≤ w+1 at le
    rw [scan,sample,Nat.succ_mul]
    dsimp only
    cases p : propose codec h bits with
    | none =>
      rw [p] at eq
      rw [eq]
      exact ⟨(ih t).1,(Nat.add_le_add le (ih t).2).trans_eq (Nat.add_comm _ _)⟩
    | some y =>
      rw [p] at eq
      rw [eq]
      exact ⟨eq,le.trans (Nat.le_add_left _ _)⟩

end Cache
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
