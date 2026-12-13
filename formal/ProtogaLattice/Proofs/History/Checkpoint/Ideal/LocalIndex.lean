import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BlockCache

/-! # Forward answers and capacity membership for a chronological local log -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.LocalIndex
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

structure Index (R C : Type) where
  replies : BitTree (R × C)
  capacities : BitTree Unit

variable {R C : Type} {M K w v : ℕ} (codec : Fin M ≃ R × C) (fit : M ≤ 2^w)
  (cap : Fin K ≃ C) (small : K ≤ 2^v)

local notation "key" => Cache.path codec fit
local notation "tag" => Cache.path cap small

def empty : Index R C := ⟨.empty,.empty⟩

def insert (i : Index R C) (x y : R × C) : Index R C × ℕ :=
  let a := i.replies.write y (key x)
  let u := i.capacities.write () (tag x.2)
  let t := u.1.write () (tag y.2)
  (⟨a.1,t.1⟩,a.2+u.2+t.2)

theorem insert_cost (i : Index R C) (x y : R × C) :
    (insert codec fit cap small i x y).2 = 2*(w+1) + 4*(v+1) := by
  simp only [insert,BitTree.write_cost,Cache.path,List.length_ofFn]
  omega

def follow {α : Type} (t : BitTree (R × C)) :
    ℕ → RoK.OracleComp (R × C) (R × C) α → Option α × ℕ
  | _,.pure a => (some a,0)
  | 0,.query _ _ => (none,0)
  | n+1,.query x k =>
    let read := t.read (key x)
    match read.1 with
    | none => (none,read.2)
    | some y =>
      let rest := follow t n (k y)
      (rest.1,read.2 + rest.2)

theorem follow_cost {α : Type} (t : BitTree (R × C)) (n : ℕ) (P : RoK.OracleComp (R × C) (R × C) α) :
    (follow codec fit t n P).2 ≤ (w+1) * n := by
  induction P generalizing n with
  | pure => cases n <;> exact Nat.zero_le _
  | query x k ih =>
    cases n with
    | zero => exact Nat.zero_le _
    | succ n =>
      rw [follow,Nat.mul_succ,Nat.add_comm (_ * n)]
      have r := Cache.read_cost codec fit t x
      split
      · exact r.trans (Nat.le_add_right _ _)
      · exact Nat.add_le_add r (ih _ _)

variable [DecidableEq R] [DecidableEq C] (p : Equiv.Perm (R × C))

structure Matches (i : Index R C) (h : Hist (R × C)) : Prop where
  reply (x : R × C) : (i.replies.read (key x)).1 =
    if x ∈ h.map Prod.fst then some (p x) else none
  seen (c : C) : (i.capacities.read (tag c)).1.isSome = true ↔
    ∃ e ∈ h, e.1.2 = c ∨ e.2.2 = c

theorem empty_matches : Matches codec fit cap small p empty [] := by
  constructor <;> intro x <;> simp [empty]

variable {i : Index R C} {h : Hist (R × C)} (ok : Matches codec fit cap small p i h)
include ok

theorem insert_matches (x : R × C) :
    Matches codec fit cap small p (insert codec fit cap small i x (p x)).1 ((x,p x)::h) := by
  constructor
  · intro z
    rw [List.map_cons]
    simp only [insert,BitTree.read_write,Cache.path_eq,ok.reply]
    split_ifs <;> simp_all only [List.mem_cons] <;> grind
  · intro c
    by_cases hx : c = x.2 <;> by_cases hy : c = (p x).2 <;>
      simp [insert,BitTree.read_write,hx,hy,Ne.symm,ok.seen]

theorem follow_trace {α : Type} (P : RoK.OracleComp (R × C) (R × C) α)
    (inside : ∀ e ∈ P.trace p, e ∈ h) (n : ℕ) (fits : (P.trace p).length ≤ n) :
    (follow codec fit i.replies n P).1 = some (P.run p) := by
  induction P generalizing n with
  | pure => cases n <;> rfl
  | query x k ih =>
    have old : x ∈ h.map Prod.fst := List.mem_map.mpr ⟨_,inside _ List.mem_cons_self,rfl⟩
    simp only [RoK.OracleComp.trace,List.length_cons] at fits
    cases n with
    | zero => omega
    | succ n =>
      simp only [follow,ok.reply,ite_eq_left old]
      exact ih (p x) (fun e m => inside e (List.mem_cons_of_mem _ m)) n (Nat.le_of_succ_le_succ fits)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.LocalIndex
