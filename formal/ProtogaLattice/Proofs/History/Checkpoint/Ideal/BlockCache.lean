import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitTree

/-! # Indexing both directions of a saved forward permutation history -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

structure Cache (S : Type) where
  answers : BitTree S
  used : BitTree Unit

namespace Cache
variable {S : Type} {M w : ℕ} (codec : Fin M ≃ S) (fit : M ≤ 2^w)

def path (x : S) := List.ofFn ((bitIndex w).symm (Fin.castLE fit (codec.symm x)))

@[simp]
theorem path_eq (x y : S) : path codec fit x = path codec fit y ↔ x = y := by
  simp [path, List.ofFn_inj]

def save (c : Cache S) (x y : S) : Cache S × ℕ :=
  let a := c.answers.write y (path codec fit x)
  let b := c.used.write () (path codec fit y)
  (⟨a.1,b.1⟩,a.2 + b.2)

def load : Hist S → Cache S × ℕ
  | [] => (⟨.empty,.empty⟩,0)
  | (x,y)::h =>
    let tail := load h
    let step := save codec fit tail.1 x y
    (step.1,tail.2 + step.2)

theorem save_cost (c : Cache S) (x y : S) : (save codec fit c x y).2 = 4*(w+1) := by
  simp [save,BitTree.write_cost,path]
  omega

theorem load_cost (h : Hist S) : (load codec fit h).2 = h.length * (4*(w+1)) := by
  induction h with
  | nil => simp [load]
  | cons e h ih => rcases e with ⟨x,y⟩; simp [load,save_cost,ih,Nat.succ_mul]

theorem read_cost {α : Type} (t : BitTree α) (x : S) : (t.read (path codec fit x)).2 ≤ w+1 := by
  simpa [path] using t.read_le (path codec fit x)

variable [DecidableEq S]

structure Matches (c : Cache S) (h : Hist S) : Prop where
  answer (x : S) : (c.answers.read (path codec fit x)).1 = lookup x h
  taken (y : S) : (c.used.read (path codec fit y)).1.isSome = true ↔ y ∈ h.map Prod.snd

theorem save_matches {c : Cache S} {h : Hist S} (ok : Matches codec fit c h) (x y : S) :
    Matches codec fit (save codec fit c x y).1 ((x,y)::h) := by
  constructor
  · intro z
    simp [save,BitTree.read_write,ok.answer,lookup]
  · intro z
    by_cases eq : z = y <;> simp [save,BitTree.read_write,eq,ok.taken]

theorem load_matches (h : Hist S) : Matches codec fit (load codec fit h).1 h := by
  induction h with
  | nil => constructor <;> intro x <;> simp [load,lookup]
  | cons e h ih => exact save_matches codec fit ih e.1 e.2

end Cache
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
