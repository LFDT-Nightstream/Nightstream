import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Meter

/-! # Persistent binary paths with one inspection per level and one allocation per rebuilt node -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy

inductive BitTree (α : Type)
  | empty
  | node (here : Option α) (lo hi : BitTree α)

namespace BitTree
variable {α : Type}

def child (b : Bool) : BitTree α → BitTree α
  | .empty => .empty
  | .node _ lo hi => if b then hi else lo

def value : BitTree α → Option α
  | .empty => none
  | .node a _ _ => a

def read (t : BitTree α) : List Bool → Option α × ℕ
  | [] => (t.value,1)
  | b::bs =>
    match t with
    | .empty => (none,1)
    | .node _ lo hi =>
      let rest := read (if b then hi else lo) bs
      (rest.1,rest.2+1)

def write (t : BitTree α) (v : α) : List Bool → BitTree α × ℕ
  | [] => (.node (some v) (t.child false) (t.child true),2)
  | b::bs =>
    let rest := write (t.child b) v bs
    let tree := if b then node t.value (t.child false) rest.1 else node t.value rest.1 (t.child true)
    (tree,rest.2+2)

@[simp]
theorem empty_read (bs : List Bool) : (read (empty : BitTree α) bs).1 = none := by
  cases bs <;> rfl

theorem read_cons (t : BitTree α) (b : Bool) (bs : List Bool) :
    (t.read (b::bs)).1 = ((t.child b).read bs).1 := by
  cases t with
  | empty => exact (empty_read bs).symm
  | node => rfl

theorem read_write (t : BitTree α) (v : α) (xs ys : List Bool) :
    ((t.write v xs).1.read ys).1 = if ys = xs then some v else (t.read ys).1 := by
  induction xs generalizing t ys with
  | nil =>
    cases ys with
    | nil => rfl
    | cons b bs => cases b <;> simp [read_cons,write,child]
  | cons b bs ih =>
    cases ys with
    | nil => cases b <;> simp [write,read,value]
    | cons c cs =>
      cases b <;> cases c <;> simp [read_cons,write,child,ih]

theorem read_le (t : BitTree α) (bs : List Bool) : (t.read bs).2 ≤ bs.length + 1 := by
  induction bs generalizing t with
  | nil => exact le_rfl
  | cons b bs ih =>
    cases t with
    | empty => simp [read]
    | node a lo hi => exact Nat.succ_le_succ (ih (if b then hi else lo))

theorem write_cost (t : BitTree α) (v : α) (bs : List Bool) :
    (t.write v bs).2 = 2*(bs.length + 1) := by
  induction bs generalizing t with
  | nil => rfl
  | cons b bs ih => simp [write,ih,Nat.mul_succ]

end BitTree
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
