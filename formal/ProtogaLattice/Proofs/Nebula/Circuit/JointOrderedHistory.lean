import ProtogaLattice.Implementation.Nebula.Circuit.JointOrdered

/-! # DR-041. Recovering independent executions from a lane's ordered links -/

namespace ProtogaLattice.Exec.Memory.Joint.Ordered

open Endpoints

structure Frame where
  start : Root
  steps : ℕ
  finish : Root

def Frame.advance (z : Root) (f : Frame) : Root := link z f.start f.steps f.finish

variable {W : Type}

def Path (edge : Root → W → Root → Prop) : Root → List W → Root → Prop
  | z, [], t => z = t
  | z, w :: ws, t => ∃ u, edge z w u ∧ Path edge u ws t

def LinkedStep (edge : Root → W → Root → Prop) (seen : List F → Prop) (z : Root) (w : W) (t : Root) : Prop :=
  ∃ (p a : Root) (i : ℕ) (b c : Root), i < 64 ∧ (i = 0 → b = a) ∧
    z = input p a i b ∧ t = link p a (i+1) c ∧ edge b w c ∧
    seen (words p a i b) ∧ seen (words p a (i+1) c)

def Frame.message (z : Root) (f : Frame) := words z f.start f.steps f.finish

def Claimed (z : Root) (fs : List Frame) (msg : List F) : Prop :=
  ∃ pre f post, fs = pre ++ f :: post ∧ msg = Frame.message (pre.foldl Frame.advance z) f

def LinkCollision (seen : List F → Prop) : Prop :=
  ∃ l r, seen l ∧ seen r ∧ l ≠ r ∧
    Endpoints.hash 0x50474c52414d07 l = Endpoints.hash 0x50474c52414d07 r

variable {seen : List F → Prop}
variable {edge : Root → W → Root → Prop} {z t : Root} {ws : List W}

theorem path_append {xs ys : List W} :
    Path edge z (xs ++ ys) t ↔ ∃ u, Path edge z xs u ∧ Path edge u ys t := by
  induction xs generalizing z with
  | nil => simp [Path]
  | cons w xs ih =>
    simp only [List.cons_append,Path,ih]
    exact ⟨fun ⟨u,h,v,g,k⟩ => ⟨v,⟨u,h,g⟩,k⟩, fun ⟨v,⟨u,h,g⟩,k⟩ => ⟨u,h,v,g,k⟩⟩

private theorem distinct (safe : ¬ LinkCollision seen)
    {p a b q d e : Root} {i j : ℕ} (hi : i < 64) (hj : j < 64)
    (left : seen (words p a (i+1) b)) (right : seen (words q d (j+1) e))
    (same : link p a (i+1) b = link q d (j+1) e) :
    p = q ∧ a = d ∧ i = j ∧ b = e := by
  have eq : words p a (i+1) b = words q d (j+1) e := by
    by_contra ne
    exact safe ⟨_,_,left,right,ne,same⟩
  unfold words at eq
  obtain ⟨fields,last⟩ := List.append_inj eq (by simp)
  obtain ⟨roots,count⟩ := List.append_inj fields (by simp)
  obtain ⟨prior,first⟩ := List.append_inj roots (by simp)
  have small : 64 < fieldModulus := by decide
  have n := natWord_injective (lt_of_le_of_lt hi small) (lt_of_le_of_lt hj small)
    (List.cons.inj count).1
  exact ⟨List.ofFn_injective prior,List.ofFn_injective first,Nat.succ.inj n,
    List.ofFn_injective last⟩

private theorem strip (safe : ¬ LinkCollision seen) {p a b : Root}
    (pos : 0 < ws.length) (bound : ws.length ≤ 64)
    (known : seen (words p a ws.length b))
    (valid : Path (LinkedStep edge seen) z ws (link p a ws.length b)) :
    z = p ∧ Path edge a ws b := by
  induction ws using List.reverseRecOn generalizing b with
  | nil => simp at pos
  | append_singleton xs w ih =>
    simp only [List.length_append,List.length_singleton] at bound valid known
    obtain ⟨u,pre,last⟩ := path_append.mp valid
    obtain ⟨v,⟨q,d,j,x,y,lt,first,left,right,row,inside,outside⟩,rfl⟩ := last
    obtain ⟨rfl,rfl,rfl,rfl⟩ := distinct safe bound lt known outside right
    subst u
    suffices h : z = p ∧ Path edge a xs x from
      ⟨h.1,path_append.mpr ⟨x,h.2,_,row,rfl⟩⟩
    by_cases empty : xs.length = 0
    · have eq := first empty
      rw [List.length_eq_zero_iff.mp empty] at pre ⊢
      exact ⟨pre,eq.symm⟩
    · rw [input,ite_eq_right empty] at pre
      exact ih (by omega) (by omega) inside pre

theorem decompose {fs : List Frame}
    (claimed : ∀ m, Claimed z fs m → seen m)
    (valid : Path (LinkedStep edge seen) z ws (fs.foldl Frame.advance z))
    (bounds : ∀ f ∈ fs, 0 < f.steps ∧ f.steps ≤ 64)
    (size : ws.length = (fs.map Frame.steps).sum) :
    (∃ parts : List (List W), parts.flatten = ws ∧
      List.Forall₂ (fun f part => part.length = f.steps ∧ Path edge f.start part f.finish)
        fs parts) ∨ LinkCollision seen := by
  by_cases collision : LinkCollision seen
  · exact Or.inr collision
  left
  induction fs using List.reverseRecOn generalizing ws with
  | nil => exact ⟨[],by simpa using size,.nil⟩
  | append_singleton fs f ih =>
    let n := (fs.map Frame.steps).sum
    have len : ws.length = n + f.steps := by simpa [n] using size
    have count : (ws.drop n).length = f.steps := by rw [List.length_drop,len,Nat.add_sub_cancel_left]
    have hp : (ws.take n).length = n := by simp [len]
    rw [← List.take_append_drop n ws,List.foldl_append,List.foldl_cons,List.foldl_nil,
      Frame.advance,← count] at valid
    obtain ⟨u,pre,tail⟩ := path_append.mp valid
    have range := bounds f (by simp)
    have last : seen (words (fs.foldl Frame.advance z) f.start (ws.drop n).length f.finish) := by
      rw [count]
      exact claimed _ ⟨fs,f,[],rfl,rfl⟩
    obtain ⟨rfl,run⟩ := strip collision (by omega) (by omega) last tail
    have previous : ∀ m, Claimed z fs m → seen m := by
      rintro m ⟨pre,g,post,eq,msg⟩
      exact claimed _ ⟨pre,g,post ++ [f],by rw [eq,List.append_assoc,List.cons_append],msg⟩
    obtain ⟨parts,flat,groups⟩ := ih previous pre (fun x h => bounds x (by simp [h])) hp
    refine ⟨parts ++ [ws.drop n],by simp [flat],?_⟩
    exact List.rel_append groups (.cons ⟨count,run⟩ .nil)

end ProtogaLattice.Exec.Memory.Joint.Ordered
