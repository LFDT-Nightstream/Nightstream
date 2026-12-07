import ProtogaLattice.Implementation.Compression.Akita.Recursive.Groups
import Init.Data.Range.Lemmas

/-!
# The native group reader selects the first matching codes

Akita d50f700 `sampler/stream.rs::first_accepted`. The returned vector contains the first group.count candidates passing both decoding and the shell filter, in message order.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSharedPoolReader

open AkitaRecursiveGroups CompressedArgument

abbrev Kept (shell : Shell) := {xs : Support // ∃ code, candidate shell code = some xs ∧ shell.keeps xs = true}

def accepted (shell : Shell) (code : ℕ) : Option (Kept shell) :=
  if let some c := (candidate shell code).attach then
    if kept : shell.keeps c.val then some ⟨c.val,code,c.property,kept⟩ else none
  else none

def step (g : Group) (raw : Array UInt8) (i : ℕ) (out : Array (Kept g.shell)) : Option (ForInStep (Array (Kept g.shell))) :=
  if out.size = g.count then some (.done out)
  else some (.yield ((accepted g.shell (codeAt g.shell.width raw i)).elim out out.push))

theorem scan (g : Group) (raw : Array UInt8) (is : List ℕ) (out : Array (Kept g.shell))
    (fits : out.size ≤ g.count) :
    forIn is out (step g raw) =
      some ((out.toList ++ is.filterMap (fun i => accepted g.shell (codeAt g.shell.width raw i))).take g.count).toArray := by
  induction is generalizing out with
  | nil => simp [List.take_of_length_le fits]
  | cons i is ih =>
    rw [List.forIn_cons]
    by_cases full : out.size = g.count
    · simp only [step,ite_eq_left full,Option.pure_def]
      rw [← full,← Array.length_toList (xs := out),List.take_left,Array.toArray_toList]
      rfl
    · simp only [step,ite_eq_right full]
      cases kept : accepted g.shell (codeAt g.shell.width raw i) with
      | none =>
        simpa [kept] using ih out fits
      | some x =>
        have room : (out.push x).size ≤ g.count := by simp; omega
        simpa [kept,List.append_assoc] using ih (out.push x) room

theorem reader (g : Group) (n : ℕ) (raw : Bytes) (len : raw.length = g.messageBytes n) :
    let kept := (List.range n).filterMap fun i => accepted g.shell (codeAt g.shell.width raw.toArray i)
    g.samplePool n raw = if h : g.count ≤ kept.length then
      some ⟨(kept.take g.count).toArray,by simp [Nat.min_eq_left h]⟩ else none := by
  dsimp only
  let f := step g raw.toArray
  unfold Group.samplePool
  simp only [len,guard,ite_true,pure,Option.bind_eq_bind,Option.bind_some]
  conv_lhs =>
    enter [1,3,i,out]
    equals f i out =>
      dsimp [f,step,accepted]
      split
      · rfl
      · cases h : (candidate g.shell (codeAt g.shell.width raw.toArray i)).attach with
        | none => rfl
        | some x => by_cases k : g.shell.keeps x.val = true <;> simp [k]
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  simp only [Std.Legacy.Range.size, Nat.sub_zero,Nat.add_sub_cancel,Nat.div_one,List.range'_eq_map_range, Nat.zero_add,show (fun x : ℕ => x) = id from rfl,List.map_id]
  rw [scan g raw.toArray _ #[] (by simp)]
  simp only [List.nil_append,Option.bind_some,List.size_toArray,List.length_take]
  split <;> rename_i h
  · have small := min_eq_left_iff.mp h
    simp [small]
  · have large : ¬g.count ≤ _ := fun bound => h (Nat.min_eq_left bound)
    simp [large]

end ProtogaLattice.Exec.IVC.Lane.AkitaSharedPoolReader
