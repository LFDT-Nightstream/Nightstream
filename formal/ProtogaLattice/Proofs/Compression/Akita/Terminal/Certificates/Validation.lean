import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.SourceTable
import ProtogaLattice.Spec.Security.Oracle.Oracle

/-! # Checking evidence from terminal opening trees

Akita Lemma 10.28 and Proposition 10.29. Each predicate checks either the two tagged digests
or the matrix equation and squared norm of the supplied vector. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCertificates
open AkitaTerminalCheck AkitaTerminalFork AkitaTensorSources AkitaTerminalSources AkitaTerminalSourceTable
open AkitaTerminalComparison AkitaTerminalEnergy AkitaTerminalReplay

inductive Evidence where
  | digestPair (left right : CompressedArgument.Bytes)
  | shortKernel (vector : Z)

def Valid (A : Matrix) : Evidence → Prop
  | .digestPair left right => collision left right
  | .shortKernel z => kernelAt A z

def valid (A : Matrix) : Evidence → Bool
  | .digestPair left right => decide (left ≠ right ∧ digest left = digest right)
  | .shortKernel z => decide (z ≠ 0 ∧ (∀ i, matVec A z i = 0) ∧ vectorEnergy z ≤ AkitaRegisteredRadius.collisionLimit)

theorem valid_iff (A : Matrix) (v : Evidence) : valid A v = true ↔ Valid A v := by
  cases v <;> simp [valid,Valid,collision,kernelAt]

def candidates (A : Matrix) (one base : Family) (k : Fin 5) : List Evidence :=
  let pair := one k
  let ref := base k
  [.digestPair (pair.left.t A) (pair.right.t A), .digestPair pair.left.e pair.right.e,
   .digestPair (pair.left.t A) ((anchor one).t A), .digestPair pair.left.e (anchor one).e,
   .digestPair (pair.left.t A) (ref.left.t A), .shortKernel (pair.cleared ref k)]

theorem candidates_iff (A : Matrix) (one base : Family) (k : Fin 5) :
    (∃ v ∈ candidates A one base k, Valid A v) ↔
      ((one k).digestCollision A ∨ collision ((one k).left.t A) ((anchor one).t A) ∨
       collision (one k).left.e (anchor one).e) ∨
      collision ((one k).left.t A) ((base k).left.t A) ∨ kernelAt A ((one k).cleared (base k) k) := by
  simp [candidates,Valid,Siblings.digestCollision,List.mem_cons,or_assoc]

open RoK

abbrev Probe := OracleComp Evidence Bool (Option Evidence)

def first {α : Type} (check : α → Probe) : List α → Probe
  | [] => .pure none
  | a :: rest => (check a).bind fun result => match result with
    | some v => .pure (some v)
    | none => first check rest

theorem first_run {α : Type} (check : α → Probe) (answer : Evidence → Bool) (xs : List α) :
    (first check xs).run answer = xs.findSome? fun x => (check x).run answer := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    simp only [first,OracleComp.run_bind,List.findSome?_cons]
    cases (check x).run answer <;> simp [OracleComp.run,ih]

theorem first_bound {α : Type} (check : α → Probe) (Q : Nat) (bound : ∀ x, (check x).QueryBound Q)
    (xs : List α) : (first check xs).QueryBound (xs.length*Q) := by
  induction xs with
  | nil => constructor
  | cons x xs ih =>
    rw [List.length_cons,Nat.succ_mul,Nat.add_comm]
    apply (bound x).bind (OracleComp.Ensures.of_forall (fun _ => trivial) _)
    rintro (_ | v) _
    · exact ih
    · constructor

def test (v : Evidence) : Probe := .query v (fun yes => .pure (if yes then some v else none))

def search (A : Matrix) (base : Family) (leaves : List Family) : Probe :=
  first (fun leaf => first (fun k => first test (candidates A leaf base k)) (List.finRange 5)) leaves

theorem search_bound (A : Matrix) (base : Family) (leaves : List Family) :
    (search A base leaves).QueryBound (leaves.length*30) := by
  apply first_bound
  intro leaf
  apply first_bound (Q := 6)
  intro k
  apply first_bound (Q := 1)
  intro v
  exact .query fun _ => .pure _ _

theorem test_list (xs : List Evidence) (answer : Evidence → Bool) :
    (xs.findSome? fun v => (test v).run answer) = xs.find? answer := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases h : answer x <;> simp [test,OracleComp.run,h] at ih ⊢; assumption

def scan (A : Matrix) (base : Family) (leaves : List Family) : Option Evidence :=
  (search A base leaves).run (valid A)

theorem scan_eq (A : Matrix) (base : Family) (leaves : List Family) :
    scan A base leaves = leaves.findSome? fun leaf => (List.finRange 5).findSome? fun k =>
      (candidates A leaf base k).find? (valid A) := by
  simp only [scan,search,first_run,test_list]

theorem scan_some (A : Matrix) (base : Family) (leaves : List Family) (v : Evidence)
    (found : scan A base leaves = some v) : Valid A v := by
  rw [scan_eq] at found
  obtain ⟨leaf,_,row⟩ := List.exists_of_findSome?_eq_some found
  obtain ⟨k,_,ok⟩ := List.exists_of_findSome?_eq_some row
  exact (valid_iff A v).mp (List.find?_some ok)

theorem scan_none (A : Matrix) (base : Family) (leaves : List Family) :
    scan A base leaves = none ↔
      ∀ leaf ∈ leaves, ¬ familyCollision leaf A ∧ ∀ k, ¬ collision ((leaf k).left.t A) ((base k).left.t A) ∧
        ¬ kernelAt A ((leaf k).cleared (base k) k) := by
  simp only [scan_eq,List.findSome?_eq_none_iff,List.find?_eq_none]
  simp only [valid_iff]
  constructor
  · intro h leaf mem
    have each (k : Fin 5) := (candidates_iff A leaf base k).not.mp
      (by simpa using h leaf mem k (by simp))
    exact ⟨fun ⟨k,bad⟩ => each k (Or.inl bad),fun k =>
      ⟨fun bad => each k (Or.inr (Or.inl bad)),fun bad => each k (Or.inr (Or.inr bad))⟩⟩
  · intro h leaf mem k _ v hv ok
    have abc := (candidates_iff A leaf base k).mp ⟨v,hv,ok⟩
    rcases abc with localBad | different | short
    · exact (h leaf mem).1 ⟨k,localBad⟩
    · exact ((h leaf mem).2 k).1 different
    · exact ((h leaf mem).2 k).2 short

theorem forest_checked {entry : Entrance} {budget : Nat} (f : OpeningForest entry budget) (A : Matrix)
    (loaded : loadMatrix budget = some A) (leaves : List Family)
    (cover : ∀ l, f.leaves l ∈ leaves) :
    match (search A (f.leaves f.base) leaves).run (valid A) with
    | some v => Valid A v
    | none => entry.opening = Compression.Lib.mle entry.predecessor.openingPoint (witnessTable f.source) := by
  change match scan A (f.leaves f.base) leaves with
    | some v => Valid A v
    | none => _
  cases found : scan A (f.leaves f.base) leaves with
  | some v => exact scan_some _ _ _ _ found
  | none =>
    have safe := (scan_none ..).mp found
    apply (f.bound A loaded).resolve_left
    rintro (⟨l,bad⟩ | ⟨l,k,bad⟩ | ⟨l,k,bad⟩)
    · exact (safe _ (cover l)).1 bad
    · exact ((safe _ (cover l)).2 k).1 bad
    · exact ((safe _ (cover l)).2 k).2 bad

open AkitaTerminalInterpolation AkitaTerminalColumns RoK.ChallengeTree

theorem leaf_listing {entry : Entrance} {budget : Nat} (f : OpeningForest entry budget)
    (regular : ∀ b i pre, (f.tree b i pre).card = 3) :
    ∃ leaves : List Family, leaves.length = 2*3^16 ∧ ∀ l, f.leaves l ∈ leaves := by
  classical
  let rows (b : Bool) := ((f.tree b).allPaths.attach.toList.map fun t =>
    f.leaves ⟨b,⟨t.val,((f.tree b).mem_allPaths _).mp t.property⟩⟩)
  have len (b : Bool) : (rows b).length = 3^16 := by
    simp [rows,(f.tree b).allPaths_card 3 (regular b)]
  have mem (b : Bool) (t : Path (f.tree b)) : f.leaves ⟨b,t⟩ ∈ rows b := by
    refine List.mem_map.mpr ⟨⟨t.val,((f.tree b).mem_allPaths _).mpr t.property⟩,?_,rfl⟩
    simp
  refine ⟨rows false ++ rows true,by rw [List.length_append,len,len]; decide,?_⟩
  rintro ⟨b,t⟩
  cases b
  · exact List.mem_append_left _ (mem false t)
  · exact List.mem_append_right _ (mem true t)

def ScanResult {entry : Entrance} {budget : Nat} (f : OpeningForest entry budget) (A : Matrix)
    (leaves : List Family) : Prop :=
  match scan A (f.leaves f.base) leaves with
  | some v => Valid A v
  | none => entry.opening = Compression.Lib.mle entry.predecessor.openingPoint (witnessTable f.source)

theorem regular_scan {entry : Entrance} {budget : Nat} (f : OpeningForest entry budget) (A : Matrix)
    (loaded : loadMatrix budget = some A) (regular : ∀ b i pre, (f.tree b i pre).card = 3) :
    ∃ leaves : List Family, (∀ l, f.leaves l ∈ leaves) ∧
      (search A (f.leaves f.base) leaves).QueryBound 2582803260 ∧
      ScanResult f A leaves := by
  obtain ⟨leaves,len,covers⟩ := leaf_listing f regular
  refine ⟨leaves,covers,?_,forest_checked f A loaded leaves covers⟩
  convert search_bound A (f.leaves f.base) leaves using 1
  rw [len]
  decide

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalCertificates
