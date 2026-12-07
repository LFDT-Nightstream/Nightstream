import ProtogaLattice.Proofs.Security.Oracle.Collision

/-!
# Early-exit scans with explicit query counts
-/

namespace ProtogaLattice.RoK.SequentialProbe

open Finset

inductive Probe (α : Type*) | skip | miss | hit (answer : α)

def Probe.answer {α : Type*} : Probe α → Option α
  | .hit a => some a | _ => none

def Probe.charge {α : Type*} : Probe α → ℕ
  | .skip => 0 | _ => 1

structure Result (α : Type*) where
  answer : Option α
  calls : ℕ

def scan {α : Type*} : (n : ℕ) → (Fin n → Probe α) → Result α
  | 0,_ => ⟨none,0⟩
  | n+1,f => match f 0 with
    | .skip => scan n (Fin.tail f)
    | .miss => let rest := scan n (Fin.tail f); ⟨rest.answer,rest.calls+1⟩
    | .hit a => ⟨some a,1⟩

theorem stopped {α : Type*} {n : ℕ} (f : Fin n → Probe α) (all : ∀ i, (f i).answer = none) :
    (scan n f).answer = none := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have tail := ih (Fin.tail f) fun i => all i.succ
    cases h : f 0 with
    | skip | miss => simpa only [scan,h] using tail
    | hit a => have impossible := all 0; simp [h,Probe.answer] at impossible

theorem first {α : Type*} {n : ℕ} (f : Fin n → Probe α) (j : Fin n) (a : α)
    (found : (f j).answer = some a) (before : ∀ i < j, (f i).answer = none) :
    (scan n f).answer = some a := by
  induction n with
  | zero => exact Fin.elim0 j
  | succ n ih =>
    refine Fin.cases ?_ (fun k => ?_) j found before
    · intro good _
      cases h : f 0 <;> simp only [h,Probe.answer] at good <;> first | contradiction | simpa only [scan,h] using good
    · intro good earlier
      have clear := earlier 0 (Fin.succ_pos k)
      have rest := ih (Fin.tail f) k good fun i lt => earlier i.succ (Fin.succ_lt_succ_iff.mpr lt)
      cases h : f 0 <;> simp only [h,Probe.answer] at clear <;> first | contradiction | simpa only [scan,h] using rest

open Classical in
noncomputable def count {α : Type*} {n : ℕ} (f : Fin n → Probe α) :=
  ∑ i : Fin n, if ∀ j < i, (f j).answer = none then (f i).charge else 0

theorem calls {α : Type*} {n : ℕ} (f : Fin n → Probe α) : (scan n f).calls = count f := by
  classical
  induction n with
  | zero => simp [scan,count]
  | succ n ih =>
    have step (i : Fin n) : (∀ j < i.succ, (f j).answer = none) ↔
        (f 0).answer=none ∧ ∀ k<i,(f k.succ).answer=none := by
      constructor
      · intro h; exact ⟨h 0 (Fin.succ_pos i),fun k lt => h k.succ (Fin.succ_lt_succ_iff.mpr lt)⟩
      · rintro ⟨zero,tail⟩ j; exact Fin.cases (fun _ => zero) (fun k lt => tail k (Fin.succ_lt_succ_iff.mp lt)) j
    rw [count,Fin.sum_univ_succ]
    have z : ∀ j < (0 : Fin (n+1)), (f j).answer=none := by simp
    rw [ite_eq_left z]
    simp_rw [step]
    cases h : f 0 with
    | skip => simp only [scan,h,ih,show (Probe.skip : Probe α).answer=none from rfl,true_and,
        show (Probe.skip : Probe α).charge=0 from rfl,zero_add]; rfl
    | miss => simp only [scan,h,ih,show (Probe.miss : Probe α).answer=none from rfl,true_and,
        show (Probe.miss : Probe α).charge=1 from rfl,Nat.add_comm _ 1]; rfl
    | hit a => simp [scan,h,Probe.answer,Probe.charge]

theorem find_answer {α : Type*} {n : ℕ} (f : Fin n → Probe α) (hit : Fin n → Prop) [DecidablePred hit]
    (val : Fin n → α) (yes : ∀ i, hit i → (f i).answer = some (val i))
    (no : ∀ i, ¬ hit i → (f i).answer = none) :
    (scan n f).answer = if h : ∃ i, hit i then some (val (Fin.find hit h)) else none := by
  split
  next h => exact first f _ _ (yes _ (Fin.find_spec h)) (fun j lt => no j (Fin.find_min h lt))
  next h => exact stopped f (fun i => no i (fun v => h ⟨i,v⟩))

theorem calls_all {α : Type*} {n : ℕ} (f : Fin n → Probe α) (hit : Fin n → Prop) [DecidablePred hit]
    (val : ∀ i, (f i).answer = none ↔ ¬ hit i) (charge : ∀ i, (f i).charge = 1) :
    (scan n f).calls = searchCost hit id := by
  classical
  rw [calls,count,searchCost,card_filter]
  apply sum_congr rfl; intro i _
  simp only [val,charge,id_eq]

end ProtogaLattice.RoK.SequentialProbe
