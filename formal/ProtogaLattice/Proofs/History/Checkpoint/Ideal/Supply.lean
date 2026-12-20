import ProtogaLattice.Proofs.History.Checkpoint.Ideal.CoinPrefix

/-! # Interleaved coin and packet requests with separate remaining capacities -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

inductive Supply (C D α : Type) : ℕ → ℕ → Type
  | done {m n} (x : α) : Supply C D α m n
  | coin {m n} (next : C → Supply C D α m n) : Supply C D α (m+1) n
  | packet {m n} (next : D → Supply C D α m n) : Supply C D α m (n+1)

namespace Supply
variable {C D α β : Type} {m n : ℕ}

def run (u v : ℕ) : {i j : ℕ} → Supply C D α i j → Retry.Tape C i → Retry.Tape D j → α × ℕ
  | _,_,.done a,_,_ => (a,0)
  | _+1,_,.coin next,(c,t),s =>
    let out := run u v (next c) t s
    (out.1,u + out.2)
  | _,_+1,.packet next,t,(d,s) =>
    let out := run u v (next d) t s
    (out.1,v + out.2)

def map (f : α → β) : {i j : ℕ} → Supply C D α i j → Supply C D β i j
  | _,_,.done x => .done (f x)
  | _,_,.coin next => .coin fun c => map f (next c)
  | _,_,.packet next => .packet fun d => map f (next d)

theorem run_map (u v : ℕ) (f : α → β) (p : Supply C D α m n) (t : Retry.Tape C m) (s : Retry.Tape D n) :
    (p.map f).run u v t s = (f (p.run u v t s).1,(p.run u v t s).2) := by
  induction p with
  | done => rfl
  | coin next ih => obtain ⟨c,t⟩ := t; simp only [map,run,ih]
  | packet next ih => obtain ⟨d,s⟩ := s; simp only [map,run,ih]

def record : {i j : ℕ} → Supply C D α i j → Retry.Tape C i → Supply C D (Retry.Tape C i × α) i j
  | _,_,.done x,fill => .done (fill,x)
  | _+1,_,.coin next,(_,fill) => .coin fun c =>
    map (fun z => ((c,z.1),z.2)) (record (next c) fill)
  | _,_,.packet next,fill => .packet fun d => record (next d) fill

theorem run_record (u v : ℕ) (p : Supply C D α m n) (t fill : Retry.Tape C m) (s : Retry.Tape D n) :
    (p.record fill).run u v t s =
      ((splice m t fill (p.run 1 0 t s).2,(p.run u v t s).1),(p.run u v t s).2) := by
  induction p with
  | @done i j x =>
    cases i with
    | zero => cases fill; rfl
    | succ => rfl
  | coin next ih =>
    obtain ⟨c,t⟩ := t
    obtain ⟨_,fill⟩ := fill
    simp only [record,run]
    erw [run_map,ih,Nat.one_add]
    rfl
  | packet next ih =>
    obtain ⟨d,s⟩ := s
    simp only [record,run,ih,zero_add]

end Supply
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
