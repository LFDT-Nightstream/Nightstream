import ProtogaLattice.Proofs.History.Checkpoint.Ideal.Supply

/-! # One shared limit on independent random requests across adaptive continuations -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput Finset Fintype
open scoped BigOperators

inductive Source (C D α : Type)
  | finish (value : α)
  | coin (next : C → Source C D α)
  | packet (next : D → Source C D α)

namespace Source
variable {C D α β : Type}

def bind (p : Source C D α) (next : α → Source C D β) : Source C D β :=
  match p with
  | .finish a => next a
  | .coin f => .coin fun c => bind (f c) next
  | .packet f => .packet fun d => bind (f d) next

def stream : {m n : ℕ} → Supply C D α m n → Source C D α
  | _,_,.done x => .finish x
  | _,_,.coin next => .coin fun c => stream (next c)
  | _,_,.packet next => .packet fun d => stream (next d)

variable (u v : ℕ)

def cap : Source C D α → ℕ → Source C D (Option α)
  | .finish x,_ => .finish (some x)
  | .coin next,b => if u ≤ b then .coin fun c => cap (next c) (b-u) else .finish none
  | .packet next,b => if v ≤ b then .packet fun d => cap (next d) (b-v) else .finish none

def Fits : Source C D α → ℕ → Prop
  | .finish _,_ => True
  | .coin next,b => u ≤ b ∧ ∀ c, Fits (next c) (b-u)
  | .packet next,b => v ≤ b ∧ ∀ d, Fits (next d) (b-v)

theorem cap_fits (p : Source C D α) (b : ℕ) : (p.cap u v b).Fits u v b := by
  induction p generalizing b with
  | finish => trivial
  | coin next ih =>
    rw [cap]
    split
    next can => exact ⟨can,fun c => ih c _⟩
    next => trivial
  | packet next ih =>
    rw [cap]
    split
    next can => exact ⟨can,fun d => ih d _⟩
    next => trivial

variable [Fintype C] [Fintype D]

noncomputable def law (g : α → ℕ → ℝ) : Source C D α → ℝ
  | .finish x => g x 0
  | .coin next => 𝔼 c, law (fun a n => g a (u+n)) (next c)
  | .packet next => 𝔼 d, law (fun a n => g a (v+n)) (next d)

theorem law_bind (g : β → ℕ → ℝ) (p : Source C D α) (f : α → Source C D β) :
    (p.bind f).law u v g =
      p.law u v (fun a i => (f a).law u v (fun b j => g b (i+j))) := by
  induction p generalizing g with
  | finish => simp [law,bind]
  | coin next ih => simp only [bind,law,ih,Nat.add_assoc]
  | packet next ih => simp only [bind,law,ih,Nat.add_assoc]

variable [Nonempty C] [Nonempty D]

theorem constant_law (p : Source C D α) (r : ℝ) : p.law u v (fun _ _ => r) = r := by
  induction p <;> simp_all only [law,Fintype.expect_const]

theorem stream_law {m n : ℕ} (p : Supply C D α m n) (g : α → ℕ → ℝ) :
    (stream p).law u v g =
      𝔼 t, 𝔼 s, g (p.run u v t s).1 (p.run u v t s).2 := by
  induction p generalizing g with
  | done => simp [stream,law,Supply.run]
  | coin next ih =>
    rw [stream,law,Retry.mean_step]
    apply expect_congr rfl
    intro c _
    rw [ih]
    rfl
  | packet next ih =>
    rw [stream,law]
    simp_rw [Retry.mean_step (α := D)]
    rw [expect_comm (ι := Retry.Tape C _) (κ := D)]
    apply expect_congr rfl
    intro d _
    rw [ih]
    rfl

theorem cap_law (g : Option α → ℝ) (p : Source C D α) (b : ℕ) :
    (p.cap u v b).law u v (fun a _ => g a) =
      p.law u v (fun a n => if n ≤ b then g (some a) else g none) := by
  induction p generalizing b with
  | finish => simp [cap,law]
  | coin next ih =>
    rw [cap,law]
    split
    next can =>
      have eq (n : ℕ) : u+n ≤ b ↔ n ≤ b-u := by omega
      simp only [law,ih,eq]
    next over =>
      have no (n : ℕ) : ¬u+n ≤ b := by omega
      simp [law,no,constant_law]
  | packet next ih =>
    rw [cap,law]
    split
    next can =>
      have eq (n : ℕ) : v+n ≤ b ↔ n ≤ b-v := by omega
      simp only [law,ih,eq]
    next over =>
      have no (n : ℕ) : ¬v+n ≤ b := by omega
      simp [law,no,constant_law]

end Source
end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy
