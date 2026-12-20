import ProtogaLattice.Proofs.History.Checkpoint.Ideal.BitRecovery

/-! # Reading the initial coin prefix without advancing over unrequested coins -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointFullOutput

variable {C D α β : Type} {u v : ℕ}
variable (coinCode : Word u ≃ C) (packetCode : Word v ≃ D)

theorem consume_cap (p : Source C D α) (b : ℕ) (t : Word b) :
    ((p.cap u v b).consume coinCode packetCode b t).join = p.consume coinCode packetCode b t := by
  induction p generalizing b with
  | finish => rfl
  | coin next ih =>
    by_cases ok : u ≤ b
    · simp only [cap,ite_eq_left ok,consume,dite_eq_left ok,ih]
    · simp only [cap,ite_eq_right ok,consume,dite_eq_right ok]; rfl
  | packet next ih =>
    by_cases ok : v ≤ b
    · simp only [cap,ite_eq_left ok,consume,dite_eq_left ok,ih]
    · simp only [cap,ite_eq_right ok,consume,dite_eq_right ok]; rfl

def decodeCoins : (m : ℕ) → Retry.Tape C m → (b : ℕ) → Word b → Retry.Tape C m
  | 0,_,_,_ => ()
  | m+1,(x,s),b,t =>
    if h : u ≤ b then
      let p := pull coinCode h t
      (p.1,decodeCoins m s (b-u) p.2)
    else (x,s)

def resume (program : Source C D β) : ℕ → (b : ℕ) → Word b → Option β
  | 0,b,t => program.consume coinCode packetCode b t
  | n+1,b,t =>
    if h : u ≤ b then resume program n (b-u) (pull coinCode h t).2 else none

theorem coins_then {m : ℕ} (p : Supply C D α m 0) (fill : Retry.Tape C m)
    (next : α → Source C D β) (b : ℕ) (t : Word b) :
    ((stream p).bind next).consume coinCode packetCode b t =
      let r := p.run 1 0 (decodeCoins coinCode m fill b t) ()
      resume coinCode packetCode (next r.1) r.2 b t := by
  induction m generalizing b with
  | zero => cases p; rfl
  | succ m ih =>
    cases p with
    | done => rfl
    | coin f =>
      obtain ⟨x,s⟩ := fill
      by_cases ok : u ≤ b
      · simp only [stream,bind,consume,ok,↓reduceDIte,decodeCoins,Supply.run,Nat.one_add,resume]
        exact ih _ s _ _
      · simp only [stream,bind,consume,ok,↓reduceDIte,decodeCoins,Supply.run,Nat.one_add,resume]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
