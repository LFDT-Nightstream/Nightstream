import ProtogaLattice.Proofs.History.Checkpoint.Ideal.LogDecode

/-! # Bounded replay from consecutive answers in the order of the forward calls -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Answers
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open RoK (OracleComp)

variable {X Y α : Type} {M w : ℕ} (codec : Fin M ≃ Y) (fit : M ≤ 2^w)

def bits (log : List (X × Y)) := log.flatMap fun e => Cache.path codec fit e.2

theorem bits_size (log : List (X × Y)) : (bits codec fit log).length = w * log.length := by
  induction log with
  | nil => simp [bits]
  | cons h t ih =>
    unfold bits at *
    rw [List.flatMap_cons,List.length_append,ih,List.length_cons,Nat.mul_succ,Nat.add_comm]
    simp [Cache.path]

def play (w : ℕ) (codec : Fin M ≃ Y) : ℕ → OracleComp X Y α → List Bool → Option α
  | _,.pure a,xs => if xs = [] then some a else none
  | 0,.query _ _,_ => none
  | n+1,.query _ k,xs => do
    let (y,rest) ← takeRank w codec xs
    play w codec n (k y) rest

variable (P : OracleComp X Y α) (p : X → Y) (n : ℕ)

theorem play_log (tail : List Bool) :
    play w codec n P (bits codec fit (P.trace p) ++ tail) =
      if (P.trace p).length ≤ n ∧ tail = [] then some (P.run p) else none := by
  induction P generalizing n with
  | pure a => simp [play,OracleComp.trace,bits,OracleComp.run]
  | query x k ih =>
    cases n with
    | zero => simp [play,OracleComp.trace]
    | succ n =>
      simp only [OracleComp.trace,OracleComp.run,List.length_cons,Nat.succ_le_succ_iff]
      change play w codec (n+1) (.query x k)
        ((Cache.path codec fit (p x) ++ bits codec fit ((k (p x)).trace p)) ++ tail) = _
      rw [List.append_assoc,play,rank_prefix codec fit]
      exact ih (p x) n

theorem play_short (j : ℕ) (short : j < w * (P.trace p).length) :
    play w codec n P ((bits codec fit (P.trace p)).take j) = none := by
  induction P generalizing n j with
  | pure => simp [OracleComp.trace] at short
  | query x k ih =>
    cases n with
    | zero => rfl
    | succ n =>
      let first := Cache.path codec fit (p x)
      have len : first.length = w := by simp [first,Cache.path]
      let rest := bits codec fit ((k (p x)).trace p)
      change play w codec (n+1) (.query x k) ((first ++ rest).take j) = none
      rw [play]
      by_cases ok : w ≤ j
      · rw [List.take_append,List.take_of_length_le (len.trans_le ok),len,rank_prefix codec fit]
        simp only [OracleComp.trace,List.length_cons,Nat.mul_succ] at short
        exact ih (p x) n (j-w) (by omega)
      · simp [takeRank,takeWord,ok]

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Answers
