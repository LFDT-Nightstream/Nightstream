import ProtogaLattice.Proofs.History.Checkpoint.Ideal.AnswerReplay

/-! # One transducer keeps both framed prefixes, seed, producer tape and each answer rank -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Answers
open Protocols.IVC AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile
open CheckpointFullOutput (blockCodec)
open CheckpointPermutation (Block)
open FoldProjectionMachine PhysicalBitFilter

abbrev State (b : ℕ) := (Bool × Bool) ⊕ Fin (256+b) ⊕ (Bool × Fin 1024)

variable (b : ℕ)

def header (first data : Bool) : State b := .inl (first,data)
def fixed (i : Fin (256+b)) : State b := .inr (.inl i)
def rank (keep : Bool) (i : Fin 1024) : State b := .inr (.inr (keep,i))

def count {n : ℕ} (atBit : Fin n → State b) (next : State b) (i : Fin n) :=
  if h : i.val = 0 then next else atBit ⟨i.val-1,by omega⟩

def afterFrame (first : Bool) : State b :=
  if first then header b false false else fixed b ⟨255+b,by omega⟩

def step : State b → Bool → State b × Option Bool
  | .inl (first,true),x => (header b first false,some x)
  | .inl (first,false),x =>
    (if x then header b first true else afterFrame b first,some x)
  | .inr (.inl i),x => (count b (fixed b) (rank b false 1023) i,some x)
  | .inr (.inr (keep,i)),x =>
    (count b (rank b keep) (rank b (!keep) 1023) i,if keep then some x else none)

theorem frames (first : Bool) (xs ys : List Bool) :
    output (step b) (header b first false) (frame xs ys) =
      frame xs (output (step b) (afterFrame b first) ys) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    exact congrArg (fun zs => true :: x :: zs) ih

theorem chunk {n : ℕ} (atBit : Fin n → State b) (next : State b) (keep : Bool)
    (transition : ∀ i x, step b (atBit i) x =
      (count b atBit next i,if keep then some x else none))
    (xs ys : List Bool) (i : Fin n) (size : xs.length = i.val + 1) :
    output (step b) (atBit i) (xs ++ ys) =
      (if keep then xs else []) ++ output (step b) next ys := by
  induction xs generalizing i with
  | nil => simp at size
  | cons x xs ih =>
    rw [List.length_cons,Nat.succ.injEq] at size
    rw [List.cons_append,output,transition]
    by_cases done : i.val = 0
    · have hx := List.length_eq_zero_iff.mp (size.trans done)
      subst xs
      cases keep <;> simp [count,done]
    · let j : Fin n := ⟨i.val-1,by omega⟩
      have tail := ih j (by dsimp [j]; omega)
      simp only [count,done,↓reduceDIte]
      rw [tail]
      cases keep <;> rfl

theorem keep_fixed (xs ys : List Bool) (size : xs.length = 256+b) :
    output (step b) (afterFrame b false) (xs ++ ys) =
      xs ++ output (step b) (rank b false 1023) ys :=
  chunk b (fixed b) (rank b false 1023) true (fun _ _ => rfl) xs ys ⟨255+b,by omega⟩
    (by dsimp; omega)

theorem rank_bits (keep : Bool) (x : Block) (ys : List Bool) :
    output (step b) (rank b keep 1023) (Cache.path blockCodec block_fits x ++ ys) =
      (if keep then Cache.path blockCodec block_fits x else []) ++ output (step b) (rank b (!keep) 1023) ys :=
  chunk b (rank b keep) (rank b (!keep) 1023) keep (fun _ _ => rfl) _ _ 1023
    (by rw [Cache.path,List.length_ofFn]; rfl)

theorem log_bits (log : List (Block × Block)) :
    output (step b) (rank b false 1023) (logBits log) = bits blockCodec block_fits log := by
  induction log with
  | nil => rfl
  | cons e t ih =>
    unfold logBits bits at *
    rw [List.flatMap_cons,List.append_assoc,rank_bits]
    simp only [Bool.false_eq_true,↓reduceIte,List.nil_append,Bool.not_false,rank_bits,Bool.not_true,
      ih,List.flatMap_cons]

def project := output (step b) (header b true false)

theorem project_log (g r xs : List Bool) (size : xs.length = 256+b) (log : List (Block × Block)) :
    project b (frame g (frame r (xs ++ logBits log))) =
      frame g (frame r (xs ++ bits blockCodec block_fits log)) := by
  rw [project,frames,show afterFrame b true = header b false false from rfl,frames,
    keep_fixed b _ _ size,log_bits]

abbrev reader := machine (header b true false) (step b)

theorem reader_control : controlSize (reader b).tm = 3*b + 6950 := by
  have stackCount : Nat.card Stack = 3 := by rw [Nat.card_eq_fintype_card]; rfl
  have alphabets : (∑ k : Stack, Nat.card (Γ k)) = 7 := by
    change (∑ k ∈ ({Stack.input,.saved,.out} : Finset Stack), Nat.card (Γ k)) = _
    simp [Γ,Nat.card_eq_fintype_card]
  have instructions : (∑ l : Bool, statementSize (reader b).tm (code (header b true false) (step b) l)) = 14 := by
    rw [Fintype.sum_bool]
    rfl
  unfold controlSize
  change Nat.card (Reg (State b)) + Nat.card Bool + Nat.card Stack +
    (∑ k : Stack, Nat.card (Γ k)) +
    (∑ l : Bool, statementSize (reader b).tm (code (header b true false) (step b) l)) = _
  rw [stackCount,alphabets,instructions]
  simp [Reg,State,Nat.card_eq_fintype_card]
  omega

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Delivery.Answers
