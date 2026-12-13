import ProtogaLattice.Proofs.History.Checkpoint.Ideal.ForwardBits

/-! # Consumed bits of a finite request stream and replay with a zero suffix -/

namespace ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped BigOperators

def pad (n : ℕ) (bits : List Bool) : Word n := fun i => bits[i.val]?.getD false

theorem cast_pad {m n : ℕ} (h : m = n) (bits : List Bool) :
    Equiv.cast (congrArg Word h) (pad m bits) = pad n bits := by
  subst n
  rfl

theorem split_pad {w : ℕ} (n : ℕ) (x : Word w) (bits : List Bool) :
    splitBits w n (pad (w+n) (List.ofFn x ++ bits)) = (x,pad n bits) := by
  apply Prod.ext
  · funext i
    change pad _ _ (Fin.castAdd n i) = x i
    simp [pad,List.getElem?_append_left]
  · funext i
    change pad _ _ (Fin.natAdd w i) = pad n bits i
    simp [pad,List.getElem?_append_right]

theorem pull_pad {X : Type} {w b : ℕ} (code : Word w ≃ X) (ok : w ≤ b) (x : X) (bits : List Bool) :
    pull code ok (pad b (List.ofFn (code.symm x) ++ bits)) = (x,pad (b-w) bits) := by
  rw [pull,Equiv.trans_apply,cast_pad (Nat.add_sub_of_le ok).symm,Equiv.trans_apply,split_pad]
  simp

variable {C D α : Type} {u v : ℕ} (cc : Word u ≃ C) (pc : Word v ≃ D)

def consumed : Source C D α → (b : ℕ) → Word b → List Bool
  | .finish _,_,_ => []
  | .coin next,b,t =>
    if ok : u ≤ b then
      let part := pull cc ok t
      List.ofFn (cc.symm part.1) ++ consumed (next part.1) (b-u) part.2
    else []
  | .packet next,b,t =>
    if ok : v ≤ b then
      let part := pull pc ok t
      List.ofFn (pc.symm part.1) ++ consumed (next part.1) (b-v) part.2
    else []

variable (p : Source C D α) (b : ℕ)

theorem consume_pad (t : Word b) :
    p.consume cc pc b (pad b (p.consumed cc pc b t)) = p.consume cc pc b t := by
  induction p generalizing b with
  | finish => rfl
  | coin next ih | packet next ih =>
    simp only [consumed,consume]
    split
    · simp only [pull_pad,ih]
    · rfl

theorem consumed_size (t : Word b) : (p.consumed cc pc b t).length ≤ b := by
  induction p generalizing b with
  | finish => exact Nat.zero_le _
  | coin next ih | packet next ih =>
    simp only [consumed]
    split
    · rw [List.length_append,List.length_ofFn]
      exact Nat.add_le_of_le_sub' (by assumption) (ih _ _ _)
    · exact Nat.zero_le _

theorem consumed_mean [Fintype C] [Nonempty C] [Fintype D] [Nonempty D] :
    (𝔼 t, ((p.consumed cc pc b t).length:ℝ)) ≤ p.mean u v := by
  induction p generalizing b with
  | finish => simp [consumed,mean_finish]
  | coin next ih =>
    by_cases ok : u ≤ b
    · simp only [consumed,dite_eq_left ok,List.length_append,List.length_ofFn,Nat.cast_add,
        expect_add_distrib,Fintype.expect_const,mean_coin]
      rw [pull_mean cc ok (fun x r => ((consumed cc pc (next x) _ r).length:ℝ))]
      exact add_le_add le_rfl (expect_le_expect fun x _ => ih x _)
    · simpa [consumed,ok] using mean_nonneg u v (.coin next)
  | packet next ih =>
    by_cases ok : v ≤ b
    · simp only [consumed,dite_eq_left ok,List.length_append,List.length_ofFn,Nat.cast_add,
        expect_add_distrib,Fintype.expect_const,mean_packet]
      rw [pull_mean pc ok (fun x r => ((consumed cc pc (next x) _ r).length:ℝ))]
      exact add_le_add le_rfl (expect_le_expect fun x _ => ih x _)
    · simpa [consumed,ok] using mean_nonneg u v (.packet next)

end ProtogaLattice.Exec.IVC.InteractiveGame.Checkpoint.Ideal.Byte.Lazy.Source
