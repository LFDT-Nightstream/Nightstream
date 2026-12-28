import tests.Whiteout.PrivateCompletion

/-! # First passing fresh challenge and its programmed reply -/

namespace Whiteout.LawNonce
open Whiteout.FiatShamir Whiteout.Privacy Whiteout.Retry Whiteout.OracleLabel
open ProtogaLattice.Exec.IVC.Lane.CompressedArgument
open scoped Classical
noncomputable section

private abbrev Nonce := Opening.Octets 32
private abbrev Ticket := Nonce × Ignored × Label

private def decode : Reply ≃ Raw :=
  Equiv.ofBijective raw (fromBytes_bijective.comp ofOctets_bijective)

private def respond (t : Ticket) : Reply := decode.symm (false,t.2)

private theorem passing_reply (t : Ticket) : raw (respond t) = (false,t.2) :=
  decode.apply_symm_apply _

private def program (ω : Oracle) (a : Prefix) (t : Ticket) : Oracle :=
  Function.update ω (some a) (respond t)

private theorem programmed (ω : Oracle) (a : Prefix) (t : Ticket) :
    passing (raw (program ω a t (some a))) t.2.2 ∧
      ∀ b, b ≠ some a → program ω a t b = ω b := by
  simp [program,passing_reply,passing]
  exact fun _ h => Function.update_of_ne h _ _

private def choose (rest : Game (Attempt Ticket)) (nonce : Nonce) (r : Reply) :=
  if (raw r).1 then rest else Game.pure (Attempt.success (nonce,(raw r).2))

private def search : ℕ → Game (Attempt Ticket) :=
  Nat.rec (motive := fun _ => Game (Attempt Ticket)) (Game.pure .fatal)
    (fun _ rest => Game.uniform fun nonce => Game.uniform (choose rest nonce))

private theorem split_average {A B : Type} [Fintype A] [Fintype B] (f : A × B → ℝ) :
    average f = average fun a => average fun b => f (a,b) := by
  unfold average
  rw [Fintype.sum_prod_type,Fintype.card_prod,Nat.cast_mul,← Finset.sum_div]
  ring

private theorem bit (rest : Game (Attempt Ticket)) (nonce : Nonce) (f : Attempt Ticket → ℝ) :
    average (fun r => (choose rest nonce r).mean f) =
      (rest.mean f + average (fun tail => f (.success (nonce,tail)))) / 2 := by
  let g : Raw → ℝ := fun r => if r.1 then rest.mean f else f (.success (nonce,r.2))
  have eq : average (fun r => (choose rest nonce r).mean f) = average g := by
    have eq' : (fun r => (choose rest nonce r).mean f) = g ∘ decode := by
      funext r
      change (choose rest nonce r).mean f = g (raw r)
      unfold choose g
      split <;> simp [Game.mean_pure]
    rw [eq',average,average,Fintype.card_congr decode]
    exact congrArg (fun v : ℝ => v / Fintype.card Raw) (Equiv.sum_comp decode g)
  rw [eq,split_average]
  simp only [average,Fintype.sum_bool,Fintype.card_bool,Nat.cast_ofNat,g,ite_true,
    Bool.false_eq_true,ite_false,Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
  rw [mul_div_cancel_left₀ _ (by positivity)]

private theorem law (n : ℕ) (f : Attempt Ticket → ℝ) :
    (search n).mean f = (1/2 : ℝ)^n * f .fatal +
      (1 - (1/2 : ℝ)^n) * average (fun t => f (.success t)) := by
  induction n with
  | zero =>
    change (Game.pure (.fatal : Attempt Ticket)).mean f = _
    rw [Game.mean_pure,pow_zero,one_mul,sub_self,zero_mul,add_zero]
  | succ n ih =>
    change (Game.uniform fun nonce => Game.uniform (choose (search n) nonce)).mean f = _
    rw [Game.mean_uniform]
    have step (i : Nonce) : (Game.uniform (choose (search n) i)).mean f =
        ((search n).mean f + average (fun tail => f (.success (i,tail)))) / 2 := by
      rw [Game.mean_uniform,bit]
    rw [show (fun i => (Game.uniform (choose (search n) i)).mean f) = _ from funext step]
    rw [split_average (A := Nonce) (B := Ignored × Label) (fun t => f (.success t))] at ih ⊢
    simp only [average,← Finset.sum_div,Finset.sum_add_distrib,Finset.sum_const,
      Finset.card_univ,nsmul_eq_mul] at ih ⊢
    rw [ih,pow_succ]
    field_simp
    ring

private theorem exhaustion :
    (search 256).mean (fun a => match a with | .fatal => 1 | _ => 0) = (1/2 : ℝ)^256 := by
  rw [law]
  rw [average,Finset.sum_const_zero,zero_div,mul_zero,add_zero,mul_one]

end
end Whiteout.LawNonce
