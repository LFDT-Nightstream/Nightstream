import ProtogaLattice.Proofs.Compression.Game.SumCheck

/-! # Perfect completeness of finite public-coin verifier games
-/

namespace ProtogaLattice.Compression.Game

def CanEnsure {α : Type} : Game α → (α → Prop) → Prop
  | pure a, P => P a
  | draw C _ next, P => ∀ c : C, CanEnsure (next c) P
  | recv M next, P => ∃ m : M, CanEnsure (next m) P

open Classical in
noncomputable def ensuring {α : Type} (P : α → Prop) : Strategy α := fun M inst next =>
  if h : ∃ m : M, CanEnsure (next m) P then h.choose else Classical.choice inst

theorem CanEnsure.prob_one {α : Type} {g : Game α} {P : α → Prop} (h : CanEnsure g P) :
    prob (ensuring P) g P = 1 := by
  classical
  induction g with
  | pure a => change P a at h; simp only [prob,ite_eq_left h]
  | draw C bad next ih => simp only [prob,fun c => ih c (h c),Fintype.expect_const]
  | recv M next ih =>
    change prob (ensuring P) (next (ensuring P M next)) P = 1
    apply ih
    change CanEnsure (next (if hx : ∃ m, CanEnsure (next m) P then hx.choose else _)) P
    change ∃ m, CanEnsure (next m) P at h
    rw [dite_eq_left h]
    exact h.choose_spec

theorem CanEnsure.mono {α : Type} {g : Game α} {P Q : α → Prop} (h : CanEnsure g P)
    (included : ∀ a, P a → Q a) : CanEnsure g Q := by
  induction g with
  | pure a => exact included a h
  | draw _ _ _ ih => exact fun c => ih c (h c)
  | recv _ _ ih => obtain ⟨m,hm⟩ := h; exact ⟨m,ih m hm⟩

theorem CanEnsure.bind {α β : Type} {g : Game α} {P : α → Prop} {Q : β → Prop}
    (h : CanEnsure g P) (f : α → Game β) (next : ∀ a, P a → CanEnsure (f a) Q) : CanEnsure (g.bind f) Q := by
  induction g with
  | pure a => exact next a h
  | draw _ _ _ ih => exact fun c => ih c (h c)
  | recv _ _ ih => obtain ⟨m,hm⟩ := h; exact ⟨m,ih m hm⟩

open Lib Polynomial in
theorem sumcheck_complete {K : Type} [Field K] [Fintype K] [DecidableEq K] {n d : Nat}
    {truth : List K → K} {round : List K → K[X]} (model : RoundTruth d n truth round) (remaining : Nat)
    (point : List K) (room : point.length + remaining = n) :
    CanEnsure (sumcheck d round remaining point (truth point)) (fun out => ∃ p, out = some (p,truth p) ∧ p.length = n) := by
  induction remaining generalizing point with
  | zero => exact ⟨point,rfl,by simpa using room⟩
  | succ r ih =>
    have short : point.length < n := by omega
    let msg := fun i : Fin (d+1) => (round point).coeff i
    refine ⟨msg,?_⟩
    dsimp only
    rw [show coeffPoly msg = round point from coeffPoly_coeff _ (model.degree point short),model.halves point short,ite_eq_left rfl]
    intro c
    dsimp only
    rw [model.binds point c short]
    exact ih _ (by simp; omega)

end ProtogaLattice.Compression.Game
