import tests.Whiteout.StepResponse

/-! # Little-endian move and dummy draws in the order consumed by Rust -/

namespace Whiteout.StepWords
open Whiteout.Privacy
noncomputable section

run_cmd do
  for m in [`CoinTape,`CoinVector,`StepChart,`StepGram,`StepResponse,`LawNonce] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev Triple := Fin (2^64) × Fin (2^64) × Fin (2^64)

private def le192 : Triple ≃ Fin (2^192) where
  toFun a := ⟨a.1.val + 2^64 * a.2.1.val + 2^128 * a.2.2.val,by omega⟩
  invFun u := (⟨u.val % 2^64,by omega⟩,⟨(u.val / 2^64) % 2^64,by omega⟩,⟨u.val / 2^128,by omega⟩)
  left_inv a := by ext <;> dsimp <;> omega
  right_inv a := by ext; dsimp; omega

private def packSix : Triple × Triple ≃ Words :=
  (Equiv.prodComm Triple Triple).trans (Equiv.prodCongr le192 le192)

private theorem order (a b : Triple) :
    (packSix (a,b)).2.val = a.1.val + 2^64 * a.2.1.val + 2^128 * a.2.2.val ∧
    (packSix (a,b)).1.val = b.1.val + 2^64 * b.2.1.val + 2^128 * b.2.2.val := ⟨rfl,rfl⟩

private def six : Game Words := Game.uniform fun a => Game.pure (packSix a)

private theorem six_mean (f : Words → ℝ) : six.mean f = words.mean f := by
  delta six words
  rw [Game.mean_uniform,Game.mean_uniform]
  have left (a : Triple × Triple) : (Game.pure (packSix a)).mean f = f (packSix a) :=
    Game.mean_pure _ _
  have right (z : Fin (2^192)) :
      (Game.uniform fun i => Game.pure (z,i)).mean f = average (fun i => f (z,i)) := by
    rw [Game.mean_uniform]
    exact congrArg average (funext fun i => Game.mean_pure _ _)
  rw [funext left,funext right]
  rw [average,Equiv.sum_comp packSix f,Fintype.card_congr packSix,Fintype.sum_prod_type]
  simp only [average,← Finset.sum_div,Words,Fintype.card_prod,Nat.cast_mul]
  ring

private def drawTape : ℕ → Game Tape :=
  Nat.rec (motive := fun _ => Game Tape) (initialPair.map fun p => (p,[]))
    fun _ d => d.bind fun c => six.map fun w => (c.1,c.2 ++ [w])

private theorem tape_eq (n : ℕ) (f : Tape → ℝ) :
    (drawTape n).mean f = (sampleTape n).mean f := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    change ((drawTape n).bind fun c => six.map fun w => (c.1,c.2 ++ [w])).mean _ =
      ((sampleTape n).bind fun c => words.map fun w => (c.1,c.2 ++ [w])).mean _
    rw [Game.mean_bind,Game.mean_bind,ih]
    apply congrArg (sampleTape n).mean
    funext c
    rw [Game.map,Game.map,Game.mean_bind,Game.mean_bind,six_mean]

end
end Whiteout.StepWords
