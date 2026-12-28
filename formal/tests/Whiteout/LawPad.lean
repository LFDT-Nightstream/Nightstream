import tests.Whiteout.LawGeometry
import tests.Whiteout.LawNonce

/-! # Joint uniform pad image and mixed coefficient after selection -/

namespace Whiteout.LawPad
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.Privacy Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  for m in [`LawGeometry,`PrivateLaw,`LawNonce] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev finiteExt : Fintype ExtRing :=
  Fintype.ofEquiv (Fin 64 → E) (Nega.cf E 64).toEquiv.symm
attribute [local instance] finiteExt

private def ringPart : Out 128 ≃ ExtRing :=
  let rows : Fin 2 × Fin 64 ≃ Fin 128 := finProdFinEquiv
  let coords : (Fin 64 → Fin 2 → ZMod Q) ≃ (Fin 64 → E) :=
    Equiv.piCongrRight fun _ => (Fq2.coordEquiv (q := Q) (r := 2)).symm.toEquiv
  (Equiv.arrowCongr ((Equiv.prodComm _ _).trans rows).symm (Equiv.refl _)).trans
    ((Equiv.curry _ _ _).trans (coords.trans (Nega.cf E 64).symm.toEquiv))

private def splitPad : Out 1408 ≃ Out 1280 × ExtRing :=
  let loc : Fin 1280 ⊕ Fin 128 ≃ Fin 1408 := finSumFinEquiv
  (Equiv.arrowCongr loc.symm (Equiv.refl _)).trans
    ((Equiv.sumArrowEquivProdArrow _ _ _).trans (Equiv.prodCongr (.refl _) ringPart))

private theorem separation {X Y : Type} (draw : Out 1280 → Game X)
    (shift : Out 1280 → X → ExtRing) (post : Out 1280 → X → ExtRing → Game Y) (f : Y → ℝ) :
    (Game.uniform fun p : Out 1408 =>
      let a := splitPad p
      (draw a.1).bind fun x => post a.1 x (a.2 + shift a.1 x)).mean f =
    (Game.uniform fun u => (draw u).bind fun x =>
      Game.uniform fun e => post u x e).mean f := by
  let g := fun v : Out 1280 × ExtRing =>
    (draw v.1).mean fun x => (post v.1 x (v.2 + shift v.1 x)).mean f
  have split : average (fun p => g (splitPad p)) = average g := by
    rw [average,average,Fintype.card_congr splitPad,Equiv.sum_comp splitPad g]
  rw [Game.mean_uniform,Game.mean_uniform]
  refine Eq.trans ?_ (split.trans ?_)
  · apply congrArg average
    funext p
    exact Game.mean_bind _ _ _
  rw [split_average]
  apply congrArg average
  funext u
  dsimp only [g]
  rw [Game.mean_bind]
  rw [switch (draw u) (fun e x => (post u x (e + shift u x)).mean f)]
  apply congrArg (draw u).mean
  funext x
  rw [Game.mean_uniform]
  unfold average
  exact congrArg (fun v : ℝ => v / Fintype.card ExtRing)
    (Equiv.sum_comp (Equiv.addRight (shift u x)) fun e => (post u x e).mean f)

private theorem mixed {n : ℕ} {T : Type} [AddCommGroup T] [Module ChallengeRing T]
    (p : Linear n T) (rel : Residual.Relation E) (pre : Whiteout.Native.Prefix) (rho : Fin 11 → E)
    (s y z : Vec n) (c : ChallengeRing) (ell : ExtRing) (blind : p.blind s = ell)
    (resp : z = y + c • s) :
    let f := compiled rel pre rho
    (p.commit rel pre rho s y).e1 =
      ell + (f (1,s) (0,z - c • s) + f (0,z - c • s) (1,s)) := by
  rw [resp,add_sub_cancel_right,← blind]
  exact add_assoc _ _ _

end
end Whiteout.LawPad
