import tests.Whiteout.StepMessage

/-! # Agreement of the quadratic cross term after changing only blinding coordinates -/

namespace Whiteout.StepAccess
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

run_cmd do
  for m in [`StepChart,`StepGram,`StepResponse,`StepMessage,`StepCap,`StepPlan,`CoinTape,
      `PrivateInput,`LawNonce,`CoinForget] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private def correction (a : Statement) (s : Vec slices) (o : Result Space) : ExtRing :=
  match o.outcome with
  | .success (t,x) => crossTerm a s t x
  | _ => 0

private def reveal (a : Statement) (w : Witness) (o : Result Space) : ExtRing :=
  blind a w + correction a (secret w) o

private def Radical (a : Statement) (d : Vec slices) :=
  ∀ v, quad a (0,d) v = 0 ∧ quad a v (0,d) = 0

private theorem polar (f : Quad slices) (s r : Vec slices) (c : ChallengeRing) (z : Vec slices)
    (h : ∀ v, f (0,s-r) v = 0 ∧ f v (0,s-r) = 0) :
    f (1,s) (0,z-c • s) + f (0,z-c • s) (1,s) =
      f (1,r) (0,z-c • r) + f (0,z-c • r) (1,r) := by
  let u := ((1 : ChallengeRing),r)
  let y := ((0 : ChallengeRing),z - c • r)
  let d := ((0 : ChallengeRing),s-r)
  have hu : ((1 : ChallengeRing),s) = u + d := by
    apply Prod.ext
    · exact (add_zero _).symm
    · change s = r + (s-r)
      abel
  have hy : ((0 : ChallengeRing),z - c • s) = y - c • d := by
    apply Prod.ext
    · simp [y,d]
    · change z - c • s = z - c • r - c • (s-r)
      rw [smul_sub]
      abel
  have left (v) : f d v = 0 := (h v).1
  have right (v) : f v d = 0 := (h v).2
  change f (1,s) (0,z-c • s) + f (0,z-c • s) (1,s) = f u y + f y u
  rw [hu,hy]
  simp only [map_add,map_sub,map_smul,LinearMap.add_apply,LinearMap.sub_apply,
    LinearMap.smul_apply,left,right,smul_zero,add_zero,sub_zero]

private theorem cross_eq (a : Statement) (s r : Vec slices) (h : Radical a (s-r))
    (t : Ticket) (x : Space) : crossTerm a s t x = crossTerm a r t x := by
  delta crossTerm quad
  delta Radical quad at h
  simp only [← compiled_eq] at h ⊢
  exact polar _ _ _ _ _ h

private theorem separate (a : Statement) (w : Witness) (s : Vec slices) (e : ExtRing)
    (he : blind a w = e) (h : Radical a (secret w-s)) :
    reveal a w = fun o => e + correction a s o := by
  funext o
  delta reveal correction
  rw [he]
  cases o.outcome with
  | success x => exact congrArg (e + ·) (cross_eq a _ _ h x.1 x.2)
  | _ => rfl

private theorem clipped {V C : Type} (sampleAt : V → C → Ticket → Option Space)
    (v : V) (c : C) (t : Ticket) (x : Space)
    (h : clip cap sampleAt v c t = some x) :
    sampleAt v c t = some x ∧ x ∈ cap t := by
  delta clip at h
  cases eq : sampleAt v c t with
  | none => rw [eq] at h; contradiction
  | some y =>
    rw [eq] at h
    dsimp only at h
    split at h
    · cases Option.some.inj h
      exact ⟨rfl,by assumption⟩
    · contradiction

end
end Whiteout.StepAccess
