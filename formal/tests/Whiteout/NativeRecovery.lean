import tests.Whiteout.NativeUnique

/-! # Completeness and decoding for native extension-ring responses -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

variable {n : ℕ} {T : Type} [AddCommGroup T] [Module ChallengeRing T]
    (p : Linear n T) (rel : Residual.Relation E) (pre : Prefix) (rho : Fin 11 → E)

def Linear.Response (a : First T) (c : ChallengeRing) (z : Vec n) :=
  p.matrix z = a.image + c • p.target ∧
  compiled rel pre rho (c,z) (c,z) + p.blind z = evaluate a c ∧ ct a.e2 = 0

theorem Linear.response_eq (a : First T) (c : ChallengeRing) (z : Vec n) :
    p.Response rel pre rho a c z ↔ Equations (p.system rel pre rho) a c z := by
  rw [Linear.Response,← compiled_eq]
  rfl

def Linear.commit (s y : Vec n) : First T :=
  let f := compiled rel pre rho
  ⟨p.matrix y, p.blind y + f (0,y) (0,y), p.blind s + f (1,s) (0,y) + f (0,y) (1,s),
    f (1,s) (1,s)⟩

private theorem expand (f : Quad n) (g : Vec n →ₗ[ChallengeRing] ExtRing)
    (c : ChallengeRing) (y s : Vec n) :
    f (c,y+c • s) (c,y+c • s) + g (y+c • s) =
      (g y + f (0,y) (0,y)) + c • (g s + f (1,s) (0,y) + f (0,y) (1,s)) +
        c^2 • f (1,s) (1,s) := by
  have split : (c,y+c • s) = (0,y) + c • ((1 : ChallengeRing),s) := by ext <;> simp
  simp only [split,map_add,LinearMap.add_apply,map_smul,LinearMap.smul_apply,smul_add,
    base_smul,map_pow]
  ring

theorem Linear.complete (s y : Vec n) (c : ChallengeRing) (matrix : p.matrix s = p.target)
    (all : Separated (rows rel pre) s 11) :
    p.Response rel pre rho (p.commit rel pre rho s y) c (y+c • s) := by
  refine ⟨by simp [Linear.commit,matrix],?_,?_⟩
  · simp only [evaluate,Linear.commit,← compiled_eq]
    exact expand _ _ c y s
  · dsimp only [Linear.commit]
    rw [← compiled_eq]
    exact aggregate_complete _ _ _ (by simpa only [List.length_ofFn] using all)

theorem Linear.recover (aligned : Aligned rel) (binding : p.Bound)
    {a : First T} {c d e : ChallengeRing} {x y z : Vec n}
    (hc : Accepted (p.system rel pre rho) p.bounds a c x)
    (hd : Accepted (p.system rel pre rho) p.bounds a d y)
    (he : Accepted (p.system rel pre rho) p.bounds a e z)
    (cd : IsUnit (c-d)) (ce : IsUnit (c-e)) (de : IsUnit (d-e))
    (good : ¬p.Bad rel pre rho) :
    ∃ s, p.Candidate s ∧ (c-d) • s = x-y ∧ compiled rel pre rho (1,s) (1,s) = a.e2 ∧
      Decoded rel pre s := by
  obtain ⟨s,ms,quad,zero,diff,small⟩ := extract _ _ hc hd he cd ce de binding
  have valid : p.Candidate s := ⟨ms,c,d,hc.2.1,hd.2.1,cd,small⟩
  refine ⟨s,valid,diff,?_,transfer rel pre aligned s rho zero (fun bad => good ⟨s,valid,bad⟩)⟩
  rw [← compiled_eq]
  exact quad

end
end Whiteout.Native
