import tests.Whiteout.NativeCompleteness
import tests.Whiteout.Authentication

/-! # Reconstructing the first message and completion products from an accepted response -/

namespace Whiteout.PrivateSigma
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

variable {n : ℕ} {T : Type} [AddCommGroup T] [Module ChallengeRing T]
    (p : Native.Linear n T) (rel : Residual.Relation E) (pre : Native.Prefix) (rho : Fin 11 → E)

private def rebuild (c : ChallengeRing) (z : Vec n) (e1 e2 : ExtRing) : First T :=
  ⟨p.matrix z - c • p.target,
    compiled rel pre rho (c,z) (c,z) + p.blind z - c^2 • e2 - c • e1, e1, e2⟩

private theorem response_iff (a : First T) (c : ChallengeRing) (z : Vec n) :
    p.Response rel pre rho a c z ↔
      rebuild p rel pre rho c z a.e1 a.e2 = a ∧ ct a.e2 = 0 := by
  cases a
  simp only [Native.Linear.Response,rebuild,evaluate,First.mk.injEq,sub_eq_iff_eq_add,
    and_true, and_assoc]

private theorem rebuild_commit {s : Vec n} (aligned : Aligned rel) (valid : Decoded rel pre s)
    (matrix : p.matrix s = p.target) (y : Vec n) (c : ChallengeRing) :
    let a := p.commit rel pre rho s y
    rebuild p rel pre rho c (y+c • s) a.e1 a.e2 = a ∧ ct a.e2 = 0 :=
  (response_iff p rel pre rho ..).mp (Native.complete rel pre p aligned valid matrix rho y c)

private theorem response_term (t : Term n) (s y : Vec n) (c : ChallengeRing) :
    t (c,y+c • s) = t (0,y) + baseMap c * t (1,s) := by
  have split : (c,y+c • s) = (0,y) + c • ((1 : ChallengeRing),s) := by ext <;> simp
  rw [split,map_add,map_smul,base_smul]

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private abbrev Terms := E × Term slices × Term slices
private abbrev PairValues := ℕ → ExtRing × ExtRing

private def terms : List Terms :=
  (List.range 26).flatMap fun l =>
    (Factors.pairs (factors rel pre l)).map fun pair => (weight (List.ofFn rho) l, pair)

private def entry (i : ℕ) : Terms := (terms rel pre rho)[i]?.getD (0,0,0)

private def weighted (r : Terms) := (times r.1 r.2.1, r.2.2)

private theorem indices :
    (terms rel pre rho).map weighted = productPairs rel pre rho := by
  simp only [terms,List.map_flatMap,List.map_map,Function.comp_def,weighted,
    productPairs]
  rfl

private theorem count (aligned : Aligned rel) : (terms rel pre rho).length = 30 := by
  rw [← List.length_map (f := weighted),indices,product_count rel pre rho aligned]

private theorem indexed (i : ℕ) :
    weighted (entry rel pre rho i) = (leftTerm rel pre rho i,rightTerm rel pre rho i) := by
  delta leftTerm rightTerm
  rw [← indices,paddedPair,List.getElem?_map,entry]
  cases (terms rel pre rho)[i]? with
  | none =>
    apply Prod.ext
    · apply LinearMap.ext
      intro v
      simp [weighted,times_apply]
    · rfl
  | some => rfl

private def pairs (v : Input slices) : PairValues := fun i =>
  let t := (entry rel pre rho i).2
  (t.1 v,t.2 v)

-- akita-zk-prover/src/sigma/prover.rs, prove_sigma, accepted response pairs.
private def combine (c : ChallengeRing) (a b : PairValues) : PairValues := fun i =>
  ((a i).1 + baseMap c * (b i).1,(a i).2 + baseMap c * (b i).2)

private theorem response_pairs (s y : Vec slices) (c : ChallengeRing) :
    combine c (pairs rel pre rho (0,y)) (pairs rel pre rho (1,s)) =
      pairs rel pre rho (c,y+c • s) := by
  funext i
  simp only [combine,pairs,response_term]

private theorem pair_values (v : Input slices) (i : ℕ) :
    (scalar (entry rel pre rho i).1 * (pairs rel pre rho v i).1,(pairs rel pre rho v i).2) =
      (leftTerm rel pre rho i v,rightTerm rel pre rho i v) :=
  congrArg (fun t : PairTerms => (t.1 v,t.2 v)) (indexed rel pre rho i)

open Polynomial Finset

private def summand (v : PairValues) (i : ℕ) : E[X] :=
  C (entry rel pre rho i).1 * representative (v i).1 * representative (v i).2

private def unreduced (v : PairValues) : E[X] := ∑ i ∈ range 30, summand rel pre rho v i

private def high (v : PairValues) (k : Fin 63) := (unreduced rel pre rho v).coeff (64+k.val)

private theorem padded_products (aligned : Aligned rel) (v : Input slices) :
    unreduced rel pre rho (pairs rel pre rho v) =
      cubeSum 5 (fun i => representative (leftTerm rel pre rho i v) *
        representative (rightTerm rel pre rho i v)) := by
  rw [unreduced,cubeSum_eq_sum_range]
  refine Eq.trans (sum_subset (s₁ := range 30) (s₂ := range (2^5))
    (range_mono (by decide)) ?_) ?_
  · intro i _ hi
    rw [mem_range,not_lt] at hi
    have no : (terms rel pre rho).length ≤ i := by rwa [count rel pre rho aligned]
    simp [summand,entry,List.getElem?_eq_none no]
  · apply sum_congr rfl
    intro i _
    obtain ⟨l,r⟩ := Prod.mk.inj (pair_values rel pre rho v i)
    rw [← l,← r,scalar,← Algebra.smul_def,map_smul,smul_eq_C_mul]
    rfl

private theorem degree_bound (aligned : Aligned rel) (v : Input slices) :
    (unreduced rel pre rho (pairs rel pre rho v)).natDegree ≤ 126 := by
  rw [padded_products rel pre rho aligned]
  have deg (x : ExtRing) : (representative x).natDegree ≤ 63 :=
    Nat.le_of_lt_succ (Nega.natDegree_modByMonicHom_lt x)
  exact natDegree_cubeSum_le _ _ _ fun i =>
    natDegree_mul_le.trans (Nat.add_le_add (deg _) (deg _))

private theorem high_eq_div (f : E[X]) (hf : f.natDegree ≤ 126) :
    thetaPoly (fun k => f.coeff (64+k.val)) = f /ₘ (X^64 + 1) := by
  let g : E[X] := X^64 + 1
  have small : (f /ₘ g).natDegree < 63 := by
    rw [natDegree_divByMonic f (Nega.monic E 64),Nega.natDegree_eq]
    omega
  have rem : (f %ₘ g).natDegree < 64 := by
    rw [← AdjoinRoot.modByMonicHom_mk (Nega.monic E 64)]
    exact Nega.natDegree_modByMonicHom_lt _
  have eqn (k : ℕ) : f.coeff (64+k) = (f /ₘ g).coeff k := by
    have identity := congrArg (fun p : E[X] => p.coeff (k+64)) (modByMonic_add_div f g)
    dsimp only [g] at identity
    rw [add_mul,one_mul,coeff_add,coeff_add,coeff_X_pow_mul,
      coeff_eq_zero_of_natDegree_lt (show (f %ₘ g).natDegree < k+64 by omega),
      coeff_eq_zero_of_natDegree_lt (show (f /ₘ g).natDegree < k+64 by omega),
      zero_add,add_zero] at identity
    rw [add_comm 64 k]
    exact identity.symm
  rw [thetaPoly]
  simp only [eqn]
  rw [Fin.sum_univ_eq_sum_range (fun i => C ((f /ₘ g).coeff i) * X ^ i)]
  exact ((f /ₘ g).as_sum_range_C_mul_X_pow' small).symm

private def columns (a : E) (v : PairValues) : Fin 2 → ℕ → E :=
  ![fun i => ev a (scalar (entry rel pre rho i).1 * (v i).1),
    fun i => ev a (v i).2]

private theorem columns_eq (x : Instance) (z : Vec slices) :
    let r := Instance.rel x
    let st := Setup.stages (Instance.setup x)
    let pt := Setup.rho (Instance.setup x)
    columns r st pt (Instance.a x) (pairs r st pt (Instance.c x,z)) = products x z := by
  dsimp only
  funext j i
  obtain ⟨l,r⟩ := Prod.mk.inj (pair_values (Instance.rel x) (Setup.stages (Instance.setup x))
    (Setup.rho (Instance.setup x)) (Instance.c x,z) i)
  fin_cases j
  · exact congrArg (ev (Instance.a x)) l
  · exact congrArg (ev (Instance.a x)) r

variable (sys : Native.Linear slices T)

private def remainder (a : First T) (c : ChallengeRing) (z : Vec slices) : ExtRing :=
  let t := affineTerm rel pre rho
  evaluate a c - sys.blind z - baseMap c * t (0,z) - scalar (value 0 t) * baseMap (c^2)

private theorem reduction (aligned : Aligned rel) (a : First T) (c : ChallengeRing)
    (z : Vec slices) (h : sys.Response rel pre rho a c z) :
    AdjoinRoot.mk (X^64 + 1 : E[X]) (unreduced rel pre rho (pairs rel pre rho (c,z))) =
      remainder rel pre rho sys a c z := by
  have repr (x : ExtRing) : AdjoinRoot.mk (X^64 + 1 : E[X]) (representative x) = x :=
    AdjoinRoot.mk_leftInverse (Nega.monic E 64) x
  rw [padded_products rel pre rho aligned,cubeSum_eq_sum_range,map_sum]
  simp only [map_mul,repr]
  have split : (c,z) = ((0:ChallengeRing),z) + c • ((1:ChallengeRing),(0:Vec slices)) :=
    by ext <;> simp
  have lin : affineTerm rel pre rho (c,z) = affineTerm rel pre rho (0,z) +
      baseMap c * scalar (value 0 (affineTerm rel pre rho)) := by
    rw [split,map_add,map_smul,base_smul,affine_scalar]
  rw [remainder,← h.2.1,decompose _ _ _ _ aligned,lin,map_pow,show 2^5 = (32 : ℕ) by decide]
  dsimp only
  ring

private theorem lift_identity (aligned : Aligned rel) (a : First T) (c : ChallengeRing)
    (z : Vec slices) (h : sys.Response rel pre rho a c z) :
    let v := pairs rel pre rho (c,z)
    representative (remainder rel pre rho sys a c z) +
      (X^64 + 1) * thetaPoly (high rel pre rho v) = unreduced rel pre rho v := by
  unfold high
  dsimp only
  rw [← reduction rel pre rho sys aligned a c z h,representative,AdjoinRoot.modByMonicHom_mk,
    high_eq_div _ (degree_bound rel pre rho aligned _),modByMonic_add_div]

private theorem residual_zero (aligned : Aligned rel) (a : First T) (c : ChallengeRing)
    (z : Vec slices) (h : sys.Response rel pre rho a c z) :
    liftResidual (remainder rel pre rho sys a c z) (high rel pre rho (pairs rel pre rho (c,z)))
      (operand c z (leftTerm rel pre rho)) (operand c z (rightTerm rel pre rho)) = 0 := by
  delta liftResidual
  rw [sub_eq_zero]
  exact (lift_identity rel pre rho sys aligned a c z h).trans (padded_products rel pre rho aligned _)

private abbrev SigmaState (T : Type) := First T × PairValues × (Fin 63 → E)

private def completionState (c : ChallengeRing) (z : Vec slices) (e1 e2 : ExtRing) : SigmaState T :=
  let v := pairs rel pre rho (c,z)
  (rebuild sys rel pre rho c z e1 e2,v,high rel pre rho v)

private def honestState (s y : Vec slices) (c : ChallengeRing) : SigmaState T :=
  let v := combine c (pairs rel pre rho (0,y)) (pairs rel pre rho (1,s))
  (sys.commit rel pre rho s y,v,high rel pre rho v)

private theorem rebuild_state {s : Vec slices} (aligned : Aligned rel) (valid : Decoded rel pre s)
    (matrix : sys.matrix s = sys.target) (y : Vec slices) (c : ChallengeRing) :
    let a := sys.commit rel pre rho s y
    completionState rel pre rho sys c (y+c • s) a.e1 a.e2 = honestState rel pre rho sys s y c := by
  dsimp only [completionState,honestState]
  rw [(rebuild_commit sys rel pre rho aligned valid matrix y c).1,response_pairs]

end
end Whiteout.PrivateSigma
