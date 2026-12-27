import tests.Whiteout.LinearCut
import tests.Whiteout.LinearPad

/-! # Compiling the lambda and product rows to pad and residual tensors -/

namespace Whiteout.LinearForms
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearTensor `Whiteout.Tensor
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearCut `Whiteout.LinearCut
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearPad `Whiteout.LinearPad
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Finset

private def atPoint (p : List E) : Term slices →+ ExtRing where
  toFun t := ∑ k, basis k • t (0,zPoint p k)
  map_zero' := by simp
  map_add' a b := by simp [smul_add,sum_add_distrib]

private theorem scale_at (p : List E) (a : ExtRing) (t : Term slices) :
    atPoint p (scale a t) = a * atPoint p t := by
  change ∑ k, basis k • (a * t (0,zPoint p k)) = a * ∑ k, basis k • t (0,zPoint p k)
  simp only [mul_sum,mul_smul_comm]

private theorem times_at (p : List E) (a : E) (t : Term slices) :
    atPoint p (times a t) = a • atPoint p t := by
  change atPoint p (scale (scalar a) t) = _
  rw [scale_at,scalar,Algebra.smul_def]

private theorem constant_at (p : List E) (a : E) : atPoint p (constant a) = 0 := by
  change ∑ k, basis k • (scalar a * baseMap 0) = 0
  simp

private theorem packed_at (p : List E) (i : ℕ) :
    atPoint p (packed 99 i) = scalarPad p i := (scalarPad_eq p i).symm

private def pad (p : List E) (i : ℕ) :=
  if i ∈ operands then scalarPad p (operands.idxOf i) else regularPad p (regularSlot i)

private theorem pad_at (p : List E) (i : ℕ) : atPoint p (slotTerm i) = pad p i := by
  change atPoint p (if i ∈ operands then packed 99 (operands.idxOf i)
    else regular (regularSlot i)) = _
  rw [pad]
  split
  · exact packed_at ..
  · exact (regularPad_eq ..).symm

private def affineAt (p : List E) (r : Residual.Affine E) :=
  (r.terms.map fun t => t.2 • pad p t.1.val).sum

private theorem affine_at (p : List E) (r : Residual.Affine E) :
    atPoint p (linearRow appPads r) = affineAt p r := by
  rw [linearRow,map_add,constant_at,zero_add,map_list_sum,List.map_map,affineAt]
  refine congrArg List.sum (List.map_congr_left fun t _ => ?_)
  exact (times_at ..).trans (congrArg (t.2 • ·) (pad_at p t.1.val))

private def claimAt (p : List E) (r : ClaimForm) :=
  (r.terms.map fun t => t.2 • pad p t.1.val).sum

private theorem claim_at (p : List E) (r : ClaimForm) :
    atPoint p r.term = claimAt p r := by
  rw [ClaimForm.term,map_add,constant_at,zero_add,map_list_sum,List.map_map,claimAt]
  refine congrArg List.sum (List.map_congr_left fun t _ => ?_)
  exact (times_at ..).trans (congrArg (t.2 • ·) (pad_at p t.1.val))

private abbrev Compiled := List (ExtRing × ExtRing) × ExtRing

private def compile (p : List E) (f : Factors) : Compiled :=
  ((Factors.pairs f).map (fun pair => (atPoint p pair.1,atPoint p pair.2)),
    atPoint p (Factors.linear f))

private def stage (p : List E) (a : Stage) (i : Fin 3) (j : ℕ) : Compiled :=
  let y := -scalarPad p (15 + 3*i.val)
  let z := -scalarPad p (16 + 3*i.val)
  let w := -scalarPad p (17 + 3*i.val)
  if j = 0 then ([(y,y)],-z)
  else if j = 1 then ([(z,a.c 4 • z + a.c 3 • y)],-(claimAt p a.rangeClaim - a.c 1 • y))
  else ([(w,a.binary • w)],-claimAt p a.evalClaim)

private theorem stage_at (p : List E) (a : Stage) (i : Fin 3) (j : ℕ) :
    compile p (stageFactors a i j) = stage p a i j := by
  have h : atPoint p (a.image i) = -scalarPad p (15 + 3*i.val) := by
    rw [Stage.image,map_sub,constant_at,packed_at,zero_sub]
  have h' : atPoint p (a.squareTerm i) = -scalarPad p (16 + 3*i.val) := by
    change atPoint p (constant a.squareMasked - packed 99 (16+3*i.val)) = _
    rw [map_sub,constant_at,packed_at,zero_sub]
  have h'' : atPoint p (a.w i) = -scalarPad p (17 + 3*i.val) := by
    rw [Stage.w,map_sub,constant_at,packed_at,zero_sub]
  unfold stageFactors stage
  split_ifs <;> simp only [compile,List.map_cons,List.map_nil,h,h',h'',map_add,map_sub,
    map_neg,times_at,constant_at,claim_at,add_zero,sub_zero]

private def pairAt (p : List E) (q : Residual.ProductPair E) :=
  (-pad p q.pad.val,affineAt p q.y)

private theorem app_at (p : List E) (q : Residual.ProductPair E) :
    (atPoint p (appPair q).1,atPoint p (appPair q).2) = pairAt p q := by
  refine Prod.ext ?_ (affine_at ..)
  change atPoint p (constant q.masked - slotTerm q.pad.val) = -pad p q.pad.val
  rw [map_sub,constant_at,pad_at,zero_sub]

private def forms (p : List E) (rel : Residual.Relation E) (pre : Native.Prefix) (l : ℕ) :
    Compiled :=
  if l = 0 then ([],scalarPad p 24)
  else if l < 15 then
    if h : l-1 < rel.products.length then
      let r := rel.products[l-1]
      ((r.first :: r.rest).map (pairAt p),-affineAt p r.z)
    else ([],0)
  else if l < 24 then
    if h : (l-15)/3 < 3 then
      stage p (pre.level ⟨(l-15)/3,h⟩) ⟨(l-15)/3,h⟩ ((l-15)%3)
    else ([],0)
  else if l = 24 then ([],affineAt p rel.affine)
  else if l = 25 then ([],cut p pre.point - -scalarPad p 23)
  else ([],0)

private theorem forms_eq (p : List E) (rel : Residual.Relation E) (pre : Native.Prefix) (l : ℕ) :
    forms p rel pre l = compile p (factors rel pre l) := by
  have tail : atPoint p ((pre.level 2).w 2) = -scalarPad p 23 := by
    rw [Stage.w,map_sub,constant_at,packed_at,zero_sub]
    rfl
  have live : atPoint p (cutTerm pre.point) = cut p pre.point := (cut_eq ..).symm
  unfold factors forms
  split_ifs
  · exact Prod.ext rfl (packed_at ..).symm
  · simp only [compile,List.map_map,Function.comp_def,app_at,map_neg,affine_at]
  · simp [compile]
  · exact (stage_at ..).symm
  · simp [compile]
  · exact Prod.ext rfl (affine_at ..).symm
  · simp only [compile,map_sub,live,tail,List.map_nil]
  · simp [compile]

private def lambdaAt (x : Instance) (p : List E) : ExtRing :=
  let s := Instance.setup x
  let rho := List.ofFn (Setup.rho s)
  (∑ l ∈ range 26, weight rho l • (forms p (Instance.rel x) (Setup.stages s) l).2) +
    negaTwR (lowWeights rho) * (∑ i ∈ range 24, weight rho (64*(i+1)) • scalarPad p i)

private theorem lambda_eq (x : Instance) (p : List E) :
    lambdaAt x p = atPoint p (lin x) := by
  simp only [lambdaAt,lin,affineTerm,map_add,map_sum,times_at,packed_at,scale_at,forms_eq,compile]

private def pairsAt (x : Instance) (p : List E) : List (ExtRing × ExtRing) :=
  let s := Instance.setup x
  (List.range 26).flatMap fun l =>
    ((forms p (Instance.rel x) (Setup.stages s) l).1.map
      fun q => (weight (List.ofFn (Setup.rho s)) l • q.1,q.2))

private theorem pairs_eq (x : Instance) (p : List E) :
    pairsAt x p = (productPairs (Instance.rel x) (Setup.stages (Instance.setup x))
      (Setup.rho (Instance.setup x))).map (fun q => (atPoint p q.1,atPoint p q.2)) := by
  simp only [pairsAt,forms_eq,compile,productPairs,weightedPairs,List.map_flatMap,
    List.map_map,Function.comp_def,times_at]

private def operandsAt (x : Instance) (p : List E) (i : ℕ) :=
  (pairsAt x p)[i]?.getD (0,0)

private theorem operands_eq (x : Instance) (p : List E) (i : ℕ) :
    operandsAt x p i = (atPoint p (left x i),atPoint p (right x i)) := by
  simp only [operandsAt,pairs_eq,List.getElem?_map,left,right,leftTerm,rightTerm,paddedPair]
  cases (productPairs (Instance.rel x) (Setup.stages (Instance.setup x))
    (Setup.rho (Instance.setup x)))[i]? <;> simp

private theorem ev_contract (a : E) (f : Fin 2 → ExtRing) :
    ev a (∑ k, basis k • f k) = contract (fun k => ev a (f k)) := by
  simp only [ev_coeffs,map_sum,Finset.sum_apply,map_smul,Pi.smul_apply,smul_eq_mul,
    contract,mul_sum,sum_mul,mul_assoc]
  rw [sum_comm]

private theorem product_eq (x : Instance) (p : List E) (t : ℕ → Term slices) :
    mle (List.ofFn (Instance.point x)) (fun i => ev (Instance.a x) (atPoint p (t i))) =
      contract (fun k => variablePart x (zPoint p k) t) := by
  have e (i : ℕ) : ev (Instance.a x) (atPoint p (t i)) =
      contract (fun k => ev (Instance.a x) (t i (0,zPoint p k))) :=
    ev_contract _ (fun k => t i (0,zPoint p k))
  simp only [e,contract,mle_finset_sum,mle_mul_left,variablePart]

private theorem lambda_ev (x : Instance) (p : List E) :
    ev (Instance.a x) (baseMap (Instance.c x) * lambdaAt x p) =
      contract (fun k => ev (Instance.a x) (baseMap (Instance.c x) * lin x (0,zPoint p k))) := by
  rw [lambda_eq]
  change ev _ (_ * ∑ k, basis k • lin x (0,zPoint p k)) = _
  rw [mul_sum]
  simp only [mul_smul_comm]
  exact ev_contract _ (fun k => baseMap (Instance.c x) * lin x (0,zPoint p k))

end
end Whiteout.LinearForms
