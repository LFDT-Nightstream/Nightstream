import ProtogaLattice.Proofs.Compression.Akita.Terminal.Openings.Interpolation

/-!
# The terminal incoming opening from two scalar trees

Akita §3.7, Theorem 5.1 and Lemma 10.28 (ePrint 2026/1983), specialized to one
quadratic-extension claim. The pinned terminal relation checks a product in
`akita-verifier/src/terminal/direct.rs::verify_terminal_trace` at d50f700.
The proof uses the weighted cube sum without assuming a nonzero factor.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalColumns

open CompressedArgument AkitaTerminalPacking AkitaTerminalCheck AkitaTerminalInterpolation
open AkitaRecursiveExtension RoK
attribute [local instance] Circuit.fact_nonSquare_v1

def liftRe (a : E) : E := Fq2.ofBase a.re
def liftIm (a : E) : E := Fq2.ofBase a.im

theorem lift_mul (a b : E) :
    liftRe (a*b) = liftRe a * liftRe b + 2 * liftIm a * liftIm b ∧
    liftIm (a*b) = liftRe a * liftIm b + liftIm a * liftRe b := by
  have k : (2:E) = Fq2.ofBase (Fin.ofNat Params.v1Modulus 2) := by decide +kernel
  rw [k]
  have real (v w : E) : (v+w).re = v.re+w.re := rfl
  have imag (v w : E) : (v+w).im = v.im+w.im := rfl
  constructor <;> apply Fq2.ext' <;> apply toZ_injective
  all_goals simp only [liftRe,liftIm,Fq2.mul_def,Fq2.ofBase,real,imag]
  all_goals simp [toZ_add,toZ_mul,mul_assoc]

def tailWeight {n : ℕ} (tail : Fin n → E) (bits : Fin n → Bool) : E :=
  ((List.ofFn fun i => if bits i then tail i else 1-tail i)).prod

theorem boolean_step (a u : E) (b : Bool) :
    tensorStep (liftRe a,liftIm a) (u,if b then 1 else 0) =
      (liftRe (a*(if b then u else 1-u)),liftIm (a*(if b then u else 1-u))) := by
  cases b
  all_goals simp only [Bool.false_eq_true,ite_false,ite_true,tensorStep,interp,sub_zero,
    sub_self,zero_mul,one_mul,add_zero,zero_add]
  all_goals exact Prod.ext (lift_mul ..).1.symm (lift_mul ..).2.symm

theorem boolean_fold (xs : List (E × Bool)) (a : E) :
    (xs.map fun p => (p.1,if p.2 then (1:E) else 0)).foldl tensorStep (liftRe a,liftIm a) =
      let w := a * (xs.map fun p => if p.2 then p.1 else 1-p.1).prod
      (liftRe w,liftIm w) := by
  induction xs generalizing a with
  | nil => simp
  | cons p rest ih => simp only [List.map_cons,List.foldl_cons,boolean_step,ih,List.prod_cons,mul_assoc]

theorem boolean_factor {n : ℕ} (tail : Fin n → E) (eta : E) (bits : Fin n → Bool) :
    factor (List.ofFn tail) eta (List.ofFn (cube bits)) =
      interp eta (liftRe (tailWeight tail bits)) (liftIm (tailWeight tail bits)) := by
  let pairs := List.ofFn fun i => (tail i,bits i)
  have zip : (List.ofFn tail).zip (List.ofFn (cube bits)) =
      pairs.map fun p => (p.1,if p.2 then (1:E) else 0) := by
    apply List.ext_getElem <;> simp [pairs,cube]
  have h := boolean_fold pairs 1
  have unit : (liftRe 1,liftIm 1) = ((1:E),(0:E)) := rfl
  rw [unit] at h
  simp only [pairs,List.map_ofFn,Function.comp_def,one_mul] at h
  rw [factor,zip]
  simpa only [tailWeight,pairs,List.map_ofFn,Function.comp_def] using
    congrArg (fun v : E × E => interp eta v.1 v.2) h

theorem mixed_add (eta a b c d : E) :
    mixed eta (a+c) (b+d) = mixed eta a b + mixed eta c d := by
  have addRows : rows (a+c) (b+d) = ((rows a b).1 + (rows c d).1,(rows a b).2 + (rows c d).2) := rfl
  simp only [mixed,addRows,interp]
  ring

theorem mixed_sum {ι : Type*} (s : Finset ι) (eta : E) (a b : ι → E) :
    mixed eta (∑ i ∈ s, a i) (∑ i ∈ s, b i) = ∑ i ∈ s, mixed eta (a i) (b i) := by
  classical
  induction s using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty,mixed,show rows 0 0 = (0,0) by rfl,interp,mul_zero,add_zero]
  | insert i s fresh ih => simp only [Finset.sum_insert fresh,mixed_add,ih]

theorem mixed_product (eta w z : E) :
    mixed eta (w * liftRe z) (w * liftIm z) = interp eta (liftRe w) (liftIm w) * z := by
  have scaled : rows (w * liftRe z) (w * liftIm z) = (liftRe w * z,liftIm w * z) := by
    apply Prod.ext <;> apply Fq2.ext' <;> apply toZ_injective
    all_goals simp [rows,liftRe,liftIm,Fq2.ofBase,Fq2.mul_def,toZ_mul,mul_comm]
  simp only [mixed,scaled,interp]
  ring

abbrev Bits := Fin 16 → Bool

noncomputable def packedValue (source : Fin 5 → Z) (bits : Bits) : E :=
  blockEvaluation (List.ofFn (cube bits)) source

noncomputable def baseValue (source : Fin 5 → Z) (high : Bool) (bits : Bits) : Fin Params.v1Modulus :=
  if high then (packedValue source bits).im else (packedValue source bits).re

noncomputable def column (tail : Fin 16 → E) (source : Fin 5 → Z) (high : Bool) : E :=
  ∑ bits : Bits, tailWeight tail bits * Fq2.ofBase (baseValue source high bits)

theorem root_mixture (tail : Fin 16 → E) (eta : E) (source : Fin 5 → Z) :
    cubeSum (integrand tail eta source) = mixed eta (column tail source false) (column tail source true) := by
  simp only [cubeSum,integrand,map_mul,AkitaTensorPolynomial.polynomial_eval,
    AkitaTensorPolynomial.source_eval,boolean_factor,column,baseValue,Bool.false_eq_true,ite_false,ite_true,mixed_sum]
  simp only [← liftRe.eq_1,← liftIm.eq_1,mixed_product]
  rfl

theorem separate (e f a b c d : E) (distinct : e ≠ f)
    (first : mixed e a b = mixed e c d) (second : mixed f a b = mixed f c d) :
    a = c ∧ b = d := by
  let r := rows a b
  let s := rows c d
  change (1-e)*r.1 + e*r.2 = (1-e)*s.1 + e*s.2 at first
  change (1-f)*r.1 + f*r.2 = (1-f)*s.1 + f*s.2 at second
  have eqn : (e-f) * ((r.2-s.2)-(r.1-s.1)) = 0 := by linear_combination first - second
  have equal := (mul_eq_zero.mp eqn).resolve_left (sub_ne_zero.mpr distinct)
  have low : r.1 = s.1 := by linear_combination first - e * equal
  have high : r.2 = s.2 := by linear_combination low + equal
  have r0 := congrArg Fq2.re low
  have r1 := congrArg Fq2.re high
  have i0 := congrArg Fq2.im low
  have i1 := congrArg Fq2.im high
  exact ⟨Fq2.ext' r0 r1,Fq2.ext' i0 i1⟩

open AkitaScalarTree AkitaTerminalSources AkitaTensorSources AkitaTerminalReplay AkitaTerminalInterpolation

abbrev Forest (T : Bool → ChallengeTree E 16) := (b : Bool) × Path (T b)

structure Fork (T : Bool → ChallengeTree E 16) (s : Bool → Strategy 16)
    (leaves : Forest T → Family) (tail : Fin 16 → E) (eta : Bool → E) (x a b value : E) : Prop where
  distinct : eta false ≠ eta true
  points : ∀ l, (anchor (leaves l)).pre.openingPoint = x :: List.ofFn tail
  opening : ∀ l, (anchor (leaves l)).entry.opening = value
  partials : ∀ l v, ScalarReplay.ReadFrom v (anchor (leaves l)).entry → v.parts 0 = a ∧ v.parts 1 = b
  branches : ∀ k, Branches (T k) (s k) (fun p => leaves ⟨k,p⟩) tail (eta k) (mixed (eta k) a b)

def Authenticates (source : Fin 5 → Z) (tail : Fin 16 → E) (x a b value : E) : Prop :=
  a = column tail source false ∧ b = column tail source true ∧
  value = interp x (column tail source false) (column tail source true)

theorem verified (T : Bool → ChallengeTree E 16) (s : Bool → Strategy 16) (leaves : Forest T → Family)
    (base : Forest T) (tail : Fin 16 → E) (eta : Bool → E) (x a b value : E) (budget : Nat)
    (fork : Fork T s leaves tail eta x a b value)
    (checked : ∀ l k, (leaves l k).Checked budget k) (shared : ∀ l, Shared (leaves l))
    (fixedT : ∀ l, (anchor (leaves l)).pre.tPrefix = (anchor (leaves base)).pre.tPrefix)
    (tagT : ∀ l, (anchor (leaves l)).pre.tDigest = (anchor (leaves base)).pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧ (
      (∃ l, familyCollision (leaves l) A) ∨
      (∃ l k, AkitaTerminalFork.collision ((leaves l k).left.t A) ((leaves base k).left.t A)) ∨
      (∃ l k, kernelAt A ((leaves l k).cleared (leaves base k) k)) ∨
      Authenticates (fun k => (leaves base k).block k) tail x a b value) := by
  obtain ⟨A,key,h⟩ := consistent base leaves budget checked shared fixedT tagT
  refine ⟨A,key,h.imp_right (Or.imp_right (Or.imp_right ?_))⟩
  intro opens
  let source := fun k => (leaves base k).block k
  have mix (k : Bool) : mixed (eta k) a b =
      mixed (eta k) (column tail source false) (column tail source true) :=
    (backward_at_leaves (T k) (s k) _ tail (eta k) _ (fork.branches k) A source
      (fun p => (checked ⟨k,p⟩ 0).left.2.1) (fun p => opens ⟨k,p⟩)).trans (root_mixture ..)
  obtain ⟨left,right⟩ := separate _ _ _ _ _ _ fork.distinct (mix false) (mix true)
  obtain ⟨x',_,v,point,_,read,carry,_⟩ := replay_evaluation _ _ (checked base 0).left.2.1
  have hx : x' = x := (List.cons.inj (point.symm.trans (fork.points base))).1
  obtain ⟨pa,pb⟩ := fork.partials base v read
  refine ⟨left,right,?_⟩
  rw [← left,← right,← pa,← pb,← hx,carry]
  exact (fork.opening base).symm

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalColumns
