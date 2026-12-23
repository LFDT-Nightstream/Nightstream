import ProtogaLattice.Proofs.Compression.Fresh.Direct.Joint
import ProtogaLattice.Proofs.Compression.Argument.HonestRounds
import ProtogaLattice.Implementation.Compression.Files.DirectReplay
import ProtogaLattice.Spec.Compression.Akita.Factorization.Relation
import ProtogaLattice.Foundations.Sumcheck.Computation.SumCheck

/-! # DirectFresh reference rounds for the seven-coefficient wire

Evaluate the registered polynomials on the two adjacent cells of each column.
The equality factor for the current coordinate is restored by the reader.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Compression.Lib

namespace Reference

/-- In a registered batch the uncovered lane, when present, occupies the first slot. -/
def wire (lane : Bool) (l : Fin 4) : Fin 5 := if lane then l.succ else l.castSucc

def laneGate {R : Type} [CommRing R] (lane : Bool) (v : Option (Fin 5) → R) : R :=
  if lane then v none * (v (some 0) * (v (some 0) ^ 2 - 1)) else 0

def powerGate {R : Type} [CommRing R] (lane : Bool) (v : Option (Fin 5) → R) : R :=
  let m := fun l => v (some (wire lane l))
  (m 0 * m 1 - m 2) + m 3 ^ 7

end Reference

namespace DirectBatch

open Reference

variable {E : Type} [Field E] {k : ℕ} (B : DirectBatch E k 5)
  (lane : Fin B.members → Bool) (T : Fin B.members × Option (Fin 5) → ℕ → E)

/-- Declares the two polynomials in the batch, independently of the table contents. -/
structure PowerRows : Prop where
  ccs : ∀ j, B.ccs j = powerGate (lane j) (fun l => MvPolynomial.X (j, l))
  rangeCheck : ∀ j, B.lane j = laneGate (lane j) (fun l => MvPolynomial.X (j, l))

noncomputable def quotient (γ β : E) (point pre suffix : List E) : E[X] :=
  ∑ i ∈ range (2 ^ suffix.length), C (eqEval pre point * eqAt suffix i) *
    ∑ j, C (β ^ j.val) *
      (let evalRow := MvPolynomial.aeval (R := E) (fun s => lineAt (fold point (T s)) i)
       evalRow (B.lane j) + C γ * evalRow (B.ccs j))

theorem rounds_eq_quotient (α : Fin B.n → E) (γ β r : E) (point pre suffix : List E)
    (split : List.ofFn α = pre ++ r :: suffix) (len : pre.length = point.length) :
    B.rounds T α γ β point = (C (1 - r) + C (2 * r - 1) * X) * B.quotient T γ β point pre suffix := by
  have left : B.n - point.length - 1 = suffix.length := by
    have h := congrArg List.length split
    simp only [List.length_ofFn, List.length_append, List.length_cons] at h
    omega
  unfold rounds combRound combination quotient
  rw [left, cubeSum_eq_sum_range, Finset.mul_sum (s := range (2 ^ suffix.length))]
  refine sum_congr rfl fun i _ => ?_
  simp only [map_mul, map_add, map_sum, MvPolynomial.aeval_X, MvPolynomial.aeval_C, tables,
    MvPolynomial.aeval_rename, Function.comp_def, Option.elim_none, Option.elim_some,
    Polynomial.algebraMap_eq, split, lineAt_equality pre suffix point r len, mul_assoc]

theorem quotient_degree (shape : B.PowerRows lane) (γ β : E) (point pre suffix : List E) :
    (B.quotient T γ β point pre suffix).natDegree ≤ 7 := by
  unfold quotient
  refine natDegree_sum_le_of_forall_le _ _ fun i _ => (natDegree_C_mul_le ..).trans ?_
  refine natDegree_sum_le_of_forall_le _ _ fun j _ => (natDegree_C_mul_le ..).trans ?_
  dsimp only
  refine (natDegree_add_le ..).trans (max_le ?_ ((natDegree_C_mul_le ..).trans ?_))
  · refine (natDegree_aeval_le _ _ fun _ => lineAt_natDegree _ _).trans ?_
    rw [shape.rangeCheck]
    unfold laneGate
    split
    · refine (MvPolynomial.totalDegree_mul _ _).trans ?_
      change _ + _ ≤ 1 + 6
      refine Nat.add_le_add (MvPolynomial.totalDegree_X _).le ?_
      refine (MvPolynomial.totalDegree_mul _ _).trans ?_
      change _ + _ ≤ 1 + 5
      refine Nat.add_le_add (MvPolynomial.totalDegree_X _).le ?_
      exact (MvPolynomial.totalDegree_sub _ _).trans (by simp)
    · simp
  · refine (natDegree_aeval_le _ _ fun _ => lineAt_natDegree _ _).trans ?_
    rw [shape.ccs]
    simp only [powerGate]
    refine (MvPolynomial.totalDegree_add _ _).trans (max_le ?_ (by simp))
    refine (MvPolynomial.totalDegree_sub _ _).trans (max_le ?_ (by simp))
    exact (MvPolynomial.totalDegree_mul _ _).trans (by simp)

end DirectBatch

namespace RegisteredLanes

open Reference Memory

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2

variable {k groups : ℕ} (C : RegisteredLanes k) (P : DirectProfile C.lane) {link : C.HeaderLink}
  (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c) (link c)) (S : Grouping k groups) (g : Fin groups)

/-- The gate shape of a registered batch. -/
def HasPowerRows : Prop :=
  ∀ j, (C.lane (S.run g j)).dk.cs.terms =
    [(1, [0, 1]), (-1, [2]), (1, [3, 3, 3, 3, 3, 3, 3])]

theorem batch_powerRows (terms : HasPowerRows C S g) :
    (batch C P hdr S g).PowerRows (fun j => S.hasLane (S.run g j)) := by
  constructor
  · intro j
    let col : Fin 4 → MvPolynomial (Fin (batch C P hdr S g).members × Option (Fin 5)) E :=
      fun l => MvPolynomial.X (j, some (wire (S.hasLane (S.run g j)) l))
    change (((C.lane (S.run g j)).dk.cs.terms).map fun t =>
      MvPolynomial.C (algebraMap (ZMod fieldModulus) E (toZ t.1)) * (t.2.map col).prod).sum =
      (col 0 * col 1 - col 2) + col 3 ^ 7
    rw [terms j]
    simp only [List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, List.sum_cons, List.sum_nil,
      toZ_neg, toZ_one, map_neg, map_one]
    ring
  · intro j
    rfl

end RegisteredLanes

private theorem toPoly_zip {E : Type} [Field E] (a b last : E) (q : List E) :
    UPoly.toPoly ⟨List.zipWith (fun x y => a*x + b*y) (q ++ [0]) (last :: q)⟩ =
      C (b * last) + (C a + C b * X) * UPoly.toPoly ⟨q⟩ := by
  induction q generalizing last with
  | nil => simp
  | cons x xs ih =>
    rw [List.cons_append, List.zipWith_cons_cons, UPoly.toPoly_cons, ih, UPoly.toPoly_cons]
    simp only [map_mul, map_add]
    ring

private theorem list_eq_of_toPoly {E : Type} [Field E] {xs ys : List E} (size : xs.length = ys.length)
    (same : UPoly.toPoly ⟨xs⟩ = UPoly.toPoly ⟨ys⟩) : xs = ys := by
  refine List.ext_getElem size (fun i hi hj => ?_)
  have h := congrArg (fun p : E[X] => p.coeff i) same
  simpa [UPoly.coeff_toPoly, UPoly.coeff, List.getD, hi, hj] using h

open Lane Lane.CompressedArgument

attribute [local instance] Circuit.fact_nonSquare_v1

private theorem restore_eq (q : E[X]) (degree : q.natDegree ≤ 7) (a claim : E)
    (tail : Fin 7 → E) (full : Fin 9 → E) (coeffs : tail = fun i => q.coeff (i.val + 1))
    (poly : coeffPoly full = (C (1 - a) + C (2 * a - 1) * X) * q)
    (ends : (coeffPoly full).eval 0 + (coeffPoly full).eval 1 = claim) :
    DirectFile.restore tail a claim = List.ofFn full := by
  have weighted : claim = AkitaFactored.weighted a (q.eval 0) (q.eval 1) := by
    rw [← ends, poly]
    simp only [eval_mul, eval_add, eval_C, eval_X, AkitaFactored.weighted]
    ring
  apply list_eq_of_toPoly
  · simp [DirectFile.restore]
  rw [DirectFile.restore, toPoly_zip, mul_zero, map_zero, zero_add,
    show a - (1 - a) = 2 * a - 1 by ring, ← List.ofFn_cons, toPoly_ofFn, toPoly_ofFn, poly]
  refine congrArg ((C (1 - a) + C (2 * a - 1) * X) * ·) ?_
  rw [weighted, coeffs]
  exact AkitaFactored.recover_polynomial _ degree a

namespace Reference

variable {K : Type} [Field K] {m n : ℕ}
  (lane : Fin m → Bool) (T : Fin m × Option (Fin 5) → ℕ → K)

def line (t : ℕ → K) (i : ℕ) : UPoly K := ⟨[t (2*i),t (2*i+1) - t (2*i)]⟩

theorem line_eq (t : ℕ → K) (i : ℕ) : (line t i).toPoly = lineAt t i := by
  simp [line,lineAt]
  ring

def gate (hasLane : Bool) (v : Option (Fin 5) → UPoly K) (γ : K) : UPoly K :=
  let col := fun l => v (some (wire hasLane l))
  let z := v (some 0)
  let bound := if hasLane then v none * (z * (z.pow 2 + UPoly.C (-1))) else 0
  bound + γ • (col 0 * col 1 + (-1 : K) • col 2 + (col 3).pow 7)

theorem gate_eq (hasLane : Bool) (v : Option (Fin 5) → UPoly K) (γ : K) :
    (gate hasLane v γ).toPoly =
      laneGate hasLane (fun l => (v l).toPoly) + C γ * powerGate hasLane (fun l => (v l).toPoly) := by
  cases hasLane <;> simp [gate,laneGate,powerGate,UPoly.toPoly_pow,sub_eq_add_neg]

def quotient (γ β : K) (point pre suffix : List K) : UPoly K :=
  UPoly.sum ((List.range (2^suffix.length)).map fun i =>
    (eqEval pre point * eqAt suffix i) • UPoly.sum (List.ofFn fun j : Fin m =>
      (β ^ j.val) • gate (lane j) (fun l => line (fold point (T (j,l))) i) γ))

theorem quotient_eq {k : ℕ} (B : DirectBatch K k 5) (lanes : Fin B.members → Bool)
    (tabs : Fin B.members × Option (Fin 5) → ℕ → K) (shape : B.PowerRows lanes)
    (γ β : K) (point pre suffix : List K) :
    (quotient lanes tabs γ β point pre suffix).toPoly = B.quotient tabs γ β point pre suffix := by
  rw [quotient,UPoly.toPoly_sum,List.map_map,DirectBatch.quotient,← List.sum_toFinset _ List.nodup_range]
  simp only [Function.comp_def,UPoly.toPoly_smul,UPoly.toPoly_sum,List.map_ofFn,List.sum_ofFn,
    gate_eq,line_eq,shape.rangeCheck,shape.ccs,laneGate,powerGate,apply_ite (MvPolynomial.aeval _),
    map_add,map_mul,map_pow,map_sub,map_one,map_zero,MvPolynomial.aeval_X,List.toFinset_range]

def atPrefix (α : Fin n → K) (γ β : K) (point : List K) :=
  quotient lane T γ β point ((List.ofFn α).take point.length) ((List.ofFn α).drop (point.length+1))

def tail (α : Fin n → K) (γ β : K) (point : List K) : Fin 7 → K :=
  fun i => (atPrefix lane T α γ β point).coeff (i.val+1)

def prover (α : Fin n → K) (γ β : K) : SumcheckProverC K n :=
  fun i past => (⟨[1 - α i,2 * α i - 1]⟩ : UPoly K) * atPrefix lane T α γ β (List.ofFn past)

end Reference

namespace Joint.Registered

open RegisteredLanes

variable {draws : ℕ} (r : Registered draws) (g : Fin r.groups) (W : ℕ → ZMod Params.v1Modulus)

noncomputable abbrev columns := (r.batches g).columns r.profile.wVars (embedTable W) r.weights

abbrev laneFlags (j : Fin (r.split.m g)) : Bool := r.split.hasLane (r.split.run g j)

theorem terms : HasPowerRows r.circuits r.split g := fun _ => rfl

theorem truth_zero (clear : Cleared r.batches r.weights (embedTable W) r.profile.wVars)
    (α : Fin (r.split.n g) → E) (γ β : E) :
    (r.batches g).truth (r.columns g W) α γ β [] = 0 := by
  have zero (t : ℕ → E) (ok : ∀ i < 2 ^ (r.batches g).n, t i = 0) : mle (List.ofFn α) t = 0 := by
    rw [← mle_const (List.ofFn α) 0]
    exact mle_congr _ (fun i hi => ok i (by simpa using! hi))
  refine (((r.batches g).roundTruth _ (r.batchDegree g)).start α γ β).trans ?_
  refine sum_eq_zero fun j _ => ?_
  erw [zero _ (clear g j).1, zero _ (clear g j).2, mul_zero, add_zero, zero_mul]

theorem quotient_spec (α : Fin (r.split.n g) → E) (γ β : E)
    (point : List E) (short : point.length < r.split.n g) :
    let Q := Reference.atPrefix (r.laneFlags g) (r.columns g W) α γ β point
    let a := α ⟨point.length,short⟩
    Q.toPoly.natDegree ≤ 7 ∧
      (r.batches g).rounds (r.columns g W) α γ β point =
        (C (1-a) + C (2*a-1) * X) * Q.toPoly := by
  have room : point.length < (List.ofFn α).length := by simpa using short
  have split := (List.take_append_drop point.length (List.ofFn α)).symm
  rw [List.drop_eq_getElem_cons room,List.getElem_ofFn] at split
  have shape := batch_powerRows r.circuits r.profile r.header r.split g (r.terms g)
  dsimp only [Reference.atPrefix]
  erw [Reference.quotient_eq (r.batches g) (r.laneFlags g) (r.columns g W) shape]
  exact ⟨DirectBatch.quotient_degree _ _ _ shape ..,
    DirectBatch.rounds_eq_quotient _ _ _ _ _ _ _ _ _ split (List.length_take.trans (min_eq_left room.le))⟩

theorem prover_toSpec (α : Fin (r.split.n g) → E) (γ β : E)
    (i : Fin (r.split.n g)) (past : Fin i → E) :
    (Reference.prover (r.laneFlags g) (r.columns g W) α γ β).toSpec i past =
      (r.batches g).rounds (r.columns g W) α γ β (List.ofFn past) := by
  rw [(r.quotient_spec g W α γ β (List.ofFn past) (by simp)).2]
  simp [Reference.prover,SumcheckProverC.toSpec,mul_comm X]

theorem restore_tail (α : Fin (r.split.n g) → E) (γ β : E)
    (point : List E) (short : point.length < r.split.n g) :
    let B := r.batches g
    let T := r.columns g W
    let claim := B.truth T α γ β point
    let full := DirectFile.restore (Reference.tail (r.laneFlags g) T α γ β point)
      (α ⟨point.length,short⟩) claim
    DirectFile.evaluate full 0 + DirectFile.evaluate full 1 = claim ∧
      ∀ c, DirectFile.evaluate full c = B.truth T α γ β (point ++ [c]) := by
  intro B T claim full
  have model : RoundTruth 8 (r.split.n g) (B.truth T α γ β) (B.rounds T α γ β) := by
    rw [← r.degree g]
    exact (B.roundTruth T (r.batchDegree g)).roundTruth α γ β
  let p := B.rounds T α γ β point
  let msg := fun i : Fin 9 => p.coeff i.val
  have eq : coeffPoly msg = p := coeffPoly_coeff p (model.degree point short)
  obtain ⟨deg,poly⟩ := r.quotient_spec g W α γ β point short
  have check : (coeffPoly msg).eval 0 + (coeffPoly msg).eval 1 = claim := by
    rw [eq]
    exact model.halves point short
  have wire : full = List.ofFn msg :=
    restore_eq _ deg _ _ _ _ (by simp only [UPoly.coeff_toPoly]; rfl) (eq.trans poly) check
  have eval (x : E) : DirectFile.evaluate full x = (coeffPoly msg).eval x := by
    rw [wire]
    exact roundValue_eq msg x
  refine ⟨by rw [eval,eval]; exact check,fun c => ?_⟩
  rw [eval,eq]
  exact model.binds point c short

end Joint.Registered
end ProtogaLattice.Exec.IVC.DirectFresh
