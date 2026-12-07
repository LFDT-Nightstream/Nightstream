import ProtogaLattice.Proofs.Compression.Lib.SumCheck
import Mathlib.Tactic.Ring

/-!
# Akita's equality-factored sumcheck round

Akita d50f700 `akita-sumcheck/src/single.rs::advance_eq_factored_claim` and Jolt 25d87ba
`jolt-poly/src/omitted_constant.rs`. The wire carries exactly the inner polynomial's
coefficients of degrees one through the bound, including trailing zeros.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaFactored

open Compression.Lib Polynomial

variable {K : Type} [Field K] {d : ℕ}

def horner (coefficients : List K) (r : K) : K :=
  coefficients.foldr (fun a acc => acc * r + a) 0

def advance (claim tau : K) (message : Fin d → K) (r : K) : K :=
  claim - tau * (List.ofFn message).sum + horner (List.ofFn message) r * r

theorem horner_eq (message : Fin d → K) (r : K) :
    horner (List.ofFn message) r = (coeffPoly message).eval r := by
  rw [coeffPoly_eval]
  induction d with
  | zero => simp [horner]
  | succ n ih =>
    rw [Fin.sum_univ_succ]
    simp only [Fin.val_zero,pow_zero,mul_one,Fin.val_succ,pow_succ,← mul_assoc,← Finset.sum_mul,
      List.ofFn_succ,horner,List.foldr_cons]
    rw [← ih (fun i => message i.succ)]
    exact add_comm ..

noncomputable def recovered (claim tau : K) (message : Fin d → K) : K[X] :=
  coeffPoly (Fin.cons (claim - tau * (List.ofFn message).sum) message)

theorem advance_eq (claim tau : K) (message : Fin d → K) (r : K) :
    advance claim tau message r = (recovered claim tau message).eval r := by
  rw [recovered,← horner_eq,List.ofFn_succ]
  simp only [Fin.cons_zero,Fin.cons_succ,advance,horner,List.foldr_cons]
  exact add_comm ..

theorem horner_one (coefficients : List K) : horner coefficients 1 = coefficients.sum := by
  induction coefficients with
  | nil => rfl
  | cons a as ih => simpa only [horner,List.foldr_cons,mul_one,List.sum_cons,add_comm a] using congrArg (· + a) ih

def weighted (tau lo hi : K) : K := (1 - tau) * lo + tau * hi

theorem recover_constant (tau constant : K) (message : Fin d → K) :
    weighted tau constant (constant + (List.ofFn message).sum) - tau * (List.ofFn message).sum = constant := by
  unfold weighted
  ring

theorem recovered_weighted (claim tau : K) (message : Fin d → K) :
    weighted tau ((recovered claim tau message).eval 0) ((recovered claim tau message).eval 1) = claim := by
  simp only [← advance_eq,advance,horner_one,mul_one,mul_zero,add_zero,weighted]
  ring

theorem recover_polynomial (p : K[X]) (degree : p.natDegree ≤ d) (tau : K) :
    recovered (weighted tau (p.eval 0) (p.eval 1)) tau (fun i : Fin d => p.coeff (i.val+1)) = p := by
  let hi := fun i : Fin d => p.coeff (i.val+1)
  have full : coeffPoly (Fin.cons (p.coeff 0) hi) = p := by
    apply Eq.trans _ (coeffPoly_coeff p degree)
    exact congrArg coeffPoly (funext fun i => Fin.cases rfl (fun _ => rfl) i)
  have evals (r : K) : p.eval r = horner (List.ofFn hi) r * r + p.coeff 0 := by
    calc
      p.eval r = (coeffPoly (Fin.cons (p.coeff 0) hi)).eval r := congrArg (fun s : K[X] => s.eval r) full.symm
      _ = _ := by rw [← horner_eq,List.ofFn_succ]; simp [horner]
  have constant : weighted tau (p.eval 0) (p.eval 1) - tau * (List.ofFn hi).sum = p.coeff 0 := by
    rw [evals 0,evals 1,horner_one]
    simp only [mul_zero,mul_one,zero_add]
    simpa only [add_comm (List.ofFn hi).sum] using recover_constant tau (p.coeff 0) hi
  change coeffPoly (Fin.cons _ hi) = p
  rw [constant]
  exact full

theorem advance_zero_coordinate (claim : K) (message : Fin d → K) (r : K) :
    advance claim 0 message r = claim + horner (List.ofFn message) r * r := by simp [advance]

abbrev Step (K : Type) (d : ℕ) := K × (Fin d → K) × K

def finish : List (Step K d) → K → K
  | [], claim => claim
  | (tau, message, r) :: rest, claim => finish rest (advance claim tau message r)

def truth (terminal : List K → K) : List K → List K → K
  | [], point => terminal point
  | tau :: rest, point =>
    weighted tau (truth terminal rest (point ++ [0])) (truth terminal rest (point ++ [1]))

def Models (d : ℕ) (terminal : List K → K) (honest : List K → K[X]) : List K → List K → Prop
  | [], _ => True
  | _ :: rest, point => (honest point).natDegree ≤ d ∧
    (∀ r, (honest point).eval r = truth terminal rest (point ++ [r])) ∧
    ∀ r, Models d terminal honest rest (point ++ [r])

end ProtogaLattice.Exec.IVC.Lane.AkitaFactored
