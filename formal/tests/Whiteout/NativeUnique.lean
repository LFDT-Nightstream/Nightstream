import tests.Whiteout.NativeSigma
import tests.Whiteout.NativeCompiled

/-! # Binding fixes the short scaled witness before aggregation -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open Finset
open scoped Classical

variable {n : ℕ} {T : Type} [AddCommGroup T] [Module ChallengeRing T]

structure Linear (n : ℕ) (T : Type) [AddCommGroup T] [Module ChallengeRing T] where
  matrix : Vec n →ₗ[ChallengeRing] T
  target : T
  blind : Vec n →ₗ[ChallengeRing] ExtRing
  bounds : Sigma.Bounds ChallengeRing (Vec n)

variable (p : Linear n T)

def Linear.system (rel : Residual.Relation E) (pre : Prefix) (rho : Fin 11 → E) :
    System (Vec n) T :=
  ⟨p.matrix,p.target,p.blind,aggregate (List.ofFn rho) (rows rel pre)⟩

def Linear.Bound := ∀ x, p.matrix x = 0 →
  p.bounds.size x ≤ 4 * p.bounds.G * p.bounds.H → x = 0

def Linear.Candidate (s : Vec n) :=
  p.matrix s = p.target ∧
  ∃ c d, p.bounds.admissible c ∧ p.bounds.admissible d ∧ IsUnit (c-d) ∧
    p.bounds.size ((c-d) • s) ≤ 2 * p.bounds.H

theorem Linear.unique (binding : p.Bound) {s t : Vec n} (x : p.Candidate s) (y : p.Candidate t) :
    s = t := by
  obtain ⟨ms,c,d,hc,hd,cd,short⟩ := x
  obtain ⟨mt,e,f,he,hf,ef,small⟩ := y
  apply cd.smul_left_cancel.mp
  apply ef.smul_left_cancel.mp
  apply sub_eq_zero.mp
  apply binding
  · rw [map_sub,map_smul,map_smul,map_smul,map_smul,ms,mt,sub_self]
  · apply (p.bounds.difference _ _).trans
    rw [smul_comm (e-f) (c-d) t]
    have scale := mul_le_mul_of_nonneg_left short p.bounds.pos
    have scale' := mul_le_mul_of_nonneg_left small p.bounds.pos
    exact (add_le_add ((p.bounds.operator _ _ he hf _).trans scale)
      ((p.bounds.operator _ _ hc hd _).trans scale')).trans (le_of_eq (by ring))

def Linear.Bad (rel : Residual.Relation E) (pre : Prefix) (rho : Fin 11 → E) :=
  ∃ s, p.Candidate s ∧ Cancelled (List.ofFn rho) (entries (rows rel pre) s)

def exceptional {K S : Type} [Field K] [Fintype K] [DecidableEq K]
    (l : ℕ) (valid : S → Prop) (a : S → ℕ → K) :=
  univ.filter fun rho : Fin l → K => ∃ s, valid s ∧ Cancelled (List.ofFn rho) (a s)

theorem exceptional_iff {K S : Type} [Field K] [Fintype K] [DecidableEq K]
    (l : ℕ) (valid : S → Prop) (a : S → ℕ → K) (rho : Fin l → K) :
    rho ∈ exceptional l valid a ↔ ∃ s, valid s ∧ Cancelled (List.ofFn rho) (a s) := by
  simp [exceptional]

theorem unique_density {K S : Type} [Field K] [Fintype K] [DecidableEq K]
    (l : ℕ) (valid : S → Prop) (a : S → ℕ → K) (unique : ∀ s t, valid s → valid t → s = t) :
    density (exceptional l valid a) ≤ l / Fintype.card K := by
  unfold exceptional
  by_cases ok : ∃ s, valid s
  · obtain ⟨s,x⟩ := ok
    refine (density_mono ?_).trans (cancelled_bound l (a s))
    intro rho h
    obtain ⟨t,y,bad⟩ := (mem_filter.mp h).2
    rw [unique s t x y]
    exact mem_filter.mpr ⟨mem_univ _,bad⟩
  · simp only [not_exists.mp ok,false_and,exists_false,filter_false,density_empty]
    positivity

theorem Linear.bad_density (binding : p.Bound) (rel : Residual.Relation E) (pre : Prefix) :
    density (exceptional 11 p.Candidate (entries (rows rel pre))) ≤ 11 / Fintype.card E := by
  simpa only [Nat.cast_ofNat] using
    unique_density 11 p.Candidate (entries (rows rel pre)) (fun _ _ => p.unique binding)

theorem Linear.bad_iff (rel : Residual.Relation E) (pre : Prefix) (rho : Fin 11 → E) :
    p.Bad rel pre rho ↔ rho ∈ exceptional 11 p.Candidate (entries (rows rel pre)) :=
  (exceptional_iff ..).symm

end
end Whiteout.Native
