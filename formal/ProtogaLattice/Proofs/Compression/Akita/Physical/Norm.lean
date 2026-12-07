import ProtogaLattice.Implementation.Compression.Akita.Digits.Range
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Physical.Range

/-! # Integer interpretation of direct physical squared norms
Akita d50f700, `akita-params/src/sis/physical_l2.rs::validate_integer_soundness` and
`layout/digit_range.rs::stage1_root_values`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalNorm

open Finset CompressedArgument CompressedPrefix
attribute [local instance] Circuit.fact_nonSquare_v1

def roots {K : Type} [CommRing K] (half : Nat) (x : K) : K :=
  ∏ i ∈ range half, (AkitaDigitRange.image x - (i : K)*(i+1))

theorem roots_iff {K : Type} [Field K] (half : Nat) (x : K) :
    roots half x = 0 ↔ ∃ d : Int, -(half : Int) ≤ d ∧ d < half ∧ x = (d : K) := by
  have factor (i : Nat) : AkitaDigitRange.image x - (i : K)*(i+1) = (x-i)*(x+(i+1)) := by
    unfold AkitaDigitRange.image
    ring
  simp only [roots,prod_eq_zero_iff,mem_range,factor,mul_eq_zero,sub_eq_zero]
  constructor
  · rintro ⟨i,hi,h|h⟩
    · exact ⟨i,by omega,by omega,by simpa using h⟩
    · refine ⟨-((i:Int)+1),by omega,by omega,?_⟩
      push_cast
      linear_combination h
  · rintro ⟨d,lo,hi,rfl⟩
    by_cases hn : 0 ≤ d
    · refine ⟨d.toNat,by omega,Or.inl ?_⟩
      simpa only [Int.cast_natCast] using congrArg (fun z : Int => (z : K)) (Int.toNat_of_nonneg hn).symm
    · let i := (-d-1).toNat
      have he : (i : Int) = -d-1 := by dsimp [i]; omega
      refine ⟨i,by omega,Or.inr ?_⟩
      simpa using congrArg (fun z : Int => (z : K)) (show d + ((i:Int)+1) = 0 by omega)

open Compression.Lib in
theorem range_loss (half n : Nat) (digits : Nat → E)
    (invalid : ∃ j < 2^n, ¬ ∃ d : Int, -(half : Int) ≤ d ∧ d < half ∧ digits j = (d : E)) :
    density (Finset.univ.filter fun tau : Fin n → E =>
      mle (List.ofFn tau) (fun j => roots half (digits j)) = 0) ≤ n / (Params.v1Modulus : ℝ)^2 := by
  obtain ⟨j,lt,bad⟩ := invalid
  have h := density_mle_zero_le n (fun j => roots half (digits j))
    ⟨j,lt,fun zero => bad ((roots_iff _ _).mp zero)⟩
  simpa only [E,Fq2.card,Nat.cast_pow] using h

structure Shape where
  count : Nat
  basis : Nat
  digits : Nat
  deriving DecidableEq

def Shape.maxCoefficient (s : Shape) : Nat :=
  ∑ j : Fin s.digits, (s.basis/2)*s.basis^j.val

def Shape.worst (s : Shape) := s.count*s.maxCoefficient^2

def Shape.coefficient (s : Shape) (z : Fin s.digits → Int) : Int :=
  ∑ j, z j * (s.basis : Int)^j.val

def Shape.squaredNorm (s : Shape) (z : Fin s.count → Fin s.digits → Int) :=
  ∑ i, (s.coefficient (z i)).natAbs^2

theorem coefficient_le (s : Shape) (z : Fin s.digits → Int) (bounded : ∀ j, (z j).natAbs ≤ s.basis/2) :
    (s.coefficient z).natAbs ≤ s.maxCoefficient := by
  have absBound : |s.coefficient z| ≤ ∑ j : Fin s.digits, ((s.basis/2:Nat):Int)*(s.basis:Int)^j.val := by
    unfold Shape.coefficient
    apply (Finset.abs_sum_le_sum_abs ..).trans
    apply sum_le_sum
    intro j _
    rw [abs_mul,abs_of_nonneg (by positivity : (0:Int) ≤ (s.basis:Int)^j.val)]
    apply mul_le_mul_of_nonneg_right _ (by positivity)
    simpa [Int.natCast_natAbs] using (show ((z j).natAbs : Int) ≤ (s.basis/2:Nat) by exact_mod_cast bounded j)
  unfold Shape.maxCoefficient
  exact_mod_cast (show ((s.coefficient z).natAbs : Int) ≤ ↑(∑ j : Fin s.digits, (s.basis/2)*s.basis^j.val) by
    push_cast
    simpa [Int.natCast_natAbs] using absBound)

theorem norm_le (s : Shape) (z : Fin s.count → Fin s.digits → Int) (bounded : ∀ i j, (z i j).natAbs ≤ s.basis/2) :
    s.squaredNorm z ≤ s.worst := by
  unfold Shape.squaredNorm Shape.worst
  calc
    _ ≤ ∑ _i : Fin s.count, s.maxCoefficient^2 :=
      sum_le_sum fun i _ => Nat.pow_le_pow_left (coefficient_le s (z i) (bounded i)) 2
    _ = _ := by simp

def registered (row : Nat × Nat) (level : Nat) : Option Shape :=
  if row ∉ CompressedSchedule.rows then none else match level with
  | 3 => if row.2 = 29 then some ⟨131072,32,2⟩ else if row = (29,30) then some ⟨65536,16,3⟩ else none
  | 4 => if row.2 = 29 then some ⟨32768,32,3⟩ else none
  | 5 => some ⟨32768,64,2⟩
  | 6 => some ⟨16384,64,2⟩
  | _ => none

theorem registered_bound (row : Nat × Nat) (level : Nat) (s : Shape) (profile : registered row level = some s) :
    s.worst < Params.v1Modulus := by
  unfold registered at profile
  split at profile <;> try contradiction
  split at profile <;> first | contradiction | (repeat' split at profile) <;> first | contradiction | (cases profile; decide)

def Shape.fieldNorm {K : Type} [Field K] (s : Shape) (x : Fin s.count → Fin s.digits → K) : K :=
  ∑ i, (∑ j, x i j * (s.basis : K)^j.val)^2

theorem norm_cast {K : Type} [Field K] (s : Shape) (z : Fin s.count → Fin s.digits → Int) :
    (s.squaredNorm z : K) = s.fieldNorm (fun i j => (z i j : K)) := by
  simp only [Shape.squaredNorm,Shape.fieldNorm,Nat.cast_sum,Nat.cast_pow]
  apply sum_congr rfl
  intro i _
  have sq (a : Int) : ((a.natAbs : K)^2) = (a : K)^2 := by
    simpa only [Int.cast_pow,Int.cast_natCast] using
      congrArg (fun t : Int => (t : K)) (show (a.natAbs : Int)^2 = a^2 by rw [Int.natCast_natAbs,sq_abs])
  rw [sq]
  simp [Shape.coefficient]

theorem integer_norm {K : Type} [Field K] [CharP K Params.v1Modulus]
    {s : Shape} (safe : s.worst < Params.v1Modulus) (x : Fin s.count → Fin s.digits → K)
    (valid : ∀ i j, roots (s.basis/2) (x i j) = 0)
    (reported : Nat) (canonical : reported < Params.v1Modulus)
    (checked : (reported : K) = s.fieldNorm x) :
    ∃ z : Fin s.count → Fin s.digits → Int,
      (∀ i j, -((s.basis/2 : Nat) : Int) ≤ z i j ∧ z i j < (s.basis/2 : Nat) ∧ x i j = (z i j : K)) ∧
      s.squaredNorm z = reported := by
  classical
  have repr := fun i j => (roots_iff _ _).mp (valid i j)
  choose z lo hi eqn using repr
  refine ⟨z,fun i j => ⟨lo i j,hi i j,eqn i j⟩,?_⟩
  have bounded i j : (z i j).natAbs ≤ s.basis/2 := by
    have := lo i j
    have := hi i j
    omega
  have small := (norm_le s z bounded).trans_lt safe
  have castEq : (s.squaredNorm z : K) = (reported : K) := by
    rw [norm_cast,checked]
    congr 1
    funext i j
    exact (eqn i j).symm
  have h := (CharP.cast_eq_iff_mod_eq K Params.v1Modulus).mp castEq
  simpa only [Nat.mod_eq_of_lt small,Nat.mod_eq_of_lt canonical] using h

theorem registered_integer_norm (row : Nat × Nat) (level : Nat) (s : Shape)
    (profile : registered row level = some s) (x : Fin s.count → Fin s.digits → E)
    (valid : ∀ i j, roots (s.basis/2) (x i j) = 0)
    (reported : Nat) (canonical : reported < Params.v1Modulus)
    (checked : (reported : E) = s.fieldNorm x) :
    ∃ z : Fin s.count → Fin s.digits → Int,
      (∀ i j, -((s.basis/2 : Nat) : Int) ≤ z i j ∧ z i j < (s.basis/2 : Nat) ∧ x i j = (z i j : E)) ∧
      s.squaredNorm z = reported := by
  let : CharP E Params.v1Modulus :=
    charP_of_injective_algebraMap (algebraMap (ZMod Params.v1Modulus) E).injective _
  exact integer_norm (registered_bound row level s profile) x valid reported canonical checked

open AkitaTerminalPhysicalRange in
theorem accepted_integer_norm (row : Nat × Nat) (level : Nat) (s : Shape)
    (profile : registered row level = some s) (leaf : Leaf) (quartets cap : Nat) (out : DirectRange)
    (accepted : readDirectRange quartets leaf cap = some out) (x : Fin s.count → Fin s.digits → E)
    (valid : ∀ i j, roots (s.basis/2) (x i j) = 0)
    (boundToReport : (wordValue (leaf.remaining.take 16) : E) = s.fieldNorm x) :
    ∃ z : Fin s.count → Fin s.digits → Int,
      (∀ i j, -((s.basis/2 : Nat) : Int) ≤ z i j ∧ z i j < (s.basis/2 : Nat) ∧ x i j = (z i j : E)) ∧
      s.squaredNorm z = wordValue (leaf.remaining.take 16) ∧ s.squaredNorm z ≤ cap := by
  obtain ⟨bytes,raw,_,_,_,_,_,split,under,canonical,_⟩ := direct_range_checked _ _ _ _ accepted
  have normBytes : leaf.remaining.take 16 = bytes.val := by
    rw [split]
    simpa only [bytes.property] using (List.take_left : (bytes.val ++ raw).take bytes.val.length = bytes.val)
  rw [normBytes] at boundToReport ⊢
  obtain ⟨z,digits,norm⟩ := registered_integer_norm row level s profile x valid _ canonical boundToReport
  exact ⟨z,digits,norm,norm ▸ under⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalNorm
