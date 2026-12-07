import ProtogaLattice.Proofs.Compression.Akita.Terminal.Relation.Comparison
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# Euclidean radius of a cleared terminal comparison
Akita equation (182) with the operator bound from the signed support.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalEnergy

open ProtogaLattice.Math AkitaTerminalCheck AkitaTerminalComparison
open Finset

theorem weighted_square {ι : Type*} [Fintype ι] (w x : ι → ℕ) :
    (∑ i, w i*x i)^2 ≤ (∑ i, w i)*(∑ i, w i*(x i)^2) :=
  sum_sq_le_sum_mul_sum_of_sq_le_mul univ (fun _ _ => Nat.zero_le _) (fun _ _ => Nat.zero_le _)
    (fun i _ => by exact (show (w i * x i)^2 = w i * (w i * (x i)^2) by ring).le)

theorem column_sign {n : ℕ} (i j : Fin n) : ∑ k : Fin n, (negaSign n i j k).natAbs = 1 := by
  let k : Fin n := ⟨(i+j.val)%n,Nat.mod_lt _ (Nat.zero_lt_of_lt i.isLt)⟩
  have val : (k : ℕ) = if i.val+j.val < n then i.val+j.val else i.val+j.val-n := by
    dsimp [k]
    split
    next h => exact Nat.mod_eq_of_lt h
    next h => rw [Nat.mod_eq_sub_mod (by omega),Nat.mod_eq_of_lt (by omega)]
  rw [sum_eq_single k]
  · simp only [negaSign,val]
    split_ifs <;> omega
  · intro l _ hl
    have ne : l.val ≠ k.val := fun e => hl (Fin.ext e)
    simp only [negaSign,val] at *
    split_ifs at * <;> omega
  · simp

theorem matrix_energy_bound {I J : Type*} [Fintype I] [Fintype J] (w : I → J → ℕ)
    (x : J → ℕ) (y : I → ℕ) (m : ℕ)
    (rows : ∀ i, ∑ j, w i j = m) (cols : ∀ j, ∑ i, w i j = m)
    (bounded : ∀ i, y i ≤ ∑ j, w i j * x j) :
    ∑ i, (y i)^2 ≤ m^2 * ∑ j, (x j)^2 := by
  calc
    _ ≤ ∑ i, m*(∑ j, w i j*(x j)^2) := sum_le_sum fun i _ =>
      (Nat.pow_le_pow_left (bounded i) 2).trans (rows i ▸ weighted_square (w i) x)
    _ = m^2*∑ j, (x j)^2 := by
      rw [← mul_sum,sum_comm,sq,mul_assoc]
      congr 1
      rw [mul_sum]
      apply sum_congr rfl
      intro j _
      rw [← sum_mul,cols]

abbrev magnitude (x : Ring) (k : Fin 64) := cabs (x.zcoeff k)

def energy (x : Ring) := ∑ k, magnitude x k ^ 2

def vectorEnergy (z : Z) := ∑ j, energy (z j)

theorem energy_mul (c x : Ring) : energy (c*x) ≤ (∑ i, magnitude c i)^2 * energy x := by
  let w (k j : Fin 64) := ∑ i : Fin 64, magnitude c i * (negaSign 64 i j k).natAbs
  apply matrix_energy_bound w
  · intro k
    rw [show (∑ j, w k j) = ∑ i, magnitude c i * ∑ j : Fin 64, (negaSign 64 i j k).natAbs by
      dsimp [w]; rw [sum_comm]; simp_rw [mul_sum]]
    simp [sum_natAbs_negaSign_left]
  · intro j
    rw [show (∑ k, w k j) = ∑ i, magnitude c i * ∑ k : Fin 64, (negaSign 64 i j k).natAbs by
      dsimp [w]; rw [sum_comm]; simp_rw [mul_sum]]
    simp [column_sign]
  · intro k
    have h := negaCabs_cf_mul_le (RqC.toRq c) (RqC.toRq x) k
    rw [← RqC.toRq_mul,RqC.cf_toRq,RqC.cf_toRq,RqC.cf_toRq] at h
    refine h.trans_eq ?_
    rw [sum_comm]
    apply sum_congr rfl
    intro j _
    simp only [w,sum_mul,magnitude]
    exact sum_congr rfl fun i _ => by ring

theorem magnitude_sub (a b : Ring) (k : Fin 64) : magnitude (a-b) k ≤ magnitude a k + magnitude b k := by
  rw [magnitude,RqC.zcoeff_sub,Pi.sub_apply,sub_eq_add_neg]
  exact (cabs_add_le ..).trans_eq (congrArg (_ + ·) (cabs_neg _))

theorem energy_sub (x y : Ring) : energy (x-y) ≤ 2*energy x + 2*energy y := by
  simp only [energy,mul_sum,← sum_add_distrib]
  apply sum_le_sum
  intro k _
  refine (Nat.pow_le_pow_left (magnitude_sub x y k) 2).trans ?_
  exact add_sq_le.trans_eq (Nat.mul_add ..)

theorem vector_sub (x y : Z) : vectorEnergy (x-y) ≤ 2*vectorEnergy x + 2*vectorEnergy y := by
  simp only [vectorEnergy,mul_sum,← sum_add_distrib]
  exact sum_le_sum fun j _ => energy_sub _ _

theorem vector_mul (c : Ring) (x : Z) :
    vectorEnergy (fun j => c*x j) ≤ (∑ i, magnitude c i)^2 * vectorEnergy x := by
  simp only [vectorEnergy,mul_sum]
  exact sum_le_sum fun j _ => energy_mul _ _

attribute [local irreducible] List.ofFn

theorem payload_energy (raw : CompressedArgument.Bytes) (zs : List ℤ) (ok : payload raw = some zs) :
    vectorEnergy (ringZ zs) ≤ normLimit := by
  obtain ⟨_,_,read,_,_,norm⟩ := (payload_iff ..).mp ok
  have len := AkitaTerminalBinding.readZWords_length read
  let coord (i : Fin (256*64)) : ℤ := zs[i.val]'(by rw [len]; exact i.isLt)
  have repr : List.ofFn coord = zs := by
    apply List.ext_getElem (by rw [List.length_ofFn,len])
    intro i hi hj
    rw [List.getElem_ofFn]
  have total : (∑ j : Fin 256, ∑ i : Fin 64, (coord (finProdFinEquiv (j,i))).natAbs^2) = normSq zs := by
    conv_rhs => rw [← repr,normSq,List.map_ofFn,List.sum_ofFn,← finProdFinEquiv.sum_comp,Fintype.sum_prod_type]
    rfl
  refine le_trans ?_ (total.le.trans norm)
  apply sum_le_sum
  intro j _
  apply sum_le_sum
  intro i _
  apply Nat.pow_le_pow_left _ 2
  have index : j.val*64+i.val < zs.length := by rw [len]; change _ < 16384; omega
  simp only [magnitude,ringZ,RqC.zcoeff_ofFn,toZ_ofInt,Array.getD_eq_getD_getElem?,List.getElem?_toArray,
    List.getElem?_eq_getElem index,Option.getD_some]
  simpa only [coord,finProdFinEquiv_apply_val,Nat.add_comm i.val,Nat.mul_comm 64] using cabs_intCast_le (q := Params.v1Modulus) zs[j.val*64+i.val]

theorem response_mass (row : Nat × Nat) (p : Prepared) (r : Response)
    (read : readResponse row p = some r) (k : Fin 5) : ∑ i, magnitude (r.challenges k) i ≤ 53 := by
  obtain ⟨shell,code,xs,h,eqn⟩ := AkitaTerminalChallengeBounds.response_sampled row p r read k
  rw [eqn]
  apply le_trans _ ((AkitaSupportMass.coefficients_mass xs).trans (AkitaSupportMass.candidate_mass shell code xs h))
  exact sum_le_sum fun i _ => by
    simp only [magnitude,denseChallenge,RqC.zcoeff_ofFn,toZ_ofInt]
    exact cabs_intCast_le _

theorem delta_mass (f : Siblings) (budget : Nat) (k : Fin 5) (ok : f.Checked budget k) :
    ∑ i, magnitude (f.delta k) i ≤ 106 := by
  refine (sum_le_sum fun i _ => magnitude_sub (f.left.reply.challenges k) (f.right.reply.challenges k) i).trans ?_
  rw [sum_add_distrib]
  exact Nat.add_le_add (response_mass _ _ _ (f.left.checked_facts budget ok.left).1 k)
    (response_mass _ _ _ (f.right.checked_facts budget ok.right).1 k)

theorem checked_energy (f g : Siblings) (budget : Nat) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k) :
    vectorEnergy (f.cleared g k) ≤ 64*53^2*normLimit := by
  have side (p t : Siblings) (hp : p.Checked budget k) (ht : t.Checked budget k) :
      vectorEnergy (fun j => p.delta k * (t.left.z-t.right.z) j) ≤ 106^2 * (4*normLimit) := by
    apply (vector_mul _ _).trans
    apply Nat.mul_le_mul (Nat.pow_le_pow_left (delta_mass _ _ _ hp) 2)
    exact (vector_sub ..).trans (by
      have l := payload_energy _ _ ht.left.2.2
      have r := payload_energy _ _ ht.right.2.2
      change vectorEnergy t.left.z ≤ normLimit at l
      change vectorEnergy t.right.z ≤ normLimit at r
      omega)
  have l := side g f second first
  have r := side f g first second
  exact (vector_sub (fun j => g.delta k*(f.left.z-f.right.z) j)
    (fun j => f.delta k*(g.left.z-g.right.z) j)).trans (by omega)

theorem verified_radii (f g : Siblings) (budget : Nat) (k : Fin 5)
    (first : f.Checked budget k) (second : g.Checked budget k)
    (sameT : f.left.pre.tPrefix = g.left.pre.tPrefix) (tagT : f.left.pre.tDigest = g.left.pre.tDigest) :
    ∃ A, loadMatrix budget = some A ∧
      (f.digestCollision A ∨ g.digestCollision A ∨ AkitaTerminalFork.collision (f.left.t A) (g.left.t A) ∨
        f.block k = g.block k ∨
        f.cleared g k ≠ 0 ∧ (∀ i, matVec A (f.cleared g k) i = 0) ∧
          model.vecNorm (f.cleared g k) ≤ 13893632 ∧ vectorEnergy (f.cleared g k) ≤ 64*53^2*normLimit) := by
  obtain ⟨A,key,result⟩ := verified_comparison f g budget k first second sameT tagT
  refine ⟨A,key,?_⟩
  rcases result with h | h | h | h | ⟨nz,rows,width⟩
  · exact Or.inl h
  · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr (Or.inl h))
  · exact Or.inr (Or.inr (Or.inr (Or.inl h)))
  · exact Or.inr (Or.inr (Or.inr (Or.inr ⟨nz,rows,width,checked_energy f g budget k first second⟩)))

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalEnergy
