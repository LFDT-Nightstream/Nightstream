import ProtogaLattice.Proofs.Security.ModuleSIS.Uniform.ConstantColumn.Minors
import Mathlib.RingTheory.PrincipalIdealDomain
import Mathlib.Data.Int.Interval

/-! # Counting primitive integer vectors in a coefficient box -/

namespace ProtogaLattice.Relations.ConstantColumnSIS

def box (d B : ℕ) := Fintype.piFinset (fun _ : Fin d => Finset.Icc (-(B : ℤ)) B)

def Primitive {d : ℕ} (x : Fin d → ℤ) := ∃ a : Fin d → ℤ, ∑ i, a i * x i = 1

theorem box_card (d B : ℕ) : (box d B).card = (2*B+1)^d := by
  simp [box,Int.card_Icc]; congr 1; omega

theorem box_mem {d B : ℕ} {x : Fin d → ℤ} : x ∈ box d B ↔ ∀ i, |x i| ≤ B := by
  simp [box,Fintype.mem_piFinset,abs_le]

theorem small_multiple {d B : ℕ} {x : Fin d → ℤ} (bound : x ∈ box d B)
    (nonprimitive : ¬ Primitive x) (radius : 2 ≤ B) :
    ∃ k ∈ Finset.Icc 2 B, ∃ y ∈ box d (B/2), x = fun i => (k : ℤ)*y i := by
  classical
  by_cases zero : x = 0
  · exact ⟨2,Finset.mem_Icc.mpr ⟨le_rfl,radius⟩,0,box_mem.mpr (fun i => by change |(0 : ℤ)| ≤ ((B/2 : ℕ) : ℤ); rw [abs_zero]; positivity),by subst x; funext i; simp⟩
  let g := Finset.univ.gcd x
  have divides (i) : g ∣ x i := Finset.gcd_dvd (Finset.mem_univ i)
  have nz : g ≠ 0 := by
    intro h
    exact zero (funext fun i => by simpa [h] using divides i)
  obtain ⟨c,bezout⟩ := Finset.univ.gcd_eq_sum_mul x
  change g = _ at bezout
  have large : 2 ≤ g.natAbs := by
    by_contra! small
    have sign : g = 1 ∨ g = -1 := by omega
    apply nonprimitive
    rcases sign with h | h
    · exact ⟨c,by simpa only [← h,mul_comm] using bezout.symm⟩
    · refine ⟨fun i => -c i,?_⟩
      have sum : (∑ i, c i * x i) = -1 := by simpa only [mul_comm] using bezout.symm.trans h
      simp only [neg_mul,Finset.sum_neg_distrib,sum,neg_neg]
  obtain ⟨j,ne⟩ : ∃ j, x j ≠ 0 := by
    by_contra! all
    exact zero (funext all)
  have small := Int.natAbs_le_of_dvd_ne_zero (divides j) ne
  have upper := box_mem.mp bound j
  have magnitude : (↑(x j).natAbs : ℤ) = |x j| := Int.natCast_natAbs _
  have positiveDiv (i) : (g.natAbs : ℤ) ∣ x i := by simpa using divides i
  choose y hy using positiveDiv
  refine ⟨g.natAbs,Finset.mem_Icc.mpr ⟨large,by omega⟩,y,box_mem.mpr ?_,funext hy⟩
  intro i
  have h := box_mem.mp bound i
  rw [hy i,abs_mul,abs_of_nonneg (Int.natCast_nonneg _)] at h
  have lower : (2 : ℤ)*|y i| ≤ (g.natAbs : ℤ)*|y i| :=
    mul_le_mul_of_nonneg_right (by exact_mod_cast large) (abs_nonneg _)
  omega

open Classical in
noncomputable def primitiveBox (d B : ℕ) := (box d B).filter Primitive

theorem primitive_count (d B : ℕ) (radius : 2 ≤ B) :
    (2*B+1)^d ≤ (primitiveBox d B).card + B*(B+1)^d := by
  classical
  let multiples (k : ℕ) := (box d (B/2)).image (fun y i => (k : ℤ)*y i)
  have covered : (box d B).filter (fun x => ¬ Primitive x) ⊆ (Finset.Icc 2 B).biUnion multiples := by
    intro x hx
    obtain ⟨k,hk,y,hy,rfl⟩ := small_multiple (Finset.mem_filter.mp hx).1 (Finset.mem_filter.mp hx).2 radius
    exact Finset.mem_biUnion.mpr ⟨k,hk,Finset.mem_image.mpr ⟨y,hy,rfl⟩⟩
  have count := (Finset.card_le_card covered).trans
    (Finset.card_biUnion_le_card_mul _ _ (box d (B/2)).card (fun _ _ => Finset.card_image_le))
  have upper : (Finset.Icc 2 B).card * (box d (B/2)).card ≤ B*(B+1)^d := by
    rw [Nat.card_Icc,box_card]
    exact Nat.mul_le_mul (by omega) (Nat.pow_le_pow_left (by omega) d)
  have split := (box d B).card_filter_add_card_filter_not Primitive
  rw [box_card] at split
  unfold primitiveBox
  omega

noncomputable def code {d : ℕ} := @Encodable.encode (Fin d → ℤ) (Encodable.ofCountable _)

open Classical in
noncomputable def directions (d B : ℕ) := (primitiveBox d B).filter fun x => code x < code (-x)

theorem neg_primitive {d : ℕ} {x : Fin d → ℤ} (prim : Primitive x) : Primitive (-x) := by
  obtain ⟨a,ha⟩ := prim
  exact ⟨-a,by simpa only [Pi.neg_apply,neg_mul_neg] using ha⟩

theorem directions_cover (d B : ℕ) : (primitiveBox d B).card ≤ 2*(directions d B).card := by
  classical
  let S := directions d B
  have cover : primitiveBox d B ⊆ S ∪ S.image Neg.neg := by
    intro x hx
    obtain ⟨hb,hp⟩ := Finset.mem_filter.mp hx
    by_cases sign : code x < code (-x)
    · exact Finset.mem_union_left _ (Finset.mem_filter.mpr ⟨hx,sign⟩)
    have ne : code x ≠ code (-x) := by
      intro h
      have eqn := (@Encodable.encode_injective _ (Encodable.ofCountable _)) h
      have zero (i : Fin d) : x i = 0 := by
        have e := congrFun eqn i
        change x i = -(x i) at e
        omega
      obtain ⟨a,ha⟩ := hp
      simp [zero] at ha
    have negmem : -x ∈ primitiveBox d B := Finset.mem_filter.mpr
      ⟨box_mem.mpr (fun i => by simpa only [Pi.neg_apply,abs_neg] using box_mem.mp hb i),neg_primitive hp⟩
    apply Finset.mem_union_right
    exact Finset.mem_image.mpr ⟨-x,Finset.mem_filter.mpr ⟨negmem,by simpa using lt_of_le_of_ne (le_of_not_gt sign) ne.symm⟩,neg_neg _⟩
  exact (Finset.card_le_card cover).trans ((Finset.card_union_le ..).trans (by
    rw [two_mul]; exact Nat.add_le_add_left Finset.card_image_le _))

theorem chain_many_directions :
    131082*Params.v1Modulus^1088 < (directions 2786 Params.v1.chainMSIS).card := by
  have h := primitive_count 2786 Params.v1.chainMSIS (by decide)
  have c := directions_cover 2786 Params.v1.chainMSIS
  have t := chain_box_counts.2
  rw [Nat.mul_assoc] at t
  omega

end ProtogaLattice.Relations.ConstantColumnSIS
