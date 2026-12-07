import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening
import ProtogaLattice.Spec.Parameters.Modulus
import ProtogaLattice.Spec.Security.Oracle.Oracle

/-! # Collisions of a fixed pair under a uniformly sampled function table

DR-018 A2. The two inputs are fixed before the function is sampled.
-/

namespace ProtogaLattice.Exec.IVC.FixedPairDensity

open Finset Compression.Game

variable {Message : Type} [Fintype Message] [DecidableEq Message]

theorem table_count (Digest : Type) [Fintype Digest] [DecidableEq Digest]
    (x y : Message) (distinct : x ≠ y) :
    #{h : Message → Digest | h x = h y} * Fintype.card Digest = Fintype.card (Message → Digest) := by
  have split : #{h : Message → Digest | h x = h y} =
      ∑ d : Digest, #{h : Message → Digest | h x = d ∧ h y = d} := by
    rw [card_eq_sum_card_fiberwise (f := fun h : Message → Digest => h y) (t := univ) fun _ _ => mem_univ _]
    refine sum_congr rfl fun d _ => ?_
    rw [filter_filter]
    congr 1
    ext h
    simp only [mem_filter, mem_univ, true_and]
    grind
  calc
    _ = ∑ d : Digest, #{h : Message → Digest | h y = d} := by
      rw [split, sum_mul]
      apply sum_congr rfl
      intro d _
      exact RoK.card_filter_point_mul x (P := fun h => h y = d)
        (fun h v => by rw [Function.update_of_ne distinct.symm]) d
    _ = _ := (card_eq_sum_card_fiberwise (s := univ) (t := univ)
      (f := fun h : Message → Digest => h y) fun _ _ => mem_univ _).symm.trans card_univ

theorem table_chance (Digest : Type) [Fintype Digest] [Nonempty Digest]
    (x y : Message) (distinct : x ≠ y) :
    chance (fun h : Message → Digest => h x = h y) = 1 / (Fintype.card Digest : ℝ) := by
  classical
  let good := univ.filter fun h : Message → Digest => h x = h y
  have mass : chance (fun h : Message → Digest => h x = h y) =
      (good.card : ℝ) / Fintype.card (Message → Digest) := by
    rw [← expect_mem _ good]
    unfold chance
    apply expect_congr rfl
    intro h _
    by_cases eq : h x = h y <;> simp [good,eq]
  rw [mass]
  apply (div_eq_div_iff (by positivity) (by positivity)).mpr
  rw [one_mul]
  exact_mod_cast table_count Digest x y distinct

theorem v1_chance (x y : Message) (distinct : x ≠ y) :
    chance (fun h : Message → Fin 4 → Fin Params.v1Modulus => h x = h y) =
      1 / (Params.v1Modulus : ℝ)^4 := by
  simpa only [Fintype.card_fun, Fintype.card_fin, Nat.cast_pow] using
    table_chance (Fin 4 → Fin Params.v1Modulus) x y distinct

end ProtogaLattice.Exec.IVC.FixedPairDensity
