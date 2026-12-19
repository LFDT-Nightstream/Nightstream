import ProtogaLattice.Implementation.Compression.Akita.Registered.KeyCheck

/-! # Running claims against the registered accumulator -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay

open Math Relations Protocols RoK CompressedArgument CompressedTranscript Compression.Verifier
open Compress.Lane
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

private def multiplier (bits : Fin 6 ↪ (Fin 3 → Bool)) (a : CompressedPrefix.Running) :
    Fin 5 → Fin 64 → E :=
  let G := stackCfC bits (laneCfOfC (binEquiv 6) (fun j => a.r (Fin.castAdd 19 j)) a.μ0 a.K) a.lam
  Fin.cases (motive := fun _ => Fin 64 → E) (scaleRead (ℓ₀ := 6) (laneScale (ℓ₀ := 6) bits a))
    fun m => G m.succ

private def coordinates (a : CompressedPrefix.Running) (named : Fin 5 → Chunk 64)
    (constant : Fin 4 → E) (l : Fin 5) (b : Fin 2) : RqC Q (2 ^ 6) :=
  RqC.ofFn fun h =>
    let value : E := Fin.cases (motive := fun _ => E) (named 0 h)
      (fun m => named m.succ h + constant m * Fq2.ofBase (a.u.coeff h)) l
    value.coord b

def runningCheck (bits : Fin 6 ↪ (Fin 3 → Bool)) (a : CompressedPrefix.Running)
    (named : Fin 5 → Chunk 64) (constant : Fin 4 → E) : Bool :=
  withTab₂ (multiplier bits a) fun G =>
  withTab₂ (coordinates a named constant) fun X =>
  decide ((∑ b : Fin 2, pow a.β b * ((∑ l, mulCoordC (G l) (X l) b) - a.Y b)) = a.e)

theorem multiplier_eq (bits : Fin 6 ↪ (Fin 3 → Bool)) (a : CompressedPrefix.Running) :
    multiplier bits a = namedMult (ℓ₀ := 6) (ℓ₁ := 19) (toLaneAcc (binEquiv 6) bits a)
      (laneScale (ℓ₀ := 6) bits a) := by
  simp only [multiplier, stackCfC_eq, laneCfOfC_eq, namedMult, toLaneAcc]

theorem running_iff {e : ℕ} (bits : Fin 6 ↪ (Fin 3 → Bool)) (a : CompressedPrefix.Running)
    (named : Fin 5 → Chunk 64) (constant : Fin 4 → E) (cs : FieldCCS Base 25 e 4)
    (v : ClaimValues Base E)
    (cm : ∀ j (hj : j < 17) h (hh : h < 64), v.commitment j h = toZ ((a.cm ⟨j,hj⟩).coeff ⟨h,hh⟩))
    (point : v.point = List.ofFn a.r)
    (key : ∀ h : Fin 64, v.evalK h = named 0 h)
    (matrix : ∀ (m : Fin 4) (h : Fin 64), v.evalA m h = named m.succ h)
    (column : ∀ m, constant m = colWeight (ℓ₀ := 6) (ℓ₁ := 19) cs a.r m (fun _ => false)) :
    runningCheck bits a named constant = true ↔
      ClaimCheck (ℓ₀ := 6) (ℓ₁ := 19) Fq2.basis cs (toLaneAcc (binEquiv 6) bits a)
        (laneScale (ℓ₀ := 6) bits a) v := by
  have coords (l : Fin 5) :
      (fun b => RqC.toRq (coordinates a named constant l b)) =
        Protocols.claimOf (namedClaims (ℓ₀ := 6) (ℓ₁ := 19) Fq2.basis cs v a.r a.u.toRq) l := by
    funext b
    rw [RqC.toRq_eq_iff]
    simp only [coordinates, RqC.zcoeff_ofFn, Protocols.claimOf, namedClaims,
      Equiv.symm_apply_apply, LinearEquiv.apply_symm_apply, Fq2.basis_repr]
    funext h
    simp only [namedLanes, key, matrix, column, Compress.cells, dite_eq_left h.isLt,
      RqC.cf_toRq, RqC.zcoeff, Fq2.algebraMap_eq, ofZ_toZ]
  rw [runningCheck, withTab₂, withTab₂, decide_eq_true_eq, ClaimCheck]
  have commitment : ∀ j (hj : j < 17), ∀ h < 2 ^ 6, v.commitment j h =
      Compress.cells (lv := 6) ((toLaneAcc (binEquiv 6) bits a).cm ⟨j,hj⟩) h := by
    intro j hj h hh
    rw [Compress.cells, dite_eq_left hh]
    exact (cm j hj h hh).trans (congrFun (RqC.cf_toRq (a.cm ⟨j,hj⟩)) ⟨h,hh⟩).symm
  change v.point = List.ofFn (toLaneAcc (binEquiv 6) bits a).r at point
  rw [and_iff_right commitment, and_iff_right point, ← RqC.toRq_injective.eq_iff,
    ← RqC.equivRq_apply, map_sum]
  apply Iff.of_eq
  apply congrArg (· = a.e.toRq)
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [map_mul, RqC.equivRq_apply, toRq_pow, map_sub, map_sum, RqC.equivRq_apply]
  refine congrArg (fun z => pow (fun j => (a.β j).toRq) b * (z - (a.Y b).toRq)) ?_
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [RqC.equivRq_apply]
  have term := congrFun (mulCoordC_eq (multiplier bits a l) (coordinates a named constant l)) b
  rw [coords, multiplier_eq] at term
  exact term

end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
