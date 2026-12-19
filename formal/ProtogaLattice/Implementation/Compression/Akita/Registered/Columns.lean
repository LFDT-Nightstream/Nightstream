import ProtogaLattice.Implementation.Compression.Akita.Registered.RowWeights

/-! # Sparse constant and public column contributions to the registered kind-15 claims -/

namespace ProtogaLattice.Exec.IVC.Lane.RegisteredReplay

open CompressedArgument CompressedVerifiedFile Compression.Verifier Compression.Lib
open Compress Compress.Lane Math Protocols RoK Finset
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev LaneCCS (e : ℕ) := FqCCS Params.v1Modulus (2^25) (2^e) 4

variable {e : ℕ} (C : LaneCCS e)

def columnValue (r : Fin 25 → E) (m : Fin 4) (pick : Fin (2^e) → Bool)
    (value : Fin (2^e) → CompressedPrefix.Field) : E :=
  withRowWeights r fun weight =>
  ((C.mats m).filter fun t => pick t.col).foldl (fun acc t =>
    acc + weight t.row * Fq2.ofBase (t.val * value t.col)) 0

theorem columnValue_eq (r : Fin 25 → E) (m : Fin 4) (pick : Fin (2^e) → Bool)
    (value : Fin (2^e) → CompressedPrefix.Field) :
    columnValue C r m pick value =
      ((C.mats m).filter fun t => pick t.col).foldr (fun t acc =>
        eqVal (cube ((binEquiv 25).symm t.row)) r * Fq2.ofBase (t.val * value t.col) + acc) 0 := by
  rw [columnValue,withRowWeights_eq]
  simp only [← eqAt_binEquiv,Equiv.apply_symm_apply,rowWeights_eq]
  generalize (C.mats m).filter _ = cells
  suffices ∀ z : E, cells.foldl (fun acc t =>
      acc + eqAt (List.ofFn r) t.row * Fq2.ofBase (t.val * value t.col)) z =
        z + cells.foldr (fun t acc =>
          eqAt (List.ofFn r) t.row * Fq2.ofBase (t.val * value t.col) + acc) 0 by
    simpa only [zero_add] using this 0
  induction cells with
  | nil => simp
  | cons t ts ih => simp only [List.foldl_cons,List.foldr_cons,ih,add_assoc,implies_true]

def constantColumn (r : Fin 25 → E) (m : Fin 4) : E :=
  columnValue C r m (fun c => decide (c.val = 0)) (fun _ => 1)

theorem publicColumn_eq (x : Fin (C.w + C.w) → CompressedPrefix.Field) (r : Fin 25 → E) (m : Fin 4) :
    columnValue C r m C.isPub (C.pubAt x) = pubValC C x r m :=
  columnValue_eq C r m _ _

theorem constantColumn_eq (r : Fin 25 → E) (m : Fin 4) :
    constantColumn C r m = colWeight (ℓ₀:=6) (ℓ₁:=19)
      (C.toSpec.priv C.pubSet) r m (fun _ => false) := by
  have sparse := foldr_pubCells (C.mats m) (fun c => decide (c.val = 0)) (fun _ => 1) r
  have nonpublic : (fun _ : Fin e => false) ∉ C.pubSet := by
    simp only [FqCCS.pubSet,mem_filter,FqCCS.isPub,decide_eq_true_eq]
    rintro ⟨_,h,_⟩
    rw [(binEquiv_eq_zero_iff e _).mpr rfl] at h
    exact (Nat.lt_irrefl _ h)
  simp only [mul_one, toZ_one, sum_filter, decide_eq_true_eq, binEquiv_eq_zero_iff,
    sum_ite_eq', mem_univ, ite_true] at sparse
  unfold constantColumn colWeight
  rw [columnValue_eq]
  simp only [mul_one]
  rw [sparse]
  refine sum_congr rfl fun y _ => ?_
  rw [mul_comm]
  simp only [FieldCCS.priv,ite_eq_right nonpublic,FqCCS.toSpec]

def freshCheck (x : Fin (C.w + C.w) → CompressedPrefix.Field) (d : FreshDraws)
    (named : Fin 5 → Chunk 64) (last : E) : Bool :=
  let values := fun m : Fin 4 =>
    named m.succ 0 + constantColumn C d.rho m + columnValue C d.rho m C.isPub (C.pubAt x)
  withTab values fun table =>
  decide (last = eqEval (List.ofFn d.alpha) (List.ofFn d.rho) *
    ((∏ a ∈ Ioo (-2 : ℤ) 2, (named 0 0 - a)) + d.gamma * combineC C table))

theorem fresh_iff (x : Fin (C.w + C.w) → CompressedPrefix.Field) (d : FreshDraws)
    (named : Fin 5 → Chunk 64) (last : E) (v : ClaimValues Base E) (cm : CompressedPrefix.Commitment)
    (commit : ∀ j (hj : j < 17), ∀ h < 2^6, v.commitment j h = cells (lv:=6) (RqC.toRq (cm ⟨j,hj⟩)) h)
    (point : v.point = List.ofFn d.rho)
    (key : v.evalK 0 = named 0 0) (matrix : ∀ m : Fin 4, v.evalA m 0 = named m.succ 0) :
    freshCheck C x d named last = true ↔
      FreshCheck (ℓ₀:=6) (ℓ₁:=19) 2 C.toSpec C.pubSet (C.pubVals x) (fun i => RqC.toRq (cm i))
        d.alpha d.gamma d.rho last v := by
  rw [FreshCheck,and_iff_right commit,and_iff_right point]
  simp only [freshCheck,withTab,decide_eq_true_eq,key,matrix,
    constantColumn_eq,publicColumn_eq,pubValC_eq,combineC_eq,Nat.cast_ofNat]

end ProtogaLattice.Exec.IVC.Lane.RegisteredReplay
