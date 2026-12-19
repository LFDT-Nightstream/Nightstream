import K30Recursive

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 750000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Primitive

open Exec Exec.IVC.AdaptiveFoldGame Math Relations Stage
open Terminal (Family Parsing)
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic

local notation "Q" => Params.v1Modulus

def key (seed : List UInt8) : Matrix (Fin 17) (Fin (2^19)) (RqC Q 64) :=
  deriveKey Q 64 17 (2^19) seed

def Winning (seed : List UInt8) (v : Unmix.Vector) : Prop :=
  IsMSISSolution (negaNorm Q 64) ((key seed).map RqC.toRq) 16777216 v

variable (a : Application) (seed : List UInt8)

theorem lane_key : (a.lane seed).key = key seed := rfl

theorem lane_iff (v : Unmix.Vector) : Raw.Kernel a seed v ↔ Winning seed v := Iff.rfl

theorem valid_iff (pre : Raw.Prefix a seed) (point : Raw.Point) :
    Raw.Valid a seed pre point ↔
      (∀ j : Fin 64, -2 ≤ (Nega.cf (ZMod Q) 64 point.c j).valMinAbs ∧
        (Nega.cf (ZMod Q) 64 point.c j).valMinAbs ≤ 2) ∧
      (negaNorm Q 64).vecNorm point.z ≤ 16384 ∧
      (key seed).map RqC.toRq *ᵥ point.z =
        (fun j => RqC.toRq (pre.running.cm j)) + point.c • (fun j => RqC.toRq (pre.fresh.1 j)) := by
  rw [Raw.Valid, Params.nega64ChallengeSet_C, mem_negaChallenges_iff (by decide)]
  rfl

def check (running fresh : Fin 17 → RqC Q 64) (c : RqC Q 64) (w : Fin (2^19) → RqC Q 64) : Bool :=
  RqC.isChallenge c && (decide (∀ j, RqC.infNorm (w j) ≤ 16384) &&
    decide (∀ i, RqC.commit (key seed) w i = running i + c * fresh i))

theorem check_iff (pre : Raw.Prefix a seed) (c : RqC Q 64) (w : Fin (2^19) → RqC Q 64) :
    check seed pre.running.cm pre.fresh.1 c w = true ↔
      Raw.Valid a seed pre ⟨RqC.toRq c, fun j => RqC.toRq (w j)⟩ := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, Raw.Valid, Params.nega64ChallengeSet_C,
    RqC.isChallenge_iff_mem (by decide : 5 ≤ Q), NormModel.vecNorm_le_iff, negaNorm_norm,
    RqC.infNorm_eq_negaInfNorm, lane_key]
  apply and_congr_right'
  apply and_congr_right'
  rw [funext_iff]
  apply forall_congr'
  intro i
  rw [← RqC.toRq_commit, Pi.add_apply, Pi.smul_apply, smul_eq_mul,
    ← RqC.toRq_mul, ← RqC.toRq_add]
  exact RqC.toRq_injective.eq_iff.symm

variable (d : Deployment) {Msg Tape : Type} (parse : Parsing Msg) (p : Family d Msg Tape)
  (plan : Plan d Msg Tape) (s : Supply) (z : Tape) (t : Terminal.Coins d Msg)

noncomputable def report : Option Unmix.Vector :=
  (IVC.kernel d parse s (p s z) t (solver d p plan s z t)).map Prod.snd

theorem kernel_iff : Recursive.kernel d parse p plan s z t ↔
    ∃ v, report d parse p plan s z t = some v ∧ Winning d.seed v := by
  unfold Recursive.kernel report
  cases found : IVC.kernel d parse s (p s z) t (solver d p plan s z t) with
  | none => simp
  | some pair =>
    obtain ⟨c, v⟩ := pair
    exact ⟨fun _ => ⟨v, rfl, (lane_iff _ _ v).mp (IVC.kernel_valid _ _ _ _ _ _ found)⟩,
      fun _ => rfl⟩

end ProtogaLattice.Akita.K30.Primitive

#audit_axioms ProtogaLattice.Akita.K30.Primitive.lane_key
#audit_axioms ProtogaLattice.Akita.K30.Primitive.lane_iff
#audit_axioms ProtogaLattice.Akita.K30.Primitive.valid_iff
#audit_axioms ProtogaLattice.Akita.K30.Primitive.kernel_iff
#audit_axioms ProtogaLattice.Akita.K30.Primitive.check_iff
