import ProtogaLattice.Spec.Security.StateHash.Domains
import Mathlib.Data.Fintype.Pigeonhole

/-!
# The seed-independent collision family in the DR-018 A2 game
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash

open Circuit Protocols.IVC

attribute [local instance] fact_nonSquare_v1

set_option maxRecDepth 4000

local notation "Q" => Params.v1Modulus

def family (seed : List UInt8) (a : Application) (v : Words × Fin Q) : HashInput (a.lane seed).types :=
  ⟨fun _ => 0,0,v.1,fun _ => v.2,laneInitAcc⟩

theorem family_injective (seed : List UInt8) (a : Application) : Function.Injective (family seed a) := by
  intro x y h
  exact Prod.ext (congrArg HashInput.z0 h) (congrArg (fun v => v.current (0 : Fin 4)) h)

theorem family_hash (a : Application) (seed : List UInt8) (v : Words × Fin Q) :
    (a.lane seed).scheme.hash (family seed a v) = (a.lane []).scheme.hash (family [] a v) := by
  rfl

theorem family_collision (a : Application) : ∃ v w : Words × Fin Q, v ≠ w ∧
    ∀ seed, (a.lane seed).scheme.hash (family seed a v) = (a.lane seed).scheme.hash (family seed a w) := by
  have size : Fintype.card Words < Fintype.card (Words × Fin Q) := by
    rw [Fintype.card_prod,Fintype.card_fin]
    exact lt_mul_of_one_lt_right Fintype.card_pos (by decide)
  obtain ⟨v,w,ne,h⟩ := Fintype.exists_ne_map_eq_of_card_lt
    (fun x : Words × Fin Q => ((a.lane []).scheme.hash (family [] a x) : Words)) size
  exact ⟨v,w,ne,fun seed => (family_hash a seed v).trans (h.trans (family_hash a seed w).symm)⟩

theorem family_header (seed : List UInt8) (a : Application) (v w : Words × Fin Q) :
    (pack ⟨a,family seed a v,family seed a w⟩).1 = (a,0,0) := by
  change (a,0/Q,0/Q) = _
  rw [Nat.zero_div]

def evidenceWidth (header : Encoding Header) (a : Application) :=
  2 * (header.encode (a,0,0)).length + 1 + 31856 * 8

theorem family_length (header : Encoding Header) (a : Application) (v w : Words × Fin Q) :
    (encode header ⟨a,family [] a v,family [] a w⟩).length = evidenceWidth header a := by
  unfold evidenceWidth
  rw [encode,FramedMSIS.frame_length,family_header,seedBits_length,payload_size]

/-- For any fixed application and header codec, one evidence string meets the A2 event for
every setup seed. This existential statement does not compute a colliding pair. -/
theorem common_evidence (base : Wire) (header : Encoding Header) (a : Application) :
    ∃ bs, bs.length = evidenceWidth header a ∧
      ∀ seed, collisionWins (wire base header) seed bs := by
  obtain ⟨v,w,diff,same⟩ := family_collision a
  refine ⟨encode header ⟨a,family [] a v,family [] a w⟩,family_length header a v w,fun seed => ?_⟩
  refine ⟨a,family seed a v,family seed a w,?_,(show 0 < Q by decide),(show 0 < Q by decide),fun h => diff (family_injective seed a h),same seed⟩
  apply (canonical seed header _ _).mpr
  rfl

theorem chance_of_constant_win {event : List UInt8 → List Bool → Prop} {bs : List Bool} (h : ∀ seed, event seed bs) :
    evidenceChance (bits:=fun _ => 0) 32 (fun _ _ => bs) event = 1 := by
  classical
  have each (z : Fin 32 → UInt8) : (Finset.univ.filter fun _ : Fin 0 → Bool => event (List.ofFn z) bs) = Finset.univ := Finset.filter_true_of_mem fun _ _ => h _
  simp only [evidenceChance,each,Finset.card_univ,Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,
    pow_zero,Nat.cast_one,div_one,Finset.sum_const,nsmul_eq_mul,mul_one]
  exact div_self (by positivity)

theorem chance_of_common {wire : Wire} {bs : List Bool} (h : ∀ seed, collisionWins wire seed bs) :
    evidenceChance (bits:=fun _ => 0) 32 (fun _ _ => bs) (collisionWins wire) = 1 :=
  chance_of_constant_win h

theorem necessary_budget (base : Wire) (header : Encoding Header) (a : Application) (p : MachineProfile) (δ : ℚ)
    (constants : ∀ bs : List Bool, bs.length = evidenceWidth header a →
      p.Admits (fun _ => 0) (fun _ _ => bs))
    (bound : BoundedSuccess (collisionWins (wire base header)) p δ) : 1 ≤ δ := by
  obtain ⟨bs,width,h⟩ := common_evidence base header a
  exact (chance_of_common h).symm.le.trans (bound _ _ (constants bs width))

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.FramedStateHash
