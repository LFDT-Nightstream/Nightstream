import ProtogaLattice.Implementation.FPrime.TwoSlot.RLayout
import ProtogaLattice.Proofs.FPrime.TwoSlot.RStepGadgets
import ProtogaLattice.Proofs.Accumulation.Hash.Compiled.OnSystem
import ProtogaLattice.Proofs.IVC.Scheme.TwoSlotRBridge

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
open ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
open ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Protocols.HashAccumulation.CompiledStep
open ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
open Poseidon2 (zAt)

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

/-! ## A side state's values -/

theorem flagElem_true : Duplex.flagElem (q := Q) true = 1 :=
  Fin.ext (by rw [Duplex.flagElem, Fin.val_ofNat, val_one_Q]; rfl)

theorem flagElem_false : Duplex.flagElem (q := Q) false = 0 :=
  rfl

/-- The side state's 26 elements in the state hash's order. -/
def rElems (e : RState Q) : List (Fin Q) :=
  List.ofFn e.pend.light ++ List.ofFn e.pend.refresh ++ VariantR.haccElems e.hacc.light ++
    VariantR.haccElems e.hacc.refresh ++ List.ofFn e.exp.light ++ List.ofFn e.exp.refresh

theorem haccElems_haccVal {v : Fin 13 → Fin Q} (h : SideWf v) :
    VariantR.haccElems (haccVal v) = sideFlag v :: List.ofFn (sideHacc v) := by
  unfold haccVal
  by_cases h0 : sideFlag v = 0
  · have hz : sideHacc v = fun _ => 0 := funext fun j =>
      (h.2 j).resolve_left fun h1 => one_ne_zero_Q (h1.symm.trans h0)
    rw [ite_eq_left h0, hz, h0]
    rfl
  · rw [ite_eq_right h0, h.1.resolve_left h0]
    show Duplex.flagElem true :: _ = _
    rw [flagElem_true]

theorem sideElems_eq {L R : Fin 13 → Fin Q} (hL : SideWf L) (hR : SideWf R) :
    sideElems L R = rElems (sideState L R) := by
  unfold sideElems rElems sideState
  rw [haccElems_haccVal hL, haccElems_haccVal hR]

theorem side_pick {p : Fin Q} (hp : p = 0 ∨ p = 1) {L R sel : Fin 13 → Fin Q}
    (hsel : ∀ j, sel j = L j + p * (R j - L j)) : sel = (⟨L, R⟩ : Slots _).get (kindOf p) := by
  funext j
  rcases hp with rfl | rfl
  · rw [hsel, kindOf_zero, zero_mul, add_zero]
    rfl
  · rw [hsel, kindOf_one, one_mul, add_sub_cancel]
    rfl

theorem side_out {p : Fin Q} (hp : p = 0 ∨ p = 1) {L R mv oL oR : Fin 13 → Fin Q}
    (hoL : ∀ j, oL j = mv j + p * (L j - mv j)) (hoR : ∀ j, oR j = R j + p * (mv j - R j)) :
    (⟨oL, oR⟩ : Slots _) = (⟨L, R⟩ : Slots _).replace (kindOf p) mv := by
  rcases hp with rfl | rfl
  · rw [kindOf_zero, show oL = mv from funext fun j => by rw [hoL, zero_mul, add_zero],
      show oR = R from funext fun j => by rw [hoR, zero_mul, add_zero]]
    rfl
  · rw [kindOf_one, show oL = L from funext fun j => by rw [hoL, one_mul, add_sub_cancel],
      show oR = mv from funext fun j => by rw [hoR, one_mul, add_sub_cancel]]
    rfl

theorem sideState_replace (L R mv : Fin 13 → Fin Q) (k : CircuitKind) :
    sideState ((⟨L, R⟩ : Slots _).replace k mv).light ((⟨L, R⟩ : Slots _).replace k mv).refresh =
      ⟨(sideState L R).pend.replace k (sidePend mv), (sideState L R).hacc.replace k (haccVal mv),
        (sideState L R).exp.replace k (sideExp mv)⟩ := by
  cases k <;> rfl

theorem sideState_get (L R : Fin 13 → Fin Q) (k : CircuitKind) :
    (sideState L R).pend.get k = sidePend ((⟨L, R⟩ : Slots _).get k) ∧
      (sideState L R).hacc.get k = haccVal ((⟨L, R⟩ : Slots _).get k) ∧
      (sideState L R).exp.get k = sideExp ((⟨L, R⟩ : Slots _).get k) := by
  cases k <;> exact ⟨rfl, rfl, rfl⟩

theorem sideWf_get {L R : Fin 13 → Fin Q} (hL : SideWf L) (hR : SideWf R) (k : CircuitKind) :
    SideWf ((⟨L, R⟩ : Slots _).get k) := by
  cases k <;> assumption

theorem sideWf_replace {L R mv : Fin 13 → Fin Q} (hL : SideWf L) (hR : SideWf R)
    (hm : SideWf mv) (k : CircuitKind) :
    SideWf ((⟨L, R⟩ : Slots _).replace k mv).light ∧
      SideWf ((⟨L, R⟩ : Slots _).replace k mv).refresh := by
  cases k <;> [exact ⟨hm, hR⟩; exact ⟨hL, hm⟩]

theorem replace_get_self {α : Type} (s : Slots α) (k : CircuitKind) : s.replace k (s.get k) = s := by
  cases k <;> rfl

theorem sideWf_init (T : RConsts) (k : CircuitKind) : SideWf (sideInit T k) :=
  ⟨Or.inl (sideFlag_sideOf _ _ _ _), fun j =>
    Or.inr (congrFun (sideHacc_sideOf T.pnone 0 (fun _ => 0) (T.enone.get k)) j)⟩

theorem sideState_init (T : RConsts) :
    sideState (sideInit T .light) (sideInit T .refresh) =
      ⟨⟨T.pnone, T.pnone⟩, ⟨none, none⟩, ⟨T.enone.light, T.enone.refresh⟩⟩ := by
  unfold sideState sideInit haccVal
  rw [sidePend_sideOf, sidePend_sideOf, sideExp_sideOf, sideExp_sideOf, sideFlag_sideOf,
    sideFlag_sideOf, ite_eq_left rfl]
  rfl

end ProtogaLattice.Exec.Circuit.TwoSlotStep
