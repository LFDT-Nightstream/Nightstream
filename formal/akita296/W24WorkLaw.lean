import W24ReplayWorkTable
import NightstreamFPrime.Spec.Compression.Akita.Replay.SamplerFair
import NightstreamFPrime.Spec.Checkpoint.Retry

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Work.Law

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open scoped BigOperators

variable {g : ℕ} {E : Type}

def low (g : ℕ) (u : Bytes 8) : Fin (2 ^ g) :=
  ⟨(Replay.Wire.word (Bytes.array u) 0).toNat % 2 ^ g, Nat.mod_lt _ (Nat.two_pow_pos g)⟩

def decodeRank (g width : ℕ) (u : Bytes 8) (r : Fin width) : Fin (2 ^ g * width) :=
  finProdFinEquiv (low g u, r)

def splitBytes (h : g ≤ 64) : Bytes 8 ≃ Fin (2 ^ (64 - g)) × Fin (2 ^ g) :=
  finFunctionFinEquiv.trans ((finCongr (by rw [← Nat.pow_add, Nat.sub_add_cancel h]; decide)).trans
    finProdFinEquiv.symm)

theorem splitBytes_low (h : g ≤ 64) (u : Bytes 8) : (splitBytes h u).2 = low g u := by
  apply Fin.ext
  change Bytes.value u % 2 ^ g = (Replay.Wire.word (Bytes.array u) 0).toNat % 2 ^ g
  rw [Bytes.word_array, pow_zero, Nat.div_one, Nat.mod_eq_of_lt (Bytes.value_lt u)]

abbrev Residual (E : Type) (g : ℕ) := E × Fin (2 ^ (131 - g)) × Fill filtered64 × Fill filtered128

def splitPhysical (E : Type) (h : g ≤ 64) : CodeSlot E ≃ Fin (2 ^ g) × Residual E g :=
  let e := splitWord (by omega : g ≤ 131)
  { toFun := fun x => ((e x.2.1).2, x.1, (e x.2.1).1, x.2.2)
    invFun := fun x => (x.2.1, e.symm (x.2.2.1, x.1), x.2.2.2)
    left_inv := by intro x; simp
    right_inv := by intro x; simp }

def physical (h : g ≤ 64) (u : Bytes 8) (r : Residual E g) : CodeSlot E :=
  (splitPhysical E h).symm (low g u, r)

noncomputable section
variable [Fintype E]

def residualFin (E : Type) [Fintype E] (h : g ≤ 64) :
    Residual E g ≃ Fin (Fintype.card (CodeSlot E) / 2 ^ g) :=
  Fintype.equivFinOfCardEq (by
    rw [Fintype.card_congr (splitPhysical E h), Fintype.card_prod (α := Fin (2 ^ g)), Fintype.card_fin,
      Nat.mul_div_cancel_left _ (Nat.two_pow_pos _)])

def splitTyped (E : Type) [Fintype E] (h : g ≤ 64) : CodeSlot E ≃ Fin (2 ^ g) × Residual E g :=
  (splitSlot E (by omega : g ≤ 131)).trans
    (Equiv.prodCongr (Equiv.refl _) (residualFin E h).symm)

/-- Convert the executable slot layout to the classical enumeration used by `Work.bucket`. -/
def relabel (E : Type) [Fintype E] (h : g ≤ 64) : Equiv.Perm (CodeSlot E) :=
  (splitPhysical E h).trans (splitTyped E h).symm

def decode (h : g ≤ 64) (u : Bytes 8) (r : Residual E g) : CodeSlot E :=
  relabel E h (physical h u r)

theorem decode_eq (h : g ≤ 64) (u : Bytes 8) (r : Residual E g) :
    decode h u r = (splitTyped E h).symm (low g u, r) := by simp [decode, relabel, physical]

theorem rank_decode (h : g ≤ 64) (u : Bytes 8) (r : Residual E g) :
    (Fintype.equivFin (CodeSlot E) (decode h u r)).val =
      (decodeRank g _ u (residualFin E h r)).val := by
  rw [decode_eq]
  simp [splitTyped, splitSlot, decodeRank]

theorem bucket_decode (h : g ≤ 64) (u : Bytes 8) (r : Residual E g) :
    bucket g (decode h u r) = (Replay.Wire.word (Bytes.array u) 0).toNat % 2 ^ g := by
  rw [decode_eq]
  exact congrArg (fun x : Fin (2 ^ g) × Residual E g => x.1.val)
    ((splitTyped E h).apply_symm_apply (low g u, r))

theorem passes_decode (h : g ≤ 64) (u : Bytes 8) (r : Residual E g) :
    decode h u r ∈ workZeros (CodeSlot E) g ↔ worked (Bytes.array u) g = true := by
  rw [passes_iff (by omega : g ≤ 131), bucket_decode]
  simp [worked]

def stageEquiv (E : Type) [Fintype E] (h : g ≤ 64) :
    Bytes 8 × Residual E g ≃ Fin (2 ^ (64 - g)) × CodeSlot E :=
  (Equiv.prodCongr (splitBytes h) (Equiv.refl _)).trans
    ((Equiv.prodAssoc _ _ _).trans (Equiv.prodCongr (Equiv.refl _) (splitTyped E h).symm))

theorem stageEquiv_snd (h : g ≤ 64) (u : Bytes 8) (r : Residual E g) :
    (stageEquiv E h (u, r)).2 = decode h u r := by
  change (splitTyped E h).symm ((splitBytes h u).2, r) = _
  rw [splitBytes_low, decode_eq]

theorem uniform (h : g ≤ 64) (f : CodeSlot E → ℝ) :
    (𝔼 u, 𝔼 r, f (decode h u r)) = 𝔼 z, f z := by
  rw [← expect_pair (fun x : Bytes 8 × Residual E g => f (decode h x.1 x.2)),
    Fintype.expect_equiv (stageEquiv E h) _ (fun y => f y.2)
      (fun x => congrArg f (stageEquiv_snd h x.1 x.2).symm), expect_pair]
  simp

theorem uniformPhysical (h : g ≤ 64) (f : CodeSlot E → ℝ) :
    (𝔼 u, 𝔼 r, f (physical h u r)) = 𝔼 z, f z := by
  have eq := uniform h (fun x => f ((relabel E h).symm x))
  simp only [decode, Equiv.symm_apply_apply] at eq
  exact eq.trans (Fintype.expect_equiv (relabel E h).symm _ f fun _ => rfl)

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.uniformPhysical
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.splitBytes_low
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.decode_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.rank_decode
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.bucket_decode
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.passes_decode
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.stageEquiv_snd
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.uniform

end
end ProtogaLattice.Akita.Fresh24.W24Link.Work.Law
