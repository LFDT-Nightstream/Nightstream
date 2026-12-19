import W24WorkLaw

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.W24Link.Work.Law

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Checkpoint (expect_pair)
open scoped BigOperators

open Replayer
noncomputable section

abbrev Stage := Fin 493

def stage (i : Stage) := 75 + i.val

theorem stage_injective : Function.Injective stage := by
  intro i j h
  exact Fin.ext (Nat.add_left_cancel h)

theorem covered (k : ℕ) (lo : 75 ≤ k) (hi : k < 568) : ∃ i, stage i = k :=
  ⟨⟨k - 75, by omega⟩, Nat.add_sub_of_le lo⟩

theorem index_injective : Function.Injective (fun i => index (stage i)) := by
  have nd : indices.Nodup := by
    unfold indices
    apply List.Nodup.sublist (List.filter_sublist.map Prod.snd)
    rw [List.zipIdx_map_snd]
    exact List.nodup_range' _
  have len : indices.length = 493 := by decide +kernel
  intro i j h
  have hi : i.val < indices.length := len.symm ▸ i.isLt
  have hj : j.val < indices.length := len.symm ▸ j.isLt
  simp only [index, stage, Nat.add_sub_cancel_left, List.getD_eq_getElem _ _ hi,
    List.getD_eq_getElem _ _ hj] at h
  exact Fin.ext (congrArg Fin.val ((nd.get_inj_iff (i := ⟨_, hi⟩) (j := ⟨_, hj⟩)).mp h))

theorem bits_le (i : Stage) : bits (stage i) ≤ 64 := by
  have word : ∀ b ∈ tierWork.flatten, b ≤ 64 := by decide +kernel
  have len : tierWork.flatten.length = 493 := by decide +kernel
  have hi : i.val < tierWork.flatten.length := len.symm ▸ i.isLt
  simp only [bits, stage, Nat.add_sub_cancel_left, List.getD_eq_getElem _ _ hi]
  exact word _ (List.getElem_mem hi)

abbrev Words := Stage → Bytes 8
abbrev Remainders (E : Type) := (i : Stage) → Residual E (bits (stage i))
abbrev High := (i : Stage) → Fin (2 ^ (64 - bits (stage i)))

variable {E : Type} [Fintype E]

def decodeAll (u : Words) (r : Remainders E) (i : Stage) : CodeSlot E :=
  decode (bits_le i) (u i) (r i)

private def zip {I : Type} (A B : I → Type) :
    ((i : I) → A i) × ((i : I) → B i) ≃ ((i : I) → A i × B i) where
  toFun x i := (x.1 i, x.2 i)
  invFun y := (fun i => (y i).1, fun i => (y i).2)
  left_inv _ := rfl
  right_inv _ := rfl

def allEquiv (E : Type) [Fintype E] :
    Words × Remainders E ≃ High × (Stage → CodeSlot E) :=
  (zip _ _).trans ((Equiv.piCongrRight fun i => stageEquiv E (bits_le i)).trans (zip _ _).symm)

theorem allEquiv_snd (u : Words) (r : Remainders E) :
    (allEquiv E (u, r)).2 = decodeAll u r :=
  funext fun i => stageEquiv_snd (bits_le i) (u i) (r i)

/-- The product measure samples fresh bytes and residuals at each distinct work operation.
This law does not specify the distribution of a deployed transcript. -/
theorem uniformAll (f : (Stage → CodeSlot E) → ℝ) :
    (𝔼 u, 𝔼 r, f (decodeAll u r)) = 𝔼 z, f z := by
  rw [← expect_pair (fun x : Words × Remainders E => f (decodeAll x.1 x.2)),
    Fintype.expect_equiv (allEquiv E) _ (fun y => f y.2)
      (fun x => congrArg f (allEquiv_snd x.1 x.2).symm), expect_pair]
  simp

theorem match_of_squeezes {Wire : Type} {read : Reader Wire} {p : Path E Wire}
    {pub : Public} {proof : ByteArray} {messages : Array Message}
    (u : Words) (r : Remainders E)
    (response : ∀ j : Fin 6, read.nonce (p.wire (start j.castSucc)) =
      nonce messages (state pub proof messages (index (start j.castSucc) - 1)))
    (squeezes : ∀ i,
      let s := state pub proof messages (index (stage i))
      ((s.sponge.absorb (le64 (nonce messages s))).squeeze 8).1 = Bytes.array (u i))
    (slots : ∀ i reply, p.reply (stage i) = some reply → reply none = decodeAll u r i) :
    Match read p pub proof messages := by
  refine ⟨response, ?_⟩
  intro k lo hi reply answered
  obtain ⟨i, rfl⟩ := covered k lo hi
  rw [slots i reply answered, decodeAll, bucket_decode, word, squeezes i]

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.stage_injective
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.covered
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.index_injective
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.bits_le
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.allEquiv_snd
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.uniformAll
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.Work.Law.match_of_squeezes

end
end ProtogaLattice.Akita.Fresh24.W24Link.Work.Law
