import ProtogaLattice.Proofs.Compression.Batch.Link
import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-! # The existing prover writes every boundary coordinate checked by the batch -/

namespace ProtogaLattice.RoK.Batch

open Math Protocols Protocols.IVC Exec Exec.IVC Exec.Circuit

attribute [local instance high] neZero_64
local notation "Q" => Params.v1Modulus
set_option maxRecDepth 4096

variable {r κ l e p t : ℕ} [Fact (NonSquare Q r)]
  (X : LaneIVC Q r 64 64 κ 6 l e 4 p t) (h8 : 4 + 4 < 2^e)

local notation "Y" => laneFprimeIVC X h8 6 v1_hk
local notation "Z" => laneFprimeShape X h8
local notation "L" => laneFprimeLayout X h8 6 v1_hk

theorem writes_slot (sponge : X.sponge = Duplex.v1) (bits : 6+l < 2^32) (low : p < 2^32)
    (positive : 1 ≤ t) (cap : X.L = 2^6)
    (inp : Input (Y).types) (out : Output (Y).types)
    (tr : (Y).scheme.Transition inp out) (lt : inp.iteration < Q)
    (c : ℕ) (hc : c < (laneInSlot Z).width) :
    laneStepFill X h8 6 v1_hk inp out c =
      (laneInSlot Z).coord (laneInputVals Z inp out.zNext ((Z).stateHash inp.prior) out.x) c := by
  have shape := (LaneIVC.transition_linkedCCS X _ [] 4 _ h8 h8 inp out).mp tr
  obtain ⟨read,znext,hin,hout⟩ := laneInputForms_eval Z inp out.zNext _ _ _
    (fun _ _ => rfl) lt
  have dep := laneInputForms_depends Z
  obtain ⟨agree,_⟩ := laneFPrimeFC_complete Z fprime_hN 6 v1_hk sponge bits low positive cap
    dep _ out inp.witness (by rw [read]; exact shape) znext (by rw [hin,read]) hout
  have same : laneStepFill X h8 6 v1_hk inp out c = laneFprimeFill X h8 6 v1_hk inp out c :=
    ite_eq_left (lt_of_lt_of_le hc (laneInSlot_le_end X h8 6 v1_hk))
  exact same.trans (agree c (Or.inl hc))

theorem encoded_private (room : 1+4+4+laneFprimeEnd X h8 6 v1_hk + X.app.k ≤ 2^e)
    (E : Env Q) (z : Fin (2^e) → Fin Q) (put : z = ccsOf E)
    (one : ∀ j : Fin (2^e), j.val = 0 → z j = 1) (fits : (Y).LaneEncodes z)
    (c : ℕ) (hc : c < (laneInSlot Z).width) :
    circuitEnv ((Y).lay.decodeLaneC ((Y).lay.encodeLaneC z)) c = E c := by
  have hle := laneInSlot_le_end X h8 6 v1_hk
  have lt : c + (1+4+4) < 2^e := by omega
  let i : Fin (2^e) := ⟨_,lt⟩
  have priv : (Y).dk.cs.isPub i = false := by
    change decide (0 < c+(1+4+4) ∧ c+(1+4+4) ≤ 4+4) = false
    simp
  have h := congrFun ((Y).pubZC_encodeLaneC z one fits) i
  simp only [pubZC,priv,Bool.false_eq_true,↓reduceIte] at h
  rw [circuitEnv,Poseidon2.zAt,dite_eq_left lt]
  refine h.trans ?_
  rw [put]
  exact (show ccsOf (ℓ₁ := e) E i = E c by
    simpa only [Poseidon2.zAt,dite_eq_left lt] using zAt_ccsOf_shift (ℓ₁ := e) E lt)

theorem writes_link (sponge : X.sponge = Duplex.v1) (bits : 6+l < 2^32) (low : p < 2^32)
    (positive : 1 ≤ t) (cap : X.L = 2^6)
    (room : 1+4+4+laneFprimeEnd X h8 6 v1_hk + X.app.k ≤ 2^e)
    (complete : (Y).FPrimeComplete L) (H : Trace (Y).types) (i : Fin 64) (w : (Y).types.Witness)
    (tr : (Y).scheme.Transition (H.input (Y).scheme i w) (H.output (Y).scheme i)) :
    let z := (L).write (H.input (Y).scheme i w) (H.output (Y).scheme i)
    ∀ c, linkEq X h8 H i (fun j => RqC.toRq ((Y).lay.encodeLaneC z j)) c = 0 := by
  intro z c
  let inp := H.input (Y).scheme i w
  let out := H.output (Y).scheme i
  have lt : inp.iteration + 1 < Q := lt_of_le_of_lt i.isLt (by decide : 64 < Q)
  obtain ⟨one,_,_,_,_,fits⟩ := complete inp out tr lt
  have h := encoded_private X h8 room (laneStepFill X h8 6 v1_hk inp out) z rfl one fits c c.isLt
  simp only [linkEq,column,RqC.ofRq_toRq]
  exact sub_eq_zero.mpr (congrArg toZ
    (h.trans (writes_slot X h8 sponge bits low positive cap inp out tr
      (lt_trans (Nat.lt_succ_self _) lt) c c.isLt)))

end ProtogaLattice.RoK.Batch
