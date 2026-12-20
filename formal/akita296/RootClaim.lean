import PglEvaluation
import OffTower
import NightstreamFPrime.Spec.Compression.Akita.Replay.RunProof
import NightstreamFPrime.Spec.Compression.Akita.Replay.Statement
import NightstreamFPrime.Spec.Compression.Akita.Replay.LinkTrace

/-! The W24 root statement for the single polynomial passed by `verify_fresh`.
Akita d50f700, `akita-types/src/opening_claims.rs::row_coefficients`, uses the coefficient
one for this claim. Point segments follow SuperNeo #296, `Replay.rootClaimIn`. -/

namespace ProtogaLattice.Akita.Fresh24

open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Memory.fieldModulus
local notation "PglField" => Fq2 Q 2

local instance : Algebra Zq PglField := inferInstanceAs (Algebra (ZMod Q) PglField)

local instance : Degree2 PglField := challengeDegreeTwo

def openingWord (v : PglField) : Replay.Ext := ⟨.ofNat v.re.val, .ofNat v.im.val⟩

theorem openingWord_into (v : PglField) : ((openingWord v).into : PglField) = v := by
  apply challengeDegreeTwo.coords.injective
  change challengeDegreeTwo.coords (challengeDegreeTwo.coords.symm _) = _
  rw [AlgEquiv.apply_symm_apply]
  change (openingWord v).toE = Fq2.toQA v
  ext <;> simp [openingWord, Replay.Ext.toE, Replay.Fq.toZq_ofNat, Fq2.toQA, Exec.toZ] <;> rfl

def openingGroup (commitment : ByteArray) (rho : List PglField) (v : PglField) : Replay.Statement :=
  ⟨commitment, (rho.map openingWord).toArray, #[openingWord v]⟩

def groupShape : Replay.RootGroup where
  vars := (Replay.Profile.ofShape (root.shape 0) (root.fold 0)).vars
  header := (Replay.Profile.ofShape (root.shape 0) (root.fold 0)).bytes
  rows := Replay.payloadCoefficients (root.shape 0)

/-- Successful statement replay validates the header and every coefficient in the original
commitment bytes, before the opening proof uses the W24 payload. -/
theorem acceptedOpeningGroup {pub : Replay.Public} {proof commitment : ByteArray}
    {rho : List PglField} {v : PglField}
    (row : pub.root = #[groupShape]) (groups : pub.groups = #[openingGroup commitment rho v])
    (accepted : Replay.verifyProof pub proof = .verdict .accept) :
    rho.length = 24 ∧ (openingGroup commitment rho v).Shaped groupShape ∧
      ∀ a ∈ Replay.commitmentRows commitment groupShape.rows,
        a.word.toNat < NightstreamFPrime.Spec.fieldModulus := by
  have checked := ((Replay.shaped_groups pub).mp
    ((Replay.verifyProof_accept_iff pub proof).mp accepted).1).2 0
  rw [row, groups] at checked
  have shape : (openingGroup commitment rho v).Shaped groupShape := checked (by simp) (by simp)
  have vars : groupShape.vars = 24 := by decide
  exact ⟨by simpa [openingGroup, vars] using shape.point, shape, shape.rows⟩

noncomputable def groupClaim (g : Replay.Statement) (openingPayload : Array Replay.Fq) :
    root.Claim PglField :=
  let p := g.point.toList.map (Replay.Ext.into (E := PglField))
  { payload := fun i => Replay.payloadOf (root.shape i).chain _ _
      (Replay.commitmentRows g.commitment (Replay.payloadCoefficients (root.shape i)))
    openPayload := Replay.payloadOf root.chain _ _ openingPayload
    point := fun i => Point.ofSegments (root.opening i) (p.drop 17) ((p.drop 10).take 7)
      (p.take 3) ((p.drop 3).take 7)
    weight := fun _ => 1
    value := (Replay.dot #[Replay.Ext.one] g.value).into }

theorem openingSingleton {pub : Replay.Public} {proof commitment : ByteArray}
    {rho : List PglField} {v : PglField} (row : pub.root = #[groupShape])
    (groups : pub.groups = #[openingGroup commitment rho v])
    (accepted : Replay.verifyProof pub proof = .verdict .accept) (payload : Array Replay.Fq) :
    Extract.FreshTower.SingletonClaim (groupClaim (openingGroup commitment rho v) payload)
      (fun i => Replay.payloadOf (root.shape i).chain _ _
        (Replay.commitmentRows commitment (Replay.payloadCoefficients (root.shape i)))) v rho := by
  have arity := (acceptedOpeningGroup row groups accepted).1
  refine ⟨rfl, rfl, ?_, fun i => ?_⟩
  · simp [groupClaim, Replay.into_dot_one, openingGroup, openingWord_into]
  · obtain rfl : i = 0 := Subsingleton.elim _ _
    refine ⟨rho.drop 17, (rho.drop 10).take 7, rho.take 3, (rho.drop 3).take 7, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp [arity]; decide
    · simp [arity]; decide
    · simp [arity]; decide
    · simp [arity]; decide
    · simp [groupClaim, openingGroup, List.map_map, Function.comp_def, openingWord_into]
    · rw [show rho.drop 17 = (rho.drop 10).drop 7 by simp, List.take_append_drop,
        show rho.drop 10 = (rho.drop 3).drop 7 by simp, List.take_append_drop, List.take_append_drop]

theorem openingGroup_scalar (commitment : ByteArray) (rho : List PglField) (v : PglField) (arity : rho.length = 24)
    (payload : Array Replay.Fq) (key : (g : Fin 1) → Key (root.shape g)) (openKey : root.OpenKey)
    {β : ∀ i, Module.Basis (Fin (root.planes i)) Zq PglField}
    {ω : root.Weak} {factorBound sourceBound : Fin 1 → ℕ}
    (opened : ω.Opens β factorBound sourceBound
      ((groupClaim (openingGroup commitment rho v) payload).statement key openKey)
      (fun g => (root.shape g).decode (ω.certified g).source)) :
    ProtogaLattice.Compression.Lib.mle rho
      (fun cell => algebraMap (ZMod Q) PglField ((root.shape 0).decode (ω.certified 0).source cell)) = v := by
  have points : ((openingGroup commitment rho v).point.toList.map (Replay.Ext.into (E := PglField))) = rho := by
    simp [openingGroup, List.map_map, Function.comp_def, openingWord_into]
  have split : rho.take 3 ++ (rho.drop 3).take 7 ++ (rho.drop 10).take 7 ++ rho.drop 17 = rho := by
    simp only [List.append_assoc]
    rw [show rho.drop 17 = (rho.drop 10).drop 7 by simp, List.take_append_drop,
      show rho.drop 10 = (rho.drop 3).drop 7 by simp, List.take_append_drop, List.take_append_drop]
  rw [← split]
  apply pglScalarEvaluation opened (rho.drop 17) ((rho.drop 10).take 7)
    (rho.take 3) ((rho.drop 3).take 7) <;> simp [arity]
  · simp only [groupClaim, points]
  · simp [groupClaim, Replay.into_dot_one, openingGroup, openingWord_into]
  · exact one_ne_zero

#audit_axioms ProtogaLattice.Akita.Fresh24.openingSingleton
#audit_axioms ProtogaLattice.Akita.Fresh24.acceptedOpeningGroup
#audit_axioms ProtogaLattice.Akita.Fresh24.openingGroup_scalar

end ProtogaLattice.Akita.Fresh24
