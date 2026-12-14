import W22StageClaims

/-! # W22 opening keys from replay setup coefficients -/

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 800000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open NightstreamFPrime.Spec.Compression.Akita.Setup (Instance view shared)
open Replayer

noncomputable section

def FoldMatch (s : Supply) (pub : Public) (level : Fin 6) : Prop :=
  ∀ i : Fin (2 ^ 24), i.val < (fold22 level).setupCount →
    (Poly.get (foldSetup pub level) i.val).toZq = s i

namespace FoldMatch

variable {s : Supply} {pub : Public} {level : Fin 6} (h : FoldMatch s pub level)

local notation "a" => flatOf (foldSetup pub level)
local notation "ncoeff" => Fold.setupCount (fold22 level)

include h

private theorem view_eq (I : Instance) (fits : I.size ≤ ncoeff) : view I a = view I s := by
  have cap : ncoeff ≤ 2 ^ 24 := by fin_cases level <;> decide
  ext r c
  refine ext_coeff fun l small => ?_
  have lt := (I.index_lt r c small).trans_le fits
  rw [view_flatOf, Poly.coeff_toRq _ small, viewEntry, Poly.ring, Poly.get_ofFn _ small,
    view, Matrix.of_apply, coeff_ofCoeffs _ small, dite_eq_left (lt.trans_le cap)]
  exact h ⟨_, lt.trans_le cap⟩ lt

private theorem shared_eq (d n width : ℕ) [NeZero d] {cols : Type} (code : cols → Fin width)
    (fits : n * width * d ≤ ncoeff) :
    shared a d n width code = shared s d n width code := by
  unfold shared
  rw [h.view_eq ⟨d, n, width, false, 0⟩ fits]

private theorem path_eq (chain : Option ChainShape) (fits : ∀ I ∈ pathInstances chain, I.size ≤ ncoeff) :
    PathKey.ofSetup a chain = PathKey.ofSetup s chain := by
  cases chain with
  | none => rfl
  | some c =>
    simp only [pathInstances, List.forall_mem_cons] at fits
    simp only [PathKey.ofSetup, h.view_eq _ fits.1, h.view_eq _ fits.2.1]
    rfl

private theorem key_eq (T : Shape) (fits : ∀ I ∈ T.instances false 0, I.size ≤ ncoeff) :
    Key.ofSetup a T = Key.ofSetup s T := by
  simp only [Shape.instances, List.forall_mem_cons] at fits
  unfold Key.ofSetup
  rw [h.shared_eq T.innerDegree T.innerRank _ T.innerSetupCode fits.1,
    h.shared_eq T.outerDegree T.outerRank _ T.outerSetupCode fits.2.1,
    h.path_eq T.chain fits.2.2]

private theorem opening_eq {T : Shape} (O : OpeningShape T) (fits : ∀ I ∈ O.instances, I.size ≤ ncoeff) :
    OpeningKey.ofSetup a O = OpeningKey.ofSetup s O := by
  simp only [OpeningShape.instances, List.forall_mem_cons] at fits
  unfold OpeningKey.ofSetup
  rw [h.shared_eq O.openDegree O.openRank _ O.openSetupCode fits.1, h.path_eq O.chain fits.2]

private theorem batch_eq {n : ℕ} (B : Batch (Fin n)) (fits : ∀ I ∈ B.openInstances, I.size ≤ ncoeff) :
    Batch.OpenKey.ofSetup a B = Batch.OpenKey.ofSetup s B := by
  simp only [Batch.openInstances, List.forall_mem_cons] at fits
  unfold Batch.OpenKey.ofSetup
  rw [h.shared_eq B.openDegree B.openRank _ B.openSetupCode fits.1, h.path_eq B.chain fits.2]

end FoldMatch

theorem keysOfSetup {s : Supply} {pub : Public} (values : ∀ j, FoldMatch s pub j) :
    Keys s pub := by
  constructor
  · funext g
    exact (values 0).key_eq (root.shape g) (by fin_cases g; decide)
  · exact (values 0).batch_eq root (by decide)
  · intro i
    exact (values i.level).key_eq i.spec.shape (by cases i <;> decide)
  · intro i
    exact (values i.level).opening_eq i.spec.opening (by cases i <;> decide)
  · intro i
    exact (values i.level).key_eq i.spec.shape (by cases i <;> decide)
  · intro i
    exact (values i.level).opening_eq i.spec.opening (by cases i <;> decide)

theorem matrixOfSetup {s : Supply} {full : Array Fq}
    (values : ∀ i : Fin (2 ^ 24), i.val < 131072 → (Poly.get full i.val).toZq = s i) :
    (NightstreamFPrime.Spec.Compression.Akita.Key.ofSetup s terminal).inner = matrixOf terminal full := by
  ext r xu
  refine ext_coeff fun k hk => ?_
  simp only [NightstreamFPrime.Spec.Compression.Akita.Key.ofSetup, Setup.shared, Matrix.submatrix_apply, id, Setup.view,
    Matrix.of_apply, coeff_ofCoeffs _ hk, matrixOf, Poly.toRq_ring_coeff _ _ hk]
  have code : (terminal.innerSetupCode xu).val = xu.1.val * terminal.sourceDigits + xu.2.val := by
    change xu.2.val + terminal.sourceDigits * xu.1.val = _
    rw [Nat.add_comm, Nat.mul_comm]
  rw [code]
  let i := (r.val * (terminal.blockLength * terminal.sourceDigits) +
    (xu.1.val * terminal.sourceDigits + xu.2.val)) * terminal.innerDegree + k
  have small : i < 131072 := by
    have hr : r.val < 8 := r.isLt
    have hx : xu.1.val < 256 := xu.1.isLt
    have hu : xu.2.val < 1 := xu.2.isLt
    change k < 64 at hk
    change (r.val * (256 * 1) + (xu.1.val * 1 + xu.2.val)) * 64 + k < 131072
    omega
  have inside : i < 2 ^ 24 := small.trans (by decide)
  change (if h : i < 2 ^ 24 then s ⟨i, h⟩ else 0) = (Poly.get full i).toZq
  rw [dite_eq_left inside]
  exact (values _ small).symm


end
end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.keysOfSetup
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.matrixOfSetup
