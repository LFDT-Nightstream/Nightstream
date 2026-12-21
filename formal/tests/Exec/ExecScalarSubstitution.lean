import ProtogaLattice.Proofs.Compression.Fresh.Direct.ScalarSubstitution
import tests.Meta.AxiomAudit

/-! # Substituting online fresh and scalar provers on the kind-17 transcript -/

namespace ProtogaLattice.Tests.ExecScalarSubstitution

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument
open Compression.Lib DirectFile DirectFresh
attribute [local instance] Circuit.fact_nonSquare_v1

/-- A quadratic kernel that agrees with the product polynomial at each prefix produces the
same wire, challenges, final value and sponge as the incremental table driver. -/
def ScalarKernel : Prop :=
  ∀ n (T : Fin 2 → ℕ → E) (s : Sponge) (v : E),
    Scalar.driveBy (Scalar.table n T) s v = Scalar.drive n (TableRounds.columns n T) s v ∧
      ∀ kernel : Scalar.Kernel n, Scalar.Correct kernel →
        Scalar.driveBy (kernel T) s v = Scalar.drive n (TableRounds.columns n T) s v

theorem scalarKernel : ScalarKernel := fun n T s v =>
  ⟨Scalar.driveBy_correct _ (Scalar.table_correct n) T s v,
    fun kernel ok => Scalar.driveBy_correct kernel ok T s v⟩

/-- Replacing both provers preserves the entire file. Under the usual size assumptions it
round-trips through the reader, and clearing the rows gives the fresh and scalar equations. -/
def FileSubstitution : Prop :=
  ∀ {budget bytes : ℕ} {valid : Bytes → Bool} (r : Joint.Registered budget) (W : ℕ → ZMod Params.v1Modulus)
    (f : File r.k (r.fileProfile bytes) valid) (fits : r.profile.wVars < Params.v1Modulus)
    (fresh : ∀ g, Fresh.Online (r.split.n g)) (kernel : Scalar.Kernel r.profile.wVars),
    (∀ g α γ β i past, (fresh g α γ β i past).get =
      r.send (fun j => r.columns j W) g α γ β (List.ofFn past)) →
    Scalar.Correct kernel →
    let sender := fun g => Fresh.fromPrefix (fresh g)
    let sent := r.fileWith W f fits sender kernel
    sent = r.withScalar W f fits ∧
    (0 < r.k → f.witnessCommitment.val.1.val = bytes →
      read (r.fileProfile bytes) valid r.batch.registry.statements
        (header ++ (codec r.k (r.fileProfile bytes) valid).encode sent) = some sent) ∧
    (Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars →
      ∃ d out, DirectFile.replay r.batch.key (fun i => (r.circuits.lane i).ppElems)
          r.batch.registry.statements sent = some d ∧
        d.fresh = List.ofFn (r.record out) ∧
        (∀ g, (out g).2.2.2.2 = terminal (r.batches g) (out g) sent.named) ∧
        d.rho = List.ofFn (r.scalarWith W f sender kernel).point ∧
        sent.witnessValue = mle d.rho (RegisteredLanes.embedTable W) ∧
        d.mainValue = sent.witnessValue *
          mle d.rho (combinedG (scalarWeights r.batches r.split.group r.weights out) d.omega d.mu))

theorem fileSubstitution : FileSubstitution := by
  intro budget bytes valid r W f fits fresh kernel same ok sender sent
  have agree (g) := Fresh.fromPrefix_agrees (fresh g) (r.send (fun j => r.columns j W) g) (same g)
  have eq : sent = r.withScalar W f fits := r.fileWith_eq W f fits sender kernel agree ok
  refine ⟨eq,?_,r.replay_fileWith W f fits sender kernel agree ok⟩
  rw [eq]
  exact r.read_scalar W f fits

/-- For any registered kind-17 input the two agreement obligations are
simultaneously inhabited and yield equality to the original file. -/
def JointReplacements : Prop :=
  ∀ {budget bytes : ℕ} {valid : Bytes → Bool} (r : Joint.Registered budget) (W : ℕ → ZMod Params.v1Modulus)
    (f : File r.k (r.fileProfile bytes) valid) (fits : r.profile.wVars < Params.v1Modulus),
    ∃ (fresh : ∀ g, Fresh.Online (r.split.n g)) (kernel : Scalar.Kernel r.profile.wVars),
      (∀ g α γ β i past, (fresh g α γ β i past).get =
        r.send (fun j => r.columns j W) g α γ β (List.ofFn past)) ∧
      Scalar.Correct kernel ∧
      r.fileWith W f fits (fun g => Fresh.fromPrefix (fresh g)) kernel = r.withScalar W f fits

theorem jointReplacements : JointReplacements := by
  intro budget bytes valid r W f fits
  let fresh : ∀ g, Fresh.Online (r.split.n g) := fun g α γ β _ past =>
    Vector.ofFn (r.send (fun j => r.columns j W) g α γ β (List.ofFn past))
  have same : ∀ g α γ β i past, (fresh g α γ β i past).get =
      r.send (fun j => r.columns j W) g α γ β (List.ofFn past) := by
    intro g α γ β i past
    funext j
    exact Vector.getElem_ofFn j.isLt
  exact ⟨fresh, Scalar.table _, same, Scalar.table_correct _,
    (fileSubstitution r W f fits fresh (Scalar.table _) same (Scalar.table_correct _)).1⟩

private def sample (j : Fin 2) (i : ℕ) : E :=
  ⟨Fin.ofNat _ (i + 2*j.val + 1), Fin.ofNat _ (i*i + j.val + 2)⟩

private def matchesDriver (n : ℕ) : Bool :=
  let s := Duplex.init (q := Params.v1Modulus) (2,3)
  let claim := cubeSum n (fun i => sample 0 i * sample 1 i)
  let a := Scalar.driveBy (Scalar.table n sample) s claim
  let b := Scalar.drive n (TableRounds.columns n sample) s claim
  (List.ofFn a.wire).map List.ofFn == (List.ofFn b.wire).map List.ofFn &&
    List.ofFn a.point == List.ofFn b.point && a.value == b.value &&
    a.value == mle (List.ofFn a.point) (sample 0) * mle (List.ofFn a.point) (sample 1)

#guard matchesDriver 0
#guard matchesDriver 3

end ProtogaLattice.Tests.ExecScalarSubstitution

#audit_axioms ProtogaLattice.Tests.ExecScalarSubstitution.scalarKernel
#audit_axioms ProtogaLattice.Tests.ExecScalarSubstitution.fileSubstitution
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.table_correct
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.driveBy_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.driveBy_correct
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.runBy_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.fromPrefix_agrees
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.produce_congr
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.batches_congr
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.fileWith_eq_fileBy
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.fileBy_congr
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.fileWith_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.replay_fileWith
#audit_axioms ProtogaLattice.Tests.ExecScalarSubstitution.jointReplacements
