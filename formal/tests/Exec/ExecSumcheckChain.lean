import ProtogaLattice.Proofs.Compression.Argument.FreshRounds
import ProtogaLattice.Proofs.Compression.Fresh.Direct.ScalarRounds
import ProtogaLattice.Proofs.Compression.Verifier.AggregateRounds
import tests.Meta.AxiomAudit

/-! # Sum-check callers shared by executable prover experiments -/

namespace ProtogaLattice.Tests.ExecSumcheckChain

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.CompressedArgument
open Compression.Lib Compression.Verifier
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "q" => Params.v1Modulus

/-- The same table expression determines online, cached and decoded rounds. -/
def TableExecution : Prop :=
  ∀ (k n d : ℕ) (T : Fin k → ℕ → E) (e : TExpr E k) (draws : Fin n → E),
    let cols := TableRounds.columns n T
    let send := TExpr.prover cols e
    (∀ i past, send.toSpec i past = combRound n T (TableRounds.polynomial e) (List.ofFn past)) ∧
    TableRounds.batch e cols draws = send.msgs draws ∧
    ((TableRounds.polynomial e).totalDegree ≤ d →
      checkRounds (TableRounds.messages n d T e draws) draws (combTruth n T (TableRounds.polynomial e) []) =
        some (combTruth n T (TableRounds.polynomial e) (List.ofFn draws)))

theorem tableExecution : TableExecution := fun _ _ d T e draws =>
  ⟨TableRounds.online T e,TableRounds.batch_eq e _ draws,TableRounds.checked d T e draws⟩

/-- Kind 15 uses the actual fresh commitment and the run's public substitution. -/
def LaneFreshRounds : Prop :=
  ∀ {e k : ℕ} (h8 : 4+4 < 2^e) (seed : List UInt8) (B : Fin k → Circuit.Block q 4)
    (spans : Fin k → List Span) (runs : Runs (v1Runs h8 seed B spans)) (c : Fin k)
    (w : Fin (2^19) → RqC q 64) (d : FreshDraws),
    let X := v1Runs h8 seed B spans
    let C := fun i => ((runs c).fresh.1 i).toRq
    FreshOK (X c) (runs c).fresh w →
    ∃ value, checkRounds (laneFresh h8 seed B spans runs c w d) d.rho 0 = some value ∧
      Compress.Lane.FreshCheck (X c).b (X c).dk.cs.toSpec (X c).dk.cs.pubSet ((X c).dk.cs.pubVals (runs c).fresh.2)
        C d.alpha d.gamma d.rho value
        (Compress.Lane.honestValues (layOf X c) (privOf X c) C d.rho 1 fun j => (w j).toRq)

theorem laneFreshRounds : LaneFreshRounds := @laneFresh_checked

/-- The cubic main and quadratic key checks accept the same argument. -/
def AggregateRounds : Prop :=
  ∀ {κ ℓ₀ ℓ₁ ℓz s n : ℕ} (B : MainLane.Batch κ ℓ₀ ℓ₁ ℓz s n)
    (τ : Fin B.params.lookups → Base) (ch : Challenges B.params)
    {k : ℕ} {steps : Fin k → ℕ} {valid : Bytes → Bool} (a : Argument steps valid)
    (four : B.params.lookups = 4) (fits : B.params.witnessVars < q) (draws : Fin B.params.witnessVars → E)
    (width : B.params.laneVars + B.params.keyBlockVars < q)
    (zeta : Fin (B.params.laneVars + B.params.keyBlockVars) → E),
    MainLane.Packed B.layout (ℓ₀ + ℓ₁) B.bound B.table →
    (∀ d, B.table d = true → (Math.negaNorm q (2 ^ ℓ₀)).vecNorm (B.witness d) ≤ B.bound d) →
    (∀ d, B.table d = true → 2 * B.bound d < q) →
    let out := B.reference τ ch a four fits draws width zeta
    (∀ d, B.table d = true → ∀ j, ∀ v < 2 * B.bound d + 1, τ j ≠ tableValue (B.bound d) v) →
     κ ≤ 2 ^ B.rowVars → (∀ i < B.rowVars, 1 + ch.omega ^ 2 ^ i ≠ 0) → ℓ₁ ≤ B.layout.keyBlockVars →
     ∀ (zeros : ℕ) (col : Fin 2 → E),
       let path : AggregateDraws out B.params := ⟨τ,ch,draws,col,zeta⟩
       ∃ main key, CheckedAggregate out path (B.verifier 2 zeros) four B.statement main key

theorem aggregateRounds : AggregateRounds := by
  intro κ ℓ₀ ℓ₁ ℓz s n B τ ch k steps valid a four fits draws width zeta packed norm small
  exact B.aggregate τ ch a four fits draws width zeta packed norm small

open DirectFresh in
/-- Registered batches use only the previous challenges and send seven coefficients. -/
def DirectRounds : Prop :=
  ∀ {budget : ℕ} (r : Joint.Registered budget) (W : ℕ → ZMod q) (g : Fin r.groups)
    (α : Fin (r.split.n g) → E) (γ β : E),
    let T := r.columns g W
    let B := r.batches g
    let prover := Reference.prover (r.laneFlags g) T α γ β
    (∀ i past, prover.toSpec i past = B.rounds T α γ β (List.ofFn past)) ∧
    ∀ (point : List E) (short : point.length < r.split.n g),
      let claim := B.truth T α γ β point
      let msg := r.send (fun i => r.columns i W) g α γ β point
      let full := DirectFile.restore msg (α ⟨point.length,short⟩) claim
      DirectFile.evaluate full 0 + DirectFile.evaluate full 1 = claim ∧
        ∀ c, DirectFile.evaluate full c = B.truth T α γ β (point ++ [c])

theorem directRounds : DirectRounds := by
  intro budget r W g α γ β
  exact ⟨r.prover_toSpec g W α γ β,r.restore_tail g W α γ β⟩

open DirectFresh in
/-- For cleared rows, replay from the registered key recovers every generated batch
and satisfies each fresh terminal equation. The wire and public inputs match the
producer and registration, and the file round-trips at the prescribed lengths. -/
def FreshTranscript : Prop :=
  ∀ {budget bytes : ℕ} {valid : Bytes → Bool} (r : Joint.Registered budget)
    (W : ℕ → ZMod Params.v1Modulus) (f : DirectFile.File r.k (r.fileProfile bytes) valid),
    let sent := r.withFresh W f
    ((∀ i (j : Fin 4), (r.header i).state (Fin.castAdd 4 j) = sent.input i j) ∧
      List.ofFn sent.fresh = (r.generated W f).wire ∧
      sent.named = r.namedAt W (r.generated W f).batches) ∧
    (0 < r.k → f.main.1.val = r.profile.wVars → f.witnessCommitment.val.1.val = bytes →
      DirectFile.read (r.fileProfile bytes) valid r.batch.registry.statements
        (DirectFile.header ++ (DirectFile.codec r.k (r.fileProfile bytes) valid).encode sent) = some sent) ∧
    (Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars →
      ∃ d out, DirectFile.replay r.batch.key (fun i => (r.circuits.lane i).ppElems)
          r.batch.registry.statements sent = some d ∧
        d.fresh = (r.generated W f).batches ∧ d.fresh = List.ofFn (r.record out) ∧
        ∀ g, (out g).2.2.2.2 = terminal (r.batches g) (out g) sent.named)

theorem freshTranscript : FreshTranscript := by
  intro budget bytes valid r W f
  exact ⟨r.fresh_fields W f, r.read_fresh W f, r.replay_fresh W f⟩

open DirectFresh in
/-- The kind-17 file includes the quadratic rounds, witness value and all fresh groups. -/
def ScalarReplay : Prop :=
  ∀ {budget : ℕ} (r : Joint.Registered budget) (W : ℕ → ZMod q)
    {bytes : ℕ} {valid : Bytes → Bool} (f : DirectFile.File r.k (r.fileProfile bytes) valid)
    (fits : r.profile.wVars < q),
    let sent := r.withScalar W f fits
    (0 < r.k → f.witnessCommitment.val.1.val = bytes →
      DirectFile.read (r.fileProfile bytes) valid r.batch.registry.statements
        (DirectFile.header ++ (DirectFile.codec r.k (r.fileProfile bytes) valid).encode sent) = some sent) ∧
    (Cleared r.batches r.weights (RegisteredLanes.embedTable W) r.profile.wVars →
      ∃ d out, DirectFile.replay r.batch.key (fun i => (r.circuits.lane i).ppElems)
          r.batch.registry.statements sent = some d ∧
        d.fresh = List.ofFn (r.record out) ∧
        (∀ g, (out g).2.2.2.2 = terminal (r.batches g) (out g) sent.named) ∧
        d.rho = List.ofFn (r.scalar W f).point ∧
        sent.witnessValue = mle d.rho (RegisteredLanes.embedTable W) ∧
        d.mainValue = sent.witnessValue *
          mle d.rho (combinedG (scalarWeights r.batches r.split.group r.weights out) d.omega d.mu))

theorem scalarReplay : ScalarReplay := by
  intro budget r W bytes valid f fits
  exact ⟨r.read_scalar W f fits,r.replay_scalar W f fits⟩

private def small : Fin 2 → ℕ → E := fun j i => ⟨Fin.ofNat _ (i + j.val + 2),Fin.ofNat _ (i*i + 1)⟩

private def draws : Fin 3 → E := fun j => small 1 (j.val + 4)

private def keyCheck (claim : E) :=
  checkRounds (TableRounds.messages 3 2 small TableRounds.product draws) draws claim

private def total := cubeSum 3 (fun i => small 0 i * small 1 i)

#guard keyCheck total == some (mle (List.ofFn draws) (small 0) * mle (List.ofFn draws) (small 1))
#guard (keyCheck (total + 1)).isNone

end ProtogaLattice.Tests.ExecSumcheckChain

-- Audit the callers and their implementation lemmas.
#audit_axioms ProtogaLattice.Tests.ExecSumcheckChain.tableExecution
#audit_axioms ProtogaLattice.Tests.ExecSumcheckChain.laneFreshRounds
#audit_axioms ProtogaLattice.Tests.ExecSumcheckChain.aggregateRounds
#audit_axioms ProtogaLattice.Tests.ExecSumcheckChain.directRounds
#audit_axioms ProtogaLattice.Tests.ExecSumcheckChain.freshTranscript
#audit_axioms ProtogaLattice.Tests.ExecSumcheckChain.scalarReplay
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.ofFn_take
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.toPoly_ofFn
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.checkRounds_honest
#audit_axioms ProtogaLattice.Exec.TableRounds.sumList
#audit_axioms ProtogaLattice.Exec.TableRounds.prodList
#audit_axioms ProtogaLattice.Exec.TableRounds.bind_columns
#audit_axioms ProtogaLattice.Exec.TableRounds.line_eq
#audit_axioms ProtogaLattice.Exec.TableRounds.first_eq
#audit_axioms ProtogaLattice.Exec.TableRounds.online
#audit_axioms ProtogaLattice.Exec.TableRounds.batch_eq
#audit_axioms ProtogaLattice.Exec.TableRounds.messages_eq
#audit_axioms ProtogaLattice.Exec.TableRounds.checked
#audit_axioms ProtogaLattice.Exec.TableRounds.product_checked
#audit_axioms ProtogaLattice.Exec.TableRounds.advance_eq
#audit_axioms ProtogaLattice.Exec.Compress.Lane.FreshRounds.expression_eq
#audit_axioms ProtogaLattice.Exec.Compress.Lane.FreshRounds.complete
#audit_axioms ProtogaLattice.Exec.IVC.Lane.CompressedArgument.laneFresh_checked
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.place_apart
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.inverses_honest
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.tables_distinct
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.wellFormed
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.shaped
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.witness_cell
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.counts_honest
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.relation
#audit_axioms ProtogaLattice.Compression.Verifier.MainRounds.polynomial_expression
#audit_axioms ProtogaLattice.Compression.Verifier.MainLane.Batch.aggregate
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.rounds_eq_quotient
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.DirectBatch.quotient_degree
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.RegisteredLanes.batch_powerRows
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.toPoly_zip private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Reference
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.list_eq_of_toPoly private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Reference
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.restore_eq private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Reference
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Reference.line_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Reference.gate_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Reference.quotient_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.terms
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.truth_zero
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.quotient_spec
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.prover_toSpec
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.restore_tail
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.replay_eq private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Transcript
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.coordinates_spec
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.consume private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Transcript
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.produce_ok private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Transcript
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.batches_ok private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Transcript
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.traverse private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Transcript
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.finish_ok private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Transcript
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.produce_length
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.batches_length
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.fill_fields
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.replay_fill
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.claimsState_ok private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.Transcript
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Fresh.replay_main
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.fileProfile_rounds
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.send_correct
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.fresh_fields
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.results
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.named_eq private_in ProtogaLattice.Proofs.Compression.Fresh.Direct.JointTranscript
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.terminal_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.read_fresh
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.replay_fresh
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.step
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.next
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.drive_ok
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.claim_eq
#audit_axioms ProtogaLattice.Exec.IVC.Lane.DirectFile.Scalar.run_ok
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.weightsAt_eq
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.read_scalar
#audit_axioms ProtogaLattice.Exec.IVC.DirectFresh.Joint.Registered.replay_scalar
