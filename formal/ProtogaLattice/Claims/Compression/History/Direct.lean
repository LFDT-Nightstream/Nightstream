import ProtogaLattice.Proofs.Compression.Transfer.Direct.Coverage
import ProtogaLattice.Proofs.Compression.Transfer.Direct.Reference
import ProtogaLattice.Implementation.Export.Circuits.RegisteredAssembly
import ProtogaLattice.Proofs.Compression.Transfer.Direct.Curve

/-! # Ten-bit conditional success bound on the submitted file -/

namespace ProtogaLattice.Claims.CompressedHistory

open Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.BatchHistory Protocols.IVC Compression.Game
  Exec.Circuit AdaptiveFoldGame ReplayWork AkitaCheckpoint
open scoped BigOperators Classical
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] chance Finset.expect
set_option maxRecDepth 4096

variable {e k : ℕ} (h8 : 4+4 < 2^e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Exec.Span)

theorem kind15_assembled_inputs :
    (fun c => Export.LanePackage.registeredLane h8 (B c) (spans c)) = RegisteredLayout.inputs h8 B spans :=
  Export.LanePackage.registered_inputs h8 B spans

theorem kind15_direct_reduction (source : ClaimSource k) (key : CompressedTranscript.Key) (budget : ℕ)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c)) (H Q : ℕ)
    (A : Solver) (X : Readback A) (report : X.Tape → Option AkitaFamily.Report)
    (machines : AkitaFamily.Target → Paired X.Tape) (C : TableRead.Comparison X.Tape Q)
    (paths : ∀ c, FoldInput.Route ⟨e,h8,B c,spans c,hB c⟩ ScheduledFile.pinnedSeed Q (2^128-1) (2^128-1)
      (fromResults h8 ScheduledFile.pinnedSeed B spans (RegisteredLayout.setup h8 B spans) c
        (TableRead.result h8 B spans key budget source A H X)) 63)
    (emitters : ∀ c, Paired (paths c).chain.last.Tape) :
    let success := chance (fun r => ∃ s, source.read (A.output r) = some s ∧
      ∃ f, RegisteredReplay.verify s.statements (RegisteredLayout.inputs h8 B spans) key budget s.file = some f ∧
        ∃ c, let S := (v1Runs h8 ScheduledFile.pinnedSeed B spans c).scheme
             let statement := s.statements c
             ¬ ∃ ws, ws.length = statement.steps ∧ S.ValidRun statement.z0 ws ∧
               ws.foldl S.step statement.z0 = statement.zn)
    let fold := fun c =>
      let last := (paths c).chain.last
      63 * adaptiveRate Q + (paths c).mismatchSum + chance (collision (v1Runs h8 ScheduledFile.pinnedSeed B spans c).scheme last) +
        (emitters c).solverLoss (broken (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c)) last)
          (keySolutionWins 17 (2^19) Params.v1.chainMSIS ScheduledFile.pinnedSeed)
    let replay := Q * (1/2^120 : ℝ) +
      chance (C.gap (TableRead.preliminary h8 B spans key budget source A H X))
    let opening := chance (fun t =>
        TableRead.wrongEvaluation h8 B spans key budget source A H X t ∧ report t = none) +
      chance (fun t => AkitaFamily.digest (report t)) +
      chance (fun t => AkitaFamily.capacity (report t)) + AkitaFamily.solverLoss report machines
    success ≤ (∑ c, fold c) + replay + opening + A.mean / ((H:ℝ)+1) :=
  BatchHistory.direct_reduction h8 B spans source key budget hB H Q A X report machines C paths emitters

theorem kind15_direct_ten (source : ClaimSource k) (key : CompressedTranscript.Key)
    (budget : ℕ)
    (hB : ∀ c, V1LaneFits h8 (B c) (spans c))
    (published : List Bool) (foldControl akitaControl : ℕ)
    (rate : AkitaFamily.Target → ℝ)
    (nonneg : ∀ I, 0 ≤ rate I) (aggregate : ∑ I, rate I ≤ 1/2^118)
    (foldHard : Solver.Hard published foldControl
      (keySolutionWins 17 (2^19) Params.v1.chainMSIS ScheduledFile.pinnedSeed) (1/2^137))
    (akitaHard : ∀ I, Solver.Hard published akitaControl (AkitaFamily.wins I) (rate I))
    (attackControl : ℕ)
    (tables : ∀ A : Solver, A.Admitted published attackControl → A.mean ≤ 2^22 → Readback A)
    (opening : ∀ (A : Solver) (adm : A.Admitted published attackControl) (small : A.mean ≤ 2^22),
      let X := tables A adm small
      X.solver.Admitted published akitaControl ∧
      ∃ (report : X.Tape → Option AkitaFamily.Report) (machines : AkitaFamily.Target → Paired X.Tape),
        chance (fun t => TableRead.wrongEvaluation h8 B spans key budget source
          A (2^34) X t ∧ report t = none) ≤ 1/2^20 ∧
        chance (fun t => AkitaFamily.digest (report t)) ≤ 1/2^19 ∧
        chance (fun t => AkitaFamily.capacity (report t)) ≤ 1/2^19 ∧
        (∀ I, (machines I).solver.Admitted published akitaControl ∧
          X.combined id (machines I) ≤ (jointAkita (2^21) (2^34)).charge A.mean) ∧
        (∀ I, AkitaFamily.Emits report I (machines I)))
    (replayTransfer : ∀ (A : Solver) (adm : A.Admitted published attackControl) (small : A.mean ≤ 2^22),
      let X := tables A adm small
      ∃ C : TableRead.Comparison X.Tape (2^21),
        chance (C.gap (TableRead.preliminary h8 B spans key budget source A (2^34) X)) ≤ 1/2^20)
    (foldTransfer : ∀ (A : Solver) (adm : A.Admitted published attackControl)
        (small : A.mean ≤ 2^22) (c : Fin k),
      let X := tables A adm small
      ∃ path : FoldInput.Route ⟨e,h8,B c,spans c,hB c⟩ ScheduledFile.pinnedSeed (2^21) (2^128-1) (2^128-1)
          (fromResults h8 ScheduledFile.pinnedSeed B spans (RegisteredLayout.setup h8 B spans) c
            (TableRead.result h8 B spans key budget source A (2^34) X)) 63,
        let ch := path.chain
        path.mismatchSum ≤ 63 * (1/2^23) ∧
        chance (collision (v1Runs h8 ScheduledFile.pinnedSeed B spans c).scheme ch.last) ≤ 1/2^19 ∧
        ∃ em : Paired ch.last.Tape, em.solver.Admitted published foldControl ∧
          X.combined ch.original em ≤ (jointFold (2^21) (2^34)).charge A.mean ∧
          EmitsKernel (v1LaneRelations h8 ScheduledFile.pinnedSeed (B c) (spans c))
            (breakBits h8 (B c) (spans c)) ch.last em)
    (A : Solver) (admitted : A.Admitted published attackControl) (within : A.mean ≤ 2^22) :
    let success := chance (fun r => ∃ s, source.read (A.output r) = some s ∧
      ∃ f, RegisteredReplay.verify s.statements (RegisteredLayout.inputs h8 B spans) key budget s.file = some f ∧
        ∃ c, let S := (v1Runs h8 ScheduledFile.pinnedSeed B spans c).scheme
             let statement := s.statements c
             ¬ ∃ ws, ws.length = statement.steps ∧ S.ValidRun statement.z0 ws ∧
               ws.foldl S.step statement.z0 = statement.zn)
    success ≤ successBound k (2^21) (2^34) 137 118
      (jointFold (2^21) (2^34)) (jointAkita (2^21) (2^34)) A.mean ∧ success < 1/2^10 :=
  BatchHistory.direct_ten h8 B spans source key budget hB
    published foldControl akitaControl rate nonneg aggregate foldHard akitaHard
    attackControl tables opening replayTransfer foldTransfer A admitted within

theorem kind15_direct_reference (z : Fin 4 → Fin Params.v1Modulus) (key : CompressedTranscript.Key)
    (bs : CompressedArgument.Bytes) (size : bs.length = 118123)
    (f : CompressedVerifiedFile.File (fun _ : Fin 1 => ⟨64,z,chainF^[64] z⟩))
    (accepted : RegisteredReplay.verify (fun _ : Fin 1 => ⟨64,z,chainF^[64] z⟩)
      (RegisteredLayout.inputs Export.LanePackage.lane_h8 (fun _ => chainApp.block)
        (fun _ => chainApp.block.fields)) key AkitaSetupPage.pageSize bs = some f) :
    let h := Export.LanePackage.lane_h8
    let blocks := fun _ : Fin 1 => chainApp.block
    let fields := fun _ : Fin 1 => chainApp.block.fields
    let st := fun _ : Fin 1 => (⟨64,z,chainF^[64] z⟩ : CompressedPrefix.Statement)
    let K := RegisteredLayout.registry h blocks fields st key AkitaSetupPage.pageSize
    let x := fun _ : Fin 1 => ((64 : CompressedPrefix.Field),z,chainF^[64] z)
    let raw := seedBits ((ClaimSource.header 1).encode x ++ bs)
    let A := resubmit raw
    let source := ClaimSource.supplied (k := 1)
    V1LaneFits h chainApp.block chainApp.block.fields ∧
    A.Admitted raw 128 ∧ A.mean = 2837068 ∧ A.mean < 2^22 ∧
    chance (fun r => A.cut (2^34) source.read r = some ⟨st,bs⟩ ∧
      RegisteredReplay.verify st (RegisteredLayout.inputs h blocks fields)
        key AkitaSetupPage.pageSize bs = some f) = 1 ∧
    (∀ c, K.HasHistory c) ∧
    (∀ X : Readback A, ∀ t : X.Tape,
      TableRead.result h blocks fields key AkitaSetupPage.pageSize source A (2^34) X t =
        some (some (K.outcome f (TableRead.witness A X t))) ∧
      (TableRead.wrongEvaluation h blocks fields key AkitaSetupPage.pageSize source A (2^34) X t ↔
        ¬ K.OpeningsAgree f (TableRead.witness A X t) (TableRead.inverse A X t))) :=
  RegisteredLayout.reference_submission z key bs size f accepted

theorem kind15_supplied_complete (st : Fin k → CompressedPrefix.Statement)
    (key : CompressedTranscript.Key) (budget : ℕ) (bs : List UInt8) (f : CompressedVerifiedFile.File st)
    (ok : RegisteredReplay.verify st (RegisteredLayout.inputs h8 B spans) key budget bs = some f) :
    ∃ raw, ClaimSource.supplied.read raw = some ⟨st,bs⟩ ∧ raw.length = (k*72 + bs.length)*8 :=
  RegisteredLayout.supplied_complete h8 B spans st key budget bs f ok

theorem kind15_preliminary_density (key : CompressedTranscript.Key) (budget : ℕ)
    (source : ClaimSource k) (A : Solver) (H : ℕ) (X : Readback A) (t : X.Tape)
    (p : CompressedArgument.Observation)
    (seen : TableRead.preliminary h8 B spans key budget source A H X t p) :
    p.risk ≤ 1/2^120 :=
  TableRead.preliminary_risk h8 B spans key budget source A H X t p seen

theorem kind15_direct_ten_budget (limit : k ≤ 32) :
    successBound k (2^21) (2^34) 137 118
      (jointFold (2^21) (2^34)) (jointAkita (2^21) (2^34)) (2^22) < 1/2^10 :=
  BatchHistory.direct_ten_budget limit

end ProtogaLattice.Claims.CompressedHistory
