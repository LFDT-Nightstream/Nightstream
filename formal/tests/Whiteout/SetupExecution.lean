import tests.Whiteout.BindingResponse
import tests.Whiteout.SetupProfile

/-! # Registered verification with derived setup and three derived stages -/

namespace Whiteout.SetupExecution
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearTensor `Whiteout.Tensor
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearRows `Whiteout.LinearRows
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearMatrix `Whiteout.LinearMatrix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearEvaluation `Whiteout.LinearEvaluation
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearStream `Whiteout.LinearStream
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.LinearResponse `Whiteout.LinearResponse
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPrefix `Whiteout.BindingPrefix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingLift `Whiteout.BindingLift
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingProjection `Whiteout.BindingProjection
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingRecord `Whiteout.BindingRecord
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingReplay `Whiteout.BindingReplay
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingVerifier `Whiteout.BindingVerifier
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
open Whiteout.Forking
open ProtogaLattice.RoK

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingOpenings `Whiteout.BindingOpenings
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingResponse `Whiteout.BindingResponse
  let aliasDecl := Lean.OpenDecl.explicit `registered_replay (ns ++ `registered_execution)
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := aliasDecl :: .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupProfile `Whiteout.SetupProfile
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {pcs : PCS} {budget : ℕ} {b : Policy} {bs : Bytes}

private def verify (budget : ℕ) (b : Policy) (pcs : PCS) (r : Joint.Registered d)
    (shape : CreateProfile r.batches r.profile.wVars) (bs : Bytes) : Bool :=
  (prepare budget).any fun a => Execution.verify r shape (direct (concrete a b) pcs) bs

private theorem verify_iff :
    verify budget b pcs r shape bs = true ↔
    ∃ a, prepare budget = some a ∧
      Execution.verify r shape (direct (concrete a b) pcs) bs = true := by
  unfold verify
  cases prepare budget <;> simp

private theorem registered_packet (ok : verify budget b pcs r shape bs = true) :
    let reg := Execution.registration r shape
    ∃ a, prepare budget = some a ∧
    let p := concrete a b
    ∃ k, ∃ run : Checked r shape (native p pcs) (OracleComp.pure bs) (actualOracle p reg) k,
      let u := Reconstruction.started (runOf run)
      runChannel p reg run.claim none = some (runOf run) ∧
      BoundPrefix p reg run.claim u ∧
      Lowered a reg run.claim u ∧
      Realizes (setup run) (stream a) ∧
      (Reliable pcs run.claim.body.payload (Reconstruction.point (runOf run))
        (Reconstruction.tag (runOf run)) →
        ∃ x, Bound pcs run.claim.body.payload x ∧
          FusedOpen run.claim.body.payload (Completion.capture run.record)
            (columns (setup run) run (data run x))) := by
  obtain ⟨a,ha,h⟩ := verify_iff.mp ok
  obtain ⟨_,v,_⟩ := packet_iff.mp h
  have key := shared a b (Reconstruction.started v)
  obtain ⟨k,run,replay,bound,fields⟩ := direct_packet key h
  exact ⟨a,ha,k,run,replay,bound,lowered bound,realizes a b _,fields⟩

private structure Admissible (b : Policy) : Prop where
  norms : ∀ reply lift, liftCheck reply lift = true →
    b.admissible (embed (OracleLabel.embedded (raw reply).2.2 lift))
  radius : Real.sqrt 913991147879040 ≤ b.H

variable {a : Loaded} {t : Prover} {k : Key} {n : ℕ} {coins : Coins n} {i j : Fin n}

private theorem concrete_key (policy : Admissible b) (u : Started) :
    KeyFacts (concrete a b) :=
  KeyFacts.mk (shared a b u) policy.norms policy.radius

variable {f : Three r shape (native (concrete a b) pcs) t coins k i j} {x y z : Sources}

private theorem registered_three (policy : Admissible b)
    (one : GoodRun f.first x) (two : GoodRun f.second y) (three : GoodRun f.third z)
    (opens : Opens) (lanes : PrivateLanes r)
    (binding : ¬Branches.conflict (three_runs
      (concrete_key policy (Reconstruction.started (runOf f.first))) f one two three))
    (conds : Conditions opens (three_runs
      (concrete_key policy (Reconstruction.started (runOf f.first))) f one two three)) :
    let u := Reconstruction.started (runOf f.first)
    let ctx := Branches.ctx (three_runs (concrete_key policy u) f one two three)
    Lowered a (Execution.registration r shape) f.first.claim u ∧
    setup f.first = setup f.second ∧ setup f.first = setup f.third ∧
    framed (setup f.first) f.first.claim.body.payload ∧
    ∃ v W, Result opens ctx f v W ∧
      (embed f.first.vector - embed f.second.vector) • v =
        responseVector (Sources.digits x) - responseVector (Sources.digits y) :=
  ⟨lowered (prefix_bound f.first),same_setup f.first f.second,same_setup f.first f.third,
    registered_replay (concrete_key policy (Reconstruction.started (runOf f.first)))
      one two three opens lanes binding conds⟩

end
end Whiteout.SetupExecution
