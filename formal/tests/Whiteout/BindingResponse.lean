import tests.Whiteout.BindingOpenings

/-! # Response equations and three accepted runs with the same setup -/

namespace Whiteout.BindingResponse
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

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingOpenings `Whiteout.BindingOpenings
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private structure KeyFacts (p : Profile) : Prop where
  stream : SharedKey p
  norms : ∀ reply lift, liftCheck reply lift = true →
    (Keys.bounds (Profile.keys p createSeed)).admissible
      (embed (OracleLabel.embedded (raw reply).2.2 lift))
  radius : Real.sqrt 913991147879040 ≤ (Keys.bounds (Profile.keys p createSeed)).H

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {p : Profile} {pcs : PCS} {t : Prover} {ω : Oracle} {k : Key}
  {n : ℕ} {coins : Coins n} {i j : Fin n}

private structure GoodRun (a : Checked r shape (native p pcs) t ω k) (x : Sources) : Prop where
  committed : Bound pcs a.claim.body.payload x
  secure : SecureAt a x
  outside : Completion.Good a.claim.body.payload (Completion.capture a.record)
    ((columns (setup a) a (data a x)).tables (Completion.capture a.record))
  batch : Completion.OutsideBatch a.claim.body.payload (columns (setup a) a (data a x))
    (Data.projection (data a x)) (Completion.capture a.record)
  noWrap : Completion.squaredLength (Sources.digits x) < Q
  separate : ¬Completion.CubeMiss
    (fun i => Matrices.apply (matrix (inst (setup a) a (data a x)))
      (columns (setup a) a (data a x)) i - rhs (inst (setup a) a (data a x)) i)
    0 (Data.eta (data a x))
  safe : ¬Miss (inst (setup a) a (data a x)) (responseVector (Sources.digits x))
    (readAux (Sources.aux x))
  size : (Setup.bounds (setup a)).size (responseVector (Sources.digits x)) ≤
    Real.sqrt (Completion.squaredLength (Sources.digits x) : ℝ)

private theorem checked (key : KeyFacts p) {a : Checked r shape (native p pcs) t ω k}
    {x : Sources} (ok : GoodRun a x) : Checks (setup a) a (data a x) := by
  refine Checks.mk (BoundPrefix.frame (prefix_bound a))
    (all_fields key.stream a x ok.committed ok.secure) ok.outside ok.batch ok.noWrap
    (public_check a x) ok.separate ok.safe ?_ ok.size key.radius
  rw [← challenge_eq a]
  exact key.norms _ _ (Replayed.lift (Verified.replayed (authenticated a)))

private theorem equations_of_replay (key : KeyFacts p)
    {a : Checked r shape (native p pcs) t ω k} {x : Sources} (ok : GoodRun a x)
    (sep : Completion.Separate a.claim.body.payload (columns (setup a) a (data a x))
      (Data.projection (data a x)) (Completion.capture a.record)) :
    (context (setup a) (readAux (Data.aux (data a x)))).linear.Response a.claim.rows
      (Setup.stages (setup a)) (Setup.rho (setup a)) (first (readAux (Data.aux (data a x))))
      (embed a.vector) (responseVector (Data.digits (data a x))) :=
  Checks.equations (checked key ok) sep

variable {f : Three r shape (native p pcs) t coins k i j} {x y z : Sources}

private def three_runs (key : KeyFacts p) (f : Three r shape (native p pcs) t coins k i j)
    (one : GoodRun f.first x) (two : GoodRun f.second y) (three : GoodRun f.third z) :
    Branches (setup f.first) f := by
  refine Branches.mk (data f.first x) (data f.second y) (data f.third z) (checked key one) ?_ ?_
  · rw [same_setup f.first f.second]
    exact checked key two
  · rw [same_setup f.first f.third]
    exact checked key three

private theorem registered_execution (key : KeyFacts p)
    (one : GoodRun f.first x) (two : GoodRun f.second y) (three : GoodRun f.third z)
    (opens : Opens) (lanes : PrivateLanes r)
    (binding : ¬Branches.conflict (three_runs key f one two three))
    (conds : Conditions opens (three_runs key f one two three)) :
    let ctx := Branches.ctx (three_runs key f one two three)
    framed (setup f.first) f.first.claim.body.payload ∧
    ∃ u W, Result opens ctx f u W ∧
      (embed f.first.vector - embed f.second.vector) • u =
        responseVector (Sources.digits x) - responseVector (Sources.digits y) :=
  execution opens (three_runs key f one two three) lanes binding conds

end
end Whiteout.BindingResponse
