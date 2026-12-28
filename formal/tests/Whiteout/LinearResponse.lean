import tests.Whiteout.LinearStream

/-! # Supplying both authenticated linear fields to the response proof -/

namespace Whiteout.LinearResponse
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

open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
open Whiteout.Forking
open scoped Classical

private def Computed (x : Instance) (eta : Chunk 15) (p : Chunk 21) (out : E × E) :=
  (∃ stream, Realizes (Instance.setup x) stream ∧ out = scanned x eta p p stream) ∨
  out = optimized x eta p p none ∨
  ∃ answers, answers = shared x eta (List.ofFn p) (List.ofFn p) ∧
    out = optimized x eta p p (some answers)

private theorem computed_eq {x : Instance} {eta : Chunk 15} {p : Chunk 21} {out : E × E}
    (h : Computed x eta p out) : out = dense x eta p p := by
  rcases h with ⟨stream,key,rfl⟩ | rfl | ⟨answers,ok,rfl⟩
  · exact (scanned_dense stream x eta p p).trans (stream_matches stream x eta p p key)
  · exact optimized_eq x eta p p
  · exact (answers_iff x eta p p answers).mpr ok

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {native : Oracle → Execution.Native} {t : Prover}
  {ω : Oracle} {k : Key} {n : ℕ} {p : Coins n} {i j : Fin n}
  {s : Setup} {a : Checked r shape native t ω k} {v : Data}

private def Evaluated (s : Setup) (a : Checked r shape native t ω k) (v : Data) :=
  let c := Completion.capture a.record
  Computed (inst s a v) (Data.eta v) c.fused (c.linearZ,c.linearAux)

private theorem linear_fields (h : Evaluated s a v) :
    let c := Completion.capture a.record
    mle (List.ofFn c.fused) (columns s a v).linearZ = c.linearZ ∧
    mle (List.ofFn c.fused) (columns s a v).linearAux = c.linearAux := by
  unfold Evaluated at h
  dsimp only at h
  have eq := (computed_eq h).symm
  unfold dense at eq
  exact Prod.mk.inj eq

private structure Remaining (s : Setup) (a : Checked r shape native t ω k) (v : Data) : Prop where
  z : mle (List.ofFn (Completion.capture a.record).fused) (columns s a v).z =
    a.claim.body.payload.completion.fused.terminal 0
  aux : mle (List.ofFn (Completion.capture a.record).fused) (columns s a v).aux =
    a.claim.body.payload.completion.fused.terminal 1
  projection : mle (List.ofFn (Completion.capture a.record).fused) (columns s a v).projection =
    (Completion.capture a.record).projectionAt
  frame : framed s a.claim.body.payload
  outside : Completion.Good a.claim.body.payload (Completion.capture a.record)
    ((columns s a v).tables (Completion.capture a.record))
  batch : Completion.OutsideBatch a.claim.body.payload (columns s a v) (Data.projection v)
    (Completion.capture a.record)
  noWrap : Completion.squaredLength (Data.digits v) < Q
  publicCheck : (Completion.capture a.record).bEta = publicTotal (inst s a v) (Data.eta v)
  separate : ¬Completion.CubeMiss
    (fun i => Matrices.apply (matrix (inst s a v)) (columns s a v) i - rhs (inst s a v) i)
    0 (Data.eta v)
  safe : ¬Miss (inst s a v) (responseVector (Data.digits v)) (readAux (Data.aux v))
  admissible : (Setup.bounds s).admissible (embed a.vector)
  size : (Setup.bounds s).size (responseVector (Data.digits v)) ≤
    Real.sqrt (Completion.squaredLength (Data.digits v) : ℝ)
  radius : Real.sqrt 913991147879040 ≤ (Setup.bounds s).H

private theorem fused (h : Evaluated s a v) (rest : Remaining s a v) :
    FusedOpen a.claim.body.payload (Completion.capture a.record) (columns s a v) :=
  FusedOpen.mk rest.z rest.aux rest.projection (linear_fields h).1 (linear_fields h).2

private theorem checks (h : Evaluated s a v) (rest : Remaining s a v) : Checks s a v :=
  Checks.mk rest.frame (fused h rest) rest.outside rest.batch rest.noWrap rest.publicCheck
    rest.separate rest.safe rest.admissible rest.size rest.radius

private theorem response_equations (h : Evaluated s a v) (rest : Remaining s a v)
    (sep : Completion.Separate a.claim.body.payload (columns s a v) (Data.projection v)
      (Completion.capture a.record)) :
    (context s (readAux (Data.aux v))).linear.Response a.claim.rows (Setup.stages s) (Setup.rho s)
      (first (readAux (Data.aux v))) (embed a.vector) (responseVector (Data.digits v)) :=
  Checks.equations (checks h rest) sep

private def branches {f : Three r shape native t p k i j} (one two three : Data)
    (h₁ : Evaluated s f.first one) (r₁ : Remaining s f.first one)
    (h₂ : Evaluated s f.second two) (r₂ : Remaining s f.second two)
    (h₃ : Evaluated s f.third three) (r₃ : Remaining s f.third three) : Branches s f :=
  Branches.mk one two three (checks h₁ r₁) (checks h₂ r₂) (checks h₃ r₃)

end
end Whiteout.LinearResponse
