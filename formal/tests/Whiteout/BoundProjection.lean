import tests.Whiteout.SetupExecution
import Mathlib.Algebra.Order.Floor.Div

/-! # The registered projection and the integer lift of the response norm -/

namespace Whiteout.BoundProjection
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Opening `Whiteout.Opening
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingProjection `Whiteout.BindingProjection
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

-- akita-projection/src/plan.rs, TOPOLOGY_3L_4X_43_43_40 and certify, step 2.
private def liftCeiling : ℕ := ((97135323819075439184 + 1) * 2^64) ⌈/⌉ (305617604672382441787 : ℕ)

private theorem lift_ceiling :
    liftCeiling = 5862981816535745363 ∧ liftCeiling < Q ∧
      2^21 * liftCeiling < (Q - liftCeiling)^2 := by decide

private def ProjectionMiss (x : Sources) (seed : Chunk 2) : Prop :=
  liftCeiling < Completion.squaredLength (Sources.digits x) ∧
    ∀ g : Fin 4, ∃ y : Fin 40 → ℤ,
      (∀ i, Completion.dot (projection createStream seed (finProdFinEquiv (g,i)))
        (fun j => (Sources.digits x j : E)) = (y i : E)) ∧
      (∀ i, (y i).natAbs ≤ 9855725433) ∧
      (∑ i, (y i).natAbs ^ 2) ≤ 97135323819075439184

private theorem reported_coordinate (p : Opening.Payload) (g : Fin 4) (i : Fin 40) :
    Completion.reported p (finProdFinEquiv (g,i)) =
      (coordinate (wordValue p.completion.projection.val) g i : E) := by
  let bits := wordValue p.completion.projection.val
  change ((Int.ofNat ((bits >>> (35 * (i.val + 40 * g.val))) % 2^35) - 9855725433 : ℤ) : E) = _
  rw [Nat.add_comm i.val]
  rfl

private theorem noWrap {x : Sources} {seed : Chunk 2} {p : Opening.Payload}
    (bounds : Opening.ProjectionBounds p.completion.projection)
    (outputs : ∀ i, Completion.dot (projection createStream seed i)
      (fun j => (Sources.digits x j : E)) = Completion.reported p i)
    (outside : ¬ProjectionMiss x seed) :
    Completion.squaredLength (Sources.digits x) < Q := by
  refine lt_of_le_of_lt (le_of_not_gt fun large => outside ⟨large,?_⟩) lift_ceiling.2.1
  intro g
  exact ⟨coordinate (wordValue p.completion.projection.val) g,
    fun i => (outputs _).trans (reported_coordinate p g i),bounds.2 g⟩

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open Completion in
private theorem fused_projection {p : Opening.Payload} {c : Challenges} {w : Completion.Columns}
    {π : Completion.Projection} (checked : Completion.check p c = true) (o : FusedOpen p c w)
    (safe : Completion.Good p c (w.tables c)) (tr : Transpose w π c)
    (batch : OutsideBatch p w π c) :
    dot w.z w.z = reportedNorm p ∧ ∀ i, project w π i = reported p i := by
  let v := {w with product := fun i _ => p.completion.product.terminal i}
  obtain ⟨z,aux,proj,linearZ,linearAux⟩ := o
  have opened : Completion.Opened p c v :=
    ⟨fun i => mle_const _ _,z,aux,proj,linearZ,linearAux⟩
  have term := (of_decide_eq_true checked).2
  rw [← opened.aligned.fused_final] at term
  have fused := fusedScheme.transfer _ _ (combRound_truth 21 3 (w.tables c).fused
    (fusedPoly c) (fused_degree c)) term safe.fused
  let q := {p with completion := {p.completion with
    claim := cubeSum 5 (fun j => w.product 0 j * w.product 1 j)}}
  have claims : Completion.Claims q c (w.tables c) := by
    refine ⟨rfl,?_⟩
    rw [combTruth_nil] at fused
    simp only [fused_eval] at fused
    exact fused
  have outside : OutsideBatch q w π c :=
    ⟨batch.fused,batch.projection,batch.binary,batch.group,batch.z,batch.aux⟩
  have eq := Completion.unbatch tr outside claims
  exact ⟨eq.norm,eq.projection⟩

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPrefix `Whiteout.BindingPrefix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingReplay `Whiteout.BindingReplay
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingVerifier `Whiteout.BindingVerifier
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingOpenings `Whiteout.BindingOpenings
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
open Whiteout.Forking

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {p : Profile} {pcs : PCS} {t : Prover} {ω : Oracle} {k : Key}

private theorem noWrap_of_fused {a : Checked r shape (native p pcs) t ω k} {x : Sources}
    (fields : FusedOpen a.claim.body.payload (Completion.capture a.record)
      (columns (setup a) a (data a x)))
    (outside : Completion.Good a.claim.body.payload (Completion.capture a.record)
      ((columns (setup a) a (data a x)).tables (Completion.capture a.record)))
    (batch : Completion.OutsideBatch a.claim.body.payload (columns (setup a) a (data a x))
      (Data.projection (data a x)) (Completion.capture a.record))
    (sound : ¬ProjectionMiss x (Batch.seed (Reconstruction.batch (runOf a)))) :
    Completion.squaredLength (Sources.digits x) < Q := by
  have valid := (Packet.pinned ((Packet.prepare_iff ..).mp a.verified.prepared).1).2.2.2.1
  have outputs := fused_projection a.verified.terminal fields outside (fun _ _ => rfl) batch
  exact noWrap valid.2.2 outputs.2 sound

end
end Whiteout.BoundProjection
