import tests.Whiteout.BindingVerifier

/-! # All five evaluations for a single accepted registered replay -/

namespace Whiteout.BindingOpenings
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

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {p : Profile} {pcs : PCS} {t : Prover} {ω ν : Oracle} {k : Key}

private theorem exists_run (a : Checked r shape (native p pcs) t ω k) :
    ∃ v, Verified p pcs (Execution.registration r shape) a.claim (some (ω k)) a.record v := by
  have h := a.verified.verified
  change verifyAt p pcs _ _ (some (ω (some (address a.claim)))) = some a.record at h
  rw [a.site] at h
  exact verify_iff.mp h

private def runOf (a : Checked r shape (native p pcs) t ω k) :=
  Classical.choose (exists_run a)

private theorem authenticated (a : Checked r shape (native p pcs) t ω k) :
    Verified p pcs (Execution.registration r shape) a.claim (some (ω k)) a.record (runOf a) :=
  Classical.choose_spec (exists_run a)

private def setup (a : Checked r shape (native p pcs) t ω k) :=
  setupOf p (Reconstruction.started (runOf a))

private theorem prefix_bound (a : Checked r shape (native p pcs) t ω k) :
    BoundPrefix p (Execution.registration r shape) a.claim (Reconstruction.started (runOf a)) :=
  bound_prefix a.verified.prepared (Replayed.startEq (Verified.replayed (authenticated a)))

private theorem shared_start (a : Checked r shape (native p pcs) t ω k)
    (b : Checked r shape (native p pcs) t ν k) :
    Reconstruction.started (runOf a) = Reconstruction.started (runOf b) := by
  have h := Replayed.startEq (Verified.replayed (authenticated a))
  have g := Replayed.startEq (Verified.replayed (authenticated b))
  rw [Option.some.inj (a.site.trans b.site.symm)] at h
  exact Option.some.inj (h.symm.trans g)

private theorem same_setup (a : Checked r shape (native p pcs) t ω k)
    (b : Checked r shape (native p pcs) t ν k) : setup a = setup b :=
  congrArg (setupOf p) (shared_start a b)

private theorem challenge_eq (a : Checked r shape (native p pcs) t ω k) :
    challenge (Reconstruction.reply (runOf a)) a.claim.body.payload = embed a.vector := by
  obtain ⟨_,_,_,_,eq,_⟩ := Replayed.channel (Verified.replayed (authenticated a))
  rw [← eq]
  rfl

private def data (a : Checked r shape (native p pcs) t ω k) (x : Sources) : Data :=
  let b := Reconstruction.batch (runOf a)
  Data.mk (Sources.aux x) (projection createStream (Batch.seed b)) (Sources.digits x)
    (Batch.alpha b) (eta b)

private theorem inst_eq (a : Checked r shape (native p pcs) t ω k) (x : Sources) :
    inst (setup a) a (data a x) =
      instanceAt (setup a) a.claim (Reconstruction.reply (runOf a))
        (Reconstruction.batch (runOf a)) := by
  unfold inst instanceAt
  rw [challenge_eq a,captured (authenticated a)]
  rfl

private theorem scan (key : SharedKey p) (a : Checked r shape (native p pcs) t ω k)
    (x : Sources) : Evaluated (setup a) a (data a x) := by
  unfold Evaluated
  dsimp only
  rw [inst_eq,captured (authenticated a)]
  exact Or.inl ⟨_,key_eq key _,rfl⟩

private theorem public_check (a : Checked r shape (native p pcs) t ω k) (x : Sources) :
    (Completion.capture a.record).bEta =
      publicTotal (inst (setup a) a (data a x)) (Data.eta (data a x)) := by
  rw [inst_eq,captured (authenticated a)]
  rfl

private def SecureAt (a : Checked r shape (native p pcs) t ω k) (x : Sources) :=
  Secure pcs a.claim.body.payload (Reconstruction.point (runOf a))
    (Reconstruction.tag (runOf a)) x

private theorem all_fields (key : SharedKey p) (a : Checked r shape (native p pcs) t ω k)
    (x : Sources) (bound : Bound pcs a.claim.body.payload x) (safe : SecureAt a x) :
    FusedOpen a.claim.body.payload (Completion.capture a.record)
      (columns (setup a) a (data a x)) := by
  have pcs_ok := pcs_fields (Verified.opened (authenticated a)) bound safe
  have both := linear_fields (scan key a x)
  refine FusedOpen.mk ?_ ?_ ?_ both.1 both.2
  · rw [captured (authenticated a)]
    exact pcs_ok.1
  · rw [captured (authenticated a)]
    exact pcs_ok.2
  · unfold columns
    rw [captured (authenticated a)]
    exact projection_eq createStream (Batch.seed (Reconstruction.batch (runOf a)))
      (Batch.weights (Reconstruction.batch (runOf a))) (Reconstruction.point (runOf a))

private theorem authenticated_fields (key : SharedKey p)
    (a : Checked r shape (native p pcs) t ω k)
    (h : Reliable pcs a.claim.body.payload (Reconstruction.point (runOf a))
      (Reconstruction.tag (runOf a))) :
    ∃ x, Bound pcs a.claim.body.payload x ∧ SecureAt a x ∧
      FusedOpen a.claim.body.payload (Completion.capture a.record)
        (columns (setup a) a (data a x)) := by
  obtain ⟨x,hx,safe⟩ := sources_exist (Verified.opened (authenticated a)) h
  exact ⟨x,hx,safe,all_fields key a x hx safe⟩

open ProtogaLattice.RoK

private theorem passed {reg : Adapter.Registration} {c : Packet.Claim} {reply : Reply}
    {v : Chunk 241} (h : verifyAt p pcs reg c (some reply) = some v) :
    (raw reply).1 = false := by
  obtain ⟨u,hu⟩ := verify_iff.mp h
  have e := Verified.replayed hu
  obtain ⟨_,_,_,_,eq,_⟩ := Replayed.channel e
  simp only [Option.getD_some] at eq
  rw [eq]
  exact Replayed.work e

private theorem direct_run (a : Checked r shape (native p pcs) t
    (actualOracle p (Execution.registration r shape)) k) :
    runChannel p (Execution.registration r shape) a.claim none = some (runOf a) := by
  rw [← native_replay,a.site]
  exact channel_iff.mpr (Verified.replayed (authenticated a))

private theorem direct_packet {bs : Bytes} (key : SharedKey p)
    (ok : Execution.verify r shape (direct p pcs) bs = true) :
    let reg := Execution.registration r shape
    ∃ k, ∃ a : Checked r shape (native p pcs) (OracleComp.pure bs) (actualOracle p reg) k,
      runChannel p reg a.claim none = some (runOf a) ∧
      BoundPrefix p reg a.claim (Reconstruction.started (runOf a)) ∧
      (Reliable pcs a.claim.body.payload (Reconstruction.point (runOf a))
        (Reconstruction.tag (runOf a)) →
        ∃ x, Bound pcs a.claim.body.payload x ∧
          FusedOpen a.claim.body.payload (Completion.capture a.record)
            (columns (setup a) a (data a x))) := by
  let reg := Execution.registration r shape
  let ω := actualOracle p reg
  rw [← execution_eq p pcs r shape] at ok
  obtain ⟨c,v,accept⟩ := (Execution.verify_iff ..).mp ok
  let k := some (address c)
  have h : verifyAt p pcs reg c (some (ω k)) = some v := accept.verified
  let a : Checked r shape (native p pcs) (OracleComp.pure bs) ω k := ⟨c,v,accept,rfl,passed h⟩
  refine ⟨k,a,direct_run a,prefix_bound a,?_⟩
  · intro reliable
    obtain ⟨x,hx,_,fields⟩ := authenticated_fields key a reliable
    exact ⟨x,hx,fields⟩

end
end Whiteout.BindingOpenings
