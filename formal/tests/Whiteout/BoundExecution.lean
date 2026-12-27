import tests.Whiteout.BoundProjection
import tests.Whiteout.BoundSpectral
import tests.Whiteout.BoundTransport
import tests.Whiteout.BoundAdaptive

/-! # Concrete response and two-row opening bounds for registered create -/

namespace Whiteout.BoundExecution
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

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  let item := Lean.OpenDecl.explicit `pcs_prepare (ns ++ `prepare)
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := item :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupExecution `Whiteout.SetupExecution
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundPolicy `Whiteout.BoundPolicy
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundProjection `Whiteout.BoundProjection
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundTransport `Whiteout.BoundTransport
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundSpectral `Whiteout.BoundSpectral
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundOpening `Whiteout.BoundOpening
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupProfile `Whiteout.SetupProfile
  let item := Lean.OpenDecl.explicit `loadSetup (ns ++ `prepare)
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := item :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundAdaptive `Whiteout.BoundAdaptive
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {pcs : PCS} {rd : Read} {a : Loaded} {budget : ℕ} {bs : Bytes}
  {t : Prover} {ω : Oracle} {k : Key} {n : ℕ} {coins : Coins n} {i j : Fin n}

open Finset
open scoped Classical

private theorem honest_projection (z : Fin 1410304 → ℤ) (aux : Fin 1666944 → ℤ)
    (cap : ∀ i, (z i).natAbs ≤ 234183) (seed : Chunk 2) :
    ¬ProjectionMiss (signedSources z aux) seed := by
  intro h
  have large := h.1
  rw [(signed_columns z aux (fun i => (cap i).trans (by decide))).1] at large
  have bound (j : ℕ) : (signed z j).natAbs ≤ 234183 := by
    delta signed
    split
    · exact cap _
    · decide
  have total := sum_le_card_nsmul (range (2^21)) (fun j => (signed z j).natAbs^2)
    (234183^2) (fun j _ => Nat.pow_le_pow_left (bound j) 2)
  rw [card_range,smul_eq_mul] at total
  exact (not_lt_of_ge (total.trans (show 2^21 * 234183^2 ≤ liftCeiling by decide))) large

private theorem registered_reliability {Ω P : Type} [Fintype Ω] [Fintype P] [Nonempty P]
    (s : Schedule Ω P n) (addr : Fin n → P → Query)
    (keys : Ω → Key) (oracles : Ω → Oracle)
    (runs : ∀ o, Checked r shape (native (concrete a policy) pcs) t (oracles o) (keys o)) :
    let p := fun o => (runs o).claim.body.payload
    let pt := fun o => Reconstruction.point (runOf (runs o))
    let tag := fun o => Reconstruction.tag (runOf (runs o))
    density (univ.filter fun o => ¬∃ x, Bound pcs (p o) x ∧ SecureAt (runs o) x ∧
      FusedOpen (p o) (Completion.capture (runs o).record)
        (columns (setup (runs o)) (runs o) (data (runs o) x))) ≤
      density (univ.filter (Exceptions pcs s addr p pt tag)) + (n:ℝ) / Fintype.card E := by
  intro p pt tag
  refine (density_mono ?_).trans (adaptive_reliability pcs s addr p pt tag)
  intro o h
  exact mem_filter.mpr ⟨mem_univ _,fun good => (mem_filter.mp h).2
    (authenticated_fields (shared a policy (Reconstruction.started (runOf (runs o)))) (runs o) good)⟩

private theorem same_verifier (p : Profile) (pcs : PCS) (rd : Read) :
    direct p (recover pcs rd) = direct p pcs := by
  funext reg c
  change verifyAt p (recover pcs rd) reg c none = verifyAt p pcs reg c none
  delta verifyAt
  simp only [unchanged]

private theorem same_acceptance (rd : Read) :
    verify budget policy (recover pcs rd) r shape bs = verify budget policy pcs r shape bs := by
  delta verify
  simp only [same_verifier]

variable {u : Checked r shape (native (concrete a policy) (recover pcs rd)) t ω k}
  {x : Sources}

private def Certified (u : Checked r shape (native (concrete a policy) (recover pcs rd)) t ω k)
    (x : Sources) : Prop :=
  let p := u.claim.body.payload
  let pt := Reconstruction.point (runOf u)
  let tag := Reconstruction.tag (runOf u)
  (∃ q, pcs_prepare p pt tag = some q ∧ source rd q = x) ∧
    Knowledge pcs rd p pt tag ∧ ¬Missed rd p pt tag

private theorem authenticated_source (h : Certified u x) :
    Bound (recover pcs rd) u.claim.body.payload x ∧ SecureAt u x := by
  obtain ⟨⟨q,prep,rfl⟩,know,safe⟩ := h
  have ok := Verified.opened (authenticated u)
  obtain ⟨y,bound,secure⟩ := sources_exist ok (reliable know safe)
  obtain ⟨q',hp,g,hg,hv⟩ := checked_iff.mp ok
  have same := Option.some.inj (hp.symm.trans prep)
  subst q'
  obtain ⟨sound,bind,_⟩ := secure _ prep _ hg hv
  have eq : Sources.flat (source rd q) = Sources.flat y :=
    Option.some.inj (extracted (prepared prep) bound sound bind).1
  have same : source rd q = y := congrArg₂ Sources.mk (congrFun eq 0) (congrFun eq 1)
  rw [same]
  exact ⟨bound,secure⟩

private structure Outside (u : Checked r shape (native (concrete a policy) (recover pcs rd)) t ω k)
    (x : Sources) : Prop where
  opened : Certified u x
  fused : Completion.Good u.claim.body.payload (Completion.capture u.record)
    ((columns (setup u) u (data u x)).tables (Completion.capture u.record))
  batch : Completion.OutsideBatch u.claim.body.payload (columns (setup u) u (data u x))
    (Data.projection (data u x)) (Completion.capture u.record)
  projection : ¬ProjectionMiss x (Batch.seed (Reconstruction.batch (runOf u)))

private theorem fields (h : Outside u x) :
    FusedOpen u.claim.body.payload (Completion.capture u.record)
      (columns (setup u) u (data u x)) :=
  all_fields (shared a policy (Reconstruction.started (runOf u))) u x
    (authenticated_source h.opened).1 (authenticated_source h.opened).2

private theorem length_bound (h : Outside u x) :
    Completion.squaredLength (Sources.digits x) =
      wordValue u.claim.body.payload.completion.projection.val >>> 5600 ∧
    Completion.squaredLength (Sources.digits x) ≤ 913991147879040 ∧
    policy.size (responseVector (Sources.digits x)) ≤ Real.sqrt 913991147879040 := by
  have ok := (Packet.pinned ((Packet.prepare_iff ..).mp u.verified.prepared).1).2.2.2.1
  have eq := fused_projection u.verified.terminal (fields h) h.fused (fun _ _ => rfl) h.batch
  have small := noWrap_of_fused (a := u) (x := x) (fields h) h.fused h.batch h.projection
  have norm := Completion.exact_norm ok ⟨fun _ _ => rfl,small⟩ eq.1
  refine ⟨norm.1,norm.2,(response_size _).trans (Real.sqrt_le_sqrt ?_)⟩
  exact_mod_cast norm.2

private structure Guards (u : Checked r shape (native (concrete a policy) (recover pcs rd)) t ω k)
    (x : Sources) : Prop where
  norm : Outside u x
  separate : ¬Completion.CubeMiss
    (fun i => Matrices.apply (matrix (inst (setup u) u (data u x)))
      (columns (setup u) u (data u x)) i - rhs (inst (setup u) u (data u x)) i)
    0 (Data.eta (data u x))
  safe : ¬Miss (inst (setup u) u (data u x)) (responseVector (Sources.digits x))
    (readAux (Sources.aux x))

private theorem good (h : Guards u x) : GoodRun u x :=
  GoodRun.mk (authenticated_source h.norm.opened).1 (authenticated_source h.norm.opened).2
    h.norm.fused h.norm.batch ((length_bound h.norm).2.1.trans_lt (by decide))
    h.separate h.safe (response_size _)

private theorem bounded_packet (rd : Read) (ok : verify budget policy pcs r shape bs = true) :
    let reg := Execution.registration r shape
    ∃ a, loadSetup budget = some a ∧
    let p := concrete a policy
    ∃ k, ∃ run : Checked r shape (native p (recover pcs rd)) (OracleComp.pure bs)
        (actualOracle p reg) k,
      let u := Reconstruction.started (runOf run)
      runChannel p reg run.claim none = some (runOf run) ∧
      BoundPrefix p reg run.claim u ∧
      Lowered a reg run.claim u ∧
      Realizes (setup run) (stream a) ∧
      (Knowledge pcs rd run.claim.body.payload (Reconstruction.point (runOf run))
          (Reconstruction.tag (runOf run)) →
       ¬Missed rd run.claim.body.payload (Reconstruction.point (runOf run))
          (Reconstruction.tag (runOf run)) →
       ∃ x, Certified run x ∧ Bound (recover pcs rd) run.claim.body.payload x ∧
          FusedOpen run.claim.body.payload (Completion.capture run.record)
            (columns (setup run) run (data run x)) ∧
          (Outside run x → policy.size (responseVector (Sources.digits x)) ≤
            Real.sqrt 913991147879040)) := by
  rw [← same_acceptance rd] at ok
  obtain ⟨a,ha,k,run,replay,bound,low,real,_⟩ := registered_packet ok
  refine ⟨a,ha,k,run,replay,bound,low,real,?_⟩
  intro know miss
  obtain ⟨q,hq,_⟩ := checked_iff.mp (Verified.opened (authenticated run))
  have certified : Certified run (source rd q) := ⟨⟨q,hq,rfl⟩,know,miss⟩
  obtain ⟨b,s⟩ := authenticated_source certified
  exact ⟨_,certified,b,all_fields (shared a policy (Reconstruction.started (runOf run))) run _ b s,fun h => (length_bound h).2.2⟩

variable {f : Three r shape (native (concrete a policy) (recover pcs rd)) t coins k i j} {y z : Sources}

private theorem bounded_three
    (one : Guards f.first x) (two : Guards f.second y) (three : Guards f.third z)
    (opens : Opens) (lanes : PrivateLanes r)
    (binding : ¬Branches.conflict (three_runs
      (concrete_key concrete_policy (Reconstruction.started (runOf f.first))) f (good one) (good two) (good three)))
    (conds : Conditions opens (three_runs
      (concrete_key concrete_policy (Reconstruction.started (runOf f.first))) f (good one) (good two) (good three))) :
    let u := Reconstruction.started (runOf f.first)
    let ctx := Branches.ctx (three_runs (concrete_key concrete_policy u) f (good one) (good two) (good three))
    Lowered a (Execution.registration r shape) f.first.claim u ∧
    setup f.first = setup f.second ∧ setup f.first = setup f.third ∧
    framed (setup f.first) f.first.claim.body.payload ∧
    ∃ v W, Result opens ctx f v W ∧
      (embed f.first.vector - embed f.second.vector) • v =
        responseVector (Sources.digits x) - responseVector (Sources.digits y) :=
  registered_three concrete_policy (good one) (good two) (good three) opens lanes binding conds

end
end Whiteout.BoundExecution
