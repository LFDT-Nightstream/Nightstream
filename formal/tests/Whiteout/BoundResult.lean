import tests.Whiteout.BoundExecution

/-! # Accepted packets with the original PCS and an optional digit range guarantee -/

namespace Whiteout.BoundResult
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib Whiteout.Native
attribute [local instance] Circuit.fact_nonSquare_v1

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPrefix `Whiteout.BindingPrefix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingProjection `Whiteout.BindingProjection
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

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingResponse `Whiteout.BindingResponse
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.SetupProfile `Whiteout.SetupProfile
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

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
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundAdaptive `Whiteout.BoundAdaptive
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BoundSpectral `Whiteout.BoundSpectral
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open ProtogaLattice.Exec.IVC.DirectFresh
open ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
open ProtogaLattice.Math Whiteout.Forking Whiteout.FiatShamir Finset
open scoped Classical
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  let item := Lean.OpenDecl.explicit `tableEntry (ns ++ `entry)
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := item :: s.openDecls }

private def Balanced (x : Sources) : Prop :=
  ∀ i, ∃ l h : ℤ, l.natAbs ≤ 512 ∧ h.natAbs ≤ 512 ∧
    Sources.response x i = ((l + 1024*h : ℤ) : B)

private theorem small_digits {x : Sources} (h : Balanced x) (seed : Chunk 2) :
    ¬ProjectionMiss x seed := by
  have bound (j : ℕ) (hj : j < 2^21) : (Sources.digits x j).natAbs ≤ 524800 := by
    obtain ⟨l,m,lo,hi,eq⟩ := h ⟨j,hj⟩
    delta Sources.digits tableEntry
    rw [dite_eq_left hj,eq,centered_signed _ (by omega)]
    omega
  have total := sum_le_card_nsmul (range (2^21)) (fun j => (Sources.digits x j).natAbs^2)
    (524800^2) (fun j hj => Nat.pow_le_pow_left (bound j (mem_range.mp hj)) 2)
  rw [card_range,smul_eq_mul] at total
  exact fun miss => (not_lt_of_ge (total.trans (show 2^21 * 524800^2 ≤ liftCeiling by decide))) miss.1

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {pcs : PCS} {a : Loaded} {t : Prover} {ω : Oracle} {k : Key} {x : Sources}
  {u : Checked r shape (native (concrete a policy) pcs) t ω k}

private structure Remaining (u : Checked r shape (native (concrete a policy) pcs) t ω k)
    (x : Sources) : Prop where
  fused : Completion.Good u.claim.body.payload (Completion.capture u.record)
    ((columns (setup u) u (data u x)).tables (Completion.capture u.record))
  batch : Completion.OutsideBatch u.claim.body.payload (columns (setup u) u (data u x))
    (Data.projection (data u x)) (Completion.capture u.record)
  projection : Balanced x ∨ ¬ProjectionMiss x (Batch.seed (Reconstruction.batch (runOf u)))
  separate : ¬Completion.CubeMiss
    (fun i => Matrices.apply (matrix (inst (setup u) u (data u x)))
      (columns (setup u) u (data u x)) i - rhs (inst (setup u) u (data u x)) i)
    0 (Data.eta (data u x))
  safe : ¬Miss (inst (setup u) u (data u x)) (responseVector (Sources.digits x))
    (readAux (Sources.aux x))

private def ResponseAt (u : Checked r shape (native (concrete a policy) pcs) t ω k) :=
  ∃ x, Bound pcs u.claim.body.payload x ∧ SecureAt u x ∧
    FusedOpen u.claim.body.payload (Completion.capture u.record)
      (columns (setup u) u (data u x)) ∧
    (Remaining u x → GoodRun u x ∧
      Completion.squaredLength (Sources.digits x) ≤ 913991147879040 ∧
      policy.size (responseVector (Sources.digits x)) ≤ policy.H)

private theorem response_at
    (ok : Reliable pcs u.claim.body.payload (Reconstruction.point (runOf u))
      (Reconstruction.tag (runOf u))) : ResponseAt u := by
  obtain ⟨x,bound,secure,fields⟩ := authenticated_fields
    (shared a policy (Reconstruction.started (runOf u))) u ok
  refine ⟨x,bound,secure,fields,?_⟩
  intro checks
  have small := noWrap_of_fused (a := u) (x := x) fields checks.fused checks.batch
    (checks.projection.elim (fun h => small_digits h _) id)
  have valid := (Packet.pinned ((Packet.prepare_iff ..).mp u.verified.prepared).1).2.2.2.1
  have eq := fused_projection u.verified.terminal fields checks.fused (fun _ _ => rfl) checks.batch
  have cap := (Completion.exact_norm valid ⟨fun _ _ => rfl,small⟩ eq.1).2
  refine ⟨GoodRun.mk bound secure checks.fused checks.batch small checks.separate checks.safe
    (response_size _),cap,(response_size _).trans ?_⟩
  change _ ≤ Real.sqrt 913991147879040
  exact Real.sqrt_le_sqrt (by exact_mod_cast cap)

private def Failure (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
    (pcs : PCS) (p : Opening.Payload) (pt : Chunk 21) (tag : Chunk 2) :=
  ∃ (a : Loaded) (t : Prover) (ω : Oracle) (k : Key)
    (u : Checked r shape (native (concrete a policy) pcs) t ω k),
    u.claim.body.payload = p ∧ Reconstruction.point (runOf u) = pt ∧
      Reconstruction.tag (runOf u) = tag ∧ ¬ResponseAt u

private theorem registered_bound {Ω P : Type} [Fintype Ω] [Fintype P] [Nonempty P] {n : ℕ}
    (s : Schedule Ω P n) (addr : Fin n → P → Query)
    (p : Ω → Opening.Payload) (pt : Ω → Chunk 21) (tag : Ω → Chunk 2) :
    density (univ.filter fun o => Failure r shape pcs (p o) (pt o) (tag o)) ≤
      density (univ.filter (Exceptions pcs s addr p pt tag)) + (n:ℝ) / Fintype.card E := by
  refine (density_mono ?_).trans (adaptive_reliability pcs s addr p pt tag)
  intro o h
  obtain ⟨a,t,ω,k,u,hp,hpt,htag,fail⟩ := (mem_filter.mp h).2
  refine mem_filter.mpr ⟨mem_univ _,fun rel => fail (response_at ?_)⟩
  rw [hp,hpt,htag]
  exact rel

end
end Whiteout.BoundResult
