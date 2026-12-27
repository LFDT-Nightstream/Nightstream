import tests.Whiteout.NativeVector
import tests.Whiteout.NativeFrame

/-! # Decoding three checked responses with the original registered rows -/

namespace Whiteout.Native

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
open Whiteout.Adapter Whiteout.Forking
open scoped Classical

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {native : Oracle → Execution.Native} {t : Prover}
  {T : Type} [AddCommGroup T] [Module ChallengeRing T]
  {ω ν : Oracle} {k : Key} {n : ℕ} {p : Coins n} {i j : Fin n}

structure Context (T : Type) [AddCommGroup T] [Module ChallengeRing T] where
  linear : Linear slices T
  stages : Prefix
  windows : Windows
  rho : Fin 11 → E
  first : First T

variable (ctx : Context T)

structure Response (a : Checked r shape native t ω k) where
  columns : Completion.Columns
  projection : Completion.Projection
  opened : Completion.Opened a.claim.body.payload (Completion.capture a.record) columns
  outside : Completion.Good a.claim.body.payload (Completion.capture a.record)
    (columns.tables (Completion.capture a.record))
  transpose : Completion.Transpose columns projection (Completion.capture a.record)
  batch : Completion.OutsideBatch a.claim.body.payload columns projection (Completion.capture a.record)
  digits : ℕ → ℤ
  integral : Completion.Integral columns digits
  admissible : ctx.linear.bounds.admissible (embed a.vector)
  equations : Completion.Separate a.claim.body.payload columns projection (Completion.capture a.record) →
    ctx.linear.Response a.claim.rows ctx.stages ctx.rho ctx.first (embed a.vector) (responseVector digits)
  size : ctx.linear.bounds.size (responseVector digits) ≤ Real.sqrt (Completion.squaredLength digits : ℝ)
  radius : Real.sqrt 913991147879040 ≤ ctx.linear.bounds.H

theorem Response.accepted {a : Checked r shape native t ω k} (b : Response ctx a)
    (base : Checked r shape native t ν k) :
    Accepted (ctx.linear.system base.claim.rows ctx.stages ctx.rho) ctx.linear.bounds
      ctx.first (embed a.vector) (responseVector b.digits) := by
  have eq := (base.prefix a).query base.verified.prepared a.verified.prepared
  have rowsEq : base.claim.rows = a.claim.rows := congrArg LinearOpening.Query.rows eq
  have sep := Completion.transfer_separate a.verified.terminal b.opened b.outside b.transpose b.batch
  have valid := (Packet.pinned ((Packet.prepare_iff ..).mp a.verified.prepared).1).2.2.2.1
  have length := (Completion.exact_norm valid b.integral sep.norm).2
  rw [rowsEq]
  refine ⟨(ctx.linear.response_eq ..).mp (b.equations sep),b.admissible,
    b.size.trans ((Real.sqrt_le_sqrt ?_).trans b.radius)⟩
  exact_mod_cast length

theorem aligned_packet (a : Checked r shape native t ω k) : Aligned a.claim.rows := by
  have ready := ((Packet.prepare_iff ..).mp a.verified.prepared).2
  rw [((Adapter.prepare_iff ..).mp ready).2.2.2,Adapter.Instance.rows]
  exact (Residual.build_layout ..).2

structure Responses (f : Three r shape native t p k i j) where
  first : Response ctx f.first
  second : Response ctx f.second
  third : Response ctx f.third

variable (f : Three r shape native t p k i j)

theorem correspondence (evidence : Responses ctx f) (binding : ctx.linear.Bound)
    (good : ¬ctx.linear.Bad f.first.claim.rows ctx.stages ctx.rho) :
    ∃ s, ctx.linear.Candidate s ∧ (embed f.first.vector - embed f.second.vector) • s =
      responseVector evidence.first.digits - responseVector evidence.second.digits ∧
      compiled f.first.claim.rows ctx.stages ctx.rho (1,s) (1,s) = ctx.first.e2 ∧
      Decoded f.first.claim.rows ctx.stages s :=
  ctx.linear.recover _ _ _ (aligned_packet f.first) binding
    (evidence.first.accepted ctx f.first) (evidence.second.accepted ctx f.first)
    (evidence.third.accepted ctx f.first) (unit_difference f.ab _ _) (unit_difference f.ac _ _)
    (unit_difference f.bc _ _) good

end
end Whiteout.Native
