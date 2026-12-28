import tests.Whiteout.BindingPrefix
import tests.Whiteout.BindingPCS
import tests.Whiteout.BindingLift
import tests.Whiteout.BindingProjection

/-! # Replaying the product, batching and fused challenges on the same channel -/

namespace Whiteout.BindingReplay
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
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingSponge `Whiteout.BindingSponge
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPrefix `Whiteout.BindingPrefix
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingPCS `Whiteout.BindingPCS
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingProjection `Whiteout.BindingProjection
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingLift `Whiteout.BindingLift
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open OracleLabel

private def rounds {w : ℕ} : (n : ℕ) → (Fin n → Chunk w) → (Fin n → Opening.Octets 8) →
    Sponge → Option (Chunk n × Sponge) :=
  Nat.rec (motive := fun n => (Fin n → Chunk w) → (Fin n → Opening.Octets 8) →
    Sponge → Option (Chunk n × Sponge)) (fun _ _ s => some (Fin.elim0,s))
    fun _ rest coeff nonce s => do
      let s ← grind 2 (nonce 0) (fields (List.ofFn (coeff 0)) s)
      let (r,s) ← draw 1 s
      let (rs,s) ← rest (Fin.tail coeff) (Fin.tail nonce) s
      return (Fin.cons (r 0) rs,s)

-- akita-zk-verifier/src/sumcheck/mod.rs::replay_whiteout_rounds.
private def sumcheck {n w : ℕ} (sc : Opening.Sumcheck n w) (claim : E)
    (s : Sponge) : Option (Chunk n × Sponge) := do
  let (rs,s) ← rounds n sc.rounds sc.nonces (fields [claim] s)
  return (rs,fields (List.ofFn sc.terminal) s)

private structure Batch where
  seed : Chunk 2
  alpha : E
  product : Chunk 5
  weights : Chunk 160
  joined : Chunk 37
  tauAux : Chunk 21
  gz : Chunk 2

private def eta (b : Batch) : Chunk 15 := fun i => b.joined ⟨i.val,by omega⟩

-- akita-zk-verifier/src/completion/{pcs.rs::prepare_opening,verifier.rs}.
private def batchDraw (c : Opening.Completion) (s : Sponge) : Option (Batch × Sponge) := do
  let s := append (rootDigest c.zRoot).val s
  let s := append (rootDigest c.auxRoot).val s
  let (seed,s) ← draw 2 s
  let s := append (AkitaRootSponge.frame c.projection.val) s
  let (alpha,s) ← draw 1 (← grind 7 c.alphaNonce s)
  let (product,s) ← sumcheck c.product c.claim s
  let (weights,s) ← draw 160 (← grind 1 (c.batching 0) s)
  let (joined,s) ← draw 37 (← grind 6 (c.batching 1) s)
  let (tau,s) ← draw 21 (← grind 5 (c.batching 2) s)
  let (gz,s) ← draw 2 (← grind 2 (c.batching 3) s)
  return (⟨seed,alpha 0,product,weights,joined,tau,gz⟩,s)

private def challenges (b : Batch) (total : E) (point : Chunk 21) (pi : E) (linear : E × E) :
    Completion.Challenges where
  product := b.product
  fused := point
  weights := b.weights
  tauPad i := b.joined ⟨16+i.val,by omega⟩
  tauAux := b.tauAux
  bEta := total
  gamma := b.gz 0
  zeta := b.gz 1
  tauGroup := b.joined 15
  projectionAt := pi
  linearZ := linear.1
  linearAux := linear.2

private def input (p : Opening.Payload) (b : Batch) (total : E) :=
  Completion.fusedInput p (challenges b total 0 0 (0,0))

private theorem input_independent (p : Opening.Payload) (b : Batch) (total : E)
    (point : Chunk 21) (pi : E) (linear : E × E) :
    Completion.fusedInput p (challenges b total point pi linear) = input p b total := rfl

private def finish (p : Opening.Payload) (b : Batch) (total : E) (s : Sponge) :
    Option (Chunk 21 × Chunk 2) := do
  let (point,s) ← sumcheck p.completion.fused (input p b total) s
  let (tag,_) ← draw 2 s
  return (point,tag)

private def challenge (reply : Reply) (p : Opening.Payload) :=
  embed (embedded (raw reply).2.2 p.sigma.lift)

private def instanceAt (s : Setup) (c : Packet.Claim) (reply : Reply) (b : Batch) :=
  Instance.mk s c.rows c.body.payload (challenge reply c.body.payload) b.alpha b.product

private structure Reconstruction where
  started : Started
  reply : Reply
  batch : Batch
  point : Chunk 21
  tag : Chunk 2

private def assembled (p : Profile) (c : Packet.Claim) (v : Reconstruction) : Completion.Challenges :=
  let x := instanceAt (setupOf p v.started) c v.reply v.batch
  let pi := evalPoint createStream v.batch.seed v.batch.weights v.point
  let linear := scanned x (eta v.batch) v.point v.point (Profile.expand p createSeed)
  challenges v.batch (publicTotal x (eta v.batch)) v.point pi linear

private def sampled (u : Started) := squeeze (Started.state u)

private def continueAt (p : Profile) (c : Packet.Claim) (u : Started)
    (reply : Reply) (s : Sponge) : Option Reconstruction := do
    let payload := c.body.payload
    guard ((raw reply).1 = false)
    guard (liftCheck reply payload.sigma.lift = true)
    let (b,s) ← batchDraw payload.completion (append payload.sigma.lift.val s)
    let x := instanceAt (setupOf p u) c reply b
    let (point,tag) ← finish payload b (publicTotal x (eta b)) s
    return ⟨u,reply,b,point,tag⟩

private def runChannel (p : Profile) (reg : Adapter.Registration) (c : Packet.Claim)
    (override : Option Reply) : Option Reconstruction := do
  let u ← start p reg (address c)
  let result ← sampled u
  continueAt p c u (override.getD result.1) result.2

private structure Replayed (p : Profile) (reg : Adapter.Registration) (c : Packet.Claim)
    (override : Option Reply) (v : Reconstruction) : Prop where
  startEq : start p reg (address c) = some v.started
  work : (raw v.reply).1 = false
  lift : liftCheck v.reply c.body.payload.sigma.lift = true
  channel : ∃ real s t, sampled v.started = some (real,s) ∧ override.getD real = v.reply ∧
    batchDraw c.body.payload.completion (append c.body.payload.sigma.lift.val s) =
      some (v.batch,t) ∧
    finish c.body.payload v.batch (assembled p c v).bEta t = some (v.point,v.tag)

private theorem channel_iff {p : Profile} {reg : Adapter.Registration} {c : Packet.Claim}
    {override : Option Reply} {v : Reconstruction} :
    runChannel p reg c override = some v ↔ Replayed p reg c override v := by
  constructor
  · intro h
    unfold runChannel at h
    obtain ⟨u,hu,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨real,s⟩,hs,h⟩ := Option.bind_eq_some_iff.mp h
    change continueAt p c u (override.getD real) s = some v at h
    unfold continueAt at h
    obtain ⟨_,work,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨_,valid,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨b,t⟩,hb,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨point,tag⟩,hf,h⟩ := Option.bind_eq_some_iff.mp h
    cases Option.some.inj h
    simp only [guard,Option.ite_none_right_eq_some,pure,failure] at work valid
    exact ⟨hu,work.1,valid.1,real,s,t,hs,rfl,hb,hf⟩
  · rintro ⟨hu,work,valid,real,s,t,hs,he,hb,hf⟩
    simp only [runChannel,hu,hs,Option.bind_eq_bind,Option.bind_some,he,continueAt]
    refine Option.bind_eq_some_iff.mpr ⟨(),?_,?_⟩
    · simp [guard,work]
    refine Option.bind_eq_some_iff.mpr ⟨(),?_,?_⟩
    · simp [guard,valid]
    exact Option.bind_eq_some_iff.mpr ⟨_,hb,Option.bind_eq_some_iff.mpr ⟨_,hf,rfl⟩⟩

private def emptyReply : Reply := ⟨List.replicate 24 0,by decide⟩

private def actualOracle (p : Profile) (reg : Adapter.Registration) : Oracle
  | none => emptyReply
  | some a => (((start p reg a).bind sampled).map Prod.fst).getD emptyReply

private theorem specialize {A B C D : Type} (first : Option A) (next : A → Option (B × C))
    (last : A → B → C → Option D) (fallback : B) :
    first.bind (fun a => (next a).bind fun bc =>
      last a (((first.bind next).map Prod.fst).getD fallback) bc.2) =
    first.bind (fun a => (next a).bind fun bc => last a bc.1 bc.2) := by
  cases first with
  | none => rfl
  | some a =>
    simp only [Option.bind_some]
    cases next a <;> rfl

private theorem native_replay (p : Profile) (reg : Adapter.Registration) (c : Packet.Claim) :
    runChannel p reg c (some (actualOracle p reg (some (address c)))) = runChannel p reg c none := by
  simp only [runChannel,actualOracle,Option.bind_eq_bind,Option.getD_some,Option.getD_none]
  exact specialize (start p reg (address c)) sampled (continueAt p c) emptyReply

end
end Whiteout.BindingReplay
