import tests.Whiteout.NativePacket
import tests.Whiteout.NativeGroup

/-! # Registered execution from the native ring correspondence -/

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

variable (opens : Opens) (ctx : Context T) (f : Three r shape native t p k i j)

structure Restoration (s : Vec slices) where
  path : Path ctx.stages s f.first.claim
  framed : path.Framed ctx.windows
  payload : Payload
  bytes : encodeGroup payload = f.first.claim.body.commitment
  authentic : opens payload path.root.source
  application : RegisteredGood r shape (Execution.draws f.first.claim.trace)
    (RegisteredLanes.embedTable path.root.source) (decode (f.first.claim.body.wire - pads appPads s))

structure Evidence where
  responses : Responses ctx f
  binding : ctx.linear.Bound
  aggregation : ¬ctx.linear.Bad f.first.claim.rows ctx.stages ctx.rho
  restore : ∀ s, ctx.linear.Candidate s → Decoded f.first.claim.rows ctx.stages s →
    Restoration opens ctx f s

structure Result (s : Vec slices) (W : ℕ → ZMod Q) : Prop where
  candidate : ctx.linear.Candidate s
  decoded : Decoded f.first.claim.rows ctx.stages s
  source : ∃ path : Path ctx.stages s f.first.claim, path.Framed ctx.windows ∧
    W = path.root.source ∧ path.root.RangeVerified (ctx.stages.level 0) 0 s ∧
    path.one.RangeVerified (ctx.stages.level 1) 1 s ∧ path.two.RangeVerified (ctx.stages.level 2) 2 s
  root : Committed opens f.first.claim.body.commitment W
  opening : f.first.claim.body.wire 358 - pads appPads s 358 =
    mle (List.ofFn f.first.claim.trace.rho) (RegisteredLanes.embedTable W)
  extracted : r.Extracted W
  collision : r.FalseClaim → r.Collision W

theorem execution (lanes : PrivateLanes r) (e : Evidence opens ctx f) :
    ∃ s W, Result opens ctx f s W ∧
      (embed f.first.vector - embed f.second.vector) • s =
        responseVector e.responses.first.digits - responseVector e.responses.second.digits := by
  obtain ⟨s,valid,diff,_,decoded⟩ :=
    correspondence ctx f e.responses e.binding e.aggregation
  let cert := e.restore s valid decoded
  have endpoint := cert.path.opening _ _ decoded
  obtain ⟨extracted,collision⟩ := Execution.extracted r shape f.first.verified.prepared lanes
    cert.path.root.source (pads appPads s) decoded.checked endpoint cert.application
  exact ⟨s,cert.path.root.source,⟨valid,decoded,
    ⟨cert.path,cert.framed,rfl,cert.path.range_verified decoded⟩,⟨cert.payload,cert.bytes,cert.authentic⟩,
    endpoint,extracted,collision⟩,diff⟩

variable (context : Key → Context T)

def Recovered (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Oracle → Execution.Native) (t : Prover) (p : Coins n) :=
  let ctx := context (selected r shape t p.1)
  ∃ i j, replays r shape native t p.1 p.2 = some (i,j) ∧
    ∃ f : Three r shape native t p (selected r shape t p.1) i j,
    ∃ responses : Responses ctx f, ∃ s W, Result opens ctx f s W ∧
      (embed f.first.vector - embed f.second.vector) • s =
        responseVector responses.first.digits - responseVector responses.second.digits

def Missing (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Oracle → Execution.Native) (t : Prover) (p : Coins n) :=
  let ctx := context (selected r shape t p.1)
  ∃ i j, replays r shape native t p.1 p.2 = some (i,j) ∧
    ∃ f : Three r shape native t p (selected r shape t p.1) i j,
    ¬Nonempty (Evidence opens ctx f)

theorem packet_bound (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Oracle → Execution.Native) (t : Prover) {q : ℕ} (limit : t.QueryBound q)
    (lanes : PrivateLanes r) :
    chance (fun p : Coins n => Execution.verify r shape (native p.1) (t.run p.1) = true ∧
      ¬Recovered opens context r shape native t p) ≤
      chance (BadGate r shape native t) + budget (q+1) n +
      chance (fun p : Coins n => Missing opens context r shape native t p) := by
  refine (Chain.chance_union _ _ _ ?_).trans (add_le_add (packet_three r shape native t n limit)
    (le_refl _))
  rintro p ⟨ok,miss⟩
  by_cases h : Found r shape native t p
  · obtain ⟨i,j,scan,⟨f⟩⟩ := h
    refine Or.inr ⟨i,j,scan,f,?_⟩
    rintro ⟨e⟩
    obtain ⟨s,W,valid,diff⟩ := execution opens _ f lanes e
    exact miss ⟨i,j,scan,f,e.responses,s,W,valid,diff⟩
  · exact Or.inl ⟨ok,h⟩

end
end Whiteout.Native
