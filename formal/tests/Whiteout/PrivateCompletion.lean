import tests.Whiteout.PrivateFrame
import tests.Whiteout.PrivateInput
import tests.Whiteout.PrivateLaw
import tests.Whiteout.BindingReplay
import tests.Whiteout.SetupProfile

/-! # A common completion procedure on correlated simulation inputs -/

namespace Whiteout.PrivateCompletion
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
open Whiteout.Privacy Whiteout.Execution Whiteout.Retry
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
noncomputable section

run_cmd do
  for m in [`PrivateInput,`PrivateLaw,`BindingPrefix,`BindingLift,`BindingSponge,`PrivateSigma] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.PrivateFrame `Whiteout.PrivateFrame
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private structure Images where
  witness : Blob
  salt : Opening.Octets 32
  pad : Raw
  interim : Fin 5 → Digest
  residual : Raw

private structure Answer where
  attempt : Opening.Octets 32
  lift : Opening.Octets 32
  label : OracleLabel.Label
  z : Signed
  mixed : ExtRing

private structure Request where
  address : FiatShamir.Prefix
  lift : Opening.Octets 32
  z : Signed
  auxiliary : Fin 1666944 → ZMod ProtogaLattice.Params.v1Modulus
  products : ℕ → ExtRing × ExtRing

private abbrev Render := Header → Slots E → (Fin 5 → Digest) → Digest → (Fin 454 → E) →
  Chunk 3 → Option (Blob × Opening.Octets 8)

private def pads (p : Profile) (x : Images) : Opening.Pad :=
  (x.salt,compress (Keys.pad (Profile.keys p createSeed)) x.pad)

private def header (p : Profile) (x : Images) : Header :=
  (x.witness.2.val.toByteArray,padBytes (pads p x))

private def squareSlots (w : Late) : Chunk 3 := fun i => w ⟨454+i.val,by omega⟩

private theorem stable (p : Profile) (reg : Adapter.Registration)
    (wit : Blob) (pad : Opening.Pad) (wire : Slots E) (path : Blob) (aux : Chunk 3)
    (nonce : Opening.Octets 8) (x y : Digest) (attempt : Opening.Octets 32) {u v : Started}
    (hu : start p reg (wit,pad,wire,path,aux,nonce,x,attempt) = some u)
    (hv : start p reg (wit,pad,wire,path,aux,nonce,y,attempt) = some v) :
    setupOf p u = setupOf p v := by
  delta start at hu hv
  obtain ⟨t,ht,hu⟩ := Option.bind_eq_some_iff.mp hu
  obtain ⟨t',ht',hv⟩ := Option.bind_eq_some_iff.mp hv
  cases Option.some.inj (ht.symm.trans ht')
  obtain ⟨w,hw,hu⟩ := Option.bind_eq_some_iff.mp hu
  obtain ⟨w',hw',hv⟩ := Option.bind_eq_some_iff.mp hv
  cases Option.some.inj (hw.symm.trans hw')
  obtain ⟨⟨cut,s⟩,hc,hu⟩ := Option.bind_eq_some_iff.mp hu
  obtain ⟨⟨cut',s'⟩,hc',hv⟩ := Option.bind_eq_some_iff.mp hv
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (hc.symm.trans hc'))
  obtain ⟨cm,hm,hu⟩ := Option.bind_eq_some_iff.mp hu
  obtain ⟨cm',hm',hv⟩ := Option.bind_eq_some_iff.mp hv
  cases Option.some.inj (hm.symm.trans hm')
  obtain ⟨_,_,hu⟩ := Option.bind_eq_some_iff.mp hu
  obtain ⟨_,_,hv⟩ := Option.bind_eq_some_iff.mp hv
  obtain ⟨⟨rho,st⟩,hr,hu⟩ := Option.bind_eq_some_iff.mp hu
  obtain ⟨⟨rho',st'⟩,hr',hv⟩ := Option.bind_eq_some_iff.mp hv
  cases Option.some.inj hu
  cases Option.some.inj hv
  delta sigmaState at hr hr'
  obtain ⟨gr,hg,hr⟩ := Option.bind_eq_some_iff.mp hr
  obtain ⟨gr',hg',hr'⟩ := Option.bind_eq_some_iff.mp hr'
  cases Option.some.inj (hg.symm.trans hg')
  obtain ⟨⟨q,z⟩,hq,hr⟩ := Option.bind_eq_some_iff.mp hr
  obtain ⟨⟨q',z'⟩,hq',hr'⟩ := Option.bind_eq_some_iff.mp hr'
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj (hq.symm.trans hq'))
  have same : rho = rho' := (Prod.mk.inj (Option.some.inj hr)).1.symm.trans
    (Prod.mk.inj (Option.some.inj hr')).1
  subst rho'
  delta setupOf
  exact Eq.refl (install (Profile.keys p createSeed) cut rho cm)

private theorem replay_tables (p : Profile) (reg : Adapter.Registration)
    (x : Images) (wire : Slots E) (path : Blob) (aux : Chunk 3)
    (nonce : Opening.Octets 8) (fm : Digest) (a : Answer) {u v : Started}
    (early : start p reg (x.witness,pads p x,wire,path,aux,nonce,
      compress (Keys.res (Profile.keys p createSeed)) x.residual,a.attempt) = some u)
    (full : start p reg (x.witness,pads p x,wire,path,aux,nonce,fm,a.attempt) = some v)
    (rel : Residual.Relation E) (s y : Vec slices) (aligned : Aligned rel)
    (valid : Decoded rel (Setup.stages (setupOf p v)) s)
    (matrix : Setup.matrix (setupOf p v) s = targetImage x.residual x.pad)
    (response : vector a.z = y + embed (OracleLabel.embedded a.label a.lift) • s) :
    let k := setupOf p v
    let sys := system k x.residual x.pad
    let first := sys.commit rel (Setup.stages k) (Setup.rho k) s y
    let c := embed (OracleLabel.embedded a.label a.lift)
    rebuildTables rel (setupOf p u) x.residual x.pad c a.z first.e1 first.e2 =
      tables k x.residual x.pad (honestState rel (Setup.stages k) (Setup.rho k) sys s y c) := by
  rw [stable p reg _ _ _ _ _ _ _ _ _ early full]
  exact honest_tables rel (setupOf p v) x.residual x.pad s y _ a.z aligned valid matrix response

private def query (p : Profile) (reg : Adapter.Registration) (get : Packet.Coefficients)
    (render : Render) (x : Images) (rounds : PublicRounds) (w : Late) (e2 : ExtRing)
    (a : Answer) : Option Request := do
  let some (wire,t) := rounds | none
  let h := header p x
  let res := compress (Keys.res (Profile.keys p createSeed)) x.residual
  let aux := squareSlots w
  let (path,nonce) ← render h wire x.interim res (fun i => w ⟨i.val,by omega⟩) aux
  let addr : Digest → FiatShamir.Prefix := fun fm => (x.witness,pads p x,wire,path,aux,nonce,fm,a.attempt)
  let (_,rel) ← Adapter.Instance.prepare ⟨reg,get reg t,h.1,h.2,wire⟩
  let u ← start p reg (addr res)
  guard (Started.cm u = res)
  let c := embed (OracleLabel.embedded a.label a.lift)
  let tables := rebuildTables rel (setupOf p u) x.residual x.pad c a.z a.mixed e2
  let full := addr tables.1
  let v ← start p reg full
  let (reply,_) ← squeeze (Started.state v)
  guard ((raw reply).1 = false ∧ (raw reply).2.2 = a.label ∧ liftCheck reply a.lift = true)
  return ⟨full,a.lift,a.z,tables.2.1,tables.2.2⟩

private def packet (reg : Adapter.Registration) (q : Request) (c : Opening.Completion) :=
  let (w,pads,wire,path,aux,nonce,fm,attempt) := q.address
  encode reg (w.2.val.toByteArray,padBytes pads) wire path aux ⟨nonce,fm,attempt,q.lift⟩ c

private theorem covers {reg : Adapter.Registration} {bs : Bytes} {claim : Packet.Claim}
    (ok : Packet.read reg bs = some claim.body) (q : Request)
    (addr : q.address = FiatShamir.address claim) (lift : q.lift = claim.body.payload.sigma.lift) :
    packet reg q claim.body.payload.completion = some bs := by
  rw [packet,addr,lift]
  exact reconstruct ok

private def publish (reg : Adapter.Registration) (q : Request) :
    Attempt Opening.Completion → Attempt Bytes
  | .retryable => .retryable
  | .fatal => .fatal
  | .success c => ((packet reg q c).map Attempt.success).getD .fatal

private def finish {Side Extra : Type} (reg : Adapter.Registration)
    (pcs : Request → Game (Recorded Opening.Completion Extra))
    (prepare : Answer → Option Request) (v : Recorded Answer Side) :
    Game (Recorded Bytes (Side × Option Extra)) :=
  let stop := fun a => Game.pure (Recorded.mk a (v.visible,none))
  match v.outcome with
  | .retryable => stop .retryable
  | .fatal => stop .fatal
  | .success a =>
    match prepare a with
    | none => stop .fatal
    | some q => (pcs q).map fun c => ⟨publish reg q c.outcome,v.visible,some c.visible⟩

private theorem completion {Side Extra : Type} (reg : Adapter.Registration)
    (pcs : Request → Game (Recorded Opening.Completion Extra))
    (prepare : Answer → Option Request) (a b : Game (Recorded Answer Side)) :
    Close (a.bind (finish reg pcs prepare)) (b.bind (finish reg pcs prepare)) (deficit a b) :=
  process (joint a b) _

end
end Whiteout.PrivateCompletion
