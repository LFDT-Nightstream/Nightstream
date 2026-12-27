import tests.Whiteout.BindingMasked

/-! # Rebuilding the Whiteout setup from the registered application and masked prefix -/

namespace Whiteout.BindingPrefix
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
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingSponge `Whiteout.BindingSponge
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.BindingMasked `Whiteout.BindingMasked
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open ProtogaLattice.Exec.IVC.DirectFresh LaneAccCodec

private abbrev Seed := Opening.Octets 32
private abbrev BaseWords := Fin 32 → CompressedPrefix.Field

private structure Keys where
  matrix : Vec slices →ₗ[ChallengeRing] Image
  blind : Vec slices →ₗ[ChallengeRing] ExtRing
  bounds : Sigma.Bounds ChallengeRing (Vec slices)
  res : ChainKey 1280
  pad : ChainKey 1280
  fm : ChainKey 1024
  commit : Bits 22144 →ₗ[B] Words 1024

private structure Cut where
  stage : Fin 3 → Stage
  path : PathWire

private def Cut.point (c : Cut) := LayerWire.evalPoint (PathWire.cut c.path)
private def Cut.windows (c : Cut) := PathWire.windows c.path
private def Cut.start (c : Cut) := LayerWire.childStart (PathWire.cut c.path)

private def install (keys : Keys) (cut : Cut) (rho : Chunk 11) (cm : BaseWords) : Setup :=
  Setup.mk keys.matrix keys.blind keys.bounds keys.res keys.pad keys.fm keys.commit
    ⟨cut.stage,List.ofFn cut.point⟩ cut.windows rho cut.start (words cm)

-- akita-types/src/proof/setup.rs::sample_akita_setup_seed.
private def createSeed : Seed :=
  ⟨wordBytes 8 0xDEADBEEFCAFEBABE ++ List.replicate 24 0,by decide⟩

private structure Profile where
  weights : Seed → Native.Payload → Chunk 22 → PathWire → Option (Fin 3 → Weights)
  keys : Seed → Keys
  expand : Seed → Stream

private def decodeWords (raw : Bytes) : Option BaseWords := (word.vector 32).decode raw

private theorem canonical (w : BaseWords) : canonicalWords (words w) = w := by
  funext i
  apply Fin.ext
  change ((↑(w i).val : ZMod Q)).val = _
  rw [ZMod.val_natCast, Nat.mod_eq_of_lt (w i).isLt]

private def group (raw : Bytes) : Option Native.Payload := do
  guard (raw.take groupHeader.length = groupHeader)
  return words (← decodeWords (raw.drop groupHeader.length))

private theorem group_exact {raw : Bytes} {cm : Native.Payload} (h : group raw = some cm) :
    encodeGroup cm = raw.toByteArray := by
  unfold group at h
  simp only [Option.bind_eq_bind, pure] at h
  obtain ⟨_,tag,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨w,hw,h⟩ := Option.bind_eq_some_iff.mp h
  cases Option.some.inj h
  simp only [guard, Option.ite_none_right_eq_some, pure, failure] at tag
  have e := ((word.vector 32).canonical _ _).mp hw
  change (groupHeader ++ (word.vector 32).encode (canonicalWords (words w))).toByteArray = _
  rw [canonical,e]
  conv => lhs; arg 1; lhs; rw [← tag.1]
  rw [List.take_append_drop]

private def residual (cut : Cut) (raw : Bytes) : Option BaseWords := do
  decodeWords (← residualBytes cut.windows cut.start raw)

private theorem residual_exact {cut : Cut} {raw : Bytes} {cm : BaseWords}
    (h : residual cut raw = some cm) :
    residualBytes cut.windows cut.start raw =
      some ((word.vector 32).encode (canonicalWords (words cm))) := by
  obtain ⟨_,bytes,ok⟩ := Option.bind_eq_some_iff.mp h
  rw [canonical,((word.vector 32).canonical _ _).mp ok,bytes]

private def padBytes (p : Opening.Pad) :=
  ((byteVector 32).encode p.1 ++ (wordBytes 8 32 ++ (word.vector 32).encode p.2)).toByteArray

private def app (reg : Adapter.Registration) (a : FiatShamir.Prefix) :=
  Transcript.fromSlots 2 reg.key (List.ofFn fun i => List.ofFn (reg.runs i))
    a.1.2.val.toByteArray (padBytes a.2.1) a.2.2.1

private theorem app_eq (reg : Adapter.Registration) (c : Packet.Claim) :
    app reg (address c) = c.body.trace reg := by rfl

private structure Started where
  trace : Trace
  witness : Native.Payload
  cut : Cut
  cm : BaseWords
  rho : Chunk 11
  state : Sponge

private def setupOf (p : Profile) (u : Started) :=
  install (p.keys createSeed) u.cut u.rho u.cm

-- adapter/src/tail.rs::lower, akita-zk-common/src/backend/mod.rs::absorb_sigma_statement
private def prelude (reg : Adapter.Registration) (a : FiatShamir.Prefix) (t : Trace) :
    Option (PathWire × Sponge) := do
  let (_,pads,wire,masked,aux,_) := a
  let salt := pads.1.val ++ (word.vector 32).encode pads.2
  let s := append salt (channelStart reg.domain)
  let s := fields [wire 358] (append t.digest.toList s)
  let (path,s) ← readPath a.1.2.val t.rho masked.2.val s
  return (path,fields (List.ofFn aux) s)

private def beforeSigma (p : Profile) (reg : Adapter.Registration) (a : FiatShamir.Prefix)
    (t : Trace) (witness : Native.Payload) : Option (Cut × Sponge) := do
  let (path,s) ← prelude reg a t
  let w ← p.weights createSeed witness t.rho path
  return (⟨stages path (a.2.2.1 358) a.2.2.2.2.1 w,path⟩,s)

-- akita-zk-verifier/src/sigma/verifier.rs::verify_sigma_transcript
private def sigmaState (a : FiatShamir.Prefix) (point : Chunk 20)
    (cm : BaseWords) (s : Sponge) : Option (Chunk 11 × Sponge) := do
  let (_,pads,_,_,_,nonce,fm,attempt) := a
  let s := append (createSeed.val ++ wordBytes 8 25256) s
  let s := append ((word.vector 32).encode pads.2 ++ (word.vector 32).encode cm) s
  let s := fields (List.ofFn point).reverse s
  let s := append (AkitaRootSponge.frame "akita/zk-sigma/v4".toUTF8.toList) s
  let s ← grind 4 nonce s
  let (rho,s) ← draw 11 s
  return (rho,append ((word.vector 32).encode fm ++ attempt.val) s)

private def start (p : Profile) (reg : Adapter.Registration) (a : FiatShamir.Prefix) :
    Option Started := do
  let t ← app reg a
  let witness ← group a.1.2.val
  let (cut,s) ← beforeSigma p reg a t witness
  let cm ← residual cut a.2.2.2.1.2.val
  guard (cm = LayerWire.child (PathWire.cut cut.path))
  let (rho,s) ← sigmaState a cut.point cm s
  return ⟨t,witness,cut,cm,rho,s⟩

private structure BoundPrefix (p : Profile) (reg : Adapter.Registration)
    (c : Packet.Claim) (u : Started) : Prop where
  trace : u.trace = c.trace
  groupBytes : encodeGroup u.witness = c.body.commitment
  eval : c.body.payload.evaluation = c.body.wire 358
  lowering : ∃ s, beforeSigma p reg (address c) c.trace u.witness = some (u.cut,s) ∧
    sigmaState (address c) u.cut.point u.cm s = some (u.rho,u.state)
  child : u.cm = LayerWire.child (PathWire.cut u.cut.path)
  frame : framed (setupOf p u) c.body.payload

private theorem bound_prefix {p : Profile} {reg : Adapter.Registration}
    {get : Packet.Coefficients} {bs : Bytes} {c : Packet.Claim} {u : Started}
    (prepared : Packet.prepare reg get bs = some c) (ok : start p reg (address c) = some u) :
    BoundPrefix p reg c u := by
  obtain ⟨read,inst⟩ := (Packet.prepare_iff ..).mp prepared
  have replay : c.body.trace reg = some c.trace := ((Adapter.prepare_iff ..).mp inst).1
  unfold start at ok
  simp only [app_eq,replay,Option.bind_eq_bind,Option.bind_some,pure] at ok
  obtain ⟨w,hw,h⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨cut,s⟩,hs,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨cm,hcm,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨_,e,h⟩ := Option.bind_eq_some_iff.mp h
  simp only [guard,Option.ite_none_right_eq_some,pure,failure] at e
  obtain ⟨⟨rho,s'⟩,hρ,h⟩ := Option.bind_eq_some_iff.mp h
  cases Option.some.inj h
  exact ⟨rfl,group_exact hw,(Packet.pinned read).2.2.2.2.1,⟨s,hs,hρ⟩,e.1,residual_exact hcm⟩

private def SharedKey (p : Profile) : Prop :=
  ∃ cut rho cm, Realizes (install (p.keys createSeed) cut rho cm) (p.expand createSeed)

private theorem key_eq {p : Profile} (h : SharedKey p) (u : Started) :
    Realizes (setupOf p u) (p.expand createSeed) := by
  obtain ⟨cut,rho,cm,key⟩ := h
  constructor
  · rintro ⟨s,rel,packet,c,a,point⟩ hs z
    change s = _ at hs
    subst s
    let x := Instance.mk (install (p.keys createSeed) cut rho cm) rel packet c a point
    have hz := Realizes.z key x rfl z
    exact hz
  · intro x
    have ha := Realizes.aux key x
    exact ha

end
end Whiteout.BindingPrefix
