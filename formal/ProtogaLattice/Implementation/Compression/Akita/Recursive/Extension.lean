import ProtogaLattice.Implementation.Compression.Akita.Recursive.Linear
import ProtogaLattice.Implementation.Compression.Akita.StageThree.Rounds

/-! # The (30,30) evaluation-trace opening at the second recursive fold

Akita d50f700, `fold/suffix.rs::prepare_fold_replay`, `stages/opening_claims/extension_claim.rs`,
`akita-types/src/{eor_sites,extension_opening_reduction}.rs`. The singleton has no row-batching
challenge. The reduced target and transparent factor go into the following trace relation. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveExtension

open CompressedArgument CompressedPrefix
attribute [local instance] Circuit.fact_nonSquare_v1

def interp (x a b : E) := (1-x)*a+x*b

def rows (a b : E) : E × E := (⟨a.re,b.re⟩,⟨a.im,b.im⟩)

def mixed (eta a b : E) := interp eta (rows a b).1 (rows a b).2

/-- Tensor multiplication in the basis (1,z), z² = 2, lifted before interpolating at the
extension-valued sumcheck coordinate. See `tensor_equality_factor_eval_at_point`. -/
def tensorStep (v : E × E) (p : E × E) : E × E :=
  let (u,r) := p
  let a := interp r ⟨(1-u).re,0⟩ ⟨u.re,0⟩
  let b := interp r ⟨(1-u).im,0⟩ ⟨u.im,0⟩
  (v.1*a+2*v.2*b,v.1*b+v.2*a)

/-- Called on the 23 original tail coordinates and the 23 replayed sumcheck challenges. -/
def factor (tail : List E) (eta : E) (rho : List E) : E :=
  let v := (tail.zip rho).foldl tensorStep (1,0)
  interp eta v.1 v.2

def protocolPoint (low : ℕ) (rho : List E) := rho.take low ++ [0] ++ rho.drop low

def packed := protocolPoint 6

def etaState (state : Array UInt64) (w a b : E) (nonce : Nat) : Array UInt64 :=
  let st : AkitaOrdinaryChild.Cursor := ⟨state,2⟩
  Keccak.keccakF ((((st.element w).element a).element b).word nonce.toUInt64).state

structure Prefix where
  left : E
  right : E
  eta : E
  input : E
  trace : AkitaSumcheckWire.Trace AkitaStageThree.wire
  output : E
  weight : E
  point : List E
  cursor : AkitaOrdinaryChild.Cursor
  remaining : Bytes

/-- Replay the singleton extension reduction from the cursor immediately after a cubic witness.
The schedule supplies the tail arity and insertion index of the extension coordinate. -/
def readAt (arity low : ℕ) (point : List E) (w : E) (state : Array UInt64) (proof : Bytes) : Option Prefix := do
  let x :: tail := point | none
  guard (tail.length = arity ∧ state.size = 25)
  let (partials,raw) ← readFixed (element.vector 2) proof
  let a := partials 0
  let b := partials 1
  guard (interp x a b = w)
  let (nonce,rest) ← AkitaFoldResponseNonce.read 256 raw
  let work := etaState state w a b nonce.val
  guard (AkitaRingSwitch.workPasses 1 work)
  let eta ← AkitaSuccessor.alphaAt work
  let input := mixed eta a b
  let trace ← AkitaSumcheckWire.readRounds AkitaStageThree.wire arity true
    (AkitaSumcheckWire.absorbElement work 0 input) rest
  let (output,suffix) ← readFixed element trace.remaining
  guard (output = AkitaStageThree.finish (trace.rounds.map fun z => (z.body,z.challenge)) input)
  let rho := trace.rounds.map (·.challenge)
  let protocolPoint := protocolPoint low rho
  let recv : AkitaOrdinaryChild.Cursor := ⟨AkitaSumcheckWire.absorbElement trace.state 0 output,2⟩
  return ⟨a,b,eta,input,trace,output,factor tail eta rho,protocolPoint,
    protocolPoint.foldl AkitaOrdinaryChild.Cursor.element recv,suffix⟩

def read := readAt 23 6

attribute [local irreducible] AkitaRingSwitch.workPasses AkitaSuccessor.alphaAt
  AkitaSumcheckWire.readRounds readFixed AkitaFoldResponseNonce.read

theorem replayed (x : E) (tail : List E) (w : E) (state : Array UInt64) (proof : Bytes) (p : Prefix)
    (ok : read (x::tail) w state proof = some p) :
    tail.length = 23 ∧ interp x p.left p.right = w ∧ p.input = mixed p.eta p.left p.right ∧
    p.trace.rounds.length = 23 ∧ p.output = AkitaStageThree.finish (p.trace.rounds.map fun r => (r.body,r.challenge)) p.input ∧
    p.point = packed (p.trace.rounds.map (·.challenge)) ∧ p.weight = factor tail p.eta (p.trace.rounds.map (·.challenge)) := by
  obtain ⟨_,hShape,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨a,rest⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,hCarry,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨n,raw⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨eta,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨trace,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨⟨v,suffix⟩,_,ok⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,he,ok⟩ := Option.bind_eq_some_iff.mp ok
  cases ok
  have length := ((AkitaSumcheckWire.readRounds_iff ..).mp hr).1
  have shape : tail.length = 23 ∧ state.size = 25 := by by_contra bad; simp [guard,bad] at hShape
  have carry : interp x (a 0) (a 1) = w := by by_contra bad; simp [guard,bad] at hCarry
  refine ⟨shape.1,carry,rfl,length,?_,rfl,rfl⟩
  by_contra bad
  simp [guard,bad] at he

structure Batch where
  reduction : Prefix
  commitment : AkitaRootPayload.Payload
  openingPayload : AkitaRootPayload.Payload
  cursor : AkitaOrdinaryChild.Cursor
  remaining : Bytes

def prepare {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g)
    (c : AkitaRecursiveCubic.Checkpoint) : Option Batch := do
  let cm ← AkitaRecursiveHandoff.outer g.successor sw.payload
  let p ← read c.point c.witness c.state c.remaining
  let (payload,rest) ← AkitaRootPayload.read p.remaining
  return ⟨p,cm,payload,AkitaOrdinaryChild.payloadState p.cursor payload,rest⟩

abbrev Next := CompressedTranscript.Key → Batch → AkitaRecursiveFold.Checkpoint → Bool

/-- For the (30,30) row the successor receives the checked trace target, transparent weight,
transformed point, inherited commitment, new payload and the proof after the signed response. -/
def resolve (linear : AkitaRecursiveCubic.Resolve) (next : Next) : AkitaRecursiveCubic.Resolve :=
  fun key row first response sw one base input c => do
    guard (row = (30,30))
    let l ← linear key row first response sw one base input c
    let m ← prepare sw.2 c
    let signed ← AkitaRecursiveFold.readAt row 2 m.cursor m.remaining
    guard (next key m signed)
    return l

def dispatch (ordinary : AkitaRecursiveHandoff.Next) (extension : Next) : AkitaRecursiveCubic.Resolve :=
  fun key row => if row = (30,30) then resolve AkitaRecursiveLinear.fixed extension key row
    else AkitaRecursiveHandoff.resolve AkitaRecursiveLinear.fixed ordinary key row

def verify (ordinary : AkitaRecursiveHandoff.Next) (extension : Next) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRecursiveCubic.verify (dispatch ordinary extension)

attribute [local irreducible] AkitaRecursiveFold.readAt AkitaOrdinaryChild.payloadState AkitaRootPayload.read

theorem checked (linear : AkitaRecursiveCubic.Resolve) (next : Next) (key : CompressedTranscript.Key)
    (first : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g)
    (one : AkitaRecursiveStageOne.Checkpoint) (base : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint)
    (ok : AkitaRecursiveCubic.afterInput (resolve linear next) key (30,30) first response sw one base mix = true) :
    ∃ c b l m signed, AkitaRecursiveCubic.read (30,30) mix = some c ∧
      AkitaRecursiveCubic.binary (30,30) mix.binary.challenge one.point c.point = some b ∧
      linear key (30,30) first response sw one base mix c = some l ∧
      c.outputClaim = AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness ∧
      read c.point c.witness c.state c.remaining = some m.reduction ∧
      AkitaRecursiveHandoff.outer sw.1.successor sw.2.payload = some m.commitment ∧
      m.reduction.remaining = CompressedProfile.coefficients.encode m.openingPayload ++ m.remaining ∧
      m.cursor = AkitaOrdinaryChild.payloadState m.reduction.cursor m.openingPayload ∧
      AkitaRecursiveFold.readAt (30,30) 2 m.cursor m.remaining = some signed ∧ next key m signed = true := by
  obtain ⟨c,b,l,hc,hb,hr,he⟩ := (AkitaRecursiveCubic.checked ..).mp ok
  simp only [resolve,guard,ite_true,pure,Option.bind_eq_bind,Option.bind_some,Option.bind_eq_some_iff] at hr
  obtain ⟨l',hl,m,hm,signed,hs,_,hn,last⟩ := hr
  obtain ⟨cm,hcm,h⟩ := Option.bind_eq_some_iff.mp hm
  obtain ⟨reduction,hp,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨⟨payload,rest⟩,hpay,h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  cases last
  refine ⟨c,b,l,⟨reduction,cm,payload,AkitaOrdinaryChild.payloadState reduction.cursor payload,rest⟩,signed,hc,hb,hl,he,hp,hcm,(AkitaRootPayload.read_iff reduction.remaining rest payload).mp hpay,rfl,hs,?_⟩
  by_contra bad
  simp [bad] at hn

open Compression.Lib

theorem transpose_injective {a b c d : E} (same : rows a b = rows c d) : a = c ∧ b = d := by
  cases a
  cases b
  cases c
  cases d
  simp only [rows,Prod.mk.injEq,Fq2.mk.injEq] at same ⊢
  exact ⟨⟨same.1.1,same.2.1⟩,same.1.2,same.2.2⟩

noncomputable def masking (a b c d : E) :=
  let (u,v) := rows a b
  let (s,t) := rows c d
  zeros (linePoly (u-s) ((v-u)-(t-s)))

theorem masking_charge (a b c d : E) :
    density (masking a b c d) ≤ 1 / Fintype.card E :=
  density_linePoly_le ..

theorem line_root {K : Type} [Field K] [Fintype K] [DecidableEq K]
    (eta u v s t : K) (different : u ≠ s ∨ v ≠ t)
    (same : (1-eta)*u+eta*v = (1-eta)*s+eta*t) :
    eta ∈ zeros (linePoly (u-s) ((v-u)-(t-s))) := by
  have nonzero : u - s ≠ 0 ∨ (v-u)-(t-s) ≠ 0 := by
    by_contra! h
    have hs := sub_eq_zero.mp h.1
    have ht : v = t := by linear_combination h.2 + h.1
    rcases different with h | h
    · exact h hs
    · exact h ht
  rw [zeros,ite_eq_right (linePoly_ne_zero nonzero)]
  refine Finset.mem_filter.mpr ⟨Finset.mem_univ _,?_⟩
  rw [linePoly_eval]
  linear_combination same

theorem masked (x eta w a b c d : E) (checked : interp x a b = w)
    (wrong : w ≠ interp x c d) (same : mixed eta a b = mixed eta c d) :
    eta ∈ masking a b c d := by
  have diff : rows a b ≠ rows c d := by
    intro h
    obtain ⟨rfl,rfl⟩ := transpose_injective h
    exact wrong checked.symm
  apply line_root _ _ _ _ _ _ same
  by_contra! eq
  exact diff (Prod.ext eq.1 eq.2)

theorem fixed_handoff (ordinary : AkitaRecursiveHandoff.Next) (next : Next)
    (key : CompressedTranscript.Key) (first : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (base : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint)
    (ok : AkitaRecursiveCubic.afterInput (dispatch ordinary next) key (30,30) first response sw one base mix = true) :
    ∃ c b l m signed, AkitaRecursiveCubic.read (30,30) mix = some c ∧
      AkitaRecursiveCubic.binary (30,30) mix.binary.challenge one.point c.point = some b ∧
      AkitaRecursiveLinear.fixed key (30,30) first response sw one base mix c = some l ∧
      c.outputClaim = AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness ∧
      AkitaRecursiveExtension.read c.point c.witness c.state c.remaining = some m.reduction ∧
      AkitaRecursiveHandoff.outer sw.1.successor sw.2.payload = some m.commitment ∧
      m.reduction.remaining = CompressedProfile.coefficients.encode m.openingPayload ++ m.remaining ∧
      m.cursor = AkitaOrdinaryChild.payloadState m.reduction.cursor m.openingPayload ∧
      AkitaRecursiveFold.readAt (30,30) 2 m.cursor m.remaining = some signed ∧ next key m signed = true :=
  AkitaRecursiveExtension.checked AkitaRecursiveLinear.fixed next key first response sw one base mix ok

theorem fixed_reduction (x w a b : E) (tail : List E) (state : Array UInt64) (proof : Bytes)
    (p : AkitaRecursiveExtension.Prefix) (ok : AkitaRecursiveExtension.read (x::tail) w state proof = some p)
    (wrong : w ≠ interp x a b) :
    p.trace.rounds.length = 23 ∧ p.output = AkitaStageThree.finish (p.trace.rounds.map fun r => (r.body,r.challenge)) p.input ∧
    p.point = packed (p.trace.rounds.map (·.challenge)) ∧ p.weight = factor tail p.eta (p.trace.rounds.map (·.challenge)) ∧
    (p.input = mixed p.eta a b → p.eta ∈ masking p.left p.right a b) ∧
    density (masking p.left p.right a b) ≤ 1 / (Params.v1Modulus : ℝ)^2 := by
  obtain ⟨_,carry,input,n,output,point,weight⟩ := replayed x tail w state proof p ok
  refine ⟨n,output,point,weight,fun same => masked x p.eta w p.left p.right a b carry wrong (input.symm.trans same),?_⟩
  simpa only [E,Fq2.card,Nat.cast_pow] using masking_charge p.left p.right a b

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveExtension
