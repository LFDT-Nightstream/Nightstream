import ProtogaLattice.Implementation.Compression.Akita.Fold.ChallengeVerifier
import ProtogaLattice.Implementation.Compression.Akita.Relation.Images

/-!
# Akita's root successor commitment and ring-switch challenge

At d50f700 every standard key30 root has a recursive successor.
`fold/mod.rs::receive_next_witness` reads that successor's outer image as 32
canonical field words. `stages/ring_switch.rs::alpha` then reads the 19-bit
work nonce, checks the first 12 squeeze bits, and draws one extension element.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSuccessor

open CompressedArgument AkitaRootVerifier AkitaFoldChallengeVerifier

abbrev Payload := AkitaRootPayload.Payload

def absorbed (start : Array UInt64) (p : Payload) : Array UInt64 :=
  let first := (List.finRange 17).foldl (fun s i => s.set! i.val (p ⟨i.val,by omega⟩).val.toUInt64) start
  (List.finRange 15).foldl (fun s i => s.set! i.val (p ⟨17+i.val,by omega⟩).val.toUInt64) (Keccak.keccakF first)

def challengeState (start : Array UInt64) (p : Payload) (nonce : Fin 524288) : Array UInt64 :=
  Keccak.keccakF ((absorbed start p).set! 15 nonce.val.toUInt64)

def passes (state : Array UInt64) : Bool := state[0]!.toNat % 4096 == 0

/-- Jolt 25d87ba `challenge.rs::decode_pool` takes the first two canonical
base-field candidates of the four complete words after the check. -/
def alphaAt (state : Array UInt64) : Option E :=
  let words := (List.range 4).filterMap fun i =>
    let x := state[i+1]!.toNat
    if h : x < Params.v1Modulus then some (⟨x,h⟩ : Fin Params.v1Modulus) else none
  match words with
  | re :: im :: _ => some ⟨re,im⟩
  | _ => none

structure Checkpoint where
  payload : Payload
  nonce : Fin 524288
  alpha : E
  remaining : Bytes
  state : Array UInt64

def Checkpoint.stream (s : Checkpoint) : AkitaFoldResponse.Stream := ⟨s.state,40⟩

def advance (start : Array UInt64) (proof : Bytes) : Option Checkpoint := do
  let (payload,rest) ← AkitaRootPayload.read proof
  let (nonce,tail) ← AkitaFoldResponseNonce.read 524288 rest
  guard (start.size = 25)
  let s := challengeState start payload nonce
  guard (passes s)
  let alpha ← alphaAt s
  return ⟨payload,nonce,alpha,tail,s⟩

def read {r : Root} (c : Decoded r) : Option Checkpoint := advance c.groups.continuation.state c.response.remaining

attribute [local irreducible] AkitaRootPayload.read AkitaFoldResponseNonce.read challengeState passes alphaAt

theorem read_iff {r : Root} (c : Decoded r) (s : Checkpoint) :
    read c = some s ↔ c.response.remaining = CompressedProfile.coefficients.encode s.payload ++
        (AkitaFoldResponseNonce.leb 3 s.nonce.val ++ s.remaining) ∧
      c.groups.continuation.state.size = 25 ∧ challengeState c.groups.continuation.state s.payload s.nonce = s.state ∧
      passes s.state = true ∧ alphaAt s.state = some s.alpha := by
  rcases s with ⟨p,n,alpha,tail,state⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨⟨p',rest⟩,payload,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨n',t⟩,nonce,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,valid,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,checked,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,drawn,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    have size : c.groups.continuation.state.size = 25 := by by_contra h; simp [guard,h] at valid
    have pass : passes (challengeState c.groups.continuation.state p n) = true := by by_contra h; simp [guard,h] at checked
    exact ⟨((AkitaRootPayload.read_iff ..).mp payload).trans (congrArg
      (CompressedProfile.coefficients.encode p ++ ·) ((AkitaFoldResponseNonce.read_iff _ (by decide) ..).mp nonce)),
      size,rfl,pass,drawn⟩
  · rintro ⟨bytes,size,rfl,pass,drawn⟩
    have payload := (AkitaRootPayload.read_iff c.response.remaining _ p).mpr bytes
    have nonce := (AkitaFoldResponseNonce.read_iff 524288 (by decide) _ tail n).mpr rfl
    simp only [read,advance,payload,nonce,Option.bind_eq_bind,Option.bind_some,guard,ite_eq_left size,pure,pass,
      ite_true,drawn]

end ProtogaLattice.Exec.IVC.Lane.AkitaSuccessor
