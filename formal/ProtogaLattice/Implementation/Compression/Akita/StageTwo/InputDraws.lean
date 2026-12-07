import ProtogaLattice.Spec.Compression.Akita.StageOne.Protocol

/-!
# Root compression and Stage 2 mixing challenges

Akita d50f700 `stages/stage1.rs::verify_stage1` draws CompressionBinary on the
quotient-lift route, followed by Stage2Batch. All six key30 root plans assign one
work bit and eight nonce bits to each. The first nonce follows the range image in
the same absorb block. The second starts a new absorb after a 40-byte squeeze.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoInput

open CompressedArgument

inductive ChallengeSite where
  | compressionBinary
  | stageTwoBatch
  deriving DecidableEq

def ChallengeSite.lane : ChallengeSite → ℕ
  | .compressionBinary => 2
  | .stageTwoBatch => 0

structure WorkDraw where
  nonce : Fin 256
  challenge : E
  state : Array UInt64
  remaining : Bytes

def workState (site : ChallengeSite) (state : Array UInt64) (n : Fin 256) :=
  Keccak.keccakF (state.set! site.lane n.val.toUInt64)

def draw (site : ChallengeSite) (state : Array UInt64) (proof : Bytes) : Option WorkDraw := do
  guard (state.size = 25)
  let (nonce,tail) ← AkitaFoldResponseNonce.read 256 proof
  let work := workState site state nonce
  guard (AkitaRingSwitch.workPasses 1 work)
  let challenge ← AkitaSuccessor.alphaAt work
  return ⟨nonce,challenge,work,tail⟩

attribute [local irreducible] workState AkitaRingSwitch.workPasses AkitaSuccessor.alphaAt AkitaFoldResponseNonce.read

theorem draw_iff (site : ChallengeSite) (state : Array UInt64) (proof : Bytes) (d : WorkDraw) :
    draw site state proof = some d ↔ state.size = 25 ∧
      proof = AkitaFoldResponseNonce.leb 3 d.nonce.val ++ d.remaining ∧
      workState site state d.nonce = d.state ∧ AkitaRingSwitch.workPasses 1 d.state = true ∧
      AkitaSuccessor.alphaAt d.state = some d.challenge := by
  rcases d with ⟨n,ch,s,tail⟩
  dsimp only
  constructor
  · intro ok
    obtain ⟨_,ready,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,nonce,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,passed,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,decoded,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    have size : state.size = 25 := by by_contra h; simp [guard,h] at ready
    have pass : AkitaRingSwitch.workPasses 1 (workState site state n) = true := by
      by_contra h; simp [guard,h] at passed
    exact ⟨size,(AkitaFoldResponseNonce.read_iff _ (by decide) ..).mp nonce,rfl,pass,decoded⟩
  · rintro ⟨size,bytes,rfl,pass,decoded⟩
    have nonce := (AkitaFoldResponseNonce.read_iff 256 (by decide) proof tail n).mpr bytes
    simp only [draw,guard,ite_eq_left size,pure,Option.bind_eq_bind,Option.bind_some,nonce,pass,
      ite_true,decoded]

end ProtogaLattice.Exec.IVC.Lane.AkitaStageTwoInput
