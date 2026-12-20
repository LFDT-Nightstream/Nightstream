import W24OracleVerifier
import W24DuplexRequests
import W24CanonicalFields
import W24CellDecode

/-! DR-034 Small. Rebuild verifier pages using the registered statement,
the kind-17 body, its Akita opening, and the observed challenge answers. -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000

namespace ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Page)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open ProtogaLattice.Exec
open W24Terminal Replayer
open Starstream (Transcript Oracle opening commitment)
open W24Link hiding opening
open W24Link.PrefixLaw (K)
open DirectBytes (Draws)
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Circuit.CompactLane.rowsOf Circuit.CompactLane.slotOn Circuit.CompactLane.slotFC

noncomputable section
local instance : Algebra Zq K := inferInstanceAs (Algebra (ZMod Memory.fieldModulus) K)
local instance : Degree2 K := challengeDegreeTwo

variable {Id : Type} {cfg : Protocol Id}

structure Input (cfg : Protocol Id) where
  entry : Id
  raw : ByteArray
  body : Argument raw (widths (cfg.registry entry).rows) tails

namespace Input
variable (x : Input cfg) (d : Draws) (y : Coupling.Y)

def proof := x.body.akita.payload

def row : W24Link.Row K 3 7 7 7 := CanonicalData.unpack (List.ofFn d.main, x.body.value)

theorem row_result : (x.row d).result = (List.ofFn d.main, x.body.value) :=
  CanonicalData.unpack_result _ (by simp)

def early := (x.body.transcript (cfg.registry x.entry).rows d).path

def publicFor : Public := statementInput cfg x.entry x.body d y

def messages (pub : Public) (proof : ByteArray) : Array Replay.Message :=
  match Replay.decode pub.ops proof with
  | .ok (ms, _) => ms
  | .error _ => #[]

def fullSetup (pub : Public) := (pub.setupFor pub.layout.terminal.setupCount).getD #[]

def response (pub : Public) (proof : ByteArray) (ms : Array Replay.Message) :=
  (Golomb.decode pub.layout.terminal.params
    (terminalMessagesIn (before pub proof ms) 6).payload).getD #[]

def assemble (pub : Public) (ms : Array Replay.Message) (log : Log) (z : Array ℤ) : Submission Id where
  raw := x.raw
  pages k :=
    ⟨((x.entry, x.body.payload), CanonicalData.fromLog pub x.proof ms log z (x.row d) k),
      Canonical.cells K (x.early d) pub x.proof ms k, CanonicalData.nonce32 pub x.proof ms k,
        Transaction.Wire.Native.Responses.atPage pub x.proof ms k⟩

def completeLog (pub : Public) (proof : ByteArray) :=
  completion pub (before pub proof (messages pub proof)) (fullSetup pub)

def restored : Submission Id :=
  let pub := (x.publicFor d y).sealed
  let ms := messages pub x.proof
  x.assemble d pub ms (completeLog pub x.proof) (response pub x.proof ms)

theorem identity : idOf (x.restored d y) = x.entry := rfl

theorem restore_eq {ms : Array Replay.Message} {full : Array Fq} {z : Array ℤ}
    (cp : Checkpoints K (x.publicFor d y).sealed x.proof ms full z) :
    let pub := (x.publicFor d y).sealed
    x.restored d y = x.assemble d pub ms (completion pub (before pub x.proof ms) full) z := by
  have seen : messages (x.publicFor d y).sealed x.proof = ms := by
    rw [messages, cp.decoded]
  have setup : fullSetup (x.publicFor d y).sealed = full := by rw [fullSetup, cp.terminalSetup]; rfl
  have final : response (x.publicFor d y).sealed x.proof ms = z := by
    unfold response W24Terminal.before
    rw [cp.response]
    rfl
  dsimp only [restored, completeLog]
  rw [seen, setup, final]

theorem checkedPrefix
    (parsed : compact (cfg.registry x.entry) x.raw = some x.body)
    (ok : x.body.Checked (cfg.registry x.entry).rows d)
    (table : Oracle Id)
    (seen : ∀ k : Fin 75, PrefixLaw.read k (table (request (x.restored d y) k)) =
      PrefixLaw.expected d k) :
    PrefixChecks cfg.registry (frame (x.restored d y) table) x.body d := by
  let sub := x.restored d y
  let pub := (x.publicFor d y).sealed
  have parts := Canonical.slices (E := K) (x.early d) pub x.proof (messages pub x.proof)
  have pt := x.row_result d
  refine ⟨parsed, rfl, ?_, ?_, ?_, ?_, ok⟩
  · rw [wire _ _ (by decide : 75 ≤ 568)]
    rfl
  · rw [wire _ _ (by decide : 75 ≤ 568)]
    exact congrArg Prod.fst pt
  · rw [wire _ _ (by decide : 75 ≤ 568)]
    exact congrArg Prod.snd pt
  · apply x.body.presented_of_reads (cfg.registry x.entry).rows d _ ok (complete sub table)
    · exact fun k => ⟨_, reply sub table (by omega : k.val < 568), seen k⟩
    · intro j hj
      rw [wire _ _ (by omega : j ≤ 568)]
      exact parts.prefixCells j hj

end Input

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.row_result
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.identity
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.restore_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw.Input.checkedPrefix

end
end ProtogaLattice.Akita.Fresh24.Factored.Small.Ideal.Raw
