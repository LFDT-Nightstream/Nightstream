import RootClaim
import PrefixTranscript
import ProtogaLattice.Proofs.Compression.Fresh.Direct.Wire

/-! Inner kind-16 bytes for the registered W24 create. The field order and widths are those
of `CompressedFinalProof::from_bytes` and `verify_fresh_only`. Akita's object is the exact
length-prefixed byte string passed to `verify_fresh`. -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.DirectBytes

open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.ThreeRunCreate
open Early.Transcript

local notation "Q" => Memory.fieldModulus
local notation "E" => Fq2 Q 2

abbrev Widths := Fin 3 → ℕ
abbrev Degrees := Fin 2 → Fin 9
abbrev roundCounts : Fin 2 → ℕ := ![22, 21]

abbrev Get := StateT ℕ Option

def take (bytes : ByteArray) (n : ℕ) : Get ByteArray := fun pos =>
  if pos + n ≤ bytes.size then some (bytes.extract pos (pos + n), pos + n) else none

def word (bytes : ByteArray) : Get (Fin Q) := fun pos =>
  if pos + 8 ≤ bytes.size then
    let a := (Replay.Wire.word bytes pos).toNat
    if h : a < Q then some (⟨a, h⟩, pos + 8) else none
  else none

def field (bytes : ByteArray) : Get E := do
  return ⟨← word bytes, ← word bytes⟩

def items : (n : ℕ) → {A : Fin n → Type} → ((i : Fin n) → Get (A i)) → Get ((i : Fin n) → A i)
  | 0, _, _ => pure fun i => i.elim0
  | n + 1, _, f => do
    let first ← f 0
    let rest ← items n (fun i => f i.succ)
    return Fin.cons first rest

structure Blob (bytes : ByteArray) where
  offset : ℕ
  canonicalLength : (Replay.Wire.word bytes offset).toNat < Q
  fits : offset + 8 + (Replay.Wire.word bytes offset).toNat ≤ bytes.size

def Blob.stop {bytes : ByteArray} (span : Blob bytes) :=
  span.offset + 8 + (Replay.Wire.word bytes span.offset).toNat

def Blob.payload {bytes : ByteArray} (span : Blob bytes) := bytes.extract (span.offset + 8) span.stop

def blob (bytes : ByteArray) : Get (Blob bytes) := fun pos =>
  if canonical : (Replay.Wire.word bytes pos).toNat < Q then
    if fits : pos + 8 + (Replay.Wire.word bytes pos).toNat ≤ bytes.size then
      let span : Blob bytes := ⟨pos, canonical, fits⟩
      some (span, span.stop)
    else none
  else none

def CanonicalW (w : ByteArray) : Prop :=
  w.size = groupShape.header.size + 8 * groupShape.rows ∧
    (w.extract 0 groupShape.header.size).data = groupShape.header.data ∧
    ∀ i : Fin groupShape.rows, (Replay.Wire.word w (groupShape.header.size + 8 * i)).toNat < Q

instance (w : ByteArray) : Decidable (CanonicalW w) :=
  inferInstanceAs (Decidable (_ ∧ _ ∧ ∀ _ : Fin groupShape.rows, _))

structure Argument (bytes : ByteArray) (widths : Widths) (degrees : Degrees) where
  inputs : (i : Fin 3) → Fin (widths i) → Fin Q
  fresh : (g : Fin 2) → Fin (roundCounts g) → Fin ((degrees g).val + 1) → E
  named : Fin 3 → Fin 5 → E
  witness : Blob bytes
  canonical : CanonicalW witness.payload
  main : Fin 24 → Fin 3 → E
  value : E
  akita : Blob bytes
  complete : akita.stop = bytes.size

private def argument (bytes : ByteArray) (widths : Widths) (degrees : Degrees) : Get (Argument bytes widths degrees) := do
  guard ((← take bytes 5).data = #[80, 71, 76, 16, 1])
  let inputs ← items 3 (fun i => items (widths i) (fun _ => word bytes))
  let fresh ← items 2 (fun g => items (roundCounts g) (fun _ =>
    items ((degrees g).val + 1) (fun _ => field bytes)))
  let named ← items 3 (fun _ => items 5 (fun _ => field bytes))
  let commitment ← blob bytes
  if canonical : CanonicalW commitment.payload then
    guard ((← word bytes).val = 24)
    let main ← items 24 (fun _ => items 3 (fun _ => field bytes))
    let value ← field bytes
    let opening ← blob bytes
    if complete : opening.stop = bytes.size then
      return ⟨inputs, fresh, named, commitment, canonical, main, value, opening, complete⟩
    else failure
  else failure

def decode (bytes : ByteArray) (widths : Widths) (degrees : Degrees) : Option (Argument bytes widths degrees) :=
  (argument bytes widths degrees).run' 0

structure Draws where
  alpha : (g : Fin 2) → Fin (roundCounts g) → E
  gamma : Fin 2 → E
  beta : Fin 2 → E
  fresh : (g : Fin 2) → Fin (roundCounts g) → E
  omega : E
  mu : E
  main : Fin 24 → E

namespace Argument

variable {raw : ByteArray} {widths : Widths} {degrees : Degrees}

def commitment (a : Argument raw widths degrees) := a.witness.payload

def opening (a : Argument raw widths degrees) := a.akita.payload

def bytesOfField (a : E) := wordBytes 8 a.re.val ++ wordBytes 8 a.im.val

def withLength (bytes : ByteArray) :=
  wordBytes 8 bytes.size ++ bytes.data.toList

def encode (a : Argument raw widths degrees) : ByteArray :=
  let inputs := encodeFn (fun ws => (ws : List (Fin Q)).flatMap fun w => wordBytes 8 w.val) 3
    (fun c => List.ofFn (a.inputs c))
  let batches := (List.ofFn fun g : Fin 2 =>
    (List.ofFn fun i : Fin (roundCounts g) => encodeFn bytesOfField _ (a.fresh g i)).flatten).flatten
  let names := (List.ofFn fun c : Fin 3 => encodeFn bytesOfField 5 (a.named c)).flatten
  let main := (List.ofFn fun i : Fin 24 => encodeFn bytesOfField 3 (a.main i)).flatten
  ⟨([80, 71, 76, 16, 1] ++ inputs ++ batches ++ names ++ withLength a.commitment ++ wordBytes 8 24 ++
    main ++ bytesOfField a.value ++ withLength a.opening).toArray⟩

noncomputable def transcript (a : Argument raw widths degrees) (r : Early.ApplicationRows) (draws : Draws) : Data r where
  fresh g :=
    { α := draws.alpha g
      γ := draws.gamma g
      β := draws.beta g
      wireRows := List.ofFn fun i : Fin (roundCounts g) =>
        { degree := (degrees g).val
          fits := Nat.le_of_lt_succ (degrees g).isLt
          coeff := a.fresh g i
          challenge := draws.fresh g i }
      count := List.length_ofFn }
  named := a.named
  ω := draws.omega
  μ := draws.mu
  main := List.ofFn fun i : Fin 24 => (a.main i, draws.main i)
  mainLength := List.length_ofFn.trans r.width.symm

def statement (a : Argument raw widths degrees) (draws : Draws) : Replay.Statement :=
  openingGroup a.commitment (List.ofFn draws.main) a.value

theorem statementShaped (a : Argument raw widths degrees) (draws : Draws) : (a.statement draws).Shaped groupShape :=
  ⟨rfl, by simp [statement, openingGroup]; decide, a.canonical.1, a.canonical.2.1,
    fun j below => a.canonical.2.2 ⟨j, below⟩⟩

theorem scalarPoint (a : Argument raw widths degrees) (r : Early.ApplicationRows) (draws : Draws) :
    (a.transcript r draws).point = List.ofFn draws.main := by
  simp [transcript, Data.point]

theorem runHeader (claims : WholeRunClaims)
    (a : Argument raw (fun c => (lanes claims.frame c).dk.cs.w) degrees)
    (c : Fin 3) (j : Fin (lanes claims.frame c).dk.cs.w) :
    (claims.header a.inputs c).state (Fin.castAdd _ j) = a.inputs c j ∧
    (claims.header a.inputs c).z0 = (claims.frame.checked c).start ∧
    (claims.header a.inputs c).zn = (claims.frame.checked c).final :=
  ⟨claims.inputWords a.inputs c j, claims.endpoints a.inputs c⟩

open NightstreamFPrime.Spec.Checkpoint NightstreamFPrime.Spec.Compression.Akita.Extract

theorem presented {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
    (a : Argument raw widths degrees) (draws : Draws) {read : Reader Wire} {registered : Wire → Early.ApplicationRows}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Replay.CodeSlot E) total}
    (ok : (a.transcript (registered (p.wire 0)) draws).Checked a.value)
    (pointAt : place (p.wire 75) 0 = List.ofFn draws.main) (valueAt : value (p.wire 75) 0 = a.value)
    (decoded : Presents read (p.wire 0) (Early.prefixMoves p) (a.transcript (registered (p.wire 0)) draws).path
      (Early.game (Early.publicGame (registered (p.wire 0)) (List.ofFn draws.main) a.value))) :
    PresentedPrefix read registered value place p := by
  refine ⟨a.transcript _ draws, valueAt ▸ ok, pointAt.trans (a.scalarPoint _ draws).symm, ?_⟩
  simpa only [a.scalarPoint, valueAt] using decoded

theorem initialPayload (a : Argument raw widths degrees) (draws : Draws) (openingPayload : Array Replay.Fq) :
    (groupClaim (a.statement draws) openingPayload).payload =
      fun g => Replay.payloadOf (root.shape g).chain _ _
        (Replay.commitmentRows
          (raw.extract (a.witness.offset + 8) (a.witness.offset + 8 + (Replay.Wire.word raw a.witness.offset).toNat))
          (Replay.payloadCoefficients (root.shape g))) := rfl

end Argument

#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.presented
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.runHeader
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.initialPayload
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.statementShaped
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.scalarPoint
end ProtogaLattice.Akita.Fresh24.DirectBytes

namespace ProtogaLattice.Akita.Fresh24.DirectBytes.SixLane

open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.DirectFresh.WholeRun
open ProtogaLattice.Exec.IVC.WholeRunCreate
open Early.SixLane.Transcript

local notation "Q" => Memory.fieldModulus
local notation "E" => Fq2 Q 2

abbrev Widths (lanes : ℕ) := Fin lanes → ℕ

abbrev Degrees (groups : ℕ) := Fin groups → Fin 9

structure Argument (bytes : ByteArray) {lanes groups : ℕ} (widths : Widths lanes)
    (roundCounts : Fin groups → ℕ) (degrees : Degrees groups) where
  inputs : (i : Fin lanes) → Fin (widths i) → Fin Q
  fresh : (g : Fin groups) → Fin (roundCounts g) → Fin ((degrees g).val + 1) → E
  named : Fin lanes → Fin 5 → E
  witness : Blob bytes
  canonical : CanonicalW witness.payload
  main : Fin 24 → Fin 3 → E
  value : E
  akita : Blob bytes
  complete : akita.stop = bytes.size

private def argument (bytes : ByteArray) {lanes groups : ℕ} (widths : Widths lanes)
    (roundCounts : Fin groups → ℕ) (degrees : Degrees groups) :
    Get (Argument bytes widths roundCounts degrees) := do
  guard ((← take bytes 5).data = #[80, 71, 76, 16, 1])
  let inputs ← items lanes (fun i => items (widths i) (fun _ => word bytes))
  let fresh ← items groups (fun g => items (roundCounts g) (fun _ =>
    items ((degrees g).val + 1) (fun _ => field bytes)))
  let named ← items lanes (fun _ => items 5 (fun _ => field bytes))
  let commitment ← blob bytes
  if canonical : CanonicalW commitment.payload then
    guard ((← word bytes).val = 24)
    let main ← items 24 (fun _ => items 3 (fun _ => field bytes))
    let value ← field bytes
    let opening ← blob bytes
    if complete : opening.stop = bytes.size then
      return ⟨inputs, fresh, named, commitment, canonical, main, value, opening, complete⟩
    else failure
  else failure

def decode (bytes : ByteArray) {lanes groups : ℕ} (widths : Widths lanes)
    (roundCounts : Fin groups → ℕ) (degrees : Degrees groups) :
    Option (Argument bytes widths roundCounts degrees) :=
  (argument bytes widths roundCounts degrees).run' 0

structure Draws {groups : ℕ} (roundCounts : Fin groups → ℕ) where
  alpha : (g : Fin groups) → Fin (roundCounts g) → E
  gamma : Fin groups → E
  beta : Fin groups → E
  fresh : (g : Fin groups) → Fin (roundCounts g) → E
  omega : E
  mu : E
  main : Fin 24 → E

namespace Argument

variable {raw : ByteArray} {lanes groups : ℕ} {widths : Widths lanes}
  {roundCounts : Fin groups → ℕ} {degrees : Degrees groups}

def commitment (a : Argument raw widths roundCounts degrees) := a.witness.payload

def opening (a : Argument raw widths roundCounts degrees) := a.akita.payload

private def bytesOfField (a : E) := wordBytes 8 a.re.val ++ wordBytes 8 a.im.val

private def withLength (bytes : ByteArray) :=
  wordBytes 8 bytes.size ++ bytes.data.toList

def encode (a : Argument raw widths roundCounts degrees) : ByteArray :=
  let inputs := encodeFn (fun ws => (ws : List (Fin Q)).flatMap fun w => wordBytes 8 w.val) lanes
    (fun c => List.ofFn (a.inputs c))
  let batches := (List.ofFn fun g : Fin groups =>
    (List.ofFn fun i : Fin (roundCounts g) => encodeFn bytesOfField _ (a.fresh g i)).flatten).flatten
  let names := (List.ofFn fun c : Fin lanes => encodeFn bytesOfField 5 (a.named c)).flatten
  let main := (List.ofFn fun i : Fin 24 => encodeFn bytesOfField 3 (a.main i)).flatten
  ⟨([80, 71, 76, 16, 1] ++ inputs ++ batches ++ names ++ withLength a.commitment ++ wordBytes 8 24 ++
    main ++ bytesOfField a.value ++ withLength a.opening).toArray⟩

/-- The transcript a decoded argument and the oracle's challenges present. The lanes are the
create's six, the rounds are the batches' and the main sum-check has the 24 variables of the W24
opening the Akita tower checks. -/
noncomputable def transcript {widths : Widths 6} (r : Registered) {degrees : Degrees r.groups}
    (a : Argument raw widths (fun g => (r.batches g).n) degrees)
    (draws : Draws (fun g => (r.batches g).n)) (wide : r.profile.wVars = 24) : Data r where
  fresh g :=
    { α := draws.alpha g
      γ := draws.gamma g
      β := draws.beta g
      wireRows := List.ofFn fun i : Fin (r.batches g).n =>
        { degree := (degrees g).val
          fits := by
            have eight : (r.batches g).d = 8 := r.small.degree g
            have := (degrees g).isLt
            omega
          coeff := a.fresh g i
          challenge := draws.fresh g i }
      count := List.length_ofFn }
  named := a.named
  ω := draws.omega
  μ := draws.mu
  main := List.ofFn fun i : Fin 24 => (a.main i, draws.main i)
  mainLength := List.length_ofFn.trans wide.symm

def statement (a : Argument raw widths roundCounts degrees) (draws : Draws roundCounts) :
    Replay.Statement :=
  openingGroup a.commitment (List.ofFn draws.main) a.value

theorem statementShaped (a : Argument raw widths roundCounts degrees) (draws : Draws roundCounts) :
    (a.statement draws).Shaped groupShape :=
  ⟨rfl, by simp [statement, openingGroup]; decide, a.canonical.1, a.canonical.2.1,
    fun j below => a.canonical.2.2 ⟨j, below⟩⟩

theorem scalarPoint {widths : Widths 6} (r : Registered) {degrees : Degrees r.groups}
    (a : Argument raw widths (fun g => (r.batches g).n) degrees)
    (draws : Draws (fun g => (r.batches g).n)) (wide : r.profile.wVars = 24) :
    (transcript r a draws wide).point = List.ofFn draws.main := by
  simp [transcript, Data.point]

/-- The decoded input words are the private half of each lane's one-step header, whose endpoints
are the lane's checked whole-run statement. -/
theorem runHeader (C : Create) (m : C.Checked)
    (a : Argument raw (fun c => ((ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.lanes C).lane c).dk.cs.w) roundCounts degrees)
    (c : Fin 6) (j : Fin ((ProtogaLattice.Exec.IVC.DirectFresh.WholeRun.lanes C).lane c).dk.cs.w) :
    (header C m a.inputs c).state (Fin.castAdd _ j) = a.inputs c j ∧
    (header C m a.inputs c).z0 = (C.statements m c).z0 ∧
    (header C m a.inputs c).zn = (C.statements m c).zn :=
  ⟨inputWords C m a.inputs c j, endpoints C m a.inputs c⟩

open NightstreamFPrime.Spec.Checkpoint NightstreamFPrime.Spec.Compression.Akita.Extract

theorem presented {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total count : ℕ}
    {widths : Widths 6} {read : Reader Wire} {registered : Wire → Registered}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Replay.CodeSlot E) total}
    {degrees : Degrees (registered (p.wire 0)).groups}
    (a : Argument raw widths (fun g => ((registered (p.wire 0)).batches g).n) degrees)
    (draws : Draws (fun g => ((registered (p.wire 0)).batches g).n))
    (wide : (registered (p.wire 0)).profile.wVars = 24)
    (ok : (transcript (registered (p.wire 0)) a draws wide).Checked a.value)
    (pointAt : place (p.wire count) 0 = List.ofFn draws.main)
    (valueAt : value (p.wire count) 0 = a.value)
    (decoded : Presents read (p.wire 0) (Early.SixLane.prefixMoves count p)
      (transcript (registered (p.wire 0)) a draws wide).path
      (Early.game (Early.SixLane.publicGame (registered (p.wire 0)) (List.ofFn draws.main) a.value))) :
    PresentedPrefix count read registered value place p := by
  refine ⟨transcript _ a draws wide, valueAt ▸ ok,
    pointAt.trans (scalarPoint _ a draws wide).symm, ?_⟩
  simpa only [scalarPoint, valueAt] using decoded

theorem initialPayload (a : Argument raw widths roundCounts degrees) (draws : Draws roundCounts)
    (openingPayload : Array Replay.Fq) :
    (groupClaim (a.statement draws) openingPayload).payload =
      fun g => Replay.payloadOf (root.shape g).chain _ _
        (Replay.commitmentRows
          (raw.extract (a.witness.offset + 8) (a.witness.offset + 8 + (Replay.Wire.word raw a.witness.offset).toNat))
          (Replay.payloadCoefficients (root.shape g))) := rfl

end Argument

#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.SixLane.Argument.presented
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.SixLane.Argument.runHeader
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.SixLane.Argument.initialPayload
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.SixLane.Argument.statementShaped
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.SixLane.Argument.scalarPoint

end ProtogaLattice.Akita.Fresh24.DirectBytes.SixLane
