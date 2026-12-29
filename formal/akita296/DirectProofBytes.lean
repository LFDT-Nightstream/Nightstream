import RootClaim
import PrefixTranscript

/-! Inner kind-16 bytes for the registered W24 create. The field order and widths are those
of `CompressedFinalProof::from_bytes` and `verify_fresh_only`. Akita's object is the exact
length-prefixed byte string passed to `verify_fresh`. -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.DirectBytes

open ProtogaLattice.Compression.Akita
open ProtogaLattice.Exec
open ProtogaLattice.Exec.IVC.DirectFresh
open Early.Transcript

attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => Memory.fieldModulus
local notation "E" => Fq2 Q 2

abbrev Widths (lanes : ℕ) := Fin lanes → ℕ

abbrev Degrees (groups : ℕ) := Fin groups → Fin 9

private abbrev Get := StateT ℕ Option

private def take (bytes : ByteArray) (n : ℕ) : Get ByteArray := fun pos =>
  if pos + n ≤ bytes.size then some (bytes.extract pos (pos + n), pos + n) else none

private def word (bytes : ByteArray) : Get (Fin Q) := fun pos =>
  if pos + 8 ≤ bytes.size then
    let a := (Replay.Wire.word bytes pos).toNat
    if h : a < Q then some (⟨a, h⟩, pos + 8) else none
  else none

private def field (bytes : ByteArray) : Get E := do
  return ⟨← word bytes, ← word bytes⟩

private def items : (n : ℕ) → {A : Fin n → Type} → ((i : Fin n) → Get (A i)) → Get ((i : Fin n) → A i)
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

private def blob (bytes : ByteArray) : Get (Blob bytes) := fun pos =>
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

/-- The transcript a decoded argument and the oracle's challenges present. The registered batches
determine the rounds. The main sum-check has the 24 variables of the W24 opening. -/
noncomputable def transcript (r : Registration) {widths : Widths r.k} {degrees : Degrees r.groups}
    (a : Argument raw widths (fun g => (r.batches g).n) degrees)
    (draws : Draws (fun g => (r.batches g).n)) (wide : r.profile.wVars = 24) : Data r where
  fresh g :=
    { α := draws.alpha g
      γ := draws.gamma g
      β := draws.beta g
      wireRows := List.ofFn fun i : Fin (r.batches g).n =>
        { degree := (degrees g).val
          fits := by
            have eight : (r.batches g).d = 8 := r.degree g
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

theorem scalarPoint (r : Registration) {widths : Widths r.k} {degrees : Degrees r.groups}
    (a : Argument raw widths (fun g => (r.batches g).n) degrees)
    (draws : Draws (fun g => (r.batches g).n)) (wide : r.profile.wVars = 24) :
    (transcript r a draws wide).point = List.ofFn draws.main := by
  simp [transcript, Data.point]

noncomputable def header (C : RegisteredLanes lanes)
    (start finish : ∀ i, (C.lane i).types.State)
    (a : Argument raw (fun i => (C.lane i).dk.cs.w) roundCounts degrees) (i : Fin lanes) :
    DirectProfile.DirectHeader (C.lane i) where
  z0 := start i
  zn := finish i
  state := Fin.addCases (a.inputs i) ((C.lane i).scheme.hash
    ⟨(C.lane i).scheme.key, 1, start i, finish i, (C.lane i).scheme.default⟩)
  binds := by funext j; exact Fin.addCases_right j

/-- Each header carries the decoded private words and the lane's public endpoints. -/
theorem runHeader (C : RegisteredLanes lanes) (start finish : ∀ i, (C.lane i).types.State)
    (a : Argument raw (fun i => (C.lane i).dk.cs.w) roundCounts degrees)
    (i : Fin lanes) (j : Fin (C.lane i).dk.cs.w) :
    (header C start finish a i).state (Fin.castAdd _ j) = a.inputs i j ∧
    (header C start finish a i).z0 = start i ∧ (header C start finish a i).zn = finish i :=
  ⟨by simp [header], rfl, rfl⟩

open ProtogaLattice.Compression.Checkpoint ProtogaLattice.Compression.Akita.Extract

theorem presented {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total count : ℕ}
    {read : Reader Wire} {registered : Wire → Registration}
    {value : Wire → Fin 1 → E} {place : Wire → Fin 1 → List E}
    {p : Prefix Wire (Option Coord → Replay.CodeSlot E) total}
    {widths : Widths (registered (p.wire 0)).k} {degrees : Degrees (registered (p.wire 0)).groups}
    (a : Argument raw widths (fun g => ((registered (p.wire 0)).batches g).n) degrees)
    (draws : Draws (fun g => ((registered (p.wire 0)).batches g).n))
    (wide : (registered (p.wire 0)).profile.wVars = 24)
    (ok : (transcript (registered (p.wire 0)) a draws wide).Checked a.value)
    (pointAt : place (p.wire count) 0 = List.ofFn draws.main)
    (valueAt : value (p.wire count) 0 = a.value)
    (decoded : Presents read (p.wire 0) (Early.prefixMoves count p)
      (transcript (registered (p.wire 0)) a draws wide).path
      (Early.game (Early.publicGame (registered (p.wire 0)) (List.ofFn draws.main) a.value))) :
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

#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.presented
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.runHeader
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.initialPayload
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.statementShaped
#audit_axioms ProtogaLattice.Akita.Fresh24.DirectBytes.Argument.scalarPoint
end ProtogaLattice.Akita.Fresh24.DirectBytes
