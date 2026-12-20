import DirectProofBytes

/-! DR-034 kind 17 in `lifecycle/compressed/codec.rs::CompressedFinalProof`.
The caller fixes the wire version, three input widths and both quotient widths.
The opening remains an opaque length-delimited Akita proof. -/

set_option autoImplicit false
namespace ProtogaLattice.Akita.Fresh24.Factored
open NightstreamFPrime.Spec.Compression.Akita
open ProtogaLattice.Exec
open DirectBytes (Widths Degrees roundCounts Get items field word take blob Blob CanonicalW)
open DirectBytes.Argument (bytesOfField withLength)

local notation "Q" => Memory.fieldModulus
local notation "E" => Fq2 Q 2

inductive Version | full | compact

def Version.byte : Version → UInt8
  | .full => 1
  | .compact => 2

abbrev Tails := Fin 2 → Fin 8

def degrees (tails : Tails) : Degrees := fun g => (tails g).succ

structure Argument (raw : ByteArray) (widths : Widths) (tails : Tails) where
  inputs : (i : Fin 3) → Fin (widths i) → Fin Q
  fresh : (g : Fin 2) → Fin (roundCounts g) → Fin (tails g).val → E
  named : Fin 3 → Fin 5 → E
  witness : Blob raw
  canonical : CanonicalW witness.payload
  main : Fin 24 → Fin 2 → E
  value : E
  akita : Blob raw
  complete : akita.stop = raw.size

variable {raw : ByteArray} {widths : Widths} {tails : Tails}

def Argument.beforeOpening (a : Argument raw widths tails) (version : Version) : List UInt8 :=
  let inputs := encodeFn (fun ws => (ws : List (Fin Q)).flatMap fun w => wordBytes 8 w.val) 3
    (fun c => List.ofFn (a.inputs c))
  let batches := (List.ofFn fun g : Fin 2 =>
    (List.ofFn fun i : Fin (roundCounts g) => encodeFn bytesOfField _ (a.fresh g i)).flatten).flatten
  let names := (List.ofFn fun c : Fin 3 => encodeFn bytesOfField 5 (a.named c)).flatten
  let main := (List.ofFn fun i : Fin 24 => encodeFn bytesOfField 2 (a.main i)).flatten
  [80, 71, 76, 17, version.byte] ++ inputs ++ batches ++ names ++ withLength a.witness.payload ++
    wordBytes 8 24 ++ main ++ bytesOfField a.value

def Argument.encode (a : Argument raw widths tails) (version : Version) : ByteArray :=
  ⟨(a.beforeOpening version ++ withLength a.akita.payload).toArray⟩

def parse (version : Version) (raw : ByteArray) (widths : Widths) (tails : Tails) :
    Get (Argument raw widths tails) := do
  guard ((← take raw 5).data = #[80, 71, 76, 17, version.byte])
  let inputs ← items 3 (fun i => items (widths i) (fun _ => word raw))
  let fresh ← items 2 (fun g => items (roundCounts g) (fun _ =>
    items (tails g).val (fun _ => field raw)))
  let named ← items 3 (fun _ => items 5 (fun _ => field raw))
  let commitment ← blob raw
  if canonical : CanonicalW commitment.payload then
    guard ((← word raw).val = 24)
    let main ← items 24 (fun _ => items 2 (fun _ => field raw))
    let value ← field raw
    let opening ← blob raw
    if complete : opening.stop = raw.size then
      return ⟨inputs, fresh, named, commitment, canonical, main, value, opening, complete⟩
    else failure
  else failure

def decode (version : Version) (raw : ByteArray) (widths : Widths) (tails : Tails) :
    Option (Argument raw widths tails) := do
  let a ← (parse version raw widths tails).run' 0
  guard ((a.encode version).data = raw.data)
  return a

theorem decode_iff {version : Version} {a : Argument raw widths tails} :
    decode version raw widths tails = some a ↔
      (parse version raw widths tails).run' 0 = some a ∧ a.encode version = raw := by
  unfold decode
  cases h : (parse version raw widths tails).run' 0 with
  | none => simp
  | some b =>
    have eq : (b.encode version).data = raw.data ↔ b.encode version = raw := by
      cases b.encode version
      cases raw
      simp
    by_cases good : (b.encode version).data = raw.data
    · simp [guard, good]
      rintro rfl
      exact eq.mp good
    · simp [guard, good]
      rintro rfl
      exact mt eq.mpr good

theorem original {version : Version} {a : Argument raw widths tails}
    (decoded : decode version raw widths tails = some a) :
    a.encode version = raw ∧ a.akita.stop = raw.size ∧
      a.akita.payload = raw.extract (a.akita.offset + 8) raw.size ∧
      a.witness.payload = raw.extract (a.witness.offset + 8) a.witness.stop :=
  ⟨(decode_iff.mp decoded).2, a.complete, by rw [Blob.payload, a.complete], rfl⟩

#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.decode_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Factored.original

end ProtogaLattice.Akita.Fresh24.Factored
