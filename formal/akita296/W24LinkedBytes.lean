import W24FactoredBytes
import W24PieceSecurity

/-! DR-034 kind 17 version 2 in `lifecycle/compressed/codec.rs::CompressedFinalProof`. -/

set_option autoImplicit false
set_option maxRecDepth 16384
namespace ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked
open ProtogaLattice.Exec
open DirectBytes (Get items field word take blob Blob CanonicalW)
open DirectBytes.Argument (bytesOfField withLength)

local notation "Q" => Memory.fieldModulus
local notation "E" => Fq2 Q 2

abbrev roundCounts : Fin 2 → ℕ := ![23, 21]

noncomputable def widths (r : Registered) : Fin 5 → ℕ := fun c => (r.lane c).dk.cs.w

structure Draws where
  alpha : (g : Fin 2) → Fin (roundCounts g) → E
  gamma : Fin 2 → E
  beta : Fin 2 → E
  fresh : (g : Fin 2) → Fin (roundCounts g) → E
  omega : E
  mu : E
  main : Fin 24 → E

structure Argument (raw : ByteArray) (widths : Fin 5 → ℕ) where
  inputs : (i : Fin 5) → Fin (widths i) → Fin Q
  fresh : (g : Fin 2) → Fin (roundCounts g) → Fin 7 → E
  named : Fin 5 → Fin 5 → E
  witness : Blob raw
  canonical : CanonicalW witness.payload
  main : Fin 24 → Fin 2 → E
  value : E
  akita : Blob raw
  complete : akita.stop = raw.size

section
variable {raw : ByteArray} {widths : Fin 5 → ℕ}

def Argument.beforeOpening (a : Argument raw widths) : List UInt8 :=
  let inputs := encodeFn (fun ws => (ws : List (Fin Q)).flatMap fun w => wordBytes 8 w.val) 5
    (fun c => List.ofFn (a.inputs c))
  let batches := (List.ofFn fun g : Fin 2 =>
    (List.ofFn fun i : Fin (roundCounts g) => encodeFn bytesOfField _ (a.fresh g i)).flatten).flatten
  let names := (List.ofFn fun c : Fin 5 => encodeFn bytesOfField 5 (a.named c)).flatten
  let main := (List.ofFn fun i : Fin 24 => encodeFn bytesOfField 2 (a.main i)).flatten
  [80, 71, 76, 17, 2] ++ inputs ++ batches ++ names ++ withLength a.witness.payload ++
    wordBytes 8 24 ++ main ++ bytesOfField a.value

def Argument.encode (a : Argument raw widths) : ByteArray :=
  ⟨(a.beforeOpening ++ withLength a.akita.payload).toArray⟩

def parse (raw : ByteArray) (widths : Fin 5 → ℕ) :
    Get (Argument raw widths) := do
  guard ((← take raw 5).data = #[80, 71, 76, 17, 2])
  let inputs ← items 5 (fun i => items (widths i) (fun _ => word raw))
  let fresh ← items 2 (fun g => items (roundCounts g) (fun _ =>
    items 7 (fun _ => field raw)))
  let named ← items 5 (fun _ => items 5 (fun _ => field raw))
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

def decode (raw : ByteArray) (widths : Fin 5 → ℕ) :
    Option (Argument raw widths) := do
  let a ← (parse raw widths).run' 0
  guard ((a.encode).data = raw.data)
  return a

theorem decode_iff {a : Argument raw widths} :
    decode raw widths = some a ↔
      (parse raw widths).run' 0 = some a ∧ a.encode = raw := by
  unfold decode
  cases h : (parse raw widths).run' 0 with
  | none => simp
  | some b =>
    have eq : (b.encode).data = raw.data ↔ b.encode = raw := by
      cases b.encode
      cases raw
      simp
    by_cases good : (b.encode).data = raw.data
    · simp [guard, good]
      rintro rfl
      exact eq.mp good
    · simp [guard, good]
      rintro rfl
      exact mt eq.mpr good

theorem original {a : Argument raw widths}
    (decoded : decode raw widths = some a) :
    a.encode = raw ∧ a.akita.stop = raw.size ∧
      a.akita.payload = raw.extract (a.akita.offset + 8) raw.size ∧
      a.witness.payload = raw.extract (a.witness.offset + 8) a.witness.stop :=
  ⟨(decode_iff.mp decoded).2, a.complete, by rw [Blob.payload, a.complete], rfl⟩


end

variable {raw : ByteArray}
noncomputable def inputWord (r : Registered) (c : Fin 5) (j : Fin (widths r c)) : Fin Q :=
  r.input c j

noncomputable def compact (r : Registered) (raw : ByteArray) :
    Option (Argument raw (widths r)) := do
  let a ← decode raw (widths r)
  guard (∀ c j, inputWord r c j = a.inputs c j)
  return a

theorem compact_iff (r : Registered) {a : Argument raw (widths r)} :
    compact r raw = some a ↔ decode raw (widths r) = some a ∧ r.input = a.inputs := by
  unfold compact
  cases h : decode raw (widths r) with
  | none => simp
  | some b =>
    by_cases good : ∀ c j, inputWord r c j = b.inputs c j
    · simp [guard, good]
      rintro rfl
      exact funext fun c => funext (good c)
    · simp [guard, good]
      rintro rfl eq
      exact good fun c j => congrFun (congrFun eq c) j

#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.decode_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.original
#audit_axioms ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked.compact_iff

end ProtogaLattice.Akita.Fresh24.Pieces.V2.Linked
