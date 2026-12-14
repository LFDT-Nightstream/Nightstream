import W22Prefix
import K30ScheduleAll
import W22ReplayKey

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1500000

namespace ProtogaLattice.Akita.K30.Change.Wire.Opening

open NightstreamFPrime.Spec.Compression.Akita
open Replay K30V29W29
open private W22.Registered.runs from W22ReplayKey

def layout : Layout :=
  let R := rowLevel K30V29W29.schedule
  assemble [ofBatch (groupOrder 3) root (R 0) (family 0) rootVars rootBatch
        (root.shape 0).openingBase true quotientDigits₀,
      ofBatch (groupOrder 2) level₁ (R 1) (family 1) vars₁ batch₁
        (level₁.shape 0).openingBase false quotientDigits,
      ofLevel level₂ (R 2) (family 2 0) (digits := quotientDigits),
      ofLevel level₃ (R 3) (family 3 0) norm₃, ofLevel level₄ (R 4) (family 4 0) norm₄,
      ofLevel level₅ (R 5) (family 5 0) norm₅, ofLevel level₆ (R 6) (family 6 0) norm₆]
    setupVars terminal (family 7 0) normTerminal.limit 24576 8

def grinding : Array Run := (W22.Registered.runs (skeleton layout) (planRules layout)).toArray

def program : Except String (Array Op) := script layout grinding

def sparseStages : List ℕ := [166, 252, 308, 380, 465, 546, 640, 734]

structure Frame where
  fields : Array Fq := #[]
  exts : List (String × Array Ext) := []
  energy : Option ℕ := none
  response : Fin 4096 := 0
  work : UInt64 := 0
  digest : ByteArray := .empty
  payload : ByteArray := .empty
  deriving Inhabited

structure Written where
  frames : Array Frame
  count : frames.size = 571

def Written.atStage (x : Written) (k : ℕ) : Frame :=
  if 165 ≤ k then x.frames[k-165]?.getD {} else {}

def Written.nonce (x : Written) (k : ℕ) : UInt64 := (x.atStage k).work

private def push (p : Array Frame × Frame) (entry : Op × Message) :
    Option (Array Frame × Frame) := do
  let (done, f) := p
  match entry.1, entry.2.data with
  | .exts key _, .exts a => return (done, { f with exts := f.exts ++ [(key.site, a)] })
  | .integer _, .integer e =>
    guard (e ≤ 3050574770)
    return (done, { f with energy := some e })
  | .fields _ _, .fields a => return (done, { f with fields := a })
  | .digest _, .bytes v => return (done, { f with digest := v })
  | .bounded _ _, .bytes v => return (done, { f with payload := v })
  | .foldNonce level _, .nonce n valid =>
    guard (valid && sparseStages[level]? == some (165 + done.size))
    if h : n < 4096 then return (done, { f with response := ⟨n,h⟩ })
    else none
  | .work _ _ bits, .nonce n valid =>
    guard (valid && 0 < bits && bits ≤ 57 && n < 2 ^ (bits+7))
    return (done.push { f with work := n.toUInt64 }, {})
  | _, _ => none

def collect (ops : Array Op) (msgs : Array Message) : Option Written := do
  let inputs := ops.filter Op.reads
  guard (inputs.size == msgs.size)
  let (done, last) ← (inputs.zip msgs).foldlM push (#[], {})
  if h : (done.push last).size = 571 then some ⟨done.push last,h⟩ else none

def readOpening (bs : ByteArray) : Option Written := do
  let ops ← program.toOption
  let (msgs, rest) ← (Replay.decode ops bs).toOption
  guard (rest == 0)
  collect ops msgs

theorem readOpening_spec {bs : ByteArray} {x : Written} (h : readOpening bs = some x) :
    ∃ ops msgs, program = .ok ops ∧ Replay.decode ops bs = .ok (msgs,0) ∧
      collect ops msgs = some x := by
  unfold readOpening at h
  obtain ⟨ops, op, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨⟨msgs, n⟩, raw, h⟩ := Option.bind_eq_some_iff.mp h
  have noRest : n = 0 := by
    by_contra ne
    simp [guard, ne] at h
  subst n
  exact ⟨ops, msgs, by cases eq : program <;> simp_all [Except.toOption], by cases eq : Replay.decode ops bs <;> simp_all [Except.toOption],
    by simpa [guard] using h⟩

end ProtogaLattice.Akita.K30.Change.Wire.Opening

#audit_axioms ProtogaLattice.Akita.K30.Change.Wire.Opening.readOpening_spec
