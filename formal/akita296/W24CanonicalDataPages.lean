import W24CanonicalDataHeld

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 2400000

namespace ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open W24Terminal

noncomputable section

section

variable {E : Type} [Zero E] {a b c k : ℕ}

def unpack (x : List E × E) : Row E a b c k :=
  let r := x.1
  ⟨fun i => (r.take a).getD i 0,
    fun i => ((r.drop a).take b).getD i 0,
    fun i => (((r.drop a).drop b).take c).getD i 0,
    fun i => (((r.drop a).drop b).drop c).getD i 0, x.2⟩

theorem unpack_result (x : List E × E) (h : x.1.length = a + (b + (c + k))) :
    (unpack x : Row E a b c k).result = x := by
  have ha : (x.1.take a).length = a := by rw [List.length_take]; omega
  have hb : ((x.1.drop a).take b).length = b := by simp only [List.length_take, List.length_drop]; omega
  have hc : (((x.1.drop a).drop b).take c).length = c := by
    simp only [List.length_take, List.length_drop]; omega
  have hk : (((x.1.drop a).drop b).drop c).length = k := by simp only [List.length_drop]; omega
  simp only [Row.result, Row.coords, unpack, Extract.ofFn_getD ha, Extract.ofFn_getD hb,
    Extract.ofFn_getD hc, Extract.ofFn_getD hk, List.take_append_drop]

theorem unpack_tensor (x : List E × E × E) (h : x.1.length = a + (c + k)) :
    (unpack (x.1, x.2.2) : Row E a 0 c k).tensor x.2.1 = x := by
  have point := congrArg Prod.fst (unpack_result (a := a) (b := 0) (c := c) (k := k)
    (x.1, x.2.2) (by rw [Nat.zero_add]; exact h))
  simp only [Row.result, Row.coords, List.ofFn_zero, List.nil_append] at point
  rw [Row.tensor, point]
  rfl

def initial (row : Row E 3 7 7 7) : Data E where
  opening₀ := fun _ => 0
  row₀ := row
  commit₁ := fun _ => 0
  opening₁ := fun _ => 0
  prefixRow := blank E
  witnessRow := blank E
  weight := 0
  commit₂ := fun _ => 0
  opening₂ := fun _ => 0
  row₂ := blank E
  commit₃ := fun _ => 0
  opening₃ := fun _ => 0
  row₃ := blank E
  scale₃ := 0
  commit₄ := fun _ => 0
  opening₄ := fun _ => 0
  row₄ := blank E
  scale₄ := 0
  commit₅ := fun _ => 0
  opening₅ := fun _ => 0
  row₅ := blank E
  scale₅ := 0
  state := 0
  rowL := blank E
  scaleL := 0
  partials := 0
  response := 0

end

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
  (pub : Public) (proof : ByteArray) (messages : Array Replay.Message)

def current (k : ℕ) := Work.state pub proof messages (Work.index k)

def handle (j : Fin 5) (S : Shape) : S.Payload :=
  payloadOf S.chain _ _ (((current pub proof messages (commitPage j)).fields.get?
    ⟨j, "next_witness", none⟩).getD #[])

def opening (j : Fin 6) :=
  ((current pub proof messages (openPage j)).fields.get? ⟨j, "opening_payload", none⟩).getD #[]

def fromLog (log : Log) (z : Array ℤ) (row : Row E 3 7 7 7) (k : ℕ) : Data E :=
  if k < 75 then initial (blank E) else
  let a := { initial row with opening₀ := payloadOf root.chain _ _ (opening pub proof messages 0) }
  if k < 76 then a else
  let b := { a with commit₁ := handle pub proof messages 0 (offload.shape 1) }
  if k < 149 then b else
  let c := { b with
    opening₁ := payloadOf offload.chain _ _ (opening pub proof messages 1)
    prefixRow := unpack (prefixResult E (foldState pub proof messages 0))
    witnessRow := unpack (foldResult E (foldState pub proof messages 0) 0) }
  if k < 150 then c else
  let d := { c with weight := fun g => ((recordedIn (current pub proof messages 150)
    ⟨1, "row_coefficients", none⟩).getD g.val Ext.zero).into }
  if k < 151 then d else
  let e := { d with commit₂ := handle pub proof messages 1 packing.shape }
  if k < 223 then e else
  let f := { e with
    opening₂ := payloadOf packing.opening.chain _ _ (opening pub proof messages 2)
    row₂ := unpack (foldResult E (foldState pub proof messages 1) 1) }
  if k < 224 then f else
  let g := { f with commit₃ := handle pub proof messages 2 trace₃.shape }
  if k < 310 then g else
  let x := tensorResult E (current pub proof messages 310) 2
  let h := { g with
    opening₃ := payloadOf trace₃.opening.chain _ _ (opening pub proof messages 3)
    row₃ := unpack (x.1, x.2.2)
    scale₃ := x.2.1 }
  if k < 311 then h else
  let i := { h with commit₄ := handle pub proof messages 3 trace₄.shape }
  if k < 395 then i else
  let x := tensorResult E (current pub proof messages 395) 3
  let j := { i with
    opening₄ := payloadOf trace₄.opening.chain _ _ (opening pub proof messages 4)
    row₄ := unpack (x.1, x.2.2)
    scale₄ := x.2.1 }
  if k < 396 then j else
  let l := { j with commit₅ := handle pub proof messages 4 trace₅.shape }
  if k < 473 then l else
  let x := tensorResult E (current pub proof messages 473) 4
  let m := { l with
    opening₅ := payloadOf trace₅.opening.chain _ _ (opening pub proof messages 5)
    row₅ := unpack (x.1, x.2.2)
    scale₅ := x.2.1 }
  if k < 474 then m else
  let o := { m with state := stateFrom log (atStage pub proof messages 399) }
  if k < 567 then o else
  let p := at567 pub proof messages log o
  if k < 568 then p else { p with response := zSource terminal z }

def pages (full : Array Fq) (z : Array ℤ) (row : Row E 3 7 7 7) :=
  fromLog pub proof messages (completion pub (before pub proof messages) full) z row

theorem carry (log : Log) (z : Array ℤ) (row : Row E 3 7 7 7) :
    PageCarry id (fromLog pub proof messages log z row) :=
  ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl⟩

theorem fromLog_row75 (log : Log) (z : Array ℤ) (row : Row E 3 7 7 7) :
    (fromLog pub proof messages log z row 75).row₀ = row := rfl

theorem row75 (full : Array Fq) (z : Array ℤ) (row : Row E 3 7 7 7) :
    (pages pub proof messages full z row 75).row₀ = row := rfl

theorem fromLog_at75 (log : Log) (z : Array ℤ) (row : Row E 3 7 7 7)
    {zMax rice : ℕ} (layout : pub.layout = layout24 zMax rice)
    (scripted : script pub.layout pub.plan = .ok pub.ops) :
    fromLog pub proof messages log z row 75 =
      { initial row with opening₀ := rootOpening pub proof messages } := by
  unfold rootOpening
  erw [open_eq layout scripted proof messages 0]
  rfl

theorem before_response (log : Log) (z z' : Array ℤ) (row : Row E 3 7 7 7)
    (k : ℕ) (h : k < 568) :
    fromLog pub proof messages log z row k = fromLog pub proof messages log z' row k := by
  unfold fromLog
  simp only [ite_eq_left h]

theorem before_log (log log' : Log) (z z' : Array ℤ) (row : Row E 3 7 7 7)
    (k : ℕ) (h : k < 474) :
    fromLog pub proof messages log z row k = fromLog pub proof messages log' z' row k := by
  unfold fromLog
  simp only [ite_eq_left h]

#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.unpack_result
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.unpack_tensor
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.carry
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.fromLog_row75
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.row75
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.fromLog_at75
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.before_response
#audit_axioms ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData.before_log

end
end ProtogaLattice.Akita.Fresh24.W24Link.CanonicalData
