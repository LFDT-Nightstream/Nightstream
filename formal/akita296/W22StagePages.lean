import W22NativeCheckpoints
import W22Levels
import W24CanonicalDataPages

/-! # W22 opening data at each public stage -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1800000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (Row foldResult tensorResult blank)
open Fresh24.W24Link.CanonicalData (unpack)
open Fresh24.W24Terminal (Last)

noncomputable section

structure Source (E : Type) where
  state : Fin 6 → Replayer
  last : Replayer
  row : Row E 4 6 5 7
  hidden : Last
  z : Array ℤ

def opening (state : Fin 6 → Replayer) (j : Fin 6) :=
  ((state j).fields.get? ⟨j, "opening_payload", none⟩).getD #[]

def handle (state : Fin 6 → Replayer) (j : Fin 6) :=
  ((state j).fields.get? ⟨j.val - 1, "next_witness", none⟩).getD #[]

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]

private def release {A : Type} (k start : ℕ) (empty value : A) := if start ≤ k then value else empty

def tensorRow {a c b : ℕ} (t : List E × E × E) : Row E a 0 c b := unpack (t.1, t.2.2)

def pages (x : Source E) (k : ℕ) : Data E where
  opening₀ := release k 71 (fun _ => 0) (payloadOf root.chain _ _ (opening x.state 0))
  row₀ := release k 71 (blank E) x.row
  commit₁ := release k 72 (fun _ => 0) (payloadOf level₁.shape.chain _ _ (handle x.state 1))
  opening₁ := release k 123 (fun _ => 0) (payloadOf level₁.opening.chain _ _ (opening x.state 1))
  row₁ := release k 123 (blank E) (unpack (foldResult E (x.state 0) 0))
  commit₂ := release k 124 (fun _ => 0) (payloadOf level₂.shape.chain _ _ (handle x.state 2))
  opening₂ := release k 171 (fun _ => 0) (payloadOf level₂.opening.chain _ _ (opening x.state 2))
  row₂ := release k 171 (blank E) (unpack (foldResult E (x.state 1) 1))
  commit₃ := release k 172 (fun _ => 0) (payloadOf trace₃.shape.chain _ _ (handle x.state 3))
  opening₃ := release k 237 (fun _ => 0) (payloadOf trace₃.opening.chain _ _ (opening x.state 3))
  row₃ := release k 237 (blank E) (tensorRow (tensorResult E (x.state 3) 2))
  scale₃ := release k 237 0 ((tensorResult E (x.state 3) 2).2.1)
  commit₄ := release k 238 (fun _ => 0) (payloadOf trace₄.shape.chain _ _ (handle x.state 4))
  opening₄ := release k 318 (fun _ => 0) (payloadOf trace₄.opening.chain _ _ (opening x.state 4))
  row₄ := release k 318 (blank E) (tensorRow (tensorResult E (x.state 4) 3))
  scale₄ := release k 318 0 ((tensorResult E (x.state 4) 3).2.1)
  commit₅ := release k 319 (fun _ => 0) (payloadOf trace₅.shape.chain _ _ (handle x.state 5))
  opening₅ := release k 412 (fun _ => 0) (payloadOf trace₅.opening.chain _ _ (opening x.state 5))
  row₅ := release k 412 (blank E) (tensorRow (tensorResult E (x.state 5) 4))
  scale₅ := release k 412 0 ((tensorResult E (x.state 5) 4).2.1)
  state := release k 413 0 (stateOf terminal (terminalMessagesIn x.last 6) x.hidden.t)
  rowL := release k 506 (blank E) (tensorRow (tensorResult E x.last 5))
  scaleL := release k 506 0 ((tensorResult E x.last 5).2.1)
  partials := release k 506 0 (partialsOf terminal (terminalMessagesIn x.last 6) x.hidden.e)
  response := release k 507 0 (zSource terminal x.z)

structure Visible (x y : Source E) (k : ℕ) : Prop where
  root : 71 ≤ k → x.row = y.row ∧ opening x.state 0 = opening y.state 0
  first : 72 ≤ k → handle x.state 1 = handle y.state 1
  row₁ : 123 ≤ k → opening x.state 1 = opening y.state 1 ∧
    foldResult E (x.state 0) 0 = foldResult E (y.state 0) 0
  second : 124 ≤ k → handle x.state 2 = handle y.state 2
  row₂ : 171 ≤ k → opening x.state 2 = opening y.state 2 ∧
    foldResult E (x.state 1) 1 = foldResult E (y.state 1) 1
  third : 172 ≤ k → handle x.state 3 = handle y.state 3
  row₃ : 237 ≤ k → opening x.state 3 = opening y.state 3 ∧
    tensorResult E (x.state 3) 2 = tensorResult E (y.state 3) 2
  fourth : 238 ≤ k → handle x.state 4 = handle y.state 4
  row₄ : 318 ≤ k → opening x.state 4 = opening y.state 4 ∧
    tensorResult E (x.state 4) 3 = tensorResult E (y.state 4) 3
  fifth : 319 ≤ k → handle x.state 5 = handle y.state 5
  row₅ : 412 ≤ k → opening x.state 5 = opening y.state 5 ∧
    tensorResult E (x.state 5) 4 = tensorResult E (y.state 5) 4
  state : 413 ≤ k → (terminalMessagesIn x.last 6).t = (terminalMessagesIn y.last 6).t ∧
    x.hidden.t = y.hidden.t
  terminal : 506 ≤ k → tensorResult E x.last 5 = tensorResult E y.last 5 ∧
    (terminalMessagesIn x.last 6).e = (terminalMessagesIn y.last 6).e ∧ x.hidden.e = y.hidden.e
  response : 507 ≤ k → x.z = y.z

private theorem release_eq {A : Type} {k n : ℕ} {empty a b : A} (same : n ≤ k → a = b) :
    release k n empty a = release k n empty b := by
  unfold release
  split
  · exact same ‹_›
  · rfl

attribute [local irreducible] release

theorem causal {x y : Source E} {k : ℕ} (same : Visible x y k) : pages x k = pages y k := by
  unfold pages
  rw [Data.mk.injEq]
  repeat' apply And.intro
  all_goals apply release_eq; intro h
  · simp only [(same.root h).2]
  · simp only [(same.root h).1]
  · simp only [same.first h]
  · simp only [(same.row₁ h).1]
  · simp only [(same.row₁ h).2]
  · simp only [same.second h]
  · simp only [(same.row₂ h).1]
  · simp only [(same.row₂ h).2]
  · simp only [same.third h]
  · simp only [(same.row₃ h).1]
  · simp only [(same.row₃ h).2]
  · simp only [(same.row₃ h).2]
  · simp only [same.fourth h]
  · simp only [(same.row₄ h).1]
  · simp only [(same.row₄ h).2]
  · simp only [(same.row₄ h).2]
  · simp only [same.fifth h]
  · simp only [(same.row₅ h).1]
  · simp only [(same.row₅ h).2]
  · simp only [(same.row₅ h).2]
  · funext i r
    simp only [stateOf, (same.state h).1, (same.state h).2]
  · simp only [(same.terminal h).1]
  · simp only [(same.terminal h).1]
  · funext i
    simp only [partialsOf, (same.terminal h).2.1, (same.terminal h).2.2]
  · simp only [same.response h]

end
end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.causal
