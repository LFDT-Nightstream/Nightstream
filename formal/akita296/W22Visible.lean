import W22VisibleFields

/-! # Local W22 pages before the response draw -/

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 300000

namespace ProtogaLattice.Akita.W22.Native.Stage

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer
open Fresh24.W24Link (Row)
open Fresh24.W24Link.Work (state)
open Fresh24.W24Terminal (Last)

noncomputable section

variable {E : Type} [Field E] [Algebra Zq E] [Degree2 E]
    {pub other : Public} {proof : ByteArray} {ms : Array Message} {k : ℕ}
    {full : Array Fq} {z : Array ℤ}
    {ideal : Option (List Duplex.Event → ℕ → ByteArray)}

def localPages (pub : Public) (proof : ByteArray) (ms : Array Message)
    (row : Row E 4 6 5 7) (hidden : Last) (k : ℕ) :=
  pages ⟨localFold pub proof ms k, localLast pub proof ms k, row, hidden, #[]⟩ k

private theorem past (layout : pub.layout = Registered.layout) (proof : ByteArray) (ms : Array Message)
    {i : Fin 6} (le : foldCut i ≤ index k) :
    localFold pub proof ms k i = foldState pub proof ms i := by
  rw [localFold, min_eq_right le, foldState, layout]
  rfl

theorem localPages_eq [Fintype E] [DecidableEq E] (cp : Checkpoints E pub proof ms full z)
    (row : Row E 4 6 5 7) (hidden : Last) (hi : k < 507) :
    localPages pub proof ms row hidden k =
      pages ⟨foldState pub proof ms, lastState pub proof ms, row, hidden, z⟩ k := by
  have opens := localOpening cp.layout cp.scripted hi proof ms
  have commits := localHandle cp.layout cp.scripted hi proof ms
  have tensors := localTensor (E := E) cp.layout cp.scripted hi proof ms
  apply causal
  refine ⟨fun h => ⟨rfl, opens 0 h⟩, commits 0, fun h => ⟨opens 1 h, ?_⟩, commits 1,
    fun h => ⟨opens 2 h, ?_⟩, commits 2, fun h => ⟨opens 3 h, tensors .third h⟩, commits 3,
    fun h => ⟨opens 4 h, tensors .fourth h⟩, commits 4, fun h => ⟨opens 5 h, tensors .fifth h⟩,
    fun h => ⟨(localState cp.layout cp.scripted hi proof ms h).1, rfl⟩,
    fun h => ⟨localTerminalTensor cp.layout cp.scripted hi proof ms h,
      (localPartials cp.layout cp.scripted hi proof ms h).1, rfl⟩, fun h => (hi.not_ge h).elim⟩
  · exact congrArg (fun s => Fresh24.W24Link.foldResult E s 0)
      (past cp.layout proof ms (i := 0) (earlier.1.trans (index_mono h hi)))
  · exact congrArg (fun s => Fresh24.W24Link.foldResult E s 1)
      (past cp.layout proof ms (i := 1) (earlier.2.trans (index_mono h hi)))

theorem localPages_replace (row : Row E 4 6 5 7) {a b : Last}
    (same : ∀ off ≤ index k, state other proof ms off = reideal (state pub proof ms off) ideal)
    (rows : 413 ≤ k → a.t = b.t) (partialEq : 506 ≤ k → a.e = b.e) :
    localPages other proof ms row a k = localPages pub proof ms row b k := by
  have folds : localFold other proof ms k =
      fun j => reideal (localFold pub proof ms k j) ideal :=
    funext fun j => same _ (min_le_left _ (foldCut j))
  have last : localLast other proof ms k = reideal (localLast pub proof ms k) ideal :=
    same _ le_rfl
  unfold localPages
  rw [folds, last]
  generalize localFold pub proof ms k = f, localLast pub proof ms k = l
  apply causal
  exact ⟨fun _ => ⟨rfl, rfl⟩, fun _ => rfl, fun _ => ⟨rfl, rfl⟩,
    fun _ => rfl, fun _ => ⟨rfl, rfl⟩, fun _ => rfl, fun _ => ⟨rfl, rfl⟩,
    fun _ => rfl, fun _ => ⟨rfl, rfl⟩, fun _ => rfl, fun _ => ⟨rfl, rfl⟩,
    fun h => ⟨rfl, rows h⟩, fun h => ⟨rfl, rfl, partialEq h⟩, fun _ => rfl⟩

theorem localPages_withDigest (layout : pub.layout = Registered.layout)
    (scripted : script pub.layout pub.plan = .ok pub.ops)
    (digest : ByteArray → ByteArray) (proof : ByteArray) (ms : Array Message)
    (row : Row E 4 6 5 7) (hidden : Last) (k : ℕ) :
    localPages (pub.withDigest digest) proof ms row hidden k =
      localPages pub proof ms row hidden k := by
  have folds : localFold (pub.withDigest digest) proof ms k = localFold pub proof ms k :=
    funext fun j => state_withDigest layout scripted digest proof ms
      ((min_le_left _ (foldCut j)).trans (index_le k))
  have last : localLast (pub.withDigest digest) proof ms k = localLast pub proof ms k :=
    state_withDigest layout scripted digest proof ms (index_le k)
  unfold localPages
  rw [folds, last]

theorem beforeResponse (x : Source E) (z' : Array ℤ) (hi : k < 507) :
    pages { x with z := z' } k = pages x k := by
  apply causal
  exact ⟨fun _ => ⟨rfl, rfl⟩, fun _ => rfl, fun _ => ⟨rfl, rfl⟩,
    fun _ => rfl, fun _ => ⟨rfl, rfl⟩, fun _ => rfl, fun _ => ⟨rfl, rfl⟩,
    fun _ => rfl, fun _ => ⟨rfl, rfl⟩, fun _ => rfl, fun _ => ⟨rfl, rfl⟩,
    fun _ => ⟨rfl, rfl⟩, fun _ => ⟨rfl, rfl, rfl⟩, fun h => (hi.not_ge h).elim⟩

end
end ProtogaLattice.Akita.W22.Native.Stage

#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localPages_eq
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localPages_replace
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.localPages_withDigest
#audit_axioms ProtogaLattice.Akita.W22.Native.Stage.beforeResponse
