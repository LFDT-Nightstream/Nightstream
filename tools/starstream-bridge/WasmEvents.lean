import WasmProjection
import EventCompression
import TraceRefinement

open ProtogaLattice.Exec.Memory (F natWord fieldModulus)
open TraceRefinement IoRows

namespace JointBridge.Wasm

open private HostRow HostRow.absorb HostRow.enter HostRow.exit HostRow.active HostRow.nextActive
  HostRow.chain HostRow.nextChain HostRow.saved HostRow.nextSaved HostRow.previous HostRow.block
  HostRow.sharedInput HostRow.sharedOutput Projection Projection.initial Projection.terminal
  Projection.steps stepCount hostColumns from WasmProjection
open private eventCompress from EventCompression

private def vector (n : Nat) (xs : List Nat) : Fin n → F :=
  fun i => natWord (xs.getD i.val 0)

private structure Cursor where
  chain : Digest
  saved : Digest
  inside : Bool

private def outer (s : Cursor) := if s.inside then s.saved else s.chain

private def encode (s : Cursor) := (List.ofFn s.chain, List.ofFn s.saved, s.inside)

private theorem encode_injective : Function.Injective encode := by
  rintro ⟨a,b,c⟩ ⟨d,e,f⟩ h
  simp only [encode, Prod.mk.injEq, List.ofFn_inj] at h
  obtain ⟨rfl,rfl,rfl⟩ := h
  rfl

private def before (r : HostRow) : Cursor :=
  ⟨vector 4 (HostRow.chain r), vector 4 (HostRow.saved r), HostRow.active r == 1⟩

private def after (r : HostRow) : Cursor :=
  ⟨vector 4 (HostRow.nextChain r), vector 4 (HostRow.nextSaved r), HostRow.nextActive r == 1⟩

private def carried (state : List Nat) : Cursor :=
  ⟨vector 4 (state.drop 22), vector 4 (state.drop 39), state[30]? == some 1⟩

private def previous (s : Cursor) (exit : Bool) := if exit then s.saved else s.chain

private def advance (s : Cursor) (enter exit absorb : Bool) (block : Block) : Cursor :=
  if enter then ⟨zeroDigest, s.chain, true⟩ else
    let prev := previous s exit
    ⟨if absorb then eventCompress prev block else prev, s.saved, s.inside && !exit⟩

private def emitted (s : Cursor) (exit absorb : Bool) (block : Block) : List Block :=
  if absorb && (!s.inside || exit) then [block] else []

private theorem advance_outer (s : Cursor) (enter exit absorb : Bool) (block : Block)
    (legal : (enter = true → s.inside = false ∧ absorb = false) ∧
      (exit = true → s.inside = true)) :
    outer (advance s enter exit absorb block) =
      foldBlocks eventCompress (outer s) (emitted s exit absorb block) := by
  cases s with
  | mk chain saved inside =>
    cases enter <;> cases exit <;> cases absorb <;> cases inside <;>
      simp_all [outer, advance, previous, emitted, foldBlocks]

private def message (r : HostRow) := vector 8 (HostRow.block r)

private def blocks (r : HostRow) :=
  emitted (before r) (HostRow.exit r == 1) (HostRow.absorb r == 1) (message r)

private def canonicalRow (r : HostRow) : Bool :=
  (hostColumns r).all (· < fieldModulus) &&
    [HostRow.chain r, HostRow.nextChain r, HostRow.saved r, HostRow.nextSaved r,
      HostRow.previous r, HostRow.sharedOutput r].all (·.length == 4) &&
    (HostRow.block r).length == 8 && (HostRow.sharedInput r).length == 12

private def checkRow (r : HostRow) : Bool :=
  let s := before r
  let enter := HostRow.enter r == 1
  let exit := HostRow.exit r == 1
  let absorb := HostRow.absorb r == 1
  let prev := previous s exit
  let next := advance s enter exit absorb (message r)
  decide (canonicalRow r = true ∧ ([HostRow.enter r, HostRow.exit r, HostRow.absorb r, HostRow.active r,
       HostRow.nextActive r].all (· ≤ 1)) = true ∧
    HostRow.previous r = (List.ofFn prev).map Fin.val ∧
    (absorb = true → HostRow.sharedInput r = HostRow.previous r ++ HostRow.block r ∧
      HostRow.sharedOutput r = HostRow.nextChain r) ∧
    ((enter = true → s.inside = false ∧ absorb = false) ∧ (exit = true → s.inside = true)) ∧
    encode (after r) = encode next)

private def checkRows (start : Cursor) (finish : Cursor) : List HostRow → Bool
  | [] => decide (encode start = encode finish)
  | r :: rs => decide (encode start = encode (before r)) && checkRow r &&
      checkRows (after r) finish rs

private theorem chain_fold (start finish : Cursor) (rs : List HostRow)
    (ok : checkRows start finish rs = true) :
    outer finish = foldBlocks eventCompress (outer start) (rs.flatMap blocks) := by
  induction rs generalizing start with
  | nil =>
    have same := encode_injective (of_decide_eq_true ok)
    subst start
    rfl
  | cons r rs ih =>
    simp only [checkRows, Bool.and_eq_true, decide_eq_true_eq] at ok
    obtain ⟨⟨first, row⟩, rest⟩ := ok
    obtain ⟨_, _, _, _, legal, next⟩ := of_decide_eq_true row
    have step : outer (after r) = foldBlocks eventCompress (outer (before r)) (blocks r) :=
      (congrArg outer (encode_injective next)).trans (advance_outer _ _ _ _ _ legal)
    rw [ih _ rest, step, encode_injective first]
    simp only [foldBlocks, List.flatMap_cons, List.foldl_append]

private def events (v : Projection) :=
  decodeGuestEvents ((Projection.steps v).flatMap blocks)

private def frame (xs : List Block) := xs.map List.ofFn

private def canonicalFrame (xs : List Block) :=
  decide (frame (guestEventBlocks (decodeGuestEvents xs)) = frame xs)

private def terminal (state : List Nat) : Bool :=
  state.length == 47 && state[3]? == some 1 &&
  [0, 1, 2, 14, 26, 29, 30].all (fun i => state[i]? == some 0)

private def checkEnds (initial output : List Nat) (root : Digest) : Bool :=
  let finish := carried output
  decide (initial.length = 47 ∧ ((initial ++ output).all (· < fieldModulus)) = true ∧
    initial[30]? = some 0 ∧ terminal output = true ∧
    encode (carried initial) = encode ⟨zeroDigest, zeroDigest, false⟩ ∧ finish.inside = false ∧
    List.ofFn finish.chain = List.ofFn root)

private def stream (v : Projection) := (Projection.steps v).flatMap blocks

private def checkChain (v : Projection) (root : Digest) : Bool :=
  checkEnds (Projection.initial v) (Projection.terminal v) root &&
    decide ((Projection.steps v).length = stepCount) &&
    checkRows (carried (Projection.initial v)) (carried (Projection.terminal v)) (Projection.steps v)

private def checkEvents (v : Projection) (root : Digest) : Bool :=
  checkChain v root && canonicalFrame (stream v)

private theorem rawFold (v : Projection) (root : Digest) (ok : checkChain v root = true) :
    terminal (Projection.terminal v) = true ∧
    (carried (Projection.terminal v)).chain = root ∧
    root = foldBlocks eventCompress zeroDigest (stream v) := by
  simp only [checkChain, Bool.and_eq_true] at ok
  obtain ⟨_, _, _, stopped, first, done, last⟩ := of_decide_eq_true ok.1.1
  have equal := List.ofFn_injective last
  have fold := chain_fold _ _ _ ok.2
  rw [encode_injective first] at fold
  simp only [outer, done, Bool.false_eq_true, ite_false] at fold
  exact ⟨stopped, equal, equal.symm.trans fold⟩

private theorem guestFold (v : Projection) (root : Digest) (ok : checkEvents v root = true) :
    terminal (Projection.terminal v) = true ∧
    (carried (Projection.terminal v)).chain = root ∧
    guestEventBlocks (events v) = stream v ∧
    root = guestCommitment eventCompress (events v) := by
  obtain ⟨checked, frameOk⟩ := Bool.and_eq_true_iff.mp ok
  obtain ⟨stopped, equal, fold⟩ := rawFold v root checked
  have full : guestEventBlocks (events v) = stream v :=
    List.map_injective_iff.mpr List.ofFn_injective (of_decide_eq_true frameOk)
  rw [← full] at fold
  exact ⟨stopped, equal, full, fold⟩

#print axioms advance_outer
#print axioms chain_fold
#print axioms rawFold
#print axioms guestFold

end JointBridge.Wasm
