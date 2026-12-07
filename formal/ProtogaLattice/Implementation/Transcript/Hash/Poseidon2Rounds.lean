import ProtogaLattice.Implementation.Transcript.Hash.Poseidon2
import Mathlib.Data.ZMod.Defs

/-!
# Poseidon2's rounds over any scalar action, and the run that records each S-box's input

DR-009 (`paper/decisions/DR-009-field-circuits-golden-vector.md`, item 3) and DR-018 (Phase 6a).
`Implementation.Transcript.Hash.Poseidon2`'s permutation, split into its parts so that both the field circuit
(`Implementation.CCS.Computation.Poseidon2`) and the circuit framework's witness language (`Implementation.Circuits.Rows.Basic`) can use
them without the run verifier.

* `externalG`, `internalG`: the linear layers over any scalar action, so the same code runs on field
  elements and on linear forms.
* `isFull`, `sboxIn`, `layer`: whether round `r` is full, its S-box inputs and its linear layer.
* `traceRun P x`: the permutation run on `x`, recording each S-box's input.
-/

namespace ProtogaLattice.Exec.Poseidon2

variable {q : ℕ} [NeZero q]

/-! ## The linear layers over a scalar action -/

section Generic

variable {α β : Type*} [Add α] [Zero α] [Add β] [Zero β]

/-- Plonky3's `M_4 = circ(2, 3, 1, 1)` with the scalar action `sm`. -/
def m4G (sm : Fin q → α → α) : List α → List α
  | [x0, x1, x2, x3] =>
    [sm 2 x0 + sm 3 x1 + x2 + x3, x0 + sm 2 x1 + sm 3 x2 + x3,
      x0 + x1 + sm 2 x2 + sm 3 x3, sm 3 x0 + x1 + x2 + sm 2 x3]
  | other => other

/-- The sum of a list. -/
def sumG (xs : List α) : α :=
  xs.foldl (· + ·) 0

/-- `M_4` on each block of four. -/
def blocksG (sm : Fin q → α → α) (s : List α) : List (List α) :=
  (List.range (s.length / 4)).map fun b => m4G sm ((s.drop (4 * b)).take 4)

/-- For each position in a block, the sum over the blocks. -/
def sumsG (blocks : List (List α)) : List α :=
  (List.range 4).map fun i => sumG (blocks.map fun blk => blk.getD i 0)

/-- `M_E` with the scalar action `sm`, as `external`. -/
def externalG (sm : Fin q → α → α) (s : List α) : List α :=
  (blocksG sm s).flatMap fun blk =>
    (List.range 4).map fun i => blk.getD i 0 + (sumsG (blocksG sm s)).getD i 0

/-- `M_I` with the scalar action `sm`, as `internal`. -/
def internalG (sm : Fin q → α → α) (diagonal : List ℕ) (s : List α) : List α :=
  let total := sumG s
  (List.range s.length).map fun i => total + sm (Fin.ofNat q (diagonal.getD i 0)) (s.getD i 0)

end Generic

section Rounds

variable {α : Type*} [Add α] [Zero α]

/-- Whether round `r` is a full round. -/
def isFull (P : Params) (r : ℕ) : Prop :=
  r < P.fullRounds / 2 ∨ P.fullRounds / 2 + P.partialRounds ≤ r

instance (P : Params) (r : ℕ) : Decidable (isFull P r) :=
  inferInstanceAs (Decidable (_ ∨ _))

/-- Round `r`'s S-box inputs on the state `s`, with `addC` adding a round constant: every element
in a full round, element `0` in a partial round. -/
def sboxIn (addC : α → Fin q → α) (P : Params) (r : ℕ) (s : List α) : List α :=
  let consts := P.roundConstants.getD r []
  if isFull P r then (List.range s.length).map fun i => addC (s.getD i 0) (Fin.ofNat q (consts.getD i 0))
  else [addC (s.getD 0 0) (Fin.ofNat q (consts.getD 0 0))]

/-- Round `r`'s linear layer on the S-box outputs `ys`, the other elements of `s` passing through
a partial round: `M_E` after a full round, `M_I` after a partial one. -/
def layer (sm : Fin q → α → α) (P : Params) (r : ℕ) (s ys : List α) : List α :=
  if isFull P r then externalG sm ys
  else internalG sm P.diagonal ((List.range s.length).map fun i => if i = 0 then ys.getD 0 0 else s.getD i 0)

end Rounds

/-! ## The run on values -/

/-- Round `r` on values, recording each S-box's input. -/
def traceRound (P : Params) (r : ℕ) (st : List (Fin q) × List (Fin q)) :
    List (Fin q) × List (Fin q) :=
  let a := sboxIn (· + ·) P r st.1
  (layer (· * ·) P r st.1 (a.map fun y => pow y P.alpha), st.2 ++ a)

/-- The run on `x` after `n` rounds: the state and every S-box's input. -/
def traceAt (P : Params) (x : List (Fin q)) (n : ℕ) : List (Fin q) × List (Fin q) :=
  (List.range n).foldl (fun st r => traceRound P r st) (external x, [])

/-- The run on `x`: the final state and every S-box's input. -/
def traceRun (P : Params) (x : List (Fin q)) : List (Fin q) × List (Fin q) :=
  traceAt P x (P.fullRounds + P.partialRounds)

end ProtogaLattice.Exec.Poseidon2
