import ProtogaLattice.Implementation.Folding.TwoSlot.Capture
import ProtogaLattice.Proofs.Folding.TwoSlot.Work

/-! # Executable checks for slot selection, rejection and a refresh of the refresh slot -/

namespace ProtogaLattice.Tests.ExecTwoSlotReader
open ProtogaLattice.Exec ProtogaLattice.Exec.TwoSlot ProtogaLattice.Protocols.TwoSlot

def key : Key 1 1 := #v[#v[1]]
def coins : Block 10 := Vector.ofFn fun i => if i.val = 0 then 2 else -1
def input : Input 1 := ⟨#v[1], 1, coins⟩

def sample (cap n : ℕ) : Capture 1 1 :=
  record key cap (initial 1) (List.replicate n input)

def run (cap : ℕ) (t : Capture 1 1) :=
  extract key cap t.last t.frames t.mixed

def agrees (cap n : ℕ) : Bool :=
  run cap (sample cap n) == some (List.replicate n input.fresh)

def boundary : Bool :=
  let t := sample 2 12
  t.last.schedule == ⟨.refresh, ⟨0, 0⟩⟩ && t.last.refresh == #v[(-2 : Word)] &&
  run 2 t == some (List.replicate 12 input.fresh) &&
  (run 2 { t with last := { t.last with light := #v[1] } }).isNone &&
  (run 2 { t with last := { t.last with refresh := #v[0] } }).isNone

def malformed : Bool :=
  let t := sample 2 1
  match t.frames with
  | [f] =>
    let reject := fun frame => (run 2 { t with frames := [frame] }).isNone
    reject { f with source := .refresh } &&
    reject { f with mode := .refresh coins } &&
    reject { f with challenge := 0 } &&
    reject { f with challenge := 3 } &&
    reject { f with fresh := #v[0] } &&
    reject { f with post := #v[0] } &&
    (run 2 { t with mixed := [] }).isNone &&
    (run 2 { t with mixed := t.mixed ++ t.mixed }).isNone &&
    (run 2 { t with mixed := [#v[0]] }).isNone
  | _ => false

def rejectNonTernary : Bool :=
  let t := record key 2 (initial 1) [{ input with fresh := #v[2] }]
  (run 2 t).isNone

def polynomialChallenge : Bool :=
  let c : Word := RqC.ofFn fun i => if i.val < 2 then 1 else 0
  let x : Input 1 := { input with challenge := c }
  let t := record key 64 (initial 1) [x]
  run 64 t == some [input.fresh]

def rejectWrongSlot : Bool :=
  let t := sample 2 12
  match t.frames.reverse with
  | f :: fs =>
    f.source == .refresh &&
    (run 2 { t with frames := ({ f with source := .light } :: fs).reverse }).isNone
  | [] => false

#guard agrees 2 0
#guard polynomialChallenge
#guard rejectWrongSlot
#guard boundary
#guard agrees 2 13
#guard malformed
#guard rejectNonTernary

end ProtogaLattice.Tests.ExecTwoSlotReader
