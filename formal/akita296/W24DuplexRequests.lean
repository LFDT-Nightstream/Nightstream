import W24DuplexBounds
import W24EventCount
import W24Timeline

set_option autoImplicit false
set_option maxRecDepth 4096

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (SqueezeInput SqueezeInputs)
open NightstreamFPrime.Spec.Compression.Akita.Replay
open Replayer W24Link Work.Law

def snapshot (s : Duplex) (nonce : Option (Fin (2 ^ 64))) : SqueezeInput :=
  ⟨fun j => (s.lanes[j.val]?.getD 0).toFin, Fin.ofNat 137 s.squeezePos, nonce⟩

def readInput (q : SqueezeInput) (n : ℕ) : ByteArray :=
  let d : Duplex := { lanes := Array.ofFn fun j => UInt64.ofFin (q.lanes j)
                      squeezePos := q.cursor.val
                      absorbPos := 0 }
  (d.squeeze n).1

theorem read_snapshot (s : Duplex) (nonce : Option (Fin (2 ^ 64)))
    (bound : DuplexBound s) (concrete : s.ideal = none) (n : ℕ) :
    readInput (snapshot s nonce) n = (s.squeeze n).1 := by
  have same : (Array.ofFn fun j => UInt64.ofFin ((snapshot s nonce).lanes j)) = s.lanes := by
    apply Array.ext
    · rw [Array.size_ofFn, bound.1]
    · intro i hi hi'
      rw [Array.getElem_ofFn]
      simp [snapshot, getElem?_pos s.lanes i hi']
  have pos : (snapshot s nonce).cursor.val = s.squeezePos := by
    exact Nat.mod_eq_of_lt (Nat.lt_succ_of_le bound.2.2)
  rw [readInput, same, pos]
  simp only [Duplex.squeeze, concrete]
  split <;> rfl

def requestSponge (ms : Array Message) (s : Replayer) : Op → Duplex
  | .work .. => s.sponge.absorb (le64 (Work.nonce ms s))
  | _ => s.sponge

/-- Akita (ePrint 2026/1983), Proposition 10.3, and Replay.Replayer.runFrom_next. -/
def workLabel (pub : Public) (ms : Array Message) (x : Op × ℕ) : Option (Fin (2 ^ 64)) :=
  match x.1 with
  | .work .. =>
    let next := ((pub.ops.zipIdx.toList.take x.2).filter (·.1.reads)).length
    some (Fin.ofNat _ (Work.nonce ms {channelStart pub with next}))
  | _ => none

def recordInputs (pub : Public) (proof : ByteArray) (ms : Array Message) :
    List (Op × ℕ) → Replayer → List SqueezeInput
  | [], _ => []
  | x :: xs, s =>
    let next := ((step pub proof ms x.2 x.1).run.run s).2
    let rest := recordInputs pub proof ms xs next
    if Timeline.charge x.1 = 1 then
      snapshot (requestSponge ms s x.1) (workLabel pub ms x) :: rest
    else rest

def concreteChannel (pub : Public) : Public :=
  {pub with sponge := Duplex.empty, digest := Keccak.sha3_256}

def inputs (pub : Public) (proof : ByteArray) (ms : Array Message) : List SqueezeInput :=
  let body := concreteChannel pub
  recordInputs body proof ms body.ops.zipIdx.toList (channelStart body)

def block (qs : List SqueezeInput) (i : Stage) : SqueezeInputs :=
  fun d => if d.val ≤ 1 ∨ stage i = 150 ∧ d.val = 2 then qs[Timeline.offset i + d.val]? else none

def atPage (pub : Public) (proof : ByteArray) (ms : Array Message) (k : ℕ) : SqueezeInputs :=
  if k < 75 then fun _ => none else block (inputs pub proof ms) (Fin.ofNat 493 (k - 75))

theorem at_stage (pub : Public) (proof : ByteArray) (ms : Array Message) (i : Stage) :
    atPage pub proof ms (stage i) = block (inputs pub proof ms) i := by
  have sub : Fin.ofNat 493 (stage i - 75) = i :=
    Fin.ext (by simp [stage, Fin.ofNat, Nat.mod_eq_of_lt i.isLt])
  rw [atPage, ite_eq_right (by unfold stage; omega), sub]

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.read_snapshot
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses.at_stage
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.Responses
