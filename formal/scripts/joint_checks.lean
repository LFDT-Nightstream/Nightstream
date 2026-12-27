import scripts.Create.JointOrderedEquivalence
import scripts.Create.JointAssignment

open CreateHistory CreateHistory.JointCircuit
open ProtogaLattice.Exec Circuit Memory

open private Rust.source Rust.parse from scripts.Create.JointRustSyntax
open private Rust.run Rust.runOrdered from scripts.Create.JointRust
open private Lowering.checkLayout from scripts.Create.JointEquivalence
open private Lowering.sameLinks from scripts.Create.JointRoutable
open private Lowering.checkOrderedLayout from scripts.Create.JointOrderedEquivalence
open private Lowering.triangular from scripts.Create.JointSolve

namespace CreateHistory.JointCircuit.Lowering

open ProtogaLattice.Protocols.Memory Unified
open private decode_width from scripts.Create.JointRefinement
open private CompleteApp from scripts.Create.JointSeed

private def emptyProgram : Joint.Program := ⟨⟨0,0⟩,0,[]⟩

private theorem empty_callback (mode : Transition) :
    let l : Layout := ⟨mode,2,1,3,0,0,0⟩
    let app : Fragment := ⟨#[],#[]⟩
    Implements l app emptyProgram ∧ CompleteApp l app emptyProgram := by
  intro l app
  refine ⟨⟨rfl,rfl,fun z rom _ _ _ => ?_⟩,⟨rfl,rfl,fun _ _ t _ => ?_⟩⟩
  · refine ⟨?_,fun _ => 0,by simp [ConstraintsHold,emptyProgram]⟩
    simp only [Step.ports,List.length_map,decode_width]
  · exact ⟨fun _ => 0,fun z _ _ _ _ _ =>
      ⟨rowsHold_nil z,(List.ofFn_zero (α := F) (f := t)).symm⟩⟩

#audit_axioms CreateHistory.JointCircuit.Lowering.empty_callback private_in scripts.joint_checks

end CreateHistory.JointCircuit.Lowering

private def encode (text : String) : ℕ :=
  text.toUTF8.data.reverse.foldl (fun n b => n <<< 8 ||| b.toNat) 1

private def checkSource (text : String) : IO Unit := do
  unless encode text == Rust.source do
    throw (IO.userError "The proof was built for different generated.rs bytes")
  for (before,after) in [("slot + 1 < self.slots","slot < self.slots"),
      ("private.split_at(self.bit_inputs)","private.split_at(self.slots)"),
      ("builder.assert_mul(bit, bit, bit)","builder.assert_mul(bit, bit, Fq::ONE)"),
      ("index + Fq::ONE","index + Fq::ZERO"),
      ("bits[1..]","bits[2..]"),
      ("first, Affine::from(Fq::ONE) - bit","first, Affine::from(Fq::ONE) + bit"),
      ("prior[i].clone() - continuation[i]","initial[i].clone() - continuation[i]"),
      ("before[i].clone() - initial[i]","before[i].clone() - prior[i]"),
      ("extra.split_at(ROOT_WIDTH)","extra.split_at(0)")] do
    if (Rust.parse (encode (text.replace before after))).isSome then
      throw (IO.userError s!"accepted modified Rust production {before}")
  unless (Rust.parse (encode (text ++ " "))).isNone do
    throw (IO.userError "accepted trailing source")

private def checkMode (text : String) (mode : Transition) : IO Unit := do
  let l : Layout := ⟨mode,2,1,3,0,0,0⟩
  let data : Vector ℕ l.rom := ⟨#[7,31],rfl⟩
  let app : Fragment := ⟨#[],#[]⟩
  let r ← IO.ofExcept (register l app data)
  unless Lowering.checkLayout l r && Rust.run Rust.source l app data == some r do
    throw (IO.userError "source and direct registration disagree")
  if mode == .committedBoundary then
    let ordered ← IO.ofExcept (registerOrdered l app data)
    unless Lowering.checkOrderedLayout l ordered && Rust.runOrdered Rust.source l app data == some ordered do
      throw (IO.userError "ordered registration failed for the empty callback")
  let plan := routingPlan l.slots l.rom l.ram
  let links := plan.switches.modify 0 fun s => {s with first := s.first+1}
  if Lowering.sameLinks l {plan with switches := links} ||
      Lowering.sameLinks l {plan with outputs := plan.outputs.modify 0 (·+1)} then
    throw (IO.userError "accepted an altered topology")
  let some i := r.defines.findIdx? (fun c => 9 ≤ c.getD 0)
    | throw (IO.userError "expected auxiliary column")
  let some j := r.defines[i]?.join | throw (IO.userError "expected defining row")
  let future := r.cells.modify 0 fun a => a.push ⟨i,j,1⟩
  let duplicate := r.cells.modify 2 fun c => c.push ⟨i,j,1⟩
  if Lowering.triangular l {r with cells := future} ||
      Lowering.triangular l {r with cells := duplicate} ||
      Lowering.triangular l {r with defines := r.defines.set! i (some 9)} then
    throw (IO.userError "accepted cyclic, duplicate or input definition")
  let mut changes := [("stamp + gap + active","stamp - gap + active"),
    ("left - b.clone()","left - a.clone()"),("active, prior.clone()","store, prior.clone()")]
  if mode == .history then
    changes := (".chain(initial)",".chain(terminal)") :: changes
  if mode == .committedBoundary then
    changes := ("COMMITTED_DOMAIN,","BOUNDARY_DOMAIN,") :: changes
  for (before,after) in changes do
    let changed := encode (text.replace before after)
    unless (Rust.parse changed).isSome && Rust.run changed l app data != some r do
      throw (IO.userError s!"failed to distinguish Rust operand {before}")

private def writeOrdered (path : System.FilePath) (r : Registration) (assignments : Array ℕ) :
    IO Unit := do
  let mut values := #[r.inputs,9+r.spans.size,r.defines.size] ++ r.defines.map (·.elim 0 (· + 1))
  for matrix in r.cells do
    values := values.push matrix.size
    for c in matrix do values := ((values.push c.row).push c.col).push c.value
  let mut bytes := ByteArray.empty
  for x in values ++ assignments do
    for i in [:8] do bytes := bytes.push (x >>> (8*i)).toUInt8
  IO.FS.writeBinFile path bytes

private def checkOrdered (text : String) (output : Option System.FilePath) : IO Unit := do
  let l : Layout := ⟨.committedBoundary,1,1,1,1,1,1⟩
  let data : Vector ℕ l.rom := ⟨#[0],rfl⟩
  let app : Fragment := ⟨#[],#[Lin.var l.stateCol + Lin.var l.auxCol]⟩
  let r ← IO.ofExcept (registerOrdered l app data)
  let committed ← IO.ofExcept (register l app data)
  unless Rust.runOrdered Rust.source l app data == some r &&
      Lowering.checkOrderedLayout l r &&
      r.inputs == committed.inputs + 14 && r.defines.size == committed.defines.size + 615 &&
      r.spans.size == committed.spans.size + 619 do
    throw (IO.userError "invalid ordered registration")
  let some i := r.defines.findIdx? (fun c => 9 ≤ c.getD 0)
    | throw (IO.userError "expected an ordered auxiliary column")
  if Lowering.checkOrderedLayout l {r with defines := r.defines.set! i (some (9+r.inputs-1))} then
    throw (IO.userError "accepted an auxiliary definition in the ordered index bits")
  for (before,after) in [("LINK_DOMAIN,","RAM_DOMAIN,"),
      ("CommittedBoundary, ORDERED_WORDS","Boundary, ORDERED_WORDS"),
      ("ORDERED_WORDS: usize = 14","ORDERED_WORDS: usize = 13"),
      (".chain(terminal)",".chain(initial)")] do
    let changed := encode (text.replace before after)
    unless (Rust.parse changed).isSome && Rust.runOrdered changed l app data != some r do
      throw (IO.userError s!"failed to distinguish ordered Rust operand {before}")
  let route ← routing 1 1 #[0,2^33,0] #[0,0,2^33]
  let witness := Array.replicate l.bitInputs 0 ++ #[7,1] ++ route.switches.map Switch.left
  let hash (tag : ℕ) (xs : Array ℕ) := (Joint.digest tag (xs.toList.map natWord)).toArray.map Fin.val
  let header := #[1,1,1,1,1] ++ hash 0x50474c52414d02 #[0] ++ hash 0x50474c52414d05 #[0]
  let boundary := fun n => hash 0x50474c52414d06 (header.push n)
  let prior := #[1,2,3,4]
  let mut assignments := #[]
  for index in [0,1,63] do
    let initial := boundary (if index == 0 then 7 else 6)
    let link := fun n state => hash 0x50474c52414d07 (prior ++ initial ++ #[n] ++ boundary state)
    let input := if index == 0 then prior else link index 7
    let bits := (Array.range 6).map fun i => (index >>> i) % 2
    let inputs := witness ++ prior ++ initial ++ bits
    let z ← IO.ofExcept (r.execute input inputs)
    unless z.extract 5 9 == link (index+1) 8 && Native.checkAssignment r z do
      throw (IO.userError s!"incorrect ordered assignment for step {index+1}")
    assignments := assignments ++ z
    for col in [1,5,9+witness.size,9+witness.size+4,9+witness.size+8,9+witness.size+13] do
      if Native.checkAssignment r (z.modify col (· + 2)) then
        throw (IO.userError s!"accepted altered ordered column {col} at step {index+1}")
    if let .ok _ := r.execute input (inputs.modify (witness.size+4) (·+1)) then
      throw (IO.userError "accepted altered ordered start")
  if let some path := output then writeOrdered path r assignments

def main (args : List String) : IO Unit := do
  let output ← match args with
    | [] => pure none
    | [path] => pure (some (System.FilePath.mk path))
    | _ => throw (IO.userError "usage: joint_checks.lean [output.bin]")
  let text ← IO.FS.readFile "../crates/protogalattice/src/circuit/memory/joint/generated.rs"
  checkSource text
  for mode in [JointProgram.Mode.boundary,.committedBoundary,.history] do checkMode text mode
  checkOrdered text output
  IO.println "Checked joint builder source, operands, routing, definition order and ordered assignments"
