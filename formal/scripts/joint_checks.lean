import scripts.Create.JointRust

open CreateHistory CreateHistory.JointCircuit
open ProtogaLattice.Exec Circuit Memory

open private Rust.source Rust.parse from scripts.Create.JointRustSyntax
open private Rust.run from scripts.Create.JointRust
open private Lowering.checkLayout from scripts.Create.JointEquivalence
open private Lowering.sameLinks from scripts.Create.JointRoutable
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
      ("builder.assert_mul(bit, bit, bit)","builder.assert_mul(bit, bit, Fq::ONE)")] do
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

#eval show IO Unit from do
  let text ← IO.FS.readFile "../crates/protogalattice/src/circuit/memory/joint/generated.rs"
  checkSource text
  for mode in [JointProgram.Mode.boundary,.committedBoundary,.history] do checkMode text mode
  IO.println "Checked joint builder source, operands, routing and definition order in all three modes"
