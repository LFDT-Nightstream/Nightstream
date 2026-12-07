import ProtogaLattice.Implementation.IVC.Scheme.Update.Witness.CanonicalWitness
import ProtogaLattice.Implementation.Machines.Bits.Polynomial

/-! # Computing a recursive successor from one setup request, parent stage and opening
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveUpdateMachine
open Protocols.IVC LaneCost ComputedRecursiveUpdate PhysicalBitProgram
open FoldProjectionMachine (frame)
open AdaptiveUpdateFields (reference)

abbrev Input := (setup : KeyInput) × Row setup.app (List.ofFn setup.seed)

def parent (v : Input) := (rowWire v.1.app (List.ofFn v.1.seed)).encode v.2
def source (v : Input) := frame (seedBits v.1.bytes) (parent v)
def witnessInput (v : Input) : AdaptiveWitnessMachine.Input := (v.1,readerOpening v.2.2)
noncomputable def result (v : Input) := (CanonicalStageWire.stage v.1.app (List.ofFn v.1.seed)).encode
  (PhysicalPendingUpdate.recordUpdate (v.1.app.scheme (List.ofFn v.1.seed))
    (v.1.app.relation (List.ofFn v.1.seed)) v.2)

noncomputable def witnessPacket := PhysicalOpeningParts.append (readerOpeningExpr Expr.input.snd.snd) Expr.input.fst

theorem packet (v : Input) : witnessPacket.eval (source v) = seedBits (AdaptiveWitnessMachine.bytes (witnessInput v)) := by
  rw [witnessPacket,PhysicalOpeningParts.append_eval,reader_opening_correct _ _ v.2.2 (by
    change Split.snd (Split.snd (frame _ (frame _ _))) = _
    rw [Split.snd_frame,Split.snd_frame])]
  change _ ++ Split.fst (frame _ _) = _
  rw [Split.fst_frame]
  exact (List.flatMap_append ..).symm

theorem expression (e : Expr) : PhysicalPolynomial.Computes source (fun v => e.eval (source v)) :=
  PhysicalPolynomial.affine e.compileAtCost source

theorem packed (xs : List (Fin Params.v1Modulus)) :
    (seedBits (Duplex.bytesOfElems xs)).map CompilerAig.ascii = xs.flatMap CompilerModel.CompilerCCS.FieldMachine.packed := by
  rw [←KeyDigestWords.unpack]
  simp only [seedBits,List.map_flatMap]
  apply List.flatMap_congr
  intro b _
  rw [List.map_ofFn]
  apply congrArg List.ofFn
  funext i
  rfl

def witnessBits (v : Input) := seedBits (Duplex.bytesOfElems (AdaptiveWitnessMachine.canonicalFields (witnessInput v)))

theorem witness : PhysicalPolynomial.Computes source witnessBits := by
  have encoded := AdaptiveWitnessMachine.complete_packed
  let vals := AdaptiveWitnessMachine.canonicalFields
  have eqn (v : AdaptiveWitnessMachine.Input) : (vals v).flatMap CompilerModel.CompilerCCS.FieldMachine.packed =
      (seedBits (Duplex.bytesOfElems (vals v))).map CompilerAig.ascii := (packed _).symm
  have step := PhysicalPolynomial.from_bytes ((funext eqn) ▸ encoded)
  have pre := (funext packet) ▸ expression witnessPacket
  exact pre.follow (step.on witnessInput)

noncomputable def key (v : Input) := keyBits v.1.app (List.ofFn v.1.seed)

attribute [local irreducible] seedBits PhysicalPolynomial.Computes in
theorem verification_key : PhysicalPolynomial.Computes source key := by
  have prep := FoldProverSetupDigest.digest.follow SeededRecursiveUpdate.expand_digest
  have eqn (v : Input) : seedBits v.1.lane.pp = key v :=
    (congrArg seedBits (SeededRecursiveUpdate.digest_bytes v.1.app v.1.seed)).symm
  have branch := (PhysicalPolynomial.from_bytes prep).on (Sigma.fst (β := fun setup : KeyInput => Row setup.app (List.ofFn setup.seed)))
  have srcEq (v : Input) : Expr.input.fst.eval (source v) = seedBits v.1.bytes := Split.fst_frame ..
  have h := ((funext srcEq) ▸ expression Expr.input.fst).follow branch
  simp only [Function.comp_def] at h
  exact Eq.mp (congrArg (PhysicalPolynomial.Computes source) (funext eqn)) h

noncomputable def assembled (v : Input) := AdaptiveRecordAssembly.input reference v.1.app (List.ofFn v.1.seed) v.2

theorem assembly_input (v : Input) : frame (witnessBits v) (frame (key v) (parent v)) =
    AdaptiveRecordAssembly.wire.encode (assembled v) := by
  apply congrArg₂ frame _ rfl
  have lhs := AdaptiveWitnessMachine.wire_bits (witnessInput v)
  have rhs := AdaptiveWitnessStream.encoded reference v.1.app (List.ofFn v.1.seed) (readerOpening v.2.2)
  exact lhs.trans rhs.symm

attribute [local irreducible] PhysicalPolynomial.Computes result AdaptiveRecordAssembly.output in
theorem computes : PhysicalPolynomial.Computes source result := by
  have par (v : Input) : Expr.input.snd.eval (source v) = parent v := Split.snd_frame ..
  have collect := witness.frame (verification_key.frame ((funext par) ▸ expression Expr.input.snd))
  have h := ((funext assembly_input) ▸ collect).follow
    (PhysicalPolynomial.affine (AdaptiveRecordAssembly.machine reference) assembled)
  have eqn (v : Input) : AdaptiveRecordAssembly.output reference (assembled v) = result v := by
    unfold assembled result
    exact AdaptiveRecordAssembly.canonical reference v.1.app (List.ofFn v.1.seed) v.2
  have raw_bits (bs : List Bool) : raw.encode bs = bs := rfl
  simp only [raw_bits] at h
  exact Eq.mp (congrArg (PhysicalPolynomial.Computes source) (funext eqn)) h

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.AdaptiveUpdateMachine
