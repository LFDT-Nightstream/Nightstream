import ProtogaLattice.Proofs.IVC.Scheme.Update.SharedRecursiveUpdate
import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Digest
import ProtogaLattice.Proofs.IVC.Scheme.Complete

/-! # Running the recursive successor from the public 32-byte setup seed

DR-011 derives the four verification-key elements from the parameter digest. A fixed
application supplies the remaining setup bytes to its polynomial-time digest preprocessor. -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededRecursiveUpdate

open LaneCost LaneCost.BytePolynomial Protocols.IVC BytePipeline PhysicalBitProgram PhysicalChildFanout
open CompilerAig (ascii)
attribute [local instance] Circuit.fact_nonSquare_v1
abbrev Seed := Fin 32 → UInt8

def readSeed (xs : List UInt8) : Option Seed :=
  if h : xs.length = 32 then some (fun i => xs[i.val]'(by omega)) else none

def seedWire : Encoding Seed := CanonicalStageWire.octets List.ofFn readSeed (by
  intro xs z
  unfold readSeed
  split
  · rename_i h
    rw [Option.some_inj]
    constructor
    · rintro rfl
      exact ByteProgram.registers_bytes xs h
    · rintro rfl
      funext i
      exact List.getElem_ofFn ..
  · constructor
    · intro no; cases no
    · rintro rfl; simp_all)

def setup (a : Application) (z : Seed) : KeyInput := ⟨z,a⟩

def descriptor (a : Application) := ((setup a fun _ => 0).bytes).drop 32

theorem setup_bytes (a : Application) (z : Seed) :
    (setup a z).bytes = List.ofFn z ++ descriptor a := by
  have drop (tail : List UInt8) : ((List.ofFn fun _ : Fin 32 => (0 : UInt8)) ++ tail).drop 32 = tail := by
    let zs := List.ofFn fun _ : Fin 32 => (0 : UInt8)
    have h : (zs ++ tail).drop zs.length = tail := List.drop_left
    simpa only [zs,List.length_ofFn] using h
  exact congrArg (List.ofFn z ++ ·) (drop _).symm

def setupExpr (a : Application) : List (ByteProgram.Expr 32) :=
  (List.ofFn ByteProgram.Expr.reg) ++ (descriptor a).map ByteProgram.Expr.const

theorem setup_machine (a : Application) : Computes (List.ofFn (n:=32) (α:=UInt8)) (fun z => (setup a z).bytes) := by
  have prep := ByteProgram.feasible (setupExpr a) le_rfl (fun z : Seed => List.ofFn z) (fun _ => [])
    (fun z => (setup a z).bytes) (fun _ => List.length_ofFn) (fun z => by
      simp only [setupExpr,List.map_append,List.map_ofFn,List.map_map,Function.comp_def,
        ByteProgram.eval,setup_bytes]
      rw [show List.ofFn (fun i => ByteProgram.registers (List.ofFn z) List.length_ofFn i) = List.ofFn z from
        ByteProgram.registers_bytes ..]
      simp)
  simpa only [List.append_nil] using fromFixed prep

def bitExpr (i : Fin 32) : List (ByteProgram.Expr 32) := List.ofFn fun j : Fin 8 =>
  .unary (fun b => ascii (b.toBitVec.getLsbD j.val)) (.reg i)

def expandExpr : List (ByteProgram.Expr 32) := (List.ofFn bitExpr).flatten

theorem expanded (r : Fin 32 → UInt8) :
    expandExpr.map (ByteProgram.eval r) = (seedBits (List.ofFn r)).map ascii := by
  simp only [expandExpr,bitExpr,List.map_flatten,List.map_ofFn,Function.comp_def,ByteProgram.eval,seedBits,
    List.flatMap_def]

theorem digest_bytes (a : Application) (z : Seed) :
    FreshHashInput.encodeFour ((a.scheme (List.ofFn z)).key) = (setup a z).lane.pp := by
  apply Eq.trans _ ((setup a z).lane.bytesOfElems_ppElems)
  simp only [FreshHashInput.encodeFour,encodeFn,Duplex.bytesOfElems,List.flatMap_def,List.map_ofFn,Function.comp_def]
  rfl

theorem digest_width (s : KeyInput) : s.lane.pp.length = 32 := by
  rw [←s.lane.bytesOfElems_ppElems,Circuit.length_bytesOfElems,List.length_ofFn]

theorem expand_digest : Computes (fun s : KeyInput => s.lane.pp) (fun s => (seedBits s.lane.pp).map ascii) := by
  have read := ByteProgram.feasible expandExpr le_rfl (fun s : KeyInput => s.lane.pp) (fun _ => [])
    (fun s => (seedBits s.lane.pp).map ascii) digest_width (fun s => by
      rw [expanded,ByteProgram.registers_bytes])
  simpa only [List.append_nil] using fromFixed read

open Turing in
def KeyMachine {α : Type} (src : α → List UInt8) (request : α → KeyInput)
    (machine : TM2ComputableAux (Option Bool) Bool) (time : Polynomial ℕ) : Prop :=
  (∀ k, Finite (machine.tm.Γ k)) ∧ ∀ x,
    Nonempty (TM2OutputsInTime machine.tm ((machineInput (seedBits (src x)) []).map machine.inputAlphabet.symm)
      (some ((ComputedRecursiveUpdate.keyBits (request x).app (List.ofFn (request x).seed)).map machine.outputAlphabet.symm))
      (time.eval (src x).length))

theorem key_machine {α : Type} (src : α → List UInt8) (request : α → KeyInput)
    (prep : Computes src (fun x => (seedBits (request x).lane.pp).map ascii)) :
    ∃ machine time, KeyMachine src request machine time := by
  obtain ⟨r,p,run⟩ := prep
  let := r.kDec
  let := r.kFin
  let := r.lFin
  let := r.vFin
  refine ⟨BitByteCall.machine r.program,9*Polynomial.X+p+516,?_,?_⟩
  · intro k
    cases k with
    | inl => exact (inferInstance : Finite UInt8)
    | inr j => cases j <;> first | exact (inferInstance : Finite (Option Bool)) | exact (inferInstance : Finite Bool)
  · intro x
    let s := request x
    have rr := BitByteCall.outputs r.program (src x) (seedBits s.lane.pp) (p.eval (src x).length) (run x)
    change Nonempty (Turing.TM2OutputsInTime (BitByteCall.machine r.program).tm ((machineInput (seedBits (src x)) []).map id)
      (some ((ComputedRecursiveUpdate.keyBits s.app (List.ofFn s.seed)).map id)) ((9*Polynomial.X+p+516).eval (src x).length))
    erw [List.map_id _,List.map_id _]
    have bytes : ComputedRecursiveUpdate.keyBits s.app (List.ofFn s.seed) = seedBits s.lane.pp :=
      congrArg seedBits (digest_bytes s.app s.seed)
    rw [bytes]
    convert rr using 2
    simp [seedBits_length,digest_width]
    omega

theorem adaptive_digest : ∃ machine time, KeyMachine KeyInput.bytes id machine time :=
  key_machine _ id (FoldProverSetupDigest.digest.follow expand_digest)

theorem physical_digest (a : Application) :
    ∃ c t : ℕ, At ⟨c,0,t⟩ seedWire raw (fun z => ComputedRecursiveUpdate.keyBits a (List.ofFn z)) := by
  have prep := (setup_machine a).follow ((FoldProverSetupDigest.digest.follow expand_digest).on (setup a))
  obtain ⟨m,p,finite,run⟩ := key_machine _ _ prep
  refine ⟨controlSize m.tm,p.eval 32,⟨⟨m,finite,le_rfl,?_⟩⟩⟩
  intro z
  simpa only [List.length_ofFn,Nat.zero_mul,Nat.zero_add,setup,seedWire,CanonicalStageWire.octets,raw,id_eq] using run z

abbrev Input := Seed × (List Bool × Opening (2^19))
def parentWire : Encoding (List Bool × Opening (2^19)) := pairEncoding raw openingEncoding
def wire : Encoding Input := pairEncoding seedWire parentWire

noncomputable def keyed (a : Application) (z : Input) : SharedRecursiveUpdate.Input :=
  (ComputedRecursiveUpdate.keyBits a (List.ofFn z.1),z.2)

noncomputable def output (a : Application) (z : Input) := SharedRecursiveUpdate.output a (keyed a z)

def inputOf (a : Application) (z : Seed) (p : ComputedRecursiveUpdate.Row a (List.ofFn z)) : Input :=
  (z,((CanonicalStageWire.stage a (List.ofFn z)).encode p.1,p.2))

attribute [local irreducible] ComputedRecursiveUpdate.keyBits SharedRecursiveUpdate.output SharedRecursiveUpdate.cost in
theorem computes (a : Application) : ∃ budget : Cost, At budget wire raw (output a) ∧
    ∀ (z : Seed) (p : ComputedRecursiveUpdate.Row a (List.ofFn z)), output a (inputOf a z p) =
      (CanonicalStageWire.stage a (List.ofFn z)).encode
        (PhysicalPendingUpdate.recordUpdate (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) p) := by
  obtain ⟨c,t,key⟩ := physical_digest a
  have seed := (Expr.input.fst).compileForAtCost wire seedWire Prod.fst (fun _ => Split.fst_frame ..)
  have parent := (Expr.input.snd).compileForAtCost wire raw (fun z => parentWire.encode z.2) (fun _ => Split.snd_frame ..)
  have digest := At.compose (p:=Expr.input.fst.cost) (q:=⟨c,0,t⟩) seed key
  let pc := (Expr.input.fst.cost.thenDo ⟨c,0,t⟩).both Expr.input.snd.cost
  have pair : At pc wire SharedRecursiveUpdate.inputWire (keyed a) :=
    At.transport (p:=pc) (At.frame (p:=Expr.input.fst.cost.thenDo ⟨c,0,t⟩) (q:=Expr.input.snd.cost) digest parent)
      id (fun _ => rfl) (fun _ => rfl)
  refine ⟨pc.thenDo (SharedRecursiveUpdate.cost a),At.compose (p:=pc) (q:=SharedRecursiveUpdate.cost a) pair (SharedRecursiveUpdate.all_seeds a).1,?_⟩
  intro z p
  exact SharedRecursiveUpdate.canonical a (List.ofFn z) p
end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.SeededRecursiveUpdate
