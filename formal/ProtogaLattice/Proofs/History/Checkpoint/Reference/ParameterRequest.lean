import ProtogaLattice.Proofs.History.Checkpoint.Reference.ParameterHash
import ProtogaLattice.Implementation.Folding.Lane.Prover.Setup.Digest
import ProtogaLattice.Implementation.IVC.Scheme.Update.Physical.OpeningParts
import ProtogaLattice.Implementation.Machines.Bits.Polynomial
import ProtogaLattice.Proofs.History.Checkpoint.Reference.EvidenceEquality

/-! # Checking parameter-hash evidence from two physical key requests -/

namespace ProtogaLattice.Exec.IVC.CheckpointWitnessPrefix
open CheckpointEvidenceEquality AdaptiveFoldGame PhysicalBitProgram PhysicalOpeningParts Protocols.IVC
local notation "F" => Fin Params.v1Modulus

theorem take_encode (n : ℕ) (xs : List F) : (encode xs).take (64*n) = encode (xs.take n) := by
  have split : encode xs = encode (xs.take n) ++ encode (xs.drop n) := by
    simpa only [encode,Duplex.bytesOfElems,seedBits,List.flatMap_append] using
      congrArg encode (List.take_append_drop n xs).symm
  by_cases room : n ≤ xs.length
  · have size : (encode (xs.take n)).length = 64*n := by rw [length,List.length_take_of_le room]
    rw [split,← size,List.take_left]
  · rw [List.take_of_length_le (by omega : xs.length ≤ n),List.take_of_length_le (by rw [length]; omega)]

noncomputable def shortTest (n : ℕ) (src : Expr) : Expr :=
  .equal (PhysicalOpeningParts.drop n (PhysicalOpeningParts.append src (.const [true]))) (.const [])

theorem short_eval (n : ℕ) (src : Expr) (tape : List Bool) :
    (shortTest n src).eval tape = [decide ((src.eval tape).length < n)] := by
  change [decide (((PhysicalOpeningParts.append src (.const [true])).eval tape).drop n = [])] = _
  rw [append_eval]
  simp only [Expr.eval,List.drop_eq_nil_iff,List.length_append,List.length_singleton,Nat.add_one_le_iff]

noncomputable def prefixTest (n : ℕ) (l r : Expr) : Expr :=
  .choice (shortTest (64*n) l) (.const [false]) (.choice (shortTest (64*n) r) (.const [false])
    (.choice (.equal (take (64*n) l) (take (64*n) r)) (.const [false]) (.const [true])))

theorem prefix_eval (n : ℕ) (l r : Expr) (tape : List Bool) (x y : List F)
    (left : l.eval tape = encode x) (right : r.eval tape = encode y) :
    (prefixTest n l r).eval tape = [CheckpointSeedBinding.prefixDiff n x y] := by
  simp only [prefixTest,Expr.eval.eq_6,short_eval,left,right,length,List.headD_cons,decide_eq_true_eq,
    Expr.eval.eq_5,Expr.eval.eq_10,take,Expr.eval.eq_12,take_encode,injective.eq_iff,
    CheckpointSeedBinding.prefixDiff]
  split_ifs <;> simp_all

theorem prefix_machine (n : ℕ) {α : Type} {source : α → List Bool} (left right : α → List F)
    (l : PhysicalPolynomial.Computes source (fun a => encode (left a)))
    (r : PhysicalPolynomial.Computes source (fun a => encode (right a))) :
    PhysicalPolynomial.Computes source
      (fun p => [CheckpointSeedBinding.prefixDiff n (left p) (right p)]) := by
  let payload := fun p => FoldProjectionMachine.frame (encode (left p)) (encode (right p))
  let test := prefixTest n Expr.input.fst Expr.input.snd
  have form (p : α) : test.eval (payload p) = [CheckpointSeedBinding.prefixDiff n (left p) (right p)] := by
    apply prefix_eval <;> simp [payload,Expr.eval]
  exact (l.frame r).follow ((funext form) ▸ PhysicalPolynomial.affine test.compileAtCost payload)

end ProtogaLattice.Exec.IVC.CheckpointWitnessPrefix

namespace ProtogaLattice.Exec.IVC.CheckpointParameterRequest
open Turing Protocols.IVC LaneCost AdaptiveFoldGame CheckpointParameterHash
open BytePipeline PhysicalBitProgram FoldProjectionMachine

def octet (b : UInt8) := (seedBits [b]).map CompilerAig.ascii

def bitProgram : List (ByteProgram.Expr 1) := List.ofFn fun j : Fin 8 =>
  .unary (fun b => CompilerAig.ascii (b.toBitVec.getLsbD j.val)) (.reg 0)

theorem octet_run : Feasible (controlSize (ByteProgram.machine bitProgram)) 1 (fun b => [b]) octet := by
  have h := ByteProgram.feasible bitProgram le_rfl (fun b : UInt8 => [b]) (fun _ => []) octet
    (fun _ => rfl) (fun b => by simp [bitProgram,octet,seedBits,ByteProgram.eval,ByteProgram.registers])
  simpa only [List.append_nil] using h

theorem expand : BytePolynomial.Computes id (fun xs => (seedBits xs).map CompilerAig.ascii) := by
  obtain ⟨a,_,run⟩ := octet_run
  let := a.kDec
  let := a.kFin
  let := a.lFin
  let := a.vFin
  refine ⟨⟨BlockMap.program a.program 1 8⟩,12*Polynomial.X+2,fun xs => ?_⟩
  have size (b : UInt8) : (octet b).length = 8 := by simp [octet,seedBits_length]
  have out : xs.flatMap octet = (seedBits xs).map CompilerAig.ascii := by
    induction xs with
    | nil => rfl
    | cons b bs ih => rw [List.flatMap_cons,ih]; simp [octet,seedBits]
  have h := BlockMap.map_time a.program 1 8 1 (fun b : UInt8 => [b]) octet (fun _ => rfl) size (by decide) run xs
  have inp : xs.flatMap (fun b => [b]) = xs := by simp
  let trace (input output : List UInt8) := Nonempty (TM2OutputsInTime (BlockMap.program a.program 1 8).tm
    input (some output) (xs.length*(1+3)+output.length+2))
  have result := Eq.mp (congrArg₂ trace inp out) h
  change Nonempty (TM2OutputsInTime (BlockMap.program a.program 1 8).tm xs (some _) _)
  simpa only [trace,List.length_map,seedBits_length,id_eq,Polynomial.eval_add,Polynomial.eval_mul,Polynomial.eval_ofNat,
    Polynomial.eval_X,show xs.length*(1+3)+xs.length*8+2 = 12*xs.length+2 by omega] using result

theorem bit_call {α : Type} {a b : α → List UInt8} (h : BytePolynomial.Computes a b) :
    PhysicalPolynomial.Computes (fun x => seedBits (a x)) (fun x => seedBits (b x)) :=
  PhysicalPolynomial.from_bytes (h.follow (expand.on b))

def originalKey (p : Pair) := p.original.key p.originalSeed
def referenceKey (p : Pair) := p.reference.key p.referenceSeed
def source (p : Pair) := frame (seedBits (originalKey p).bytes) (seedBits (referenceKey p).bytes)
def digest (p : Pair) := Duplex.hash Duplex.v1 (CheckpointSeedBinding.tag p.original p.originalSeed)
  (CheckpointSeedBinding.input p.reference p.referenceSeed) 4

theorem read_original : PhysicalPolynomial.Computes source (fun p => seedBits (originalKey p).bytes) := by
  have h (p : Pair) : Expr.input.fst.eval (source p) = seedBits (originalKey p).bytes := Split.fst_frame ..
  exact (funext h) ▸ PhysicalPolynomial.affine Expr.input.fst.compileAtCost source

theorem read_reference : PhysicalPolynomial.Computes source (fun p => seedBits (referenceKey p).bytes) := by
  have h (p : Pair) : Expr.input.snd.eval (source p) = seedBits (referenceKey p).bytes := Split.snd_frame ..
  exact (funext h) ▸ PhysicalPolynomial.affine Expr.input.snd.compileAtCost source

theorem preimage : PhysicalPolynomial.Computes source (fun p => seedBits (src (selected p))) := by
  let tag := fun p => seedBits (KeyTagFrames.src (originalKey p))
  let msg := fun p => seedBits (KeyParameterDigest.payload (referenceKey p))
  have left : PhysicalPolynomial.Computes source tag := read_original.follow ((bit_call FoldProverSetupDigest.counts).on originalKey)
  have right : PhysicalPolynomial.Computes source msg := read_reference.follow ((bit_call FoldProverSetupDigest.payload).on referenceKey)
  let join := PhysicalOpeningParts.append Expr.input.fst Expr.input.snd
  have form (p : Pair) : join.eval (frame (tag p) (msg p)) = seedBits (src (selected p)) := by
    rw [PhysicalOpeningParts.append_eval]
    change Split.fst (frame _ _) ++ Split.snd (frame _ _) = _
    rw [Split.fst_frame,Split.snd_frame]
    exact (List.flatMap_append ..).symm
  exact (left.frame right).follow ((funext form) ▸ PhysicalPolynomial.affine join.compileAtCost _)

theorem reference : PhysicalPolynomial.Computes source (fun p => CheckpointEvidenceEquality.encode (digest p)) := by
  have bound (p : Pair) : 22*(src (selected p)).length+3200 ≤
      (22*Polynomial.X+3200 : Polynomial ℕ).eval (src (selected p)).length := by simp
  have machine := BytePolynomial.fromTime reference_hash (22*Polynomial.X+3200) bound
  exact preimage.follow (bit_call machine)

def message (s : KeyInput) := (KeyDigestInput.words s).map (Fin.ofNat Params.v1Modulus)

theorem compare_fields {α : Type} {source : α → List Bool} (x y : α → List (Fin Params.v1Modulus))
    (left : PhysicalPolynomial.Computes source (fun a => CheckpointEvidenceEquality.encode (x a)))
    (right : PhysicalPolynomial.Computes source (fun a => CheckpointEvidenceEquality.encode (y a))) :
    PhysicalPolynomial.Computes source (fun a => [decide (x a = y a)]) := by
  let test := Expr.equal Expr.input.fst Expr.input.snd
  let tape := fun a => frame (CheckpointEvidenceEquality.encode (x a)) (CheckpointEvidenceEquality.encode (y a))
  have form (a : α) : test.eval (tape a) = [decide (x a = y a)] := by
    change [decide (Split.fst (frame _ _) = Split.snd (frame _ _))] = _
    simp only [Split.fst_frame,Split.snd_frame,CheckpointEvidenceEquality.injective.eq_iff]
  exact (left.frame right).follow ((funext form) ▸ PhysicalPolynomial.affine test.compileAtCost tape)

def evidence (p : Pair) : CheckpointSeedBinding.Evidence :=
  .inl (message (originalKey p),message (referenceKey p))

private theorem gate (b c out : Bool) (ok : out ↔ b ∧ c) :
    (Expr.choice Expr.input.fst Expr.input.snd (.const [false])).eval (frame [b] [c]) = [out] := by
  change (if (Split.fst (frame [b] [c])).headD false then Split.snd (frame [b] [c]) else [false]) = _
  simp only [Split.fst_frame,Split.snd_frame,List.headD_cons]
  cases b <;> simp_all

attribute [local irreducible] PhysicalPolynomial.Computes seedBits Duplex.hash Duplex.bytesOfElems in
theorem checker : PhysicalPolynomial.Computes source
    (fun p => [CheckpointCheckedReference.check p.original p.originalSeed (evidence p)]) := by
  let left := fun p => message (originalKey p)
  let right := fun p => message (referenceKey p)
  let hashed := fun p => Duplex.hash Duplex.v1 (KeyDigestInput.tag (originalKey p)) (left p) 4
  have msg := bit_call FoldProverSetupDigest.payload
  have different := CheckpointWitnessPrefix.prefix_machine 8 left right
    (read_original.follow (msg.on originalKey)) (read_reference.follow (msg.on referenceKey))
  have pp : PhysicalPolynomial.Computes source (fun p => CheckpointEvidenceEquality.encode (hashed p)) := by
    have h : PhysicalPolynomial.Computes source (fun p => seedBits (originalKey p).lane.pp) :=
      read_original.follow ((bit_call FoldProverSetupDigest.digest).on originalKey)
    have form (p : Pair) : seedBits (originalKey p).lane.pp = CheckpointEvidenceEquality.encode (hashed p) :=
      congrArg seedBits (KeyDigestInput.digest (originalKey p))
    exact (congrArg (PhysicalPolynomial.Computes source) (funext form)).mp h
  have equalHash := compare_fields hashed digest pp reference
  let tape := fun p => frame [CheckpointSeedBinding.prefixDiff 8 (left p) (right p)] [decide (hashed p = digest p)]
  let test := Expr.choice Expr.input.fst Expr.input.snd (.const [false])
  have form (p : Pair) : test.eval (tape p) = [CheckpointCheckedReference.check p.original p.originalSeed (evidence p)] := by
    apply gate
    rw [CheckpointCheckedReference.check_iff,decide_eq_true_iff]
    rfl
  exact (different.frame equalHash).follow ((funext form) ▸ PhysicalPolynomial.affine test.compileAtCost tape)

end ProtogaLattice.Exec.IVC.CheckpointParameterRequest
