import ProtogaLattice.Implementation.IVC.History.Checkpoint.Reference.Parameters.ArgumentKeyRequest
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Witness.Range
import ProtogaLattice.Proofs.History.Checkpoint.Reference.Retry
import ProtogaLattice.Proofs.Security.StateHash.StateRecordHash
import ProtogaLattice.Implementation.Machines.Bytecode.ClockedOutput

/-! # Reading the state-hash record from kind-14 verifier arguments -/

namespace ProtogaLattice.Exec.IVC.CheckpointArgumentStateRecord
open AdaptiveFoldGame Protocols.IVC PhysicalBitProgram Kind14History CheckpointArgumentKeyRequest
open FoldProjectionMachine (frame)
local notation "F" => Fin Params.v1Modulus

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Submission.read Submission.key Application.lane in
structure Loaded where
  request : SeededArgument
  claim : Claim (request.1.submission.key request.2).lane.types (request.1.submission.key request.2).lane.types.RunningWitness
  proof : Kind14File.Proof (request.1.submission.key request.2).lane
  read : request.1.submission.read request.2 = some claim
  present : claim.proof = some proof

def file (x : Loaded) := Kind14File.encode (x.request.1.submission.key x.request.2).lane (by decide)
  (Kind14Verifier.liveWidth (x.request.1.submission.key x.request.2)) x.proof

theorem file_present (x : Loaded) : x.request.1.args.file = some (file x) := by
  have checked := (Kind14Arguments.check_iff _ _).mp x.request.1.valid
  have wire := ((read_iff _ _ _).mp x.read).2.2.2
  rw [x.present] at wire
  rw [← checked.2.2.2.2.2.2.2.2]
  cases eqn : x.request.1.submission.file with
  | none => rw [eqn] at wire; exact False.elim wire
  | some bytes => rw [eqn] at wire; exact congrArg some wire.1.symm

def optionalFile := Expr.input.fst.fst.fst.fst.fst
theorem file_bits (x : Loaded) : optionalFile.tail.eval (argument x.request.1) = seedBits (file x) := by
  have get : optionalFile.eval (argument x.request.1) =
      (CanonicalStageWire.optional Kind14Arguments.bytes).encode x.request.1.args.file := by
    change Split.fst (Split.fst (Split.fst (Split.fst (Split.fst (frame (frame (frame (frame (frame _ _) _) _) _) _))))) = _
    rw [Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.fst_frame]
  rw [Expr.eval.eq_8,get,file_present]
  rfl

noncomputable def running := PhysicalUpdatePrefix.takeRunning (PhysicalOpeningParts.drop (8*Kind14File.header.length) optionalFile.tail)

theorem running_bytes (x : Loaded) : running.eval (argument x.request.1) = seedBits (laneAccBytes x.proof.running) := by
  rw [running,PhysicalUpdatePrefix.takeRunning,PhysicalOpeningParts.drop,Expr.eval.eq_12,Expr.eval.eq_12,file_bits]
  have layout : ∃ suffix, file x = Kind14File.header ++ (laneAccBytes x.proof.running ++ suffix) := ⟨_,rfl⟩
  obtain ⟨suffix,eqn⟩ := layout
  have length : (seedBits (laneAccBytes x.proof.running)).length = PhysicalUpdateFields.runningBits := by
    rw [seedBits_length,LaneCost.accumulator_size]; rfl
  have size : (seedBits Kind14File.header).length = 8*Kind14File.header.length := by rw [seedBits_length]; omega
  rw [eqn,← size,← length]
  simp only [seedBits,List.flatMap_append,List.drop_left,List.take_left]

noncomputable def endpoint : ℕ → Expr
  | 0 => .const []
  | n+1 => PhysicalOpeningParts.append Expr.input.fst (.seq Expr.input.snd (endpoint n))

theorem endpoint_bytes (xs : List F) :
    (endpoint xs.length).eval (CanonicalStageWire.listBody Kind14Arguments.field xs) = seedBits (Duplex.bytesOfElems xs) := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.length_cons,endpoint,PhysicalOpeningParts.append_eval,Expr.eval.eq_13,CanonicalStageWire.listBody]
    change Split.fst (frame _ _) ++ (endpoint xs.length).eval (Split.snd (frame _ _)) = _
    rw [Split.fst_frame,Split.snd_frame,ih]
    change seedBits (wordBytes 8 x.val) ++ seedBits (Duplex.bytesOfElems xs) =
      seedBits (wordBytes 8 x.val ++ Duplex.bytesOfElems xs)
    exact (List.flatMap_append ..).symm

noncomputable def counter := PhysicalOpeningParts.take 64
  (PhysicalOpeningParts.append .input (.const (List.replicate 64 false)))

theorem counter_word (n : UInt32) : counter.eval (Kind14Arguments.count.encode n) = seedBits (wordBytes 8 n.toNat) := by
  have fits : n.toNat < 2^64 := n.toNat_lt.trans_le (by decide)
  have small := (Nat.digits_length_le_iff (by decide : 1 < 2) _).mpr fits
  rw [Nat.digits_two_eq_bits,List.length_map] at small
  simp only [counter,PhysicalOpeningParts.take,Expr.eval.eq_12,PhysicalOpeningParts.append_eval,Expr.eval.eq_1,Expr.eval.eq_5]
  change (CanonicalStageWire.nat.encode n.toNat ++ _).take 64 = _
  rw [FreshCounter.canonical_bits,FreshStateWitness.encoded_word,FreshCounter.padded _ 64 fits,List.take_append]
  rw [List.take_of_length_le small,List.take_replicate,min_eq_left (Nat.sub_le ..)]

def stepArg := Expr.input.fst.fst.snd
def startArg := Expr.input.fst.fst.fst.snd
def finishArg := Expr.input.fst.fst.fst.fst.snd

theorem argument_fields (v : Kind14Arguments.Arguments) :
    stepArg.eval (Kind14Arguments.encoding.encode v) = Kind14Arguments.count.encode v.steps ∧
    startArg.eval (Kind14Arguments.encoding.encode v) = (CanonicalStageWire.list Kind14Arguments.field).encode v.start ∧
    finishArg.eval (Kind14Arguments.encoding.encode v) = (CanonicalStageWire.list Kind14Arguments.field).encode v.finish := by
  constructor
  · change Split.snd (Split.fst (Split.fst (frame (frame (frame _ _) _) _))) = _
    rw [Split.fst_frame,Split.fst_frame,Split.snd_frame]
  constructor
  · change Split.snd (Split.fst (Split.fst (Split.fst (frame (frame (frame (frame _ _) _) _) _)))) = _
    rw [Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.snd_frame]
  · change Split.snd (Split.fst (Split.fst (Split.fst (Split.fst (frame (frame (frame (frame (frame _ _) _) _) _) _))))) = _
    rw [Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.fst_frame,Split.snd_frame]

def data (x : Loaded) : FramedStateHash.Data :=
  ⟨(x.request.1.submission.key x.request.2).lane.ppElems,Fin.ofNat Params.v1Modulus x.claim.steps,
    x.claim.z0,x.claim.zn,x.proof.running⟩

noncomputable def stateTail :=
  let endpointBits := fun (e : Expr) => Expr.seq e.snd (endpoint 4)
  let append := PhysicalOpeningParts.append
  append (.seq stepArg counter) (append (endpointBits startArg) (append (endpointBits finishArg) running))

theorem state_tail (x : Loaded) : stateTail.eval (argument x.request.1) =
    seedBits (wordBytes 8 x.claim.steps ++ Duplex.bytesOfElems (List.ofFn x.claim.z0) ++
      Duplex.bytesOfElems (List.ofFn x.claim.zn) ++ laneAccBytes x.proof.running) := by
  obtain ⟨_,_,_,_,_,count,start,finish,_⟩ := (Kind14Arguments.check_iff _ _).mp x.request.1.valid
  obtain ⟨iteration,z0,zn,_⟩ := (read_iff _ _ _).mp x.read
  obtain ⟨steps,first,last⟩ := argument_fields x.request.1.args
  have point (v : Fin 4 → F) : (endpoint 4).eval (Split.snd ((CanonicalStageWire.list Kind14Arguments.field).encode (List.ofFn v))) =
      seedBits (Duplex.bytesOfElems (List.ofFn v)) := by
    have cut : Split.snd ((CanonicalStageWire.list Kind14Arguments.field).encode (List.ofFn v)) =
        CanonicalStageWire.listBody Kind14Arguments.field (List.ofFn v) := Split.snd_frame ..
    rw [cut]; simpa using endpoint_bytes (List.ofFn v)
  have run := running_bytes x
  unfold argument at run ⊢
  simp only [stateTail,PhysicalOpeningParts.append_eval,Expr.eval.eq_13,Expr.eval.eq_3,run,
    steps,first,last,counter_word,← count,iteration,← start,← z0,← finish,← zn]
  erw [point x.claim.z0,point x.claim.zn]
  simp only [seedBits,List.flatMap_append,List.append_assoc]; rfl

def record (x : Loaded) := seedBits (FramedStateHash.fields.encode (data x))
def src (x : Loaded) := source x.request

attribute [local irreducible] PhysicalPolynomial.Computes Duplex.hash seedBits in
theorem record_machine : PhysicalPolynomial.Computes src record := by
  let setup := fun x : Loaded => x.request.1.submission.key x.request.2
  have hashed := (computes_key.on Loaded.request).follow
    ((CheckpointParameterRequest.bit_call LaneCost.FoldProverSetupDigest.digest).on setup)
  have tail (x : Loaded) : (Expr.seq Expr.input.snd stateTail).eval (src x) = stateTail.eval (argument x.request.1) := by
    rw [Expr.eval.eq_13]; exact congrArg stateTail.eval (Split.snd_frame ..)
  have readTail := (funext tail) ▸ PhysicalPolynomial.affine (Expr.seq Expr.input.snd stateTail).compileAtCost src
  let join := PhysicalOpeningParts.append Expr.input.fst Expr.input.snd
  let bytes (x : Loaded) := frame (seedBits (setup x).lane.pp) (stateTail.eval (argument x.request.1))
  have combine (x : Loaded) : join.eval (bytes x) = record x := by
    have fit : x.claim.steps < Params.v1Modulus := by
      have it := ((read_iff _ _ _).mp x.read).1
      rw [← it]; exact x.request.1.submission.steps.toNat_lt.trans_le (by decide)
    dsimp only [join]
    rw [PhysicalOpeningParts.append_eval]
    change Split.fst (frame _ _) ++ Split.snd (frame _ _) = _
    rw [Split.fst_frame,Split.snd_frame,state_tail,record,LaneCost.StateRecordHash.record]
    simp only [LaneCost.StateRecordHash.head,LaneCost.StateRecordHash.headWords,data,Circuit.bytesOfElems_append,
      LaneIVC.bytesOfElems_ppElems]
    simp only [seedBits,List.flatMap_append,List.append_assoc,Duplex.bytesOfElems,List.flatMap_cons,
      List.flatMap_nil,List.append_nil,Fin.val_ofNat,Nat.mod_eq_of_lt fit,setup]; rfl
  exact (hashed.frame readTail).follow ((funext combine) ▸ PhysicalPolynomial.affine join.compileAtCost bytes)

def words (x : Loaded) := FramedStateHash.words (data x)
private theorem words_width (x : Loaded) : (words x).length = HashDomain.state.words := by
  simp only [words,FramedStateHash.words,List.length_append,List.length_ofFn,List.length_singleton,Circuit.laneAccDigest,length_hash]
  rfl

def digest (x : Loaded) := Duplex.hash Duplex.v1 HashDomain.state.tag (words x) 4

theorem reported_words (x : Loaded) : CheckpointCrossApplication.stateWords x.request.1.submission x.request.2 = some (words x) := by
  simp only [CheckpointCrossApplication.stateWords,x.read,Option.bind_some,x.present,bind,pure]
  exact congrArg some (FramedStateHash.words_parts x.request.1.submission.app (List.ofFn x.request.2)
    (CheckpointSeedBinding.expected x.request.1.submission x.request.2 x.claim x.proof)).symm

attribute [local irreducible] PhysicalPolynomial.Computes Duplex.hash in
theorem messages : PhysicalPolynomial.Computes src (fun x => CheckpointEvidenceEquality.encode (words x)) :=
  record_machine.follow ((CheckpointParameterRequest.bit_call (LaneCost.BytePolynomial.fromFixed LaneCost.StateRecordHash.message)).on data)

attribute [local irreducible] PhysicalPolynomial.Computes Duplex.hash in
theorem digests : PhysicalPolynomial.Computes src (fun x => CheckpointEvidenceEquality.encode (digest x)) :=
  record_machine.follow ((CheckpointParameterRequest.bit_call (LaneCost.BytePolynomial.fromFixed LaneCost.StateRecordHash.digest)).on data)

abbrev Comparison := Loaded × Loaded
def both (p : Comparison) := frame (src p.1) (src p.2)
def evidence (p : Comparison) : CheckpointSeedBinding.Evidence := .inr ⟨.state,words p.1,words p.2⟩
def checked (p : Comparison) := [CheckpointCheckedReference.check p.1.request.1.submission p.1.request.2 (evidence p)]

theorem report_state (p : Comparison)
    (different : (p.1.request.1.submission.key p.1.request.2).lane.ppElems ≠
      (p.2.request.1.submission.key p.2.request.2).lane.ppElems) :
    CheckpointCrossApplication.report p.1.request.1.submission p.2.request.1.submission
      p.1.request.2 p.2.request.2 = some (evidence p) := by
  simp only [CheckpointCrossApplication.report,ite_eq_right different,reported_words p.1,reported_words p.2]
  rfl

attribute [local irreducible] PhysicalPolynomial.Computes Duplex.hash words digest in
theorem checker : PhysicalPolynomial.Computes both checked := by
  have l (x : Comparison) : Expr.input.fst.eval (both x) = src x.1 := Split.fst_frame ..
  have r (x : Comparison) : Expr.input.snd.eval (both x) = src x.2 := Split.snd_frame ..
  have left : PhysicalPolynomial.Computes both (fun x : Comparison => src x.1) :=
    (funext l) ▸ PhysicalPolynomial.affine Expr.input.fst.compileAtCost both
  have right : PhysicalPolynomial.Computes both (fun x : Comparison => src x.2) :=
    (funext r) ▸ PhysicalPolynomial.affine Expr.input.snd.compileAtCost both
  have msgs := CheckpointParameterRequest.compare_fields (fun p : Comparison => words p.1) (fun p => words p.2)
    (left.follow (messages.on Prod.fst)) (right.follow (messages.on Prod.snd))
  have hashes := CheckpointParameterRequest.compare_fields (fun p : Comparison => digest p.1) (fun p => digest p.2)
    (left.follow (digests.on Prod.fst)) (right.follow (digests.on Prod.snd))
  let tape (p : Comparison) := frame [decide (words p.1 = words p.2)] [decide (digest p.1 = digest p.2)]
  let select := Expr.choice Expr.input.fst (.const [false]) Expr.input.snd
  have value (p : Comparison) : select.eval (tape p) = checked p := by
    have eqn : CheckpointCheckedReference.check p.1.request.1.submission p.1.request.2 (evidence p) =
        decide (words p.1 ≠ words p.2 ∧ digest p.1 = digest p.2) := by
      apply Bool.eq_iff_iff.mpr
      rw [CheckpointCheckedReference.check_iff,decide_eq_true_iff]
      rw [evidence,CheckpointSeedBinding.wins,and_iff_right
        (show (SpongePair.mk .state (words p.1) (words p.2)).AtDomainWidth from ⟨words_width _,words_width _⟩)]
      simp only [SpongePair.Wins,digest]
    simp only [select,tape,Expr.eval,Split.fst_frame,Split.snd_frame,List.headD_cons,decide_eq_true_eq,checked,eqn]
    by_cases same : words p.1 = words p.2 <;> simp [same]
  exact (msgs.frame hashes).follow ((funext value) ▸ PhysicalPolynomial.affine select.compileAtCost tape)

def parameters (x : Loaded) := List.ofFn (x.request.1.submission.key x.request.2).lane.ppElems

attribute [local irreducible] PhysicalPolynomial.Computes Duplex.hash seedBits in
theorem parameter_words : PhysicalPolynomial.Computes src (fun x => CheckpointEvidenceEquality.encode (parameters x)) := by
  let setup := fun x : Loaded => x.request.1.submission.key x.request.2
  have hashed := (computes_key.on Loaded.request).follow
    ((CheckpointParameterRequest.bit_call LaneCost.FoldProverSetupDigest.digest).on setup)
  have form (x : Loaded) : seedBits (setup x).lane.pp = CheckpointEvidenceEquality.encode (parameters x) :=
    congrArg seedBits (LaneIVC.bytesOfElems_ppElems (setup x).lane).symm
  exact (congrArg (PhysicalPolynomial.Computes src) (funext form)).mp hashed

def reportedCheck (p : Comparison) := [((CheckpointCrossApplication.report p.1.request.1.submission
    p.2.request.1.submission p.1.request.2 p.2.request.2).map
    (CheckpointCheckedReference.check p.1.request.1.submission p.1.request.2)).getD false]

attribute [local irreducible] PhysicalPolynomial.Computes Duplex.hash in
theorem report_checker : PhysicalPolynomial.Computes both reportedCheck := by
  let args := fun p : Comparison => (p.1.request,p.2.request)
  have l (p : Comparison) : Expr.input.fst.eval (both p) = src p.1 := Split.fst_frame ..
  have r (p : Comparison) : Expr.input.snd.eval (both p) = src p.2 := Split.snd_frame ..
  have left : PhysicalPolynomial.Computes both (fun p : Comparison => src p.1) := (funext l) ▸ PhysicalPolynomial.affine Expr.input.fst.compileAtCost both
  have right : PhysicalPolynomial.Computes both (fun p : Comparison => src p.2) := (funext r) ▸ PhysicalPolynomial.affine Expr.input.snd.compileAtCost both
  have equal := CheckpointParameterRequest.compare_fields (fun p : Comparison => parameters p.1) (fun p => parameters p.2)
    (left.follow (parameter_words.on Prod.fst)) (right.follow (parameter_words.on Prod.snd))
  let flags (p : Comparison) := frame [decide (parameters p.1 = parameters p.2)]
    (frame (checkedEvidence (args p)) (checked p))
  let choose := Expr.choice Expr.input.fst Expr.input.snd.fst Expr.input.snd.snd
  have form (p : Comparison) : choose.eval (flags p) = reportedCheck p := by
    simp only [choose,flags,Expr.eval,Split.fst_frame,Split.snd_frame,List.headD_cons,decide_eq_true_eq,
      parameters,List.ofFn_inj,reportedCheck]
    by_cases same : (p.1.request.1.submission.key p.1.request.2).lane.ppElems = (p.2.request.1.submission.key p.2.request.2).lane.ppElems
    · rw [ite_eq_left same,CheckpointCrossApplication.report,ite_eq_left same,Option.map_some,Option.getD_some]
      unfold checkedEvidence
      apply congrArg (fun b : Bool => [b])
      apply congrArg (CheckpointCheckedReference.check _ _)
      rfl
    · rw [ite_eq_right same,report_state p same,Option.map_some,Option.getD_some]
      exact Eq.refl (checked p)
  exact (equal.frame ((computes_evidence.on args).frame checker)).follow
    ((funext form) ▸ PhysicalPolynomial.affine choose.compileAtCost flags)

def collisionBit (p : Comparison) := [(CheckpointCheckedReference.collision p.1.request.2 p.2.request.2
  (argument p.1.request.1) (argument p.2.request.1)).isSome]

theorem collision_machine : PhysicalPolynomial.Computes both collisionBit := by
  have decoded (x : Loaded) : Kind14Arguments.decode (argument x.request.1) = some x.request.1.submission :=
    (Kind14Arguments.decode_iff ..).mpr ⟨x.request.1.args,rfl,x.request.1.valid⟩
  suffices reportedCheck = collisionBit from this ▸ report_checker
  funext p
  simp only [reportedCheck,collisionBit,CheckpointCheckedReference.collision,decoded,Option.bind_eq_bind,Option.bind_some]
  cases CheckpointCrossApplication.report p.1.request.1.submission p.2.request.1.submission p.1.request.2 p.2.request.2 with
  | none => rfl
  | some e => cases h : CheckpointCheckedReference.check p.1.request.1.submission p.1.request.2 e <;> simp [h]

def pairBits (x y : List F) := frame (CheckpointEvidenceEquality.encode x) (CheckpointEvidenceEquality.encode y)

def evidenceBits : CheckpointSeedBinding.Evidence → List Bool
  | .inl (x,y) => frame [true] (pairBits x y)
  | .inr ⟨.state,x,y⟩ => frame [false] (pairBits x y)
  | .inr ⟨.accumulator,_,_⟩ => []

def witnessBits : Option CheckpointReferenceReporter.Result → List Bool
  | some (.inl (_,_,e)) => evidenceBits e
  | _ => []

def witnessRead (tape : List Bool) : Option CheckpointSeedBinding.Evidence := do
  let (parameter,left,right) ← CheckpointWitnessRange.readCanonical tape
  let x := Duplex.elemsOfBytes (q := Params.v1Modulus) (← readOctets left)
  let y := Duplex.elemsOfBytes (q := Params.v1Modulus) (← readOctets right)
  return if parameter then .inl (x,y) else .inr ⟨.state,x,y⟩

theorem canonical_witness {tape : List Bool} {e : CheckpointSeedBinding.Evidence}
    (read : witnessRead tape = some e) : evidenceBits e = tape := by
  obtain ⟨⟨b,l,r⟩,parsed,decoded⟩ := Option.bind_eq_some_iff.mp read
  obtain ⟨wire,x,y,hx,hy⟩ := CheckpointWitnessRange.canonical_parts parsed
  change seedBits (Duplex.bytesOfElems x) = l at hx
  change seedBits (Duplex.bytesOfElems y) = r at hy
  subst l
  subst r
  cases b <;> simp [readOctets_seedBits,Circuit.elemsOfBytes_bytesOfElems (by decide : Params.v1Modulus ≤ 2^64)] at decoded <;>
    subst e <;> exact wire

theorem witness_read (s t : Submission) (z w : Seed) (bytes refs : List Bool)
    (left : Kind14Arguments.decode bytes = some s) (right : Kind14Arguments.decode refs = some t) :
    witnessRead (witnessBits (CheckpointCheckedReference.collision z w bytes refs)) =
      (CheckpointCrossApplication.report s t z w).filter (CheckpointCheckedReference.check s z) := by
  have fields (x y : List F) (b : Bool) :
      witnessRead (frame [b] (pairBits x y)) =
        some (if b then .inl (x,y) else .inr ⟨.state,x,y⟩) := by
    have whole (words : List F) : CheckpointWitnessFrame.aligned (seedBits (Duplex.bytesOfElems words)) = true := by
      change CheckpointWitnessFrame.aligned (CheckpointEvidenceEquality.encode words) = true
      simp [CheckpointWitnessFrame.aligned,CheckpointEvidenceEquality.length]
    cases b <;> simp [witnessRead,CheckpointWitnessRange.readCanonical,CheckpointWitnessRange.range_encoding,
      CheckpointWitnessFrame.readAligned,CheckpointWitnessFrame.read,pairBits,StageProjection.unframe_frame,Option.filter_some,whole,CheckpointEvidenceEquality.encode,
      readOctets_seedBits,Circuit.elemsOfBytes_bytesOfElems (by decide : Params.v1Modulus ≤ 2^64)]
  simp only [CheckpointCheckedReference.collision,left,right,Option.bind_eq_bind,Option.bind_some]
  unfold CheckpointCrossApplication.report
  split
  · simp only [Option.bind_some,Option.filter_some]
    split <;> first | exact fields _ _ true | rfl
  · cases hx : CheckpointCrossApplication.stateWords s z <;> cases hy : CheckpointCrossApplication.stateWords t w <;>
      simp only [Option.bind_eq_bind,Option.bind_some,Option.bind_none,pure,Option.filter_some]
    all_goals first | rfl | split <;> first | exact fields _ _ false | rfl

def collisionWitness (p : Comparison) := witnessBits (CheckpointCheckedReference.collision
  p.1.request.2 p.2.request.2 (argument p.1.request.1) (argument p.2.request.1))

attribute [local irreducible] PhysicalPolynomial.Computes in
theorem witness_machine : PhysicalPolynomial.Computes both collisionWitness := by
  let param (x : Loaded) := CheckpointSeedBinding.input x.request.1.submission x.request.2
  have payload : PhysicalPolynomial.Computes src (fun x => CheckpointEvidenceEquality.encode (param x)) :=
    (computes_key.on Loaded.request).follow ((CheckpointParameterRequest.bit_call LaneCost.FoldProverSetupDigest.payload).on
      (fun x : Loaded => x.request.1.submission.key x.request.2))
  have l (p : Comparison) : Expr.input.fst.eval (both p) = src p.1 := Split.fst_frame ..
  have r (p : Comparison) : Expr.input.snd.eval (both p) = src p.2 := Split.snd_frame ..
  have left : PhysicalPolynomial.Computes both (fun p : Comparison => src p.1) := (funext l) ▸ PhysicalPolynomial.affine Expr.input.fst.compileAtCost both
  have right : PhysicalPolynomial.Computes both (fun p : Comparison => src p.2) := (funext r) ▸ PhysicalPolynomial.affine Expr.input.snd.compileAtCost both
  have equal := CheckpointParameterRequest.compare_fields (fun p : Comparison => parameters p.1) (fun p => parameters p.2)
    (left.follow (parameter_words.on Prod.fst)) (right.follow (parameter_words.on Prod.snd))
  have pp := (left.follow (payload.on Prod.fst)).frame (right.follow (payload.on Prod.snd))
  have state := (left.follow (messages.on Prod.fst)).frame (right.follow (messages.on Prod.snd))
  let parts (p : Comparison) := frame (collisionBit p) (frame [decide (parameters p.1 = parameters p.2)]
    (frame (pairBits (param p.1) (param p.2)) (pairBits (words p.1) (words p.2))))
  let select := Expr.choice Expr.input.fst
    (.frame Expr.input.snd.fst (.choice Expr.input.snd.fst Expr.input.snd.snd.fst Expr.input.snd.snd.snd)) (.const [])
  have decode (x : Loaded) : Kind14Arguments.decode (argument x.request.1) = some x.request.1.submission :=
    (Kind14Arguments.decode_iff ..).mpr ⟨x.request.1.args,rfl,x.request.1.valid⟩
  have form (p : Comparison) : select.eval (parts p) = collisionWitness p := by
    simp only [select,parts,Expr.eval,Split.fst_frame,Split.snd_frame,collisionBit,collisionWitness,
      CheckpointCheckedReference.collision,decode,Option.bind_eq_bind,Option.bind_some,List.headD_cons,
      parameters,List.ofFn_inj]
    by_cases same : (p.1.request.1.submission.key p.1.request.2).lane.ppElems = (p.2.request.1.submission.key p.2.request.2).lane.ppElems
    · simp only [CheckpointCrossApplication.report,ite_eq_left same,Option.bind_some,decide_eq_true same]
      split <;> rfl
    · rw [report_state p same]
      simp only [Option.bind_some,decide_eq_false same]
      split <;> rfl
  exact (collision_machine.frame (equal.frame (pp.frame state))).follow
    ((funext form) ▸ PhysicalPolynomial.affine select.compileAtCost parts)

open CheckpointSeedBinding in
theorem parameter_collision (s t : Submission) (z w : Seed) (bytes refs : List Bool) (x y : List F)
    (left : Kind14Arguments.decode bytes = some s) (right : Kind14Arguments.decode refs = some t)
    (hit : CheckpointCheckedReference.collision z w bytes refs = some (.inl (s,z,.inl (x,y)))) :
    x = input s z ∧ y = input t w ∧ z ≠ w ∧ prefixDiff 8 x y ∧
      Duplex.hash Duplex.v1 (tag s z) x 4 = Duplex.hash Duplex.v1 (tag t w) y 4 := by
  simp only [CheckpointCheckedReference.collision,left,right,Option.bind_eq_bind,Option.bind_some,
    Option.bind_eq_some_iff] at hit
  obtain ⟨e,report,checked⟩ := hit
  split at checked
  next ok =>
    cases Option.some.inj checked
    have valid := (CheckpointCheckedReference.check_iff ..).mp ok
    have diff : prefixDiff 8 x y := valid.1
    rw [CheckpointCrossApplication.report] at report
    split at report
    next same =>
      cases Option.some.inj report
      refine ⟨rfl,rfl,?_,diff,pp_hash s z w t same⟩
      intro eqn
      subst w
      apply (of_decide_eq_true diff).2.2
      have size : ((seedWords (List.ofFn z)).map (Fin.ofNat Params.v1Modulus)).length = 8 := by
        simp [seedWords]
      simp only [input,ppInput,List.append_assoc,List.map_append,List.take_left' size]
    next =>
      simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at report
      obtain ⟨_,_,_,_,bad⟩ := report
      cases bad
  next => cases checked

abbrev SeededPair := CheckpointArgumentKeyRequest.Comparison

def parameterWitness (p : SeededPair) :=
  match CheckpointCheckedReference.collision p.1.2 p.2.2 (argument p.1.1) (argument p.2.1) with
  | some (.inl (_,_,.inl (x,y))) => frame [true] (pairBits x y)
  | _ => []

attribute [local irreducible] PhysicalPolynomial.Computes Duplex.hash seedBits CheckpointCheckedReference.check Application.lane in
theorem parameter_witness_machine : PhysicalPolynomial.Computes bothArguments parameterWitness := by
  let setup (x : SeededArgument) := x.1.submission.key x.2
  let param (x : SeededArgument) := CheckpointSeedBinding.input x.1.submission x.2
  let digestWords (x : SeededArgument) := List.ofFn (setup x).lane.ppElems
  have payload : PhysicalPolynomial.Computes source (fun x => CheckpointEvidenceEquality.encode (param x)) :=
    computes_key.follow ((CheckpointParameterRequest.bit_call LaneCost.FoldProverSetupDigest.payload).on setup)
  have digest := computes_key.follow ((CheckpointParameterRequest.bit_call LaneCost.FoldProverSetupDigest.digest).on setup)
  have form (x : SeededArgument) : seedBits (setup x).lane.pp = CheckpointEvidenceEquality.encode (digestWords x) :=
    congrArg seedBits (LaneIVC.bytesOfElems_ppElems (setup x).lane).symm
  have hashes := (congrArg (PhysicalPolynomial.Computes source) (funext form)).mp digest
  have l (p : SeededPair) : Expr.input.fst.eval (bothArguments p) = source p.1 := Split.fst_frame ..
  have r (p : SeededPair) : Expr.input.snd.eval (bothArguments p) = source p.2 := Split.snd_frame ..
  have left : PhysicalPolynomial.Computes bothArguments (fun p : SeededPair => source p.1) :=
    (funext l) ▸ PhysicalPolynomial.affine Expr.input.fst.compileAtCost bothArguments
  have right : PhysicalPolynomial.Computes bothArguments (fun p : SeededPair => source p.2) :=
    (funext r) ▸ PhysicalPolynomial.affine Expr.input.snd.compileAtCost bothArguments
  have equal := CheckpointParameterRequest.compare_fields (fun p : SeededPair => digestWords p.1) (fun p => digestWords p.2)
    (left.follow (hashes.on Prod.fst)) (right.follow (hashes.on Prod.snd))
  have fields := (left.follow (payload.on Prod.fst)).frame (right.follow (payload.on Prod.snd))
  let parts (p : SeededPair) := frame [decide (digestWords p.1 = digestWords p.2)]
    (frame (checkedEvidence p) (pairBits (param p.1) (param p.2)))
  let emit := Expr.choice Expr.input.fst (.choice Expr.input.snd.fst (.frame (.const [true]) Expr.input.snd.snd)
    (.const [])) (.const [])
  have decode (x : Checked) : Kind14Arguments.decode (argument x) = some x.submission :=
    (Kind14Arguments.decode_iff ..).mpr ⟨x.args,rfl,x.valid⟩
  have flag (p : SeededPair) : checkedEvidence p =
      [CheckpointCheckedReference.check p.1.1.submission p.1.2 (.inl (param p.1,param p.2))] := rfl
  have output (p : SeededPair) : emit.eval (parts p) = parameterWitness p := by
    simp only [emit,parts,Expr.eval,Split.fst_frame,Split.snd_frame,List.headD_cons,flag,param,
      parameterWitness,CheckpointCheckedReference.collision,decode,Option.bind_eq_bind,Option.bind_some,
      digestWords,setup,List.ofFn_inj,decide_eq_true_eq,CheckpointCrossApplication.report]
    by_cases same : (p.1.1.submission.key p.1.2).lane.ppElems = (p.2.1.submission.key p.2.2).lane.ppElems
    · simp only [ite_eq_left same,Option.bind_some]
      split <;> rfl
    · rw [ite_eq_right same,ite_eq_right same]
      cases CheckpointCrossApplication.stateWords p.1.1.submission p.1.2 <;>
        cases CheckpointCrossApplication.stateWords p.2.1.submission p.2.2 <;>
        simp only [Option.bind_some,Option.bind_none,pure]
      split_ifs <;> rfl
  exact (equal.frame (computes_evidence.frame fields)).follow
    ((funext output) ▸ PhysicalPolynomial.affine emit.compileAtCost parts)

def unavailable (x : SeededArgument) := CheckpointCrossApplication.stateWords x.1.submission x.2 = none

theorem missing_file (x : SeededArgument) (missing : x.1.submission.file = none) : unavailable x := by
  unfold unavailable CheckpointCrossApplication.stateWords
  cases h : x.1.submission.read x.2 with
  | none => rfl
  | some c =>
    have represented := ((read_iff _ _ _).mp h).2.2.2
    rw [missing] at represented
    cases hp : c.proof with
    | none => simp [hp]
    | some p => rw [hp] at represented; exact False.elim represented

theorem unavailable_witness (p : SeededPair) (absent : unavailable p.1 ∨ unavailable p.2) :
    parameterWitness p = witnessBits (CheckpointCheckedReference.collision p.1.2 p.2.2
      (argument p.1.1) (argument p.2.1)) := by
  have decode (x : Checked) : Kind14Arguments.decode (argument x) = some x.submission :=
    (Kind14Arguments.decode_iff ..).mpr ⟨x.args,rfl,x.valid⟩
  simp only [parameterWitness,CheckpointCheckedReference.collision,decode,Option.bind_eq_bind,Option.bind_some,
    CheckpointCrossApplication.report]
  by_cases same : (p.1.1.submission.key p.1.2).lane.ppElems = (p.2.1.submission.key p.2.2).lane.ppElems
  · simp only [ite_eq_left same,Option.bind_some]
    split_ifs <;> rfl
  · simp only [ite_eq_right same]
    rcases absent with h | h
    · unfold unavailable at h
      rw [h]; rfl
    · unfold unavailable at h
      rw [h]
      cases CheckpointCrossApplication.stateWords p.1.1.submission p.1.2 <;> rfl

theorem clocked_witness :
    ∃ (control : ℕ) (time : Polynomial ℕ), ∀ width : ℕ,
      ∃ run : List Bool → List Bool,
        (ClockedOutput.profile control (time.eval width) 0).Admits (fun _ => 0) (fun x _ => run x) ∧
        ∀ p : Comparison, (both p).length ≤ width → run (both p) = collisionWitness p := by
  obtain ⟨m,time,finite,correct⟩ := witness_machine
  refine ⟨controlSize m.tm,time,fun width => ?_⟩
  let limit := time.eval width
  refine ⟨fun x => ClockedOutput.output m limit (machineInput x []),?_,?_⟩
  · simpa only [List.ofFn_zero] using ClockedOutput.admits m (controlSize m.tm) limit 0 (fun _ => 0)
      le_rfl finite (fun _ => Nat.zero_le _)
  · intro p room
    obtain ⟨h⟩ := correct p
    exact ClockedOutput.agrees m h (BytePipeline.monotone_eval time room)

def comparisonTape (z w : Seed) (bytes refs : List Bool) :=
  frame (frame (seedBits (List.ofFn z)) bytes) (frame (seedBits (List.ofFn w)) refs)

private theorem loaded_label (z : Seed) (bytes : List Bool) (v : CheckpointCrossApplication.Label)
    (hit : CheckpointReferenceRetry.verifiedLabel z bytes = some v) :
    ∃ x : Loaded, x.request.2 = z ∧ argument x.request.1 = bytes ∧
      CheckpointReferenceFiles.accepted x.request.1.submission z ∧
      CheckpointCrossApplication.label x.request.1.submission z = some v := by
  obtain ⟨s,read,valid⟩ := Option.bind_eq_some_iff.mp hit
  split at valid
  next ok =>
    obtain ⟨a,wire,checked⟩ := (Kind14Arguments.decode_iff bytes s).mp read
    obtain ⟨d,digest,_⟩ := Option.map_eq_some_iff.mp valid
    obtain ⟨c,hc,p,hp,_⟩ := CheckpointOutputBinding.digest_read s z d digest
    exact ⟨⟨(⟨a,s,checked⟩,z),c,p,hc,hp⟩,rfl,wire,ok,valid⟩
  next => cases valid

open CheckpointSeedBinding (prefixDiff)

def distinctPrefix : CheckpointSeedBinding.Evidence → Bool
  | .inl (x,y) => prefixDiff 8 x y
  | .inr ⟨.state,x,y⟩ => decide (x.length = HashDomain.state.words ∧ y.length = HashDomain.state.words) && prefixDiff 4 x y
  | .inr ⟨.accumulator,_,_⟩ => false

theorem prefix_persists (n : ℕ) (x y u v : List F) (distinct : prefixDiff n x y) :
    (x ++ u).take n ≠ (y ++ v).take n := by
  obtain ⟨left,right,ne⟩ := of_decide_eq_true distinct
  rwa [List.take_append_of_le_length left,List.take_append_of_le_length right]

def firstBlock (x : List F) := (x ++ List.replicate 12 0).take 12

theorem different_blocks (e : CheckpointSeedBinding.Evidence) (valid : distinctPrefix e) :
    match e with
    | .inl (x,y) => firstBlock x ≠ firstBlock y
    | .inr pair => firstBlock pair.left ≠ firstBlock pair.right := by
  have kept {n : ℕ} {x y : List F} (room : n ≤ 12) (h : prefixDiff n x y) : firstBlock x ≠ firstBlock y := by
    intro eqn
    apply prefix_persists n x y (List.replicate 12 0) (List.replicate 12 0) h
    simpa only [firstBlock,List.take_take,Nat.min_eq_left room] using congrArg (List.take n) eqn
  cases e with
  | inl p => exact kept (by decide : 8 ≤ 12) valid
  | inr p =>
    cases p with
    | mk domain x y => cases domain with
      | state => exact kept (by decide : 4 ≤ 12) (Bool.and_eq_true_iff.mp valid).2
      | accumulator => cases valid

private theorem separated_heads (n : ℕ) (x y u v : List F) (left : x.length = n)
    (right : y.length = n) (ne : x ≠ y) : prefixDiff n (x ++ u) (y ++ v) := by
  apply decide_eq_true
  simp only [List.length_append,left,right,List.take_left' left,List.take_left' right]
  exact ⟨by omega,by omega,ne⟩

private theorem report_prefix (p : Comparison) (different : p.1.request.2 ≠ p.2.request.2)
    (e : CheckpointSeedBinding.Evidence) (report : CheckpointCrossApplication.report p.1.request.1.submission
      p.2.request.1.submission p.1.request.2 p.2.request.2 = some e) : distinctPrefix e := by
  by_cases same : (p.1.request.1.submission.key p.1.request.2).lane.ppElems =
      (p.2.request.1.submission.key p.2.request.2).lane.ppElems
  · rw [CheckpointCrossApplication.report,ite_eq_left same] at report
    cases Option.some.inj report
    exact CheckpointSeedBinding.seed_prefix _ _ _ _ different
  · rw [report_state p same] at report
    cases Option.some.inj report
    simp only [evidence,distinctPrefix,Bool.and_eq_true_iff]
    refine ⟨decide_eq_true ⟨words_width p.1,words_width p.2⟩,?_⟩
    have shape (x : Loaded) : words x = (x.request.1.submission.key x.request.2).lane.stateElems
        (CheckpointSeedBinding.expected _ _ x.claim x.proof) := by
      have h := reported_words x
      simp only [CheckpointCrossApplication.stateWords,x.read,Option.bind_eq_bind,Option.bind_some,x.present,pure] at h
      exact (Option.some.inj h).symm
    rw [shape,shape]
    simp only [LaneIVC.stateElems,List.append_assoc]
    exact separated_heads _ _ _ _ _ (List.length_ofFn ..) (List.length_ofFn ..)
      (fun eqn => same (List.ofFn_injective eqn))

def checkedOutput (z : Seed) (bytes out : List Bool) : Prop :=
  ∃ s e, Kind14Arguments.decode bytes = some s ∧ witnessRead out = some e ∧ distinctPrefix e ∧ CheckpointSeedBinding.wins s z e

attribute [local irreducible] CheckpointReferenceRetry.verifiedLabel CheckpointCrossApplication.label CheckpointSeedBinding.wins Kind14Arguments.decode CheckpointCrossApplication.report ClockedOutput.profile in
theorem matched_profile :
    ∃ (control : ℕ) (time : Polynomial ℕ), ∀ width : ℕ, ∃ run : List Bool → List Bool,
      (ClockedOutput.profile control (time.eval width) 0).Admits (fun _ => 0) (fun x _ => run x) ∧
      ∀ (z w : Seed) (bytes refs : List Bool) (v : CheckpointCrossApplication.Label), z ≠ w →
        CheckpointReferenceRetry.verifiedLabel z bytes = some v →
        CheckpointReferenceRetry.verifiedLabel w refs = some v →
        (comparisonTape z w bytes refs).length ≤ width →
        checkedOutput z bytes (run (comparisonTape z w bytes refs)) := by
  obtain ⟨control,time,bounded⟩ := clocked_witness
  refine ⟨control,time,fun width => ?_⟩
  obtain ⟨run,cost,correct⟩ := bounded width
  refine ⟨run,cost,?_⟩
  intro z w bytes refs v different first second room
  obtain ⟨x,rfl,rfl,ok,lx⟩ := loaded_label z bytes v first
  obtain ⟨y,rfl,rfl,valid,ly⟩ := loaded_label w refs v second
  have decoded (a : Loaded) : Kind14Arguments.decode (argument a.request.1) = some a.request.1.submission :=
    (Kind14Arguments.decode_iff ..).mpr ⟨a.request.1.args,rfl,a.request.1.valid⟩
  obtain ⟨e,report,win⟩ := CheckpointCrossApplication.reports _ _ _ _ different v lx ly ok valid
  refine ⟨_,e,decoded x,?_,report_prefix (x,y) different e report,win⟩
  apply (congrArg witnessRead (correct (x,y) room)).trans
  exact (witness_read _ _ _ _ _ _ (decoded x) (decoded y)).trans (by
    simp only [report,Option.filter_some,ite_eq_left ((CheckpointCheckedReference.check_iff ..).mpr win)])

open HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped BigOperators Classical

noncomputable def missedMatch (width : ℕ) (z : Seed) (bytes : List Bool) (refs : Seed → List Bool)
    (v : CheckpointCrossApplication.Label) : ℝ := 𝔼 w : Seed,
  if z ≠ w ∧ CheckpointReferenceRetry.verifiedLabel w (refs w) = some v ∧
      (comparisonTape z w bytes (refs w)).length ≤ width then 0 else 1

def winsAt (run : List Bool → List Bool) (z : Seed) (bytes : List Bool) (refs : Seed → List Bool)
    (w : Seed) : Bool := (Kind14Arguments.decode bytes).any fun s =>
  (witnessRead (run (comparisonTape z w bytes (refs w)))).any (fun e => distinctPrefix e && CheckpointCheckedReference.check s z e)

def validationCandidate (bytes out : List Bool) := do
  let s ← Kind14Arguments.decode bytes
  let e ← (witnessRead out).filter distinctPrefix
  return (s,e)

def validate (z : Seed) (bytes out : List Bool) : CheckpointEvidenceCost.Program Bool :=
  match validationCandidate bytes out with
  | none => pure false
  | some (s,e) => CheckpointEvidenceCost.check s z e

def validationCalls (bytes out : List Bool) :=
  ((validationCandidate bytes out).map (fun p => CheckpointEvidenceCost.evidenceCalls p.2)).getD 0

theorem validation_bound (z : Seed) (bytes out : List Bool) :
    (validate z bytes out).QueryBound (validationCalls bytes out) := by
  unfold validate validationCalls
  cases validationCandidate bytes out with
  | none => exact .pure _ _
  | some p => exact CheckpointEvidenceCost.budget p.1 z p.2

private theorem hash_call_limit (n : ℕ) : RoK.Duplex.hashCalls 12 n 4 ≤ n / 12 + 1 := by
  have count (k : ℕ) (a : Fin 13) :
      12 * (RoK.Duplex.absorbCalls a k).2 + (RoK.Duplex.absorbCalls a k).1.val = a.val + k := by
    induction k generalizing a with
    | zero => simp [RoK.Duplex.absorbCalls]
    | succ k ih =>
      rw [RoK.Duplex.absorbCalls]
      split
      next last =>
        subst a
        have h := ih (RoK.Duplex.succPos (0 : Fin 13))
        change 12 * ((RoK.Duplex.absorbCalls (RoK.Duplex.succPos (0 : Fin 13)) k).2 + 1) +
          (RoK.Duplex.absorbCalls (RoK.Duplex.succPos (0 : Fin 13)) k).1.val = 12 + (k+1)
        change 12 * _ + _ = 1 + k at h
        omega
      next other =>
        have small : a.val < 12 := by
          have ne : a.val ≠ 12 := fun eqn => other (Fin.ext eqn)
          omega
        have h := ih (RoK.Duplex.succPos a)
        simpa only [RoK.Duplex.succPos,dite_eq_left small,Nat.add_assoc,Nat.add_comm 1 k] using h
  have h := count n 0
  have squeeze (p : Fin 13) : (RoK.Duplex.squeezeCalls (p, Fin.last 12) 4).2 = 1 := rfl
  rw [RoK.Duplex.hashCalls,squeeze]
  change 12 * _ + _ = 0 + n at h
  omega

theorem validation_size (bytes out : List Bool) : validationCalls bytes out ≤ out.length / 768 + 2 := by
  have bound (b : Bool) (x y : List F) :
      CheckpointEvidenceCost.calls x y ≤ (frame [b] (pairBits x y)).length / 768 + 2 := by
    simp only [pairBits,FramedMSIS.frame_length,CheckpointEvidenceEquality.length,List.length_cons,List.length_nil]
    unfold CheckpointEvidenceCost.calls
    split
    · omega
    · have hx := hash_call_limit x.length
      have hy := hash_call_limit y.length
      omega
  unfold validationCalls
  cases hc : validationCandidate bytes out with
  | none => simp
  | some p =>
    obtain ⟨s,e⟩ := p
    simp only [validationCandidate,Option.bind_eq_bind,Option.bind_eq_some_iff,pure] at hc
    obtain ⟨_,_,q,read,eqn⟩ := hc
    cases Option.some.inj eqn
    have ⟨parsed,distinct⟩ := Option.filter_eq_some_iff.mp read
    rw [←canonical_witness parsed]
    cases e with
    | inl pair => exact bound true pair.1 pair.2
    | inr pair =>
      cases pair with
      | mk d x y => cases d with
        | state => exact bound false x y
        | accumulator => cases distinct

theorem validation_value (run : List Bool → List Bool) (z : Seed) (bytes : List Bool) (refs : Seed → List Bool)
    (w : Seed) : (validate z bytes (run (comparisonTape z w bytes (refs w)))).run Duplex.v1.permute =
      winsAt run z bytes refs w := by
  unfold validate validationCandidate winsAt
  cases Kind14Arguments.decode bytes with
  | none => rfl
  | some s =>
    cases witnessRead (run (comparisonTape z w bytes (refs w))) with
    | none => rfl
    | some e => cases h : distinctPrefix e <;> simp [Option.filter_some,h,CheckpointEvidenceCost.checked]; rfl

theorem winsAt_iff (run : List Bool → List Bool) (z : Seed) (bytes : List Bool) (refs : Seed → List Bool) (w : Seed) :
    winsAt run z bytes refs w ↔ checkedOutput z bytes (run (comparisonTape z w bytes (refs w))) := by
  simp only [winsAt,checkedOutput,Option.any_eq_true,Bool.and_eq_true,CheckpointCheckedReference.check_iff]
  constructor
  · rintro ⟨s,read,e,report,win⟩
    exact ⟨s,e,read,report,win⟩
  · rintro ⟨s,e,read,report,win⟩
    exact ⟨s,read,e,report,win⟩

def searchCharge (test : Seed → Bool) (price : Seed → ℕ) : (n : ℕ) → Retry.Tape Seed n → ℕ
  | 0,_ => 0
  | n+1,(w,tail) => price w + if test w then 0 else searchCharge test price n tail

theorem mean_charge (test : Seed → Bool) (price : Seed → ℕ) (n : ℕ) :
    (𝔼 tape : Retry.Tape Seed n, (searchCharge test price n tape : ℝ)) =
      (𝔼 w : Seed, (price w : ℝ)) * Retry.calls (Retry.rejects test) n := by
  induction n with
  | zero => simp [searchCharge,Retry.calls]
  | succ n ih =>
    rw [Retry.mean_step]
    have step (w : Seed) : (𝔼 tail : Retry.Tape Seed n, (searchCharge test price (n+1) (w,tail) : ℝ)) =
        price w + (if test w then (0:ℝ) else 1) *
          ((𝔼 u : Seed, (price u : ℝ)) * Retry.calls (Retry.rejects test) n) := by
      cases flag : test w <;> simp [searchCharge,flag,expect_add_distrib,ih]
    simp_rw [step,expect_add_distrib,←expect_mul]
    change _ + Retry.rejects test * _ = _
    rw [Retry.calls]
    ring

theorem validation_charge (run : List Bool → List Bool) (z : Seed) (bytes : List Bool) (refs : Seed → List Bool)
    (n : ℕ) :
    let out w := run (comparisonTape z w bytes (refs w))
    let test := winsAt run z bytes refs
    (𝔼 tape : Retry.Tape Seed n, (searchCharge test
        (fun w => ((validate z bytes (out w)).trace Duplex.v1.permute).length) n tape : ℝ)) ≤
      (𝔼 w : Seed, (validationCalls bytes (out w) : ℝ)) * Retry.calls (Retry.rejects test) n := by
  intro out test
  rw [mean_charge]
  apply mul_le_mul_of_nonneg_right _ (Retry.calls_nonneg (expect_nonneg fun _ _ => by split <;> norm_num) n)
  apply expect_le_expect fun w _ => ?_
  exact_mod_cast CheckpointPermutation.trace_bound Duplex.v1.permute (validation_bound z bytes (out w))

theorem validation_profile_charge (profile : MachineProfile) (run : List Bool → List Bool)
    (bounded : profile.Admits (fun _ => 0) (fun x _ => run x))
    (z : Seed) (bytes : List Bool) (refs : Seed → List Bool) (n : ℕ) :
    let input w := comparisonTape z w bytes (refs w)
    let test := winsAt run z bytes refs
    (𝔼 tape : Retry.Tape Seed n, (searchCharge test
        (fun w => ((validate z bytes (run (input w))).trace Duplex.v1.permute).length) n tape : ℝ)) ≤
      (𝔼 w : Seed, ((meanOutputBudget profile (input w).length / 768 + 2 : ℕ) : ℝ)) *
        Retry.calls (Retry.rejects test) n := by
  intro input test
  apply (validation_charge run z bytes refs n).trans
  apply mul_le_mul_of_nonneg_right _ (Retry.calls_nonneg (expect_nonneg fun _ _ => by split <;> norm_num) n)
  apply expect_le_expect fun w _ => ?_
  have size : (run (input w)).length ≤ meanOutputBudget profile (input w).length := by
    simpa using output_sum_le bounded (input w)
  exact_mod_cast (validation_size bytes (run (input w))).trans (Nat.add_le_add_right (Nat.div_le_div_right size) 2)

theorem retry_profile :
    ∃ (control : ℕ) (time : Polynomial ℕ), ∀ width : ℕ, ∃ run : List Bool → List Bool,
      (ClockedOutput.profile control (time.eval width) 0).Admits (fun _ => 0) (fun x _ => run x) ∧
      ∀ (z : Seed) (bytes : List Bool) (refs : Seed → List Bool) (v : CheckpointCrossApplication.Label)
        (n : ℕ), CheckpointReferenceRetry.verifiedLabel z bytes = some v →
        (𝔼 tape : Retry.Tape Seed n, Retry.miss (fun _ => false) (Retry.search (winsAt run z bytes refs) n tape).1) ≤
          missedMatch width z bytes refs v ^ n ∧
        (𝔼 tape : Retry.Tape Seed n, ((Retry.search (winsAt run z bytes refs) n tape).2 : ℝ)) ≤
          Retry.calls (missedMatch width z bytes refs v) n ∧
        let price (w : Seed) := (ClockedOutput.profile control (time.eval width) 0).time.eval
          (comparisonTape z w bytes (refs w)).length
        (𝔼 tape : Retry.Tape Seed n, (searchCharge (winsAt run z bytes refs) price n tape : ℝ)) ≤
          (𝔼 w : Seed, (price w : ℝ)) * Retry.calls (missedMatch width z bytes refs v) n := by
  obtain ⟨control,time,bounded⟩ := matched_profile
  refine ⟨control,time,fun width => ?_⟩
  obtain ⟨run,profile,matched⟩ := bounded width
  refine ⟨run,profile,?_⟩
  intro z bytes refs v n original
  let test := winsAt run z bytes refs
  have le : Retry.rejects test ≤ missedMatch width z bytes refs v := by
    apply expect_le_expect fun w _ => ?_
    split_ifs with hit qualifies qualifies
    all_goals norm_num
    obtain ⟨different,label,room⟩ := qualifies
    exact False.elim (hit ((winsAt_iff ..).mpr (matched z w bytes (refs w) v different original label room)))
  have zero : Retry.badMass test (fun _ => false) = 0 := by simp [Retry.badMass,Retry.miss]
  have lo : 0 ≤ Retry.rejects test := expect_nonneg fun _ _ => by split <;> norm_num
  constructor
  · rw [Retry.failure,show Retry.badMass (winsAt run z bytes refs) (fun _ => false) = 0 from zero,zero_mul,add_zero]
    exact pow_le_pow_left₀ lo le n
  · have count := calls_mono lo le n
    refine ⟨(Retry.cost test n).le.trans count,?_⟩
    intro price
    rw [mean_charge]
    exact mul_le_mul_of_nonneg_left count (expect_nonneg fun _ _ => Nat.cast_nonneg _)

def producerCoins (bits : ℕ → ℕ) (z : Seed) :
    (Fin (bits 256) → Bool) ≃ (Fin (bits (seedBits (List.ofFn z)).length) → Bool) :=
  Equiv.cast (by rw [seedBits_length,List.length_ofFn])

variable {bits : ℕ → ℕ} (A : AdaptiveFoldGame.Run bits) {budget : Polynomial ℕ} (S : ExpectedTime budget bits A)

def produced (t : Fin (bits 256) → Bool) (w : Seed) :=
  A (seedBits (List.ofFn w)) (producerCoins bits w t)

def generationSteps (t : Fin (bits 256) → Bool) (w : Seed) :=
  S.steps (seedBits (List.ofFn w)) (producerCoins bits w t)

theorem generation_mean (w : Seed) : (𝔼 t, (generationSteps A S t w : ℝ)) ≤ budget.eval 256 := by
  let x := seedBits (List.ofFn w)
  unfold generationSteps
  rw [Fintype.expect_equiv (producerCoins bits w) _ (fun r => (S.steps x r : ℝ)) (fun _ => rfl)]
  have h := S.expected x
  have len : x.length = 256 := by simp [x,seedBits_length]
  rw [Fintype.expect_eq_sum_div_card,div_le_iff₀ (by positivity)]
  rw [←len]
  simpa only [Fintype.card_fun,Fintype.card_fin,Fintype.card_bool,Nat.cast_pow,Nat.cast_ofNat,
    Nat.cast_sum,Nat.cast_mul] using (Nat.cast_le (α := ℝ)).mpr h

theorem producer_charge (run : List Bool → List Bool) (z : Seed) (n : ℕ) :
    let test t := winsAt run z (produced A t z) (produced A t)
    (𝔼 t, ((generationSteps A S t z : ℝ) +
        𝔼 tape : Retry.Tape Seed n, (searchCharge (test t) (generationSteps A S t) n tape : ℝ))) ≤
      (n+1 : ℕ) * ((budget.eval 256 : ℕ) : ℝ) := by
  intro test
  have maxCalls (r : ℝ) (lo : 0 ≤ r) (hi : r ≤ 1) : ∀ m : ℕ, Retry.calls r m ≤ m := by
    intro m
    induction m with
    | zero => simp [Retry.calls]
    | succ m ih =>
      rw [Retry.calls,Nat.cast_succ]
      linarith only [mul_le_mul hi ih (Retry.calls_nonneg lo m) zero_le_one]
  have per (t : Fin (bits 256) → Bool) :
      (𝔼 tape : Retry.Tape Seed n, (searchCharge (test t) (generationSteps A S t) n tape : ℝ)) ≤
        (𝔼 w : Seed, (generationSteps A S t w : ℝ)) * n := by
    rw [mean_charge]
    apply mul_le_mul_of_nonneg_left _ (expect_nonneg fun _ _ => Nat.cast_nonneg _)
    apply maxCalls
    · exact expect_nonneg fun _ _ => by split <;> norm_num
    · exact expect_le univ_nonempty fun _ _ => by split <;> norm_num
  rw [expect_add_distrib]
  have avg := expect_le_expect (s := univ) fun t _ => per t
  rw [←expect_mul,expect_comm (f := fun t w => (generationSteps A S t w : ℝ))] at avg
  have bound := expect_le univ_nonempty fun w _ => generation_mean A S w
  calc
    _ ≤ ((budget.eval 256 : ℕ) : ℝ) + ((budget.eval 256 : ℕ) : ℝ) * n :=
      add_le_add (generation_mean A S z) (avg.trans (mul_le_mul_of_nonneg_right bound (Nat.cast_nonneg n)))
    _ = _ := by push_cast; ring

theorem width_loss (z w : Seed) (extra : ℕ) :
    (𝔼 t : Fin (bits 256) → Bool, if 1540 + extra <
        (comparisonTape z w (produced A t z) (produced A t w)).length then (1:ℝ) else 0) ≤
      ((3 * controlSize S.machine.tm * budget.eval 256 : ℕ) : ℝ) / (extra + 1) := by
  let ctrl := controlSize S.machine.tm
  have size (t : Fin (bits 256) → Bool) (v : Seed) :
      (produced A t v).length ≤ ctrl * generationSteps A S t v := by
    obtain ⟨h⟩ := S.computes (seedBits (List.ofFn v)) (producerCoins bits v t)
    simpa only [produced,generationSteps,ctrl,Nat.mul_comm,List.length_map] using binary_output_length_le S.machine h
  have each (t : Fin (bits 256) → Bool) :
      (if 1540 + extra < (comparisonTape z w (produced A t z) (produced A t w)).length then (1:ℝ) else 0) * (extra+1) ≤
        (ctrl : ℝ) * (2 * (generationSteps A S t z : ℝ) + (generationSteps A S t w : ℝ)) := by
    split
    next h =>
      simp only [comparisonTape,FramedMSIS.frame_length,seedBits_length,List.length_ofFn] at h
      have bound : extra+1 ≤ ctrl * (2*generationSteps A S t z + generationSteps A S t w) := by
        rw [Nat.mul_add,Nat.mul_left_comm ctrl 2]
        have := size t z
        have := size t w
        omega
      rw [one_mul]
      exact_mod_cast bound
    next => rw [zero_mul]; positivity
  apply (le_div_iff₀ (by positivity)).mpr
  have avg := expect_le_expect (s := univ) fun t _ => each t
  rw [←expect_mul,←mul_expect,expect_add_distrib,←mul_expect] at avg
  have total := add_le_add (mul_le_mul_of_nonneg_left (generation_mean A S z) (by norm_num : (0:ℝ) ≤ 2))
    (generation_mean A S w)
  exact avg.trans ((mul_le_mul_of_nonneg_left total (Nat.cast_nonneg ctrl)).trans (by push_cast; dsimp [ctrl]; ring_nf; rfl))

end ProtogaLattice.Exec.IVC.CheckpointArgumentStateRecord
