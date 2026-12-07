import ProtogaLattice.Proofs.History.Recovery.RawWork
import ProtogaLattice.Proofs.History.Recovery.Base.Chance

/-! # A one-step raw-file reader that recovers witnesses across accumulator mismatches -/

namespace ProtogaLattice.Exec.IVC.Kind14BaseRecovery
open Protocols.IVC AdaptiveFoldGame Kind14History LaneCost
attribute [local instance] Circuit.fact_nonSquare_v1
variable (key : KeyInput)
local notation "seed" => List.ofFn key.seed

def sameStep (i : ℕ) (zi start next finish : Fin 4 → Fin Params.v1Modulus) : Bool :=
  decide (i = 0 ∧ zi = start ∧ next = finish)

def select (expected : HashInput key.lane.types) (inp : Input key.lane.types) (out : Output key.lane.types) :
    key.lane.types.Witness ⊕ SpongePair :=
  if sameStep inp.iteration inp.zi expected.z0 out.zNext expected.current then .inl inp.witness
  else .inr ⟨.state,key.lane.stateElems expected,key.lane.stateElems (inp.next out)⟩

def readProof (start finish : key.lane.types.State) (p : Kind14File.Proof key.lane) :
    Option (key.lane.types.Witness ⊕ SpongePair) :=
  let z := pubZC key.lane.lay key.lane.dk.cs p.fresh.2 (CheckpointBaseOpening.fromProof key.app seed p)
  if key.lane.dk.cs.satC z then
    let io := (v1LaneLayout key.app.room seed key.app.block key.app.spans).read z
    some (select key ⟨key.lane.ppElems,1,start,finish,p.running⟩ io.1 io.2)
  else none

def StateReport (start finish : key.lane.types.State) (pair : SpongePair) : Prop :=
  pair.domain = .state ∧ pair.Wins ∧ ∃ running,
    pair.left = key.lane.stateElems ⟨key.lane.ppElems,1,start,finish,running⟩

def ValidResult (start finish : key.lane.types.State) : key.lane.types.Witness ⊕ SpongePair → Prop
  | .inl w => key.lane.scheme.valid start w ∧ key.lane.scheme.step start w = finish
  | .inr pair => StateReport key start finish pair

theorem select_valid (expected : HashInput key.lane.types) (inp : Input key.lane.types) (out : Output key.lane.types)
    (keyEq : expected.key = key.lane.ppElems) (one : expected.iteration = 1) (bounded : inp.iteration + 1 < Params.v1Modulus)
    (tr : key.lane.scheme.Transition inp out) (digest : key.lane.scheme.hash expected = out.x) :
    ValidResult key expected.z0 expected.current (select key expected inp out) := by
  unfold select
  split
  next good =>
    simp only [sameStep,decide_eq_true_eq] at good
    exact ⟨good.2.1 ▸ tr.1,good.2.1 ▸ (tr.2.1.symm.trans good.2.2)⟩
  next bad =>
    simp only [sameStep,decide_eq_true_eq] at bad
    have different : key.lane.stateElems expected ≠ key.lane.stateElems (inp.next out) := by
      intro same
      obtain ⟨_,it,z0,zn,_⟩ := key.lane.stateElems_eq (by rw [one]; decide) bounded same
      change expected.iteration = inp.iteration + 1 at it
      have zero : inp.iteration = 0 := by omega
      have initial : inp.zi = inp.z0 := tr.2.2.2.elim (fun h => h.2.1) (fun h => by omega)
      exact bad ⟨zero,initial.trans z0.symm,zn.symm⟩
    have win := spongePair_wins key.lane rfl rfl rfl rfl expected (inp.next out)
      (by rw [one]; decide) bounded
      (fun e => different (congrArg key.lane.stateElems e)) (digest.trans tr.2.2.1)
    rw [spongePair,ite_eq_right different] at win
    refine ⟨rfl,win,expected.running,?_⟩
    exact congrArg key.lane.stateElems (by cases expected; simp_all)

attribute [local irreducible] CheckpointBaseOpening.fromProof select ValidResult in
theorem proof_of_hash (start finish : key.lane.types.State) (p : Kind14File.Proof key.lane)
    (hash : key.lane.scheme.out p.fresh = key.lane.scheme.hash ⟨key.lane.ppElems,1,start,finish,p.running⟩) :
    (readProof key start finish p).elim (CheckpointBaseCircuit.satisfies key.app seed p = false)
      (ValidResult key start finish) := by
  let z := pubZC key.lane.lay key.lane.dk.cs p.fresh.2 (CheckpointBaseOpening.fromProof key.app seed p)
  let io := (v1LaneLayout key.app.room seed key.app.block key.app.spans).read z
  let expected : HashInput key.lane.types := ⟨key.lane.ppElems,1,start,finish,p.running⟩
  change (if key.lane.dk.cs.satC z then some (select key expected io.1 io.2) else none).elim _ _
  split
  next sat =>
    obtain ⟨tr,output,_,bounded⟩ := Circuit.laneFprime_v1_sound key.app.room seed key.app.block key.app.spans
      key.app.fits z (pubZC_zero key.lane.lay key.lane.dk.cs p.fresh.2 _) sat
    apply select_valid key expected io.1 io.2 rfl rfl bounded tr
    refine hash.symm.trans ?_
    funext j
    exact ((congrFun (pubOf_pubZC key.lane.lay key.lane.dk.cs key.lane.dk.two_w_lt p.fresh.2 _) _).symm.trans (congrFun output j))
  next bad => exact Bool.eq_false_iff.mpr bad

attribute [local irreducible] readProof ValidResult CheckpointBaseCircuit.satisfies in
theorem proof_verdict (start finish : key.lane.types.State) (p : Kind14File.Proof key.lane)
    (ok : clearAccepts key.app seed ⟨1,start,finish,some p⟩) :
    (readProof key start finish p).elim (CheckpointBaseCircuit.satisfies key.app seed p = false)
      (ValidResult key start finish) :=
  proof_of_hash key start finish p ((key.lane.verifyAccepts 1 start finish (some p)).mp ok).2.1

def finishSuffix (start current : key.lane.types.State) (suffix : List key.lane.types.Witness)
    (f : FoldClaim key.lane.types) : Option (List key.lane.types.Witness ⊕ SpongePair) :=
  (readProof key start current ⟨f.running,f.fresh,f.proof,f.witness⟩).map (Sum.map (· :: suffix) id)

attribute [local irreducible] readProof in
theorem suffix_verdict {P : Type} (original : Claim key.lane.types P) (depth : ℕ)
    (start current : key.lane.types.State) (suffix : List key.lane.types.Witness) (f : FoldClaim key.lane.types)
    (good : (Pending.fold 1 start current suffix f).Good key.lane.scheme (key.app.relation seed) depth original) :
    (finishSuffix key start current suffix f).elim
      (CheckpointBaseCircuit.satisfies key.app seed ⟨f.running,f.fresh,f.proof,f.witness⟩ = false)
      (Sum.elim (fun ws => (Extraction.history ws).Valid key.lane.scheme (key.app.relation seed) original)
        (StateReport key original.z0 current)) := by
  obtain ⟨_,_,rfl,_,_,hash,len,valid,last⟩ := good
  let p : Kind14File.Proof key.lane := ⟨f.running,f.fresh,f.proof,f.witness⟩
  have verdict := proof_of_hash key original.z0 current p hash
  unfold finishSuffix
  cases hit : readProof key original.z0 current p with
  | none => rw [hit] at verdict; exact verdict
  | some result =>
    rw [hit] at verdict
    cases result with
    | inr pair => exact verdict
    | inl w =>
      change key.lane.scheme.valid original.z0 w ∧ key.lane.scheme.step original.z0 w = current at verdict
      obtain ⟨first,rfl⟩ := verdict
      exact ⟨len,⟨first,valid⟩,last⟩

def fromClaim : Option (Claim key.lane.types key.lane.types.RunningWitness) → Option (key.lane.types.Witness ⊕ SpongePair)
  | some ⟨_,z0,zn,some p⟩ => readProof key z0 zn p
  | _ => none

def readFile (start finish : List (Fin Params.v1Modulus)) (file : List UInt8) :=
  fromClaim key (CheckpointBaseFile.decode key start finish file)

attribute [local irreducible] readProof ValidResult CheckpointBaseCircuit.satisfies in
theorem file_verdict (start finish : List (Fin Params.v1Modulus)) (file : List UInt8)
    (ok : Kind14Verifier.verifyV1 key 1 start finish (some file) = some ()) :
    ∃ (z0 zn : key.lane.types.State) (p : Kind14File.Proof key.lane),
      List.ofFn z0 = start ∧ List.ofFn zn = finish ∧
      CheckpointBaseFile.decode key start finish file = some ⟨1,z0,zn,some p⟩ ∧
      (readFile key start finish file).elim (CheckpointBaseCircuit.satisfies key.app seed p = false)
        (ValidResult key z0 zn) := by
  obtain ⟨z0,zn,proof,h0,hn,wire,verified⟩ := (Kind14Verifier.acceptsV1 ..).mp ok
  cases proof with
  | none => exact wire.elim
  | some p =>
    have read := (Kind14History.read_iff (⟨key.app,1,start,finish,some file⟩ : Submission) key.seed
      ⟨1,z0,zn,some p⟩).mpr ⟨rfl,h0,hn,wire⟩
    have okProof : clearAccepts key.app seed ⟨1,z0,zn,some p⟩ :=
      (key.lane.verifyAccepts 1 z0 zn (some p)).mpr verified
    refine ⟨z0,zn,p,h0,hn,read,?_⟩
    have eqn := congrArg (fromClaim key) read
    change readFile key start finish file = readProof key z0 zn p at eqn
    rw [eqn]
    exact proof_verdict key z0 zn p okProof

def event (app : Application) (start finish : List (Fin Params.v1Modulus))
    (P : KeyInput → List UInt8 → Prop) (seedBytes : List UInt8) (bits : List Bool) : Prop :=
  ∃ (z : Seed) (file : List UInt8), List.ofFn z = seedBytes ∧ readOctets bits = some file ∧
    Kind14Verifier.verifyV1 ⟨z,app⟩ 1 start finish (some file) = some () ∧ P ⟨z,app⟩ file

def failedAssignment (start finish : List (Fin Params.v1Modulus)) (file : List UInt8) : Prop :=
  ∃ z0 zn p, CheckpointBaseFile.decode key start finish file = some ⟨1,z0,zn,some p⟩ ∧
    CheckpointBaseCircuit.satisfies key.app seed p = false

def stateCollision (start finish : List (Fin Params.v1Modulus)) (file : List UInt8) : Prop :=
  ∃ pair, readFile key start finish file = some (.inr pair) ∧ ∃ z0 zn, List.ofFn z0 = start ∧ List.ofFn zn = finish ∧ StateReport key z0 zn pair

theorem false_outcome (app : Application) (start finish : List (Fin Params.v1Modulus))
    (seedBytes : List UInt8) (bits : List Bool) (bad : Kind14RawWork.falseFile app 1 start finish seedBytes bits) :
    event app start finish (fun k => failedAssignment k start finish) seedBytes bits ∨
    event app start finish (fun k => stateCollision k start finish) seedBytes bits := by
  obtain ⟨z,rfl,accepted,absent⟩ := bad
  let s := Kind14RawWork.caller app 1 start finish (List.ofFn z) bits
  obtain ⟨file,read⟩ := Option.isSome_iff_exists.mp (Kind14Work.file_present s z accepted absent)
  change readOctets bits = some file at read
  let k : KeyInput := ⟨z,app⟩
  change Kind14Verifier.verifyV1 k 1 start finish (readOctets bits) = some () at accepted
  rw [read] at accepted
  obtain ⟨z0,zn,p,h0,hn,decoded,verdict⟩ := file_verdict k start finish file accepted
  cases out : readFile k start finish file with
  | none =>
    rw [out] at verdict
    exact Or.inl ⟨z,file,rfl,read,accepted,z0,zn,p,decoded,verdict⟩
  | some result =>
    rw [out] at verdict
    cases result with
    | inl w =>
      change k.lane.scheme.valid z0 w ∧ k.lane.scheme.step z0 w = zn at verdict
      exact (absent ⟨[w],z0,h0,rfl,⟨verdict.1,trivial⟩,(congrArg List.ofFn verdict.2).trans hn⟩).elim
    | inr pair => exact Or.inr ⟨z,file,rfl,read,accepted,pair,out,z0,zn,h0,hn,verdict⟩

theorem false_chance (app : Application) (start finish : List (Fin Params.v1Modulus)) {b : ℕ → ℕ} (A : Run b) :
    evidenceChance 32 A (Kind14RawWork.falseFile app 1 start finish) ≤
      evidenceChance 32 A (event app start finish (fun k => failedAssignment k start finish)) +
      evidenceChance 32 A (event app start finish (fun k => stateCollision k start finish)) := by
  have cover := projectedChance 32 A (fun _ bits => bits) _ _ (false_outcome app start finish)
  exact cover.trans (SplitStateHash.evidenceChance_union A _ _)

end ProtogaLattice.Exec.IVC.Kind14BaseRecovery
