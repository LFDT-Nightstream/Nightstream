import ProtogaLattice.Proofs.History.Checkpoint.Replay.Witness.Prefix

/-! # Machine cost of checking retry witnesses under the parameter and state hash domains -/

namespace ProtogaLattice.Exec.IVC.CheckpointWitnessHash
open AdaptiveFoldGame Protocols.IVC LaneCost ByteTime BytePipeline PhysicalBitProgram FoldProjectionMachine
open CheckpointParameterRequest (compare_fields)
open CheckpointArgumentStateRecord CheckpointEvidenceEquality
local notation "F" => Fin Params.v1Modulus

abbrev Message := {xs : List F // xs ≠ []}
def raw (x : Message) := Duplex.bytesOfElems x.val
def blocks (x : Message) := (KeyDigestChunks.blocks x.val).flatMap KeyFieldProgram.encode
def header : List UInt8 := List.replicate 16 0
def root (tag : F × F) := KeyFieldProgram.encode (KeyDigestRate.state (0,Duplex.rootOf tag))

private def replaceProgram (n : ℕ) (out : List UInt8) : List (ByteProgram.Expr n) := out.map ByteProgram.Expr.const

private theorem replace {α : Type} (src out : List UInt8) (tail : α → List UInt8) :
    Feasible (controlSize (ByteProgram.machine (replaceProgram src.length out))) 1
      (fun x => src ++ tail x) (fun x => out ++ tail x) := by
  apply ByteProgram.feasible (replaceProgram src.length out) le_rfl (fun _ => src) tail (fun _ => out) (fun _ => rfl)
  intro x
  simp [replaceProgram,List.map_map,Function.comp_def,ByteProgram.eval]

private theorem pad : Timed 9000 (fun x => 9*((raw x).length + KeyDigestWire.pad (raw x).length)+4)
    (fun x => header ++ raw x) (fun x => header ++ blocks x) := by
  refine ⟨⟨KeyDigestWire.program⟩,KeyDigestWire.cost,fun x => ?_⟩
  have h := KeyDigestWire.time header (raw x) (by simp [header])
  have e : (raw x).flatMap KeyDigestWire.bits ++ KeyDigestWire.fill (raw x) = blocks x := KeyDigestWords.field_payload x.val x.property
  rwa [e] at h

noncomputable def control (tag : F × F) :=
  controlSize (ByteProgram.machine (replaceProgram 0 header)) +
  (9000 + (controlSize (ByteProgram.machine (replaceProgram header.length (root tag))) + KeyDigestHash.control + 6) + 6) + 6

theorem fixed_tag (tag : F × F) : Timed (control tag) (fun x => 22*(raw x).length+3200) raw
    (fun x => Duplex.bytesOfElems (Duplex.hash Duplex.v1 tag x.val 4)) := by
  have finish : Timed KeyDigestHash.control (fun x => (KeyDigestChunks.blocks x.val).length*1188+6)
      (fun x : Message => root tag ++ blocks x) (fun x => Duplex.bytesOfElems (Duplex.hash Duplex.v1 tag x.val 4)) := by
    obtain ⟨r,c,run⟩ := KeyDigestHash.prepared_time
    exact ⟨r,c,fun x => run ⟨tag,x.val⟩⟩
  have joined := (constant (replace [] header raw)).thenRun
    (pad.thenRun ((constant (replace header (root tag) blocks)).thenRun finish))
  apply joined.enlarge
  intro x
  have extra := Nat.mod_lt (96-(raw x).length%96) (by decide : 0<96)
  change KeyDigestWire.pad (raw x).length < 96 at extra
  have len : (raw x).length = 8*x.val.length := Circuit.length_bytesOfElems _
  simp only [KeyDigestHash.block_count]
  omega

theorem state_hash : PhysicalPolynomial.Computes (fun x => seedBits (raw x))
    (fun x => CheckpointEvidenceEquality.encode (Duplex.hash Duplex.v1 HashDomain.state.tag x.val 4)) :=
  CheckpointParameterRequest.bit_call (BytePolynomial.fromTime (fixed_tag _) (22*Polynomial.X+3200) (fun _ => by simp))

theorem parameter_hash : PhysicalPolynomial.Computes (fun a => seedBits (CheckpointParameterHash.src a))
    (fun a => CheckpointEvidenceEquality.encode (Duplex.hash Duplex.v1 (KeyDigestInput.tag a.1) a.2.val 4)) :=
  CheckpointParameterRequest.bit_call (BytePolynomial.fromTime CheckpointParameterHash.hash (22*Polynomial.X+3200) (fun _ => by simp))


private theorem concat {α : Type} {source : α → List Bool} {x y : α → List UInt8}
    (l : PhysicalPolynomial.Computes source (fun a => seedBits (x a)))
    (r : PhysicalPolynomial.Computes source (fun a => seedBits (y a))) :
    PhysicalPolynomial.Computes source (fun a => seedBits (x a ++ y a)) := by
  let join := PhysicalOpeningParts.append Expr.input.fst Expr.input.snd
  let pair a := frame (seedBits (x a)) (seedBits (y a))
  have form (a : α) : join.eval (pair a) = seedBits (x a ++ y a) := by
    simp [join,pair,PhysicalOpeningParts.append_eval,Expr.eval,seedBits,List.flatMap_append]
  exact (l.frame r).follow ((funext form) ▸ PhysicalPolynomial.affine join.compileAtCost pair)

theorem state_pair {α : Type} {source : α → List Bool} (l r : α → Message)
    (left : PhysicalPolynomial.Computes source (fun a => seedBits (raw (l a))))
    (right : PhysicalPolynomial.Computes source (fun a => seedBits (raw (r a)))) :
    PhysicalPolynomial.Computes source (fun a => [decide
      (Duplex.hash Duplex.v1 HashDomain.state.tag (l a).val 4 = Duplex.hash Duplex.v1 HashDomain.state.tag (r a).val 4)]) :=
  compare_fields _ _ (left.follow (state_hash.on l)) (right.follow (state_hash.on r))

theorem parameter_pair {α : Type} {source : α → List Bool} (key : α → KeyInput) (l r : α → Message)
    (counts : PhysicalPolynomial.Computes source (fun a => seedBits (KeyTagFrames.src (key a))))
    (left : PhysicalPolynomial.Computes source (fun a => seedBits (raw (l a))))
    (right : PhysicalPolynomial.Computes source (fun a => seedBits (raw (r a)))) :
    PhysicalPolynomial.Computes source (fun a => [decide
      (Duplex.hash Duplex.v1 (KeyDigestInput.tag (key a)) (l a).val 4 =
       Duplex.hash Duplex.v1 (KeyDigestInput.tag (key a)) (r a).val 4)]) :=
  compare_fields _ _ ((concat counts left).follow (parameter_hash.on fun a => (key a,l a)))
    ((concat counts right).follow (parameter_hash.on fun a => (key a,r a)))


def messages : Option CheckpointSeedBinding.Evidence → Bool × List F × List F
  | some (.inl (x,y)) => (true,x,y)
  | some (.inr ⟨.state,x,y⟩) => (false,x,y)
  | _ => (false,[],[])

def normalize (x : List F) : Message :=
  if h : x = [] then ⟨[0],by simp⟩ else ⟨x,h⟩

def normalizeTape (e : Expr) := Expr.choice (.equal e (.const [])) (.const (encode [0])) e

theorem normalize_eval (e : Expr) (tape : List Bool) (x : List F) (h : e.eval tape = encode x) :
    (normalizeTape e).eval tape = seedBits (raw (normalize x)) := by
  have empty : encode x = [] ↔ x = [] := injective.eq_iff (b := [])
  simp only [normalizeTape,Expr.eval.eq_6,Expr.eval.eq_10,Expr.eval.eq_5,h,List.headD_cons,decide_eq_true_eq,empty]
  by_cases hx : x = [] <;> simp [normalize,hx,raw,encode]

abbrev Input := CheckpointArgumentKeyRequest.SeededArgument × List Bool
def source (a : Input) := frame (CheckpointArgumentKeyRequest.source a.1) a.2
def view (a : Input) := CheckpointWitnessFrame.output (CheckpointWitnessRange.readCanonical a.2)
def fields (a : Input) := messages (witnessRead a.2)

theorem view_fields (a : Input) :
    Split.fst (view a) = encode (fields a).2.1 ∧ Split.fst (Split.snd (view a)) = encode (fields a).2.2 ∧
    (Split.snd (Split.snd (view a))).headD false = (fields a).1 := by
  cases h : CheckpointWitnessRange.readCanonical a.2 with
  | none => simp only [view,h,CheckpointWitnessFrame.output,fields,witnessRead,messages]; decide
  | some p =>
    obtain ⟨b,l,r⟩ := p
    obtain ⟨_,x,y,hx,hy⟩ := CheckpointWitnessRange.canonical_parts h
    change encode x = l at hx
    change encode y = r at hy
    subst l
    subst r
    cases b <;> simp [view,h,CheckpointWitnessFrame.output,fields,witnessRead,encode,
      readOctets_seedBits,Circuit.elemsOfBytes_bytesOfElems (by decide : Params.v1Modulus ≤ 2^64),messages]


def key (a : Input) := a.1.1.submission.key a.1.2
def checked (a : Input) := (witnessRead a.2).any fun e => distinctPrefix e && CheckpointCheckedReference.check a.1.1.submission a.1.2 e

def eqHash (tag : F × F) (a : Input) := decide
  (Duplex.hash Duplex.v1 tag (normalize (fields a).2.1).val 4 =
   Duplex.hash Duplex.v1 tag (normalize (fields a).2.2).val 4)

theorem checked_eq (a : Input) :
    checked a = ((witnessRead a.2).any distinctPrefix &&
      (if (fields a).1 then eqHash (KeyDigestInput.tag (key a)) a else eqHash HashDomain.state.tag a)) := by
  unfold checked eqHash fields
  cases h : witnessRead a.2 with
  | none => rfl
  | some e =>
    simp only [Option.any_some]
    cases good : distinctPrefix e with
    | false => rfl
    | true =>
      simp only [Bool.true_and]
      have proof (n : ℕ) (x y : List F) (pos : 0 < n) (prefixCheck : CheckpointSeedBinding.prefixDiff n x y) :
          x ≠ [] ∧ y ≠ [] ∧ x ≠ y := by
        obtain ⟨lx,ly,ne⟩ := of_decide_eq_true prefixCheck
        exact ⟨fun empty => by subst x; simp at lx; omega,fun empty => by subst y; simp at ly; omega,
          fun same => ne (congrArg (List.take n) same)⟩
      apply Bool.eq_iff_iff.mpr
      rw [CheckpointCheckedReference.check_iff]
      cases e with
      | inl pair =>
        obtain ⟨x,y⟩ := pair
        change CheckpointSeedBinding.prefixDiff 8 x y = true at good
        obtain ⟨lx,ly,_⟩ := proof 8 x y (by decide) good
        simp [CheckpointSeedBinding.wins,messages,normalize,lx,ly,good]
        rfl
      | inr pair =>
        obtain ⟨domain,x,y⟩ := pair
        cases domain with
        | accumulator => cases good
        | state =>
          have width : (SpongePair.mk .state x y).AtDomainWidth :=
            of_decide_eq_true (p := x.length = HashDomain.state.words ∧ y.length = HashDomain.state.words)
              (Bool.and_eq_true_iff.mp good).1
          obtain ⟨lx,ly,ne⟩ := proof 4 x y (by decide) (Bool.and_eq_true_iff.mp good).2
          simp [CheckpointSeedBinding.wins,width,SpongePair.Wins,messages,normalize,lx,ly,ne]

theorem checker : PhysicalPolynomial.Computes source (fun a => [checked a]) := by
  have original : PhysicalPolynomial.Computes source (fun a => CheckpointArgumentKeyRequest.source a.1) :=
    (funext (fun a : Input => Split.fst_frame (CheckpointArgumentKeyRequest.source a.1) a.2)) ▸
      PhysicalPolynomial.affine Expr.input.fst.compileAtCost source
  have tape : PhysicalPolynomial.Computes source Prod.snd :=
    (funext (fun a : Input => Split.snd_frame (CheckpointArgumentKeyRequest.source a.1) a.2)) ▸
      PhysicalPolynomial.affine Expr.input.snd.compileAtCost source
  have parsed : PhysicalPolynomial.Computes source view := tape.follow (CheckpointWitnessRange.parser_time.on Prod.snd)
  let l (a : Input) := normalize (fields a).2.1
  let r (a : Input) := normalize (fields a).2.2
  have left : PhysicalPolynomial.Computes source (fun a => seedBits (raw (l a))) :=
    parsed.follow ((funext (fun a => normalize_eval Expr.input.fst (view a) _ (view_fields a).1)) ▸
      PhysicalPolynomial.affine (normalizeTape Expr.input.fst).compileAtCost view)
  have right : PhysicalPolynomial.Computes source (fun a => seedBits (raw (r a))) :=
    parsed.follow ((funext (fun a => normalize_eval Expr.input.snd.fst (view a) _ (view_fields a).2.1)) ▸
      PhysicalPolynomial.affine (normalizeTape Expr.input.snd.fst).compileAtCost view)
  have counts := (original.follow (CheckpointArgumentKeyRequest.computes_key.on Prod.fst)).follow
    ((CheckpointParameterRequest.bit_call FoldProverSetupDigest.counts).on key)
  have state := state_pair l r left right
  have parameter := parameter_pair key l r counts left right
  have prefixCheck := tape.follow (CheckpointWitnessPrefix.physical_prefix.on Prod.snd)
  let joined (a : Input) := frame [(witnessRead a.2).any distinctPrefix]
    (frame (view a) (frame [eqHash (KeyDigestInput.tag (key a)) a] [eqHash HashDomain.state.tag a]))
  let choose := Expr.choice Expr.input.fst (.choice Expr.input.snd.fst.snd.snd Expr.input.snd.snd.fst Expr.input.snd.snd.snd) (.const [false])
  have form (a : Input) : choose.eval (joined a) = [checked a] := by
    rw [checked_eq]
    simp only [choose,joined,Expr.eval,Split.fst_frame,Split.snd_frame,List.headD_cons,(view_fields a).2.2]
    cases (witnessRead a.2).any distinctPrefix <;> cases (fields a).1 <;> rfl
  exact (prefixCheck.frame (parsed.frame (parameter.frame state))).follow
    ((funext form) ▸ PhysicalPolynomial.affine choose.compileAtCost joined)

open Kind14History
open HistoryAdaptiveFork.ChosenFile Finset Fintype
open scoped BigOperators Classical

def trial (s : CheckpointArgumentKeyRequest.Checked) (z : Seed) (run : List Bool → List Bool)
    (refs : Seed → List Bool) (w : Seed) : Input :=
  ((s,z), run (comparisonTape z w (CheckpointArgumentKeyRequest.argument s) (refs w)))

theorem retry_cost :
    ∃ (m : PhysicalPolynomial.Machine) (p : Polynomial ℕ), (∀ k, Finite (m.tm.Γ k)) ∧
    ∀ (s : CheckpointArgumentKeyRequest.Checked) (z : Seed) (run : List Bool → List Bool) (refs : Seed → List Bool) (n : ℕ),
      let bytes := CheckpointArgumentKeyRequest.argument s
      let test := winsAt run z bytes refs
      let input w := source (trial s z run refs w)
      let charge w := p.eval (input w).length
      (∀ w, PhysicalPolynomial.Runs m (input w) [test w] (charge w)) ∧
      (𝔼 tape : Retry.Tape Seed n, (searchCharge test charge n tape : ℝ)) =
        (𝔼 w : Seed, (charge w : ℝ)) * Retry.calls (Retry.rejects test) n := by
  obtain ⟨m,p,fin,exec⟩ := checker
  refine ⟨m,p,fin,?_⟩
  intro s z run refs n bytes test input charge
  refine ⟨fun w => ?_,mean_charge test charge n⟩
  have decode : Kind14Arguments.decode bytes = some s.submission :=
    (Kind14Arguments.decode_iff ..).mpr ⟨s.args,rfl,s.valid⟩
  have correct : test w = checked (trial s z run refs w) := by
    simp only [test,winsAt,decode,Option.any_some]
    rfl
  rw [correct]
  exact exec (trial s z run refs w)

end ProtogaLattice.Exec.IVC.CheckpointWitnessHash
