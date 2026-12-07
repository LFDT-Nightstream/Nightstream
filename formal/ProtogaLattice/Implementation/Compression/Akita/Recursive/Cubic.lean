import ProtogaLattice.Implementation.Compression.Akita.Recursive.Stages.StageTwo
import ProtogaLattice.Implementation.Compression.Akita.Packing.BinaryWeight

/-! # The first recursive child's cubic sumcheck and endpoint

Akita d50f700 `stages/stage2.rs::{replay_stage2,validate_stage2_replay}`. The level-one
key30 routes use quotient-lift compression, coefficient-packing openings and the
infinity norm. The support endpoints come from `WitnessLayout::negative_binary_support_intervals`
on the six registered first-child layouts. The suffix verifier must resolve the
matrix, packing and compression contributions to the linear weight.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveCubic

open CompressedArgument CompressedPrefix
attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Checkpoint := AkitaStageTwoReplay.Checkpoint

def read (row : Nat × Nat) (input : AkitaRecursiveStageTwo.Checkpoint) : Option Checkpoint := do
  let route ← AkitaRecursiveStageOne.route row
  let trace ← AkitaStageTwoReplay.readRounds route.variables true input.state input.remaining
  let (witness,tail) ← readFixed element trace.remaining
  let claim := AkitaStageTwoRounds.finish (trace.rounds.map fun r => (r.body,r.challenge)) input.inputClaim
  return ⟨trace,claim,witness,AkitaSumcheckWire.absorbElement trace.state 0 witness,tail⟩

attribute [local irreducible] AkitaStageTwoReplay.readRounds readFixed AkitaStageTwoRounds.finish

theorem read_iff (row : Nat × Nat) (input : AkitaRecursiveStageTwo.Checkpoint) (c : Checkpoint) :
    read row input = some c ↔ ∃ route, AkitaRecursiveStageOne.route row = some route ∧
      c.rounds.length = route.variables ∧
      AkitaStageTwoReplay.Replayed true input.state input.remaining c.rounds c.trace.state c.trace.remaining ∧
      c.trace.remaining = element.encode c.witness ++ c.remaining ∧
      AkitaStageTwoRounds.finish c.steps input.inputClaim = c.outputClaim ∧
      AkitaSumcheckWire.absorbElement c.trace.state 0 c.witness = c.state := by
  rcases c with ⟨t,claim,w,s,tail⟩
  dsimp only [AkitaStageTwoReplay.Checkpoint.rounds,AkitaStageTwoReplay.Checkpoint.steps]
  constructor
  · intro ok
    obtain ⟨r,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,rounds,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨_,_⟩,hw,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases ok
    obtain ⟨len,replayed⟩ := (AkitaStageTwoReplay.readRounds_iff ..).mp rounds
    exact ⟨r,hr,len,replayed,(readFixed_iff ..).mp hw,rfl,rfl⟩
  · rintro ⟨r,hr,len,replayed,bytes,rfl,rfl⟩
    have rounds := (AkitaStageTwoReplay.readRounds_iff r.variables true input.state input.remaining t).mpr ⟨len,replayed⟩
    have terminal := (readFixed_iff element t.remaining tail w).mpr bytes
    simp [read,hr,rounds,terminal]

def supports : List ((Nat × Nat) × AkitaBinaryWeight.Support) :=
  [((26,27),⟨11128832,11194368,11197440,11209728⟩),
   ((27,28),⟨11341824,11407360,11410432,11422720⟩),
   ((28,29),⟨19178496,19244032,19248256,19260544⟩),
   ((29,29),⟨19482624,19548160,19552384,19564672⟩),
   ((29,30),⟨14872576,14938112,14941184,14953472⟩),
   ((30,30),⟨15618048,15716352,15719424,15731712⟩)]

theorem registered_supports : supports.map Prod.fst = CompressedSchedule.rows ∧
    supports.all (fun (row,s) => (AkitaRecursiveStageOne.route row).any fun g =>
      decide (s.firstStart < s.firstEnd ∧ s.firstEnd ≤ s.secondStart ∧
        s.secondStart < s.secondEnd ∧ s.secondEnd ≤ 2^g.variables)) := by decide

def binary (row : Nat × Nat) (gamma : E) (x y : List E) : Option E := do
  let g ← AkitaRecursiveStageOne.route row
  let s ← supports.lookup row
  guard (x.length = g.variables ∧ y.length = g.variables)
  return gamma * s.eval x y

theorem binary_iff (row : Nat × Nat) (gamma : E) (x y : List E) (b : E) :
    binary row gamma x y = some b ↔ ∃ r s, AkitaRecursiveStageOne.route row = some r ∧
      supports.lookup row = some s ∧ x.length = r.variables ∧ y.length = r.variables ∧
      b = gamma * ((∑ i ∈ Finset.Ico s.firstStart s.firstEnd, AkitaBinaryWeight.joint x y i) +
        (∑ i ∈ Finset.Ico s.secondStart s.secondEnd, AkitaBinaryWeight.joint x y i)) := by
  have ordered (r s) (hr : AkitaRecursiveStageOne.route row = some r) (hs : supports.lookup row = some s) :
      s.firstStart ≤ s.firstEnd ∧ s.secondStart ≤ s.secondEnd := by
    obtain ⟨pre,post,eq,_⟩ := List.lookup_eq_some_iff.mp hs
    have mem : (row,s) ∈ supports := by rw [eq]; simp
    have h := List.all_eq_true.mp registered_supports.2 (row,s) mem
    dsimp only at h
    rw [hr,Option.any_some,decide_eq_true_eq] at h
    exact ⟨h.1.le,h.2.2.1.le⟩
  constructor
  · intro h
    obtain ⟨r,hr,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨s,hs,h⟩ := Option.bind_eq_some_iff.mp h
    by_cases dims : x.length = r.variables ∧ y.length = r.variables
    · obtain ⟨a,z⟩ := ordered r s hr hs
      exact ⟨r,s,hr,hs,dims.1,dims.2,by simpa [guard,dims,s.eval_eq x y (dims.1.trans dims.2.symm) a z] using h.symm⟩
    · simp [guard,dims] at h
  · rintro ⟨r,s,hr,hs,lx,ly,rfl⟩
    obtain ⟨a,z⟩ := ordered r s hr hs
    simp [binary,hr,hs,lx,ly,s.eval_eq x y (lx.trans ly.symm) a z]

open Compression.Lib Finset

def intervalTable (lo hi : Nat) (gamma : E) (x : List E) (i : Nat) : E :=
  if lo ≤ i ∧ i < hi then gamma * eqAt x i else 0

theorem interval_mle (lo hi : Nat) (gamma : E) (x y : List E) (bound : hi ≤ 2^y.length) :
    mle y (intervalTable lo hi gamma x) = gamma * ∑ i ∈ Ico lo hi, AkitaBinaryWeight.joint x y i := by
  rw [mle_eq_cubeSum,cubeSum_eq_sum_range,Finset.mul_sum]
  have sets : (range (2^y.length)).filter (fun i => lo ≤ i ∧ i < hi) = Ico lo hi := by
    ext i
    simp only [mem_filter,mem_range,mem_Ico]
    omega
  rw [←sets,Finset.sum_filter]
  apply sum_congr rfl
  intro i _
  by_cases h : lo ≤ i ∧ i < hi
  · simp [intervalTable,h,AkitaBinaryWeight.joint]; ring
  · simp [intervalTable,h]

def table (s : AkitaBinaryWeight.Support) (gamma : E) (x : List E) (i : Nat) : E :=
  intervalTable s.firstStart s.firstEnd gamma x i + intervalTable s.secondStart s.secondEnd gamma x i

theorem binary_mle (row : Nat × Nat) (gamma : E) (x y : List E) (b : E)
    (hb : binary row gamma x y = some b) : ∃ s, supports.lookup row = some s ∧ b = mle y (table s gamma x) := by
  obtain ⟨r,s,hr,hs,_,ly,eq⟩ := (binary_iff ..).mp hb
  obtain ⟨pre,post,lookup,_⟩ := List.lookup_eq_some_iff.mp hs
  have mem : (row,s) ∈ supports := by rw [lookup]; simp
  have bounds := List.all_eq_true.mp registered_supports.2 (row,s) mem
  dsimp only at bounds
  rw [hr,Option.any_some,decide_eq_true_eq,←ly] at bounds
  refine ⟨s,hs,?_⟩
  change b = mle y (fun i => intervalTable s.firstStart s.firstEnd gamma x i + intervalTable s.secondStart s.secondEnd gamma x i)
  rw [mle_add,interval_mle _ _ _ _ _ (bounds.2.1.trans (bounds.2.2.1.le.trans bounds.2.2.2)),
    interval_mle _ _ _ _ _ bounds.2.2.2,eq,mul_add]

/-- The remaining verifier authenticates the current witness opening, checks the
suffix, and returns the sum of the relation matrix, coefficient-packing, and
quotient-lift linear compression weights at this child's cubic point. -/
abbrev Resolve := CompressedTranscript.Key → (Nat × Nat) → AkitaOrdinaryChild.Checkpoint → AkitaRecursiveFold.Checkpoint →
  ((g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) → AkitaRecursiveStageOne.Checkpoint →
  AkitaRecursiveRelation.Base → AkitaRecursiveStageTwo.Checkpoint → Checkpoint → Option E

def checkOutput (one : AkitaRecursiveStageOne.Checkpoint) (mix : AkitaRecursiveStageTwo.Checkpoint)
    (c : Checkpoint) (linear binaryWeight : E) : Bool :=
  c.outputClaim == AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point)
    linear binaryWeight c.witness

open AkitaStageTwoRelation in
theorem classify (row : Nat × Nat) (one : AkitaRecursiveStageOne.Checkpoint) (p : AkitaRecursiveRelation.Base)
    (mix : AkitaRecursiveStageTwo.Checkpoint) (c : Checkpoint) (s : AkitaBinaryWeight.Support) (linear b : E)
    (witness weights : Nat → E) (hs : supports.lookup row = some s) (hm : AkitaRecursiveStageTwo.read p one = some mix)
    (hc : read row mix = some c) (hb : binary row mix.binary.challenge one.point c.point = some b)
    (pass : checkOutput one mix c linear b = true)
    (wrong : one.rangeImage ≠ mle one.point (fun i => AkitaDigitRange.image (witness i))) :
    let t : Tables E := ⟨witness,weights,table s mix.binary.challenge one.point⟩
    mix.batch.challenge ∈ batchRoots t one.point one.rangeImage p.relation p.opening ∨
      AkitaStageTwoRounds.Collision (rounds t one.point mix.batch.challenge) c.steps [] mix.inputClaim ∨
      c.witness ≠ mle c.point witness ∨ linear ≠ mle c.point weights := by
  let t : Tables E := ⟨witness,weights,table s mix.binary.challenge one.point⟩
  obtain ⟨_,_,_,hinput,_⟩ := (AkitaRecursiveStageTwo.read_iff ..).mp hm
  by_cases agree : mix.inputClaim = truth t one.point mix.batch.challenge []
  · exact Or.inl (batch_root t one.point one.rangeImage p.relation p.opening _ wrong (hinput.trans agree))
  obtain ⟨_,_,_,_,_,endClaim,_⟩ := (read_iff ..).mp hc
  obtain ⟨_,_,_,_,xlen,ylen,_⟩ := (binary_iff ..).mp hb
  have len := ylen.trans xlen.symm
  have steps : c.steps.length = one.point.length := by
    simpa [AkitaStageTwoReplay.Checkpoint.steps,AkitaStageTwoReplay.Checkpoint.point] using len
  obtain collision | different := AkitaStageTwoRounds.trajectory (model t one.point mix.batch.challenge)
    c.steps [] mix.inputClaim (by simp [steps]) agree
  · exact Or.inr (Or.inl collision)
  obtain ⟨s',hs',weight⟩ := binary_mle _ _ _ _ _ hb
  cases Option.some.inj (hs.symm.trans hs')
  have point : c.steps.map Prod.snd = c.point := by
    simp [AkitaStageTwoReplay.Checkpoint.steps,AkitaStageTwoReplay.Checkpoint.point,Function.comp_def]
  rw [endClaim,List.nil_append,point,final t one.point c.point mix.batch.challenge len] at different
  right; right
  by_cases hw : c.witness = mle c.point witness
  · right
    intro hl
    apply different
    simpa [checkOutput,hw,hl,weight,t] using pass
  · exact Or.inl hw

def afterInput (resolve : Resolve) : AkitaRecursiveStageTwo.Next := fun key row batch response sw one p input =>
  (read row input).any fun c => (binary row input.binary.challenge one.point c.point).any fun b =>
    (resolve key row batch response sw one p input c).any fun l => checkOutput one input c l b

def verify (resolve : Resolve) : CompressedVerifiedFile.VerifyOpening := AkitaRecursiveStageTwo.verify (afterInput resolve)

theorem checked (resolve : Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g)
    (one : AkitaRecursiveStageOne.Checkpoint) (p : AkitaRecursiveRelation.Base) (input : AkitaRecursiveStageTwo.Checkpoint) :
    afterInput resolve key row batch response sw one p input = true ↔
      ∃ c b l, read row input = some c ∧ binary row input.binary.challenge one.point c.point = some b ∧
        resolve key row batch response sw one p input c = some l ∧ c.outputClaim =
          AkitaStageTwoRelation.output input.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness := by
  cases hc : read row input with
  | none => simp [afterInput,hc]
  | some c =>
    cases hb : binary row input.binary.challenge one.point c.point with
    | none => simp [afterInput,hc,hb]
    | some b =>
      cases hl : resolve key row batch response sw one p input c with
      | none => simp [afterInput,hc,hb,hl]
      | some l => simp [afterInput,hc,hb,hl,checkOutput]

theorem child_cubic (resolve : Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat) {r : AkitaRootVerifier.Root}
    (d : AkitaFoldChallengeVerifier.Decoded r) (s : AkitaSuccessor.Checkpoint) (t : AkitaRingSwitch.Checkpoint)
    (two : AkitaStageTwoReplay.Checkpoint) (v : E)
    (resolved : AkitaOrdinaryRoot.matrix (AkitaOrdinarySetup.suffix (AkitaRecursiveOpening.afterBatch
      (AkitaRecursiveSwitch.afterResponse (AkitaRecursiveStageOne.afterSwitch (AkitaRecursiveStageTwo.afterStageOne (afterInput resolve))))) key row s t two)
      key row d s t two = some v) :
    ∃ three batch response sw one p mix c b l, AkitaStageThree.read key row two = some three ∧
      AkitaOrdinaryChild.read row s two three = some batch ∧ AkitaRecursiveFold.child row batch = some response ∧
      AkitaRecursiveSwitch.readAt row 1 response = some sw ∧ AkitaRecursiveStageOne.read row sw = some one ∧
      AkitaRecursiveRelation.prepare row batch sw.2 = some p ∧ AkitaRecursiveStageTwo.read p one = some mix ∧ read row mix = some c ∧
      binary row mix.binary.challenge one.point c.point = some b ∧ resolve key row batch response sw one p mix c = some l ∧
      c.outputClaim = AkitaStageTwoRelation.output mix.batch.challenge (Compression.Lib.eqEval one.point c.point) l b c.witness := by
  obtain ⟨three,batch,response,sw,one,p,mix,ht,hb,hf,hs,ho,hp,hm,ok⟩ :=
    AkitaRecursiveStageTwo.child_input (afterInput resolve) key row d s t two v resolved
  obtain ⟨c,b,l,hc,hb',hl,eq⟩ := (checked ..).mp ok
  exact ⟨three,batch,response,sw,one,p,mix,c,b,l,ht,hb,hf,hs,ho,hp,hm,hc,hb',hl,eq⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveCubic
