import ProtogaLattice.Implementation.Compression.Akita.Recursive.Packing

/-! # Ordinary relation-matrix terms at the first recursive cubic endpoint

Akita d50f700 `relation/evaluation.rs::{eval_flat_at_point,evaluate_quotient_tail}` and
`setup_contribution/structured.rs::evaluate_structured_group_cached`. The two packing
groups contribute their signed T-column evaluations. The ordinary quotient tail excludes
the dedicated consistency and compression rows. The direct public setup scan is separate.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveMatrix

open CompressedArgument Compression.Lib AkitaCompressionLinear
attribute [local instance] Circuit.fact_nonSquare_v1

structure Group where
  tStart : Nat
  innerDimension : Nat
  innerRow : Nat
  rank : Nat
  outerCount : Nat
  quotientStart : Nat
  deriving DecidableEq

def Group.ofPacking (g : AkitaRecursivePacking.Layout) (u : AkitaRecursivePacking.Unit)
    (commitmentRows : Source) : Group :=
  let planeSize := g.opening.depth*2*2^g.tailBits
  let first := u.consistencyRow+1
  ⟨u.eStart+u.liveBlocks*planeSize,2^(g.packBits+g.tailBits),first,commitmentRows.firstRow-first,
    commitmentRows.count,u.qStart+planeSize⟩

def Group.outerRow (g : Group) := g.innerRow + g.rank
def Group.outerQuotient (g : Group) (levels : Nat) := g.quotientStart + g.rank*levels*g.innerDimension

structure Shape where
  lowBits : Nat
  levels : Nat
  basis : Nat
  setup : Group
  witness : Group
  deriving DecidableEq

def shape (row : Nat × Nat) : Option Shape := do
  let layout ← AkitaRecursivePacking.layout row
  let [witnessRows,setupRows,_] := AkitaRecursiveCompression.sources row | none
  return ⟨layout.tailBits,layout.opening.depth,2^layout.opening.logBasis,
    Group.ofPacking layout layout.setup setupRows,Group.ofPacking layout layout.witness witnessRows⟩

def Group.Fits (g : Group) (s : Shape) (blocks vars rowVars : Nat) : Prop :=
  let d := 2^s.lowBits
  d ∣ 256 ∧ 256 ∣ g.innerDimension ∧ d ∣ g.tStart ∧ d ∣ g.quotientStart ∧
  g.tStart + blocks*g.rank*g.innerDimension*s.levels ≤ 2^vars ∧
  g.outerQuotient s.levels + g.outerCount*256*s.levels ≤ 2^vars ∧ g.outerRow+g.outerCount ≤ 2^rowVars

instance (g : Group) (s : Shape) (blocks vars rowVars : Nat) : Decidable (g.Fits s blocks vars rowVars) := by
  unfold Group.Fits
  infer_instance

theorem registered : CompressedSchedule.rows.all (fun row => (shape row).any fun s =>
    (AkitaRecursiveSwitch.Shape.forLevel row 1).any fun g => ((AkitaRecursiveFold.schedule row).bind (·[0]?)).any
    fun level => match level.groups with
      | [setup,witness] => decide (s.lowBits ≤ g.tau0Vars ∧ s.setup.Fits s setup.count g.tau0Vars g.tau1Vars ∧
          s.witness.Fits s witness.count g.tau0Vars g.tau1Vars ∧ setup.ambientDimension = s.setup.innerDimension ∧
          witness.ambientDimension = s.witness.innerDimension ∧ s.setup.outerRow + s.setup.outerCount < 2^g.tau1Vars ∧
          s.setup.outerQuotient s.levels + (s.setup.outerCount+1)*256*s.levels ≤ 2^g.tau0Vars)
      | _ => false) := by decide

def Shape.quotientRows (s : Shape) (alpha : E) (tau : List E) (select : Nat → E)
    (first count start dimension : Nat) : E :=
  let d := 2^s.lowBits
  let lanes := dimension/d
  let digits := ((List.range s.levels).map (fun k => (s.basis:E)^k)).zipIdx
  let powers := ((List.range lanes).map (fun j => alpha^(d*j))).zipIdx
  Neg.neg (alpha^dimension+1) * sumRange count fun i =>
    eqAt tau (first+i) * (digits.map fun (digit,k) => digit *
      (powers.map fun (power,j) => power*select (start/d+(i*s.levels+k)*lanes+j)).sum).sum

def Shape.quotient (s : Shape) (alpha : E) (tau : List E) (select : Nat → E) : E :=
  let group := fun (g : Group) => s.quotientRows alpha tau select g.innerRow g.rank g.quotientStart g.innerDimension +
    s.quotientRows alpha tau select g.outerRow g.outerCount (g.outerQuotient s.levels) 256
  group s.setup + group s.witness +
    s.quotientRows alpha tau select (s.setup.outerRow+s.setup.outerCount) 1
      (s.setup.outerQuotient s.levels + s.setup.outerCount*s.levels*256) 256

def Shape.structured (s : Shape) (g : Group) (alpha : E) (tau : List E) (select : Nat → E)
    (challenges : List AkitaRecursiveGroups.Support) : E :=
  let d := 2^s.lowBits
  let subcolumns := g.innerDimension/256
  let lanes := 256/d
  let powers := ((List.range g.innerDimension).scanl (fun x _ => x*alpha) 1).toArray
  let digits := ((List.range s.levels).map (fun k => (s.basis:E)^k)).zipIdx
  let low := ((List.range lanes).map (fun j => powers[d*j]?.getD 0)).zipIdx
  let selectDigit := fun idx => (digits.map fun (digit,i) => digit *
    (low.map fun (power,j) => power * select (g.tStart/d+(idx*s.levels+i)*lanes+j)).sum).sum
  (challenges.zipIdx.map fun (c,block) =>
    let signed := (c.map fun (pos,sign) => (sign:E) * powers[pos]?.getD 0).sum
    signed * sumRange g.rank fun i => eqAt tau (g.innerRow+i) * sumRange subcolumns fun j =>
      powers[j*256]?.getD 0 * selectDigit ((block*g.rank+i)*subcolumns+j)).sum

def ambient (g : AkitaRecursiveFold.Drawn) := g.supports.toList.map g.group.ambient

structure Terms where
  common : E
  structured : E
  quotient : E

def evaluate (s : Shape) (alpha : E) (tau point : List E)
    (setup witness : List AkitaRecursiveGroups.Support) : Terms :=
  let common := mle (point.take s.lowBits) (fun i => alpha^i)
  let select := (AkitaRelationMatrix.selector (point.drop s.lowBits)).get
  ⟨common,common*(s.structured s.setup alpha tau select setup + s.structured s.witness alpha tau select witness),
    common*s.quotient alpha tau select⟩

def terms (row : Nat × Nat) (response : AkitaRecursiveFold.Checkpoint) (alpha : E) (tau point : List E) : Option Terms := do
  let s ← shape row
  let rg ← AkitaRecursiveSwitch.Shape.forLevel row 1
  let schedule ← AkitaRecursiveFold.schedule row
  let level ← schedule[0]?
  let [setup,witness] := response.draws | none
  guard ([setup.group,witness.group] = level.groups ∧ tau.length = rg.tau1Vars ∧ point.length = rg.tau0Vars)
  return evaluate s alpha tau point (ambient setup) (ambient witness)

open AkitaSetupQuery AkitaRecursiveCompression

theorem Shape.mle_quotient (s : Shape) (alpha : E) (tau high : List E) :
    mle high (fun address => s.quotient alpha tau (fun i => AkitaSetupQuery.basis high.length i address)) =
      s.quotient alpha tau (eqAt high) := by
  simp only [Shape.quotient,Shape.quotientRows,mle_add,mle_mul_left,mle_rangeSum,mle_list_sum,mle_basis]

theorem Shape.mle_structured (s : Shape) (g : Group) (alpha : E) (tau high : List E)
    (cs : List AkitaRecursiveGroups.Support) :
    mle high (fun address => s.structured g alpha tau (fun i => AkitaSetupQuery.basis high.length i address) cs) =
      s.structured g alpha tau (eqAt high) cs := by
  simp only [Shape.structured,mle_mul_left,mle_rangeSum,mle_list_sum,mle_basis]

def Shape.physicalTable (s : Shape) (vars : Nat) (alpha : E) (tau : List E)
    (setup witness : List AkitaRecursiveGroups.Support) : Nat → E :=
  joinTable s.lowBits (fun i => alpha^i) fun address =>
    let select := fun i => AkitaSetupQuery.basis (vars-s.lowBits) i address
    s.structured s.setup alpha tau select setup + s.structured s.witness alpha tau select witness +
      s.quotient alpha tau select

theorem Shape.mle_table (s : Shape) (alpha : E) (tau point : List E)
    (setup witness : List AkitaRecursiveGroups.Support) (fit : s.lowBits ≤ point.length) :
    let v := evaluate s alpha tau point setup witness
    mle point (s.physicalTable point.length alpha tau setup witness) = v.structured+v.quotient := by
  let lo := point.take s.lowBits
  let hi := point.drop s.lowBits
  have parts : lo ++ hi = point := List.take_append_drop ..
  have nl : lo.length = s.lowBits := by simp [lo,fit]
  have nh : hi.length = point.length-s.lowBits := by simp [hi]
  unfold Shape.physicalTable
  dsimp only
  conv_lhs => arg 1; rw [←parts]
  rw [←nl,mle_joinTable,nl,←nh,mle_add,mle_add,s.mle_quotient,s.mle_structured,s.mle_structured]
  have selector : (AkitaRelationMatrix.selector hi).get = eqAt hi := funext (AkitaRelationMatrix.selector_eq hi)
  simp only [evaluate,hi] at selector ⊢
  rw [selector,mul_add]

theorem terms_iff (row : Nat × Nat) (response : AkitaRecursiveFold.Checkpoint) (alpha : E)
    (tau point : List E) (t : Terms) :
    terms row response alpha tau point = some t ↔ ∃ s rg schedule level setup witness,
      shape row = some s ∧ AkitaRecursiveSwitch.Shape.forLevel row 1 = some rg ∧
      AkitaRecursiveFold.schedule row = some schedule ∧ schedule[0]? = some level ∧
      response.draws = [setup,witness] ∧ [setup.group,witness.group] = level.groups ∧
      tau.length = rg.tau1Vars ∧ point.length = rg.tau0Vars ∧
      evaluate s alpha tau point (ambient setup) (ambient witness) = t := by
  constructor
  · intro ok
    obtain ⟨s,hs,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨rg,hg,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨schedule,hr,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨level,hl,ok⟩ := Option.bind_eq_some_iff.mp ok
    split at ok
    next setup witness h =>
      by_cases dims : [setup.group,witness.group] = level.groups ∧ tau.length = rg.tau1Vars ∧ point.length = rg.tau0Vars
      · exact ⟨s,rg,schedule,level,setup,witness,hs,hg,hr,hl,h,dims.1,dims.2.1,dims.2.2,by simpa [guard,dims] using ok⟩
      · simp [guard,dims] at ok
    next => contradiction
  · rintro ⟨s,rg,schedule,level,setup,witness,hs,hg,hr,hl,h,hd,ht,hp,rfl⟩
    simp [terms,hs,hg,hr,hl,h,hd,ht,hp]

def resolve (unscaledScan : AkitaRecursiveCubic.Resolve) : AkitaRecursiveCubic.Resolve :=
  fun key row batch response sw one p mix c => do
    let v ← terms row response sw.2.alpha sw.2.tau1.point c.point
    let setup ← unscaledScan key row batch response sw one p mix c
    return v.structured + v.quotient + v.common*setup

theorem resolve_iff (unscaledScan : AkitaRecursiveCubic.Resolve) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (v : E) :
    resolve unscaledScan key row batch response sw one p mix c = some v ↔ ∃ t setup,
      terms row response sw.2.alpha sw.2.tau1.point c.point = some t ∧
      unscaledScan key row batch response sw one p mix c = some setup ∧ t.structured+t.quotient+t.common*setup = v := by
  cases ht : terms row response sw.2.alpha sw.2.tau1.point c.point <;>
    cases hs : unscaledScan key row batch response sw one p mix c <;> simp [resolve,ht,hs]

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveMatrix
