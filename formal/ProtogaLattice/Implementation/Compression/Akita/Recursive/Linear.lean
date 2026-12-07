import ProtogaLattice.Implementation.Compression.Akita.Recursive.Scan
import ProtogaLattice.Proofs.Compression.Akita.Recursive.Handoff

/-! # The fixed linear table for the first child's cubic sumcheck

Akita d50f700 `akita-verifier/src/relation/evaluation.rs::eval_flat_at_point`
and `AkitaStage2Verifier::expected_output_claim`. The ordinary matrix,
coefficient-packing terms and quotient-lift compression share the fixed setup.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveLinear

open CompressedArgument CompressedPrefix Compression.Lib
attribute [local instance] Circuit.fact_nonSquare_v1

def relation (matrix : Array Field) : AkitaRecursiveCubic.Resolve :=
  AkitaRecursiveMatrix.resolve fun _ row _ _ sw _ _ _ c =>
    AkitaRecursiveScan.scan row matrix sw.2.alpha sw.2.tau1.point c.point

def linear (matrix : Array Field) : AkitaRecursiveCubic.Resolve :=
  AkitaRecursiveCompression.linear matrix (AkitaRecursivePacking.resolve (relation matrix))

def fixed : AkitaRecursiveCubic.Resolve := fun k row batch response sw one p mix c => do
  let matrix ← AkitaRecursiveMatrixSetup.derive 4096
  linear matrix k row batch response sw one p mix c

def verify (next : AkitaRecursiveHandoff.Next) : CompressedVerifiedFile.VerifyOpening :=
  AkitaRecursiveHandoff.verify fixed next

attribute [local irreducible] AkitaRecursiveMatrixSetup.derive

theorem fixed_iff (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (v : E) :
    fixed key row batch response sw one p mix c = some v ↔ ∃ matrix terms scan packing compression,
      AkitaRecursiveMatrixSetup.derive 4096 = some matrix ∧
      AkitaRecursiveMatrix.terms row response sw.2.alpha sw.2.tau1.point c.point = some terms ∧
      AkitaRecursiveScan.scan row matrix sw.2.alpha sw.2.tau1.point c.point = some scan ∧
      AkitaRecursivePacking.weight row batch response sw.2 c = some packing ∧
      AkitaRecursiveCompression.weight row matrix sw.2.alpha sw.2.tau1.point c.point = some compression ∧
      terms.structured+terms.quotient+terms.common*scan+packing+compression = v := by
  constructor
  · intro ok
    obtain ⟨m,hm,h⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨comp,r,b,hc,hr,rfl⟩ := (AkitaRecursiveCompression.linear_iff ..).mp h
    obtain ⟨hr,hb⟩ := (AkitaRecursivePacking.resolve_iff ..).mp hr
    obtain ⟨t,s,ht,hs,rfl⟩ := (AkitaRecursiveMatrix.resolve_iff ..).mp hr
    exact ⟨m,t,s,b,comp,hm,ht,hs,hb,hc,rfl⟩
  · rintro ⟨m,t,s,b,comp,hm,ht,hs,hb,hc,rfl⟩
    apply Option.bind_eq_some_iff.mpr
    refine ⟨m,hm,(AkitaRecursiveCompression.linear_iff ..).mpr ⟨comp,_,b,hc,?_,rfl⟩⟩
    exact (AkitaRecursivePacking.resolve_iff ..).mpr ⟨(AkitaRecursiveMatrix.resolve_iff ..).mpr ⟨t,s,ht,hs,rfl⟩,hb⟩

def ordinaryTable (l : AkitaRecursivePacking.Layout) (s : AkitaRecursiveMatrix.Shape) (vars : Nat)
    (base : Array E) (alpha : E) (tau : List E) (setup witness : AkitaRecursiveFold.Drawn) : Nat → E :=
  fun i => s.physicalTable vars alpha tau (AkitaRecursiveMatrix.ambient setup) (AkitaRecursiveMatrix.ambient witness) i +
    AkitaRecursiveScan.physicalTable l s vars base alpha tau i

theorem relation_mle (matrix : Array Field) (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint) (v : E)
    (ok : relation matrix key row batch response sw one p mix c = some v) :
    ∃ l s rg base setup witness, AkitaRecursivePacking.layout row = some l ∧ AkitaRecursiveMatrix.shape row = some s ∧
      AkitaRecursiveSwitch.Shape.forLevel row 1 = some rg ∧ AkitaRecursiveScan.baseColumns matrix sw.2.alpha = some base ∧
      response.draws = [setup,witness] ∧ v = mle c.point (ordinaryTable l s rg.tau0Vars base sw.2.alpha sw.2.tau1.point setup witness) := by
  obtain ⟨t,scan,ht,hs,rfl⟩ := (AkitaRecursiveMatrix.resolve_iff ..).mp ok
  obtain ⟨s,rg,schedule,level,setup,witness,hshape,hreg,_,_,hdraw,_,_,n,rfl⟩ := (AkitaRecursiveMatrix.terms_iff ..).mp ht
  obtain ⟨base,l,s',rg',hb,hl,hshape',hreg',_,_,_,rfl⟩ := (AkitaRecursiveScan.scan_iff ..).mp hs
  have eqs : s' = s := Option.some.inj (hshape'.symm.trans hshape)
  subst s'
  have eqg : rg' = rg := Option.some.inj (hreg'.symm.trans hreg)
  subst rg'
  have hr : row ∈ CompressedSchedule.rows := by
    unfold AkitaRecursivePacking.layout at hl
    split at hl <;> simp_all [CompressedSchedule.rows]
  have props := List.all_eq_true.mp AkitaRecursiveScan.registered row hr
  simp only [hl,hshape,hreg,Option.any_some,decide_eq_true_eq] at props
  have fits : l.tailBits ≤ c.point.length := n ▸ props.2.1
  refine ⟨l,s,rg,base,setup,witness,hl,hshape,hreg,hb,hdraw,?_⟩
  rw [←n]
  unfold ordinaryTable
  rw [mle_add,s.mle_table _ _ _ _ _ (props.1 ▸ fits),AkitaRecursiveScan.mle_table _ _ _ _ _ _ fits]
  simp only [AkitaRecursiveMatrix.evaluate,props.1]

def preparedTable (row : Nat × Nat) (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    {g : AkitaRecursiveSwitch.Shape} (sw : AkitaRecursiveSwitch.Checkpoint g) : Option (Nat → E) := do
  let matrix ← AkitaRecursiveMatrixSetup.derive 4096
  let base ← AkitaRecursiveScan.baseColumns matrix sw.alpha
  let l ← AkitaRecursivePacking.layout row
  let s ← AkitaRecursiveMatrix.shape row
  let rg ← AkitaRecursiveSwitch.Shape.forLevel row 1
  let compression ← AkitaRecursiveCompression.layout row
  let first ← AkitaRecursiveRelation.rows.lookup row
  let [setup,witness] := response.draws | none
  let scalar := eqAt sw.tau1.point (first+3)
  let ordinary := ordinaryTable l s rg.tau0Vars base sw.alpha sw.tau1.point setup witness
  let pack := fun i => l.setup.physicalTable l g.tau0Vars sw.alpha (scalar*batch.weights.1) sw.tau1.point batch.groups.setup.point setup i +
    l.witness.physicalTable l g.tau0Vars sw.alpha (scalar*batch.weights.2) sw.tau1.point batch.groups.witness.point witness i
  let fh := AkitaRecursiveCompression.physicalTable compression matrix sw.alpha sw.tau1.point
  return fun i => ordinary i + pack i + fh i

theorem fixed_table (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint)
    (v : E) (computed : fixed key row batch response sw one p mix c = some v) :
    ∃ table, preparedTable row batch response sw.2 = some table ∧ mle c.point table = v := by
  obtain ⟨matrix,seed,hl⟩ := Option.bind_eq_some_iff.mp computed
  obtain ⟨compression,r,packing,hc,hp,rfl⟩ := (AkitaRecursiveCompression.linear_iff ..).mp hl
  obtain ⟨hr,hp⟩ := (AkitaRecursivePacking.resolve_iff ..).mp hp
  obtain ⟨l,s,rg,base,setup,witness,hl,hs,hg,hb,hd,hr⟩ := relation_mle _ _ _ _ _ _ _ _ _ _ _ hr
  obtain ⟨compr,hcompr,hc⟩ := AkitaRecursiveCompression.weight_mle _ _ _ _ _ _ hc
  obtain ⟨l',first,u,w,hl',hf,huw,_,_,hp⟩ := AkitaRecursivePacking.weight_mle _ _ _ _ _ _ hp
  have eql : l' = l := Option.some.inj (hl'.symm.trans hl)
  subst l'
  obtain ⟨rfl,rfl⟩ : u = setup ∧ w = witness := by simpa using huw.symm.trans hd
  simp [preparedTable,seed,hb,hl,hs,hg,hcompr,hf,hd]
  rw [mle_add,mle_add,←hr,hc,hp]

open AkitaRecursiveCubic AkitaStageTwoRelation in
theorem checked_failure (key : CompressedTranscript.Key) (row : Nat × Nat)
    (batch : AkitaOrdinaryChild.Checkpoint) (response : AkitaRecursiveFold.Checkpoint)
    (sw : (g : AkitaRecursiveSwitch.Shape) × AkitaRecursiveSwitch.Checkpoint g) (one : AkitaRecursiveStageOne.Checkpoint)
    (p : AkitaRecursiveRelation.Base) (mix : AkitaRecursiveStageTwo.Checkpoint) (c : AkitaRecursiveCubic.Checkpoint)
    (s : AkitaBinaryWeight.Support) (linearWeight b : E) (witness : Nat → E)
    (hs : supports.lookup row = some s) (hm : AkitaRecursiveStageTwo.read p one = some mix)
    (hc : read row mix = some c) (hb : binary row mix.binary.challenge one.point c.point = some b)
    (computed : fixed key row batch response sw one p mix c = some linearWeight)
    (pass : checkOutput one mix c linearWeight b = true)
    (wrong : one.rangeImage ≠ mle one.point (fun i => AkitaDigitRange.image (witness i))) :
    ∃ weights, preparedTable row batch response sw.2 = some weights ∧
      let t : Tables E := ⟨witness,weights,table s mix.binary.challenge one.point⟩
      mix.batch.challenge ∈ batchRoots t one.point one.rangeImage p.relation p.opening ∨
        AkitaStageTwoRounds.Collision (rounds t one.point mix.batch.challenge) c.steps [] mix.inputClaim ∨
        c.witness ≠ mle c.point witness := by
  obtain ⟨weights,hw,hv⟩ := fixed_table _ _ _ _ _ _ _ _ _ _ computed
  refine ⟨weights,hw,?_⟩
  have cases := classify row one p mix c s linearWeight b witness weights hs hm hc hb pass wrong
  simpa only [←hv,ne_self_iff_false,or_false] using cases

end ProtogaLattice.Exec.IVC.Lane.AkitaRecursiveLinear
