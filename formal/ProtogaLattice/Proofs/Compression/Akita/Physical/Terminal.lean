import ProtogaLattice.Proofs.Compression.Akita.Physical.TwoStage
import ProtogaLattice.Implementation.Compression.Akita.Terminal.Relation.Matrix
import ProtogaLattice.Proofs.Compression.Akita.Physical.NormTrace

/-! # False physical norms in the terminal verifier transcript
Akita d50f700, `stages/{physical_l2_norm,stage2}.rs` and `proof/relation_range_image.rs`. -/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalTerminal
open Compression.Lib Finset CompressedArgument AkitaPhysicalNorm AkitaPhysicalStageTwo AkitaTerminalPhysicalRange
attribute [local instance] Circuit.fact_nonSquare_v1

open AkitaTerminalPhysicalWeight in
theorem binary_weight (bits : Nat) (eta : E) (xlo xhi xtail ylo yhi ytail : List E) (limb : E)
    (xl : xlo.length = 6) (yl : ylo.length = 6) (xh : xhi.length = bits) (yh : yhi.length = bits)
    (inside : ∀ (i : Fin (2^bits * 2^6)) (d : Fin 2), address (2^6) 2 i d < 2^(ylo ++ limb :: (yhi ++ ytail)).length) :
    eta * mle (ylo ++ limb :: (yhi ++ ytail))
      (weightAt ⟨2^bits * 2^6,64,2⟩ (2^6) (xlo ++ (xhi ++ xtail))) =
      weight eta xlo xhi xtail ylo yhi ytail limb := by
  rw [endpoint_weight 6 (2^bits) 2 64 eta _ _ _ _ xl yl inside,Nat.cast_ofNat,
    ← indexed_digits 6 (2^bits) 2 (64:E) eta _ _ _ _ xl yl,
    ← indexedAt bits eta _ _ _ _ _ _ limb xl yl xh yh]
  apply sum_congr rfl
  intro b _
  rw [sum_comm]
  apply sum_congr rfl
  intro k _
  simp only [sum_range_succ,sum_range_zero,zero_add,pow_zero,pow_one,Nat.add_zero,mul_one,Nat.mul_comm b 2]
  rw [Nat.add_comm (2*b) 1]
  ring

def terminalShape : Shape := ⟨16384,64,2⟩

theorem terminal_weight (range : RangeOutput) (point : List E) (xlen : range.point.length = 17) (ylen : point.length = 17) :
    AkitaTerminalCubicOutput.physicalWeight range point =
      range.virtualChallenge * mle point (weightAt terminalShape 64 range.point) := by
  let x := range.point
  let bounds : ∀ (i : Fin (2^8 * 2^6)) (d : Fin 2), address (2^6) 2 i d < 2^point.length :=
    fun i d => address_lt (shape := terminalShape) (by decide) (by decide) (by rw [ylen]; decide) i d
  have xs : x.take 6 ++ ((x.drop 6).take 8 ++ x.drop (6+8)) = x := by
    rw [← List.drop_drop,List.take_append_drop,List.take_append_drop]
  have ys : point.take 6 ++ point.getD 6 0 :: ((point.drop 7).take 8 ++ point.drop (7+8)) = point := by
    rw [← List.drop_drop]
    rw [List.take_append_drop]
    have h : 6 < point.length := by omega
    have eqn := List.getElem_cons_drop h
    simp [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem h,eqn]
  have h := binary_weight 8 range.virtualChallenge (x.take 6) ((x.drop 6).take 8) (x.drop (6+8))
    (point.take 6) ((point.drop 7).take 8) (point.drop (7+8)) (point.getD 6 0)
    (by simp [List.length_take,x,xlen]) (by simp [List.length_take,ylen])
    (by simp [List.length_take,x,xlen]) (by simp [List.length_take,ylen]) (by rw [ys]; exact bounds)
  rw [xs,ys] at h
  exact h.symm

def rawTables (witness baseWeight : Nat → E) : AkitaStageTwoRelation.Tables E := ⟨witness,baseWeight,fun _ => 0⟩

open AkitaTerminalCubicOutput in
theorem endpoint_truth (witness baseWeight : Nat → E) (p : AkitaTerminalRawRelation.Prepared)
    (sw : AkitaTerminalWitness.Checkpoint) (range : RangeOutput) (c : AkitaStageTwoReplay.Checkpoint)
    (matrix : E) (xlen : range.point.length = 17) (ylen : c.point.length = 17)
    (weightBound : matrix + traceWeight p sw c.point = mle c.point baseWeight)
    (witnessBound : c.witness = mle c.point witness) (checked : c.outputClaim = output p sw range c.point c.witness matrix) :
    c.outputClaim = AkitaStageTwoRelation.truth (augmented (rawTables witness baseWeight) terminalShape 64
      range.point range.virtualChallenge) range.point range.batch.challenge c.point := by
  rw [AkitaStageTwoRelation.final _ _ _ _ (ylen.trans xlen.symm),checked]
  simp only [output,augmented,rawTables,AkitaStageTwoRelation.output,mle_add,mle_mul_left,mle_const,
    terminal_weight range c.point xlen ylen,witnessBound,weightBound,add_zero]
  ring

def FusedHit (t : AkitaPhysicalSumcheck.Tables) (leaf : Leaf) : Prop :=
  ∃ (bytes : List.Vector UInt8 16) (raw : Bytes) (merge : Draw) (tr : AkitaSumcheckWire.Trace fused),
    let reported := wordValue bytes.val
    let start := ((AkitaOrdinaryChild.Cursor.mk leaf.state 0).word reported.toUInt64).word 0
    let claim := leaf.input + merge.challenge * (reported : E)
    leaf.remaining = bytes.val ++ raw ∧ draw 1 start raw = some merge ∧
    AkitaSumcheckWire.readRounds fused leaf.point.length true
      (AkitaSumcheckWire.absorbElement merge.state 0 claim) merge.remaining = some tr ∧
    (merge.challenge ∈ AkitaPhysicalSumcheck.batchRoots t leaf.point 8 leaf.gamma leaf.input (reported : E) ∨
      ∃ pre r post, tr.rounds = pre ++ r :: post ∧ r.challenge ∈ AkitaPhysicalSumcheck.roundRoots t leaf 8 merge.challenge
        (pre.map (·.challenge)) (pre.foldl advance claim) r.body)

def Restored (t : AkitaStageTwoRelation.Tables E) (leaf : Leaf) (cap : Nat) (range : RangeOutput)
    (c : AkitaStageTwoReplay.Checkpoint) (extra opening : E) : Prop :=
  FusedHit (physicalTables t terminalShape 64) leaf ∨
      ∃ r, readDirectRange 8 leaf cap = some r ∧
        let claims : Claims := ⟨r.image,r.virtual,extra,opening⟩
        let tabs := augmented t terminalShape 64 range.point range.virtualChallenge
        (range.virtualChallenge,range.batch.challenge) ∈ masked t terminalShape 64 range.point claims ∨
        AkitaStageTwoRounds.Collision (AkitaStageTwoRelation.rounds tabs range.point range.batch.challenge)
          c.steps [] (range.claim extra opening)

open AkitaTerminalCubicOutput in
theorem terminal_inputs (witness baseWeight : Nat → E) (p : AkitaTerminalRawRelation.Prepared)
    (sw : AkitaTerminalWitness.Checkpoint) (leaf : Leaf) (cap : Nat) (range : RangeOutput) (c : AkitaStageTwoReplay.Checkpoint)
    (accepted : readDirect leaf cap = some range) (xlen : range.point.length = 17)
    (parsed : AkitaTerminalHandoff.read range.batch.state range.batch.remaining
      (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c)
    (wrong : leaf.input ≠ (physicalTables (rawTables witness baseWeight) terminalShape 64).rangeClaim leaf.point 8 leaf.gamma ∨
      (wordValue (leaf.remaining.take 16) : E) ≠
      (physicalTables (rawTables witness baseWeight) terminalShape 64).norm leaf.point.length)
    (matrix : E) (weightBound : matrix + traceWeight p sw c.point = mle c.point baseWeight)
    (witnessBound : c.witness = mle c.point witness) (checked : c.outputClaim = output p sw range c.point c.witness matrix) :
    Restored (rawTables witness baseWeight) leaf cap range c (p.fields.relation sw.alpha sw.tau1.point)
      (p.fields.openingClaim sw.tau1.point) := by
  obtain ⟨r,readR,next⟩ := Option.bind_eq_some_iff.mp accepted
  obtain ⟨batch,_,done⟩ := Option.bind_eq_some_iff.mp next
  cases done
  let t := rawTables witness baseWeight
  let extra := p.fields.relation sw.alpha sw.tau1.point
  let op := p.fields.openingClaim sw.tau1.point
  let claims : Claims := ⟨r.image,r.virtual,extra,op⟩
  by_cases bad : Wrong t terminalShape 64 r.point claims
  · refine Or.inr ⟨r,readR,?_⟩
    by_cases maskedPair : (r.eta.challenge,batch.challenge) ∈ masked t terminalShape 64 r.point claims
    · exact Or.inl maskedPair
    · apply Or.inr
      have falseClaim : claims.input r.eta.challenge batch.challenge ≠ AkitaStageTwoRelation.truth
          (augmented t terminalShape 64 r.point r.eta.challenge) r.point batch.challenge [] := by
        simpa only [masked,ite_eq_left bad,mem_filter,mem_univ,true_and] using maskedPair
      obtain ⟨arity,_,_,finished,_⟩ := AkitaTerminalHandoff.verified _ _ _ _ parsed
      have ylen : c.point.length = 17 := arity
      have size : c.steps.length = r.point.length := by
        simpa [AkitaStageTwoReplay.Checkpoint.point,AkitaStageTwoReplay.Checkpoint.steps] using ylen.trans xlen.symm
      have path := AkitaStageTwoRounds.trajectory (AkitaStageTwoRelation.model (augmented t terminalShape 64 r.point r.eta.challenge)
        r.point batch.challenge) c.steps [] (claims.input r.eta.challenge batch.challenge) (by simp [size]) falseClaim
      apply path.resolve_right
      rw [List.nil_append,show c.steps.map Prod.snd = c.point by simp [AkitaStageTwoReplay.Checkpoint.steps,AkitaStageTwoReplay.Checkpoint.point]]
      let actual : RangeOutput := ⟨r.point,r.image,r.virtual*r.eta.challenge,r.eta.challenge,batch⟩
      have endpoint := endpoint_truth witness baseWeight p sw actual c matrix xlen ylen weightBound witnessBound checked
      exact not_not.mpr (finished.trans endpoint)
  · apply Or.inl
    simp only [Wrong,not_or,not_not] at bad
    exact AkitaPhysicalSumcheck.checked_inputs _ leaf 8 cap r readR wrong bad.1 bad.2

open AkitaTerminalCubicOutput in
theorem terminal_restoration (witness baseWeight : Nat → E) (p : AkitaTerminalRawRelation.Prepared)
    (sw : AkitaTerminalWitness.Checkpoint) (leaf : Leaf) (cap : Nat) (range : RangeOutput) (c : AkitaStageTwoReplay.Checkpoint)
    (accepted : readDirect leaf cap = some range) (xlen : range.point.length = 17)
    (parsed : AkitaTerminalHandoff.read range.batch.state range.batch.remaining
      (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c)
    (wrong : (wordValue (leaf.remaining.take 16) : E) ≠
      (physicalTables (rawTables witness baseWeight) terminalShape 64).norm leaf.point.length)
    (matrix : E) (weightBound : matrix + traceWeight p sw c.point = mle c.point baseWeight)
    (witnessBound : c.witness = mle c.point witness) (checked : c.outputClaim = output p sw range c.point c.witness matrix) :
    Restored (rawTables witness baseWeight) leaf cap range c (p.fields.relation sw.alpha sw.tau1.point)
      (p.fields.openingClaim sw.tau1.point) :=
  terminal_inputs witness baseWeight p sw leaf cap range c accepted xlen parsed (Or.inr wrong) matrix weightBound witnessBound checked

open AkitaRecursiveStageOne in
theorem read_width (row : Nat × Nat) (sw : AkitaTerminalWitness.Checkpoint) (range : RangeOutput)
    (accepted : read row sw = some range) :
    ∃ product leaf cap, normCap row = some cap ∧
      readProduct (equality sw.tau0.point) sw.tau1.continuation.state sw.tau1.remaining = some product ∧
      readQuartic product = some leaf ∧ readDirect leaf cap = some range ∧
      leaf.point.length = 17 ∧ range.point.length = 17 := by
  obtain ⟨cap,p,leaf,profile,width,product,quarticRead,direct⟩ := (read_iff ..).mp accepted
  have pt := ((AkitaSumcheckWire.readRounds_iff ..).mp ((readProduct_iff ..).mp product).1).1
  have eqLen : (equality sw.tau0.point).length = 17 := by simp [equality,width]
  have productLen := pt.trans eqLen
  have leafLen : leaf.point.length = 17 := by
    obtain ⟨tr,parsed,rest⟩ := Option.bind_eq_some_iff.mp quarticRead
    obtain ⟨_,_,rest⟩ := Option.bind_eq_some_iff.mp rest
    obtain ⟨_,_,rest⟩ := Option.bind_eq_some_iff.mp rest
    obtain ⟨_,_,last⟩ := Option.bind_eq_some_iff.mp rest
    cases last
    simpa only [List.length_map] using (((AkitaSumcheckWire.readRounds_iff ..).mp parsed).1.trans
      (by simpa only [List.length_map] using productLen))
  obtain ⟨_,_,_,_,tr,_,_,_,_,_,_,parsed,point,_⟩ := checked_output leaf cap range direct
  rw [point,List.length_map]
  exact ⟨p,leaf,cap,profile,product,quarticRead,direct,leafLen,((AkitaSumcheckWire.readRounds_iff ..).mp parsed).1.trans leafLen⟩

open AkitaTerminalCubicOutput AkitaRecursiveStageOne in
theorem fixed_report (row : Nat × Nat) (signed : AkitaRecursiveFold.Checkpoint) (previous : AkitaStageTwoReplay.Checkpoint)
    (invalid : Bool) (plan : List AkitaTerminalReplay.Run) (offset budget : Nat) (result : AkitaTerminalCheck.Response)
    (accepted : verify row signed previous (AkitaTerminalRawMatrix.fixed budget) invalid plan offset budget = some result) :
    ∃ prior p s sw range c weight matrix product leaf cap,
      AkitaRecursiveSwitch.readAt row 5 signed = some ⟨AkitaTerminalRawRelation.priorShape,prior⟩ ∧
      AkitaTerminalRawRelation.prepare prior.payload.1 previous.point previous.witness previous.state previous.remaining = some p ∧
      AkitaRecursiveFold.readAt row 6 p.cursor p.remaining = some s ∧
      AkitaRecursiveSwitch.readAt row 6 s = some ⟨AkitaTerminalWitness.lastSwitch,sw⟩ ∧
      normCap row = some cap ∧ readProduct (equality sw.tau0.point) sw.tau1.continuation.state sw.tau1.remaining = some product ∧
      readQuartic product = some leaf ∧ readDirect leaf cap = some range ∧ leaf.point.length = 17 ∧
      AkitaTerminalHandoff.read range.batch.state range.batch.remaining
        (range.claim (p.fields.relation sw.alpha sw.tau1.point) (p.fields.openingClaim sw.tau1.point)) = some c ∧
      AkitaTerminalCheck.loadMatrix budget = some matrix ∧
      AkitaTerminalRawMatrix.evaluate matrix (matrixContext p s sw) c.point = some weight ∧
      AkitaTerminalReplay.verify (AkitaTerminalHandoff.entry row sw c invalid) plan offset budget = some result ∧
      ∀ witness baseWeight : Nat → E,
        weight + traceWeight p sw c.point = mle c.point baseWeight →
        c.witness = mle c.point witness →
        (wordValue (leaf.remaining.take 16) : E) ≠ (physicalTables (rawTables witness baseWeight) terminalShape 64).norm 17 →
        Restored (rawTables witness baseWeight) leaf cap range c (p.fields.relation sw.alpha sw.tau1.point)
          (p.fields.openingClaim sw.tau1.point) := by
  obtain ⟨prior,p,s,sw,range,c,weight,matrix,hp,prep,folded,switched,ranged,cubic,pages,evaluated,output,last⟩ :=
    AkitaTerminalRawMatrix.checked _ _ _ _ _ _ _ _ accepted
  obtain ⟨product,leaf,cap,hcap,hp',hq,hd,hlen,rlen⟩ := read_width row sw range ranged
  refine ⟨prior,p,s,sw,range,c,weight,matrix,product,leaf,cap,hp,prep,folded,switched,hcap,hp',hq,hd,hlen,cubic,
    pages,evaluated,last,?_⟩
  intro witness baseWeight weights bound wrong
  apply terminal_restoration witness baseWeight p sw leaf cap range c hd rlen cubic _ weight weights bound output
  rwa [hlen]

end ProtogaLattice.Exec.IVC.Lane.AkitaPhysicalTerminal
