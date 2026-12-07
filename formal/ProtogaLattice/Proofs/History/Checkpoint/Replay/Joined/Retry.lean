import ProtogaLattice.Proofs.History.Checkpoint.Replay.JoinOffset
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Preset.Retry

/-! # Retrying a checked zero-fresh report with the original commitment and digest prefixes -/

namespace ProtogaLattice.Exec.IVC.CheckpointJoinedRetry
open CheckpointPermutation LaneCost AdaptiveFoldGame HistoryFoldCollision Protocols.IVC Kind14History
  CheckpointInitialAverage CheckpointBlockVisits CheckpointRoundOrder CheckpointSetupProjection CheckpointJoinOffset
  RoK PermQuery Finset
open scoped BigOperators Classical
attribute [local irreducible] Params.v1Modulus
variable {ι : Type}

structure Target where
  app : Application
  incoming : Fin 17 → RqC Params.v1Modulus 64
  pair : PrefixPair

abbrev Source (ι : Type) := Run (List Bool × Option (ι × Block))

noncomputable def program (z : Seed) (src : Source ι) (allowance : ℕ) : Run (Option (ι × Block)) :=
  src.bind fun (bs,site) => (fun ok => if ok then site else none) <$>
    (CheckpointSetupFold.bytesCheck z allowance bs).mapQuery (Sum.inl : Block → PermQuery Block)

def Target.Report (t : Target) (z : Seed) (bs : List Bool) (x : Block) (p : Equiv.Perm Block) : Prop :=
  let k : KeyInput := ⟨z,t.app⟩
  ∃ (f : FoldClaim k.lane.types) (v : FramedStateHash.Running),
    CheckpointTargetCheck.read z bs = some ⟨k,f⟩ ∧
    evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v ∧
    f.fresh.1 = 0 ∧ f.running.cm = t.incoming ∧ t.pair.follows p f.folded v ∧
    (x,p x) ∈ foldTrace k f (roundSuffix k f) p

def Target.ofLastPrefix (app : Application) (pair : PrefixPair) : Target := ⟨app,pair.incoming,pair⟩

theorem last_prefix_report (app : Application) (pair : PrefixPair) (last : pair.right.length = 90)
    (z : Seed) (bs : List Bool) (x : Block) (p : Equiv.Perm Block) :
    let k : KeyInput := ⟨z,app⟩
    (Target.ofLastPrefix app pair).Report z bs x p ↔
      ∃ (f : FoldClaim k.lane.types) (v : FramedStateHash.Running),
        CheckpointTargetCheck.read z bs = some ⟨k,f⟩ ∧
        evalWithAnswerFn (answers p) (CheckpointSetupFold.compute k f) = some v ∧
        f.fresh.1 = 0 ∧ pair.follows p f.folded v ∧
        (x,p x) ∈ foldTrace k f (roundSuffix k f) p := by
  intro k
  constructor
  · rintro ⟨f,v,read,out,zero,_,paths,site⟩
    exact ⟨f,v,read,out,zero,paths,site⟩
  · rintro ⟨f,v,read,out,zero,paths,site⟩
    have cm := CheckpointSavedCommitment.zero_fresh k f p v zero out
    exact ⟨f,v,read,out,zero,cm.symm.trans (pair.last_commitment p f.folded v paths last),paths,site⟩

noncomputable def mark (z : Seed) (src : Source ι) (allowance : ℕ) (target : ι → Target)
    (i : ι) (x : Block) (p : Equiv.Perm Block) : Bool :=
  decide ((program z src allowance).run (answer p) = some (i,x) ∧ (target i).Report z (src.run (answer p)).1 x p)

private theorem accepted (z : Seed) (src : Source ι) (allowance : ℕ) (p : Equiv.Perm Block) (i : ι) (x : Block)
    (selected : (program z src allowance).run (answer p) = some (i,x)) :
    (CheckpointSetupFold.bytesCheck z allowance (src.run (answer p)).1).run p = true := by
  rw [program,RoK.OracleComp.run_bind] at selected
  cases source : src.run (answer p) with
  | mk bs site =>
    rw [source] at selected
    simp only [RoK.OracleComp.run_map,RoK.OracleComp.run_mapQuery] at selected
    change (if (CheckpointSetupFold.bytesCheck z allowance bs).run p then site else none) = some (i,x) at selected
    split at selected <;> first | assumption | contradiction

private theorem coverage (h : CheckpointBlockVisits.History) (z : Seed) (src : Source ι) (allowance : ℕ)
    (target : ι → Target) (p : Equiv.Perm Block) (i : ι) (x : Block) (yes : mark z src allowance target i x p = true) :
    CheckpointPresetRetry.RecordedSite h z (program z src allowance) p x := by
  obtain ⟨sel,kdata⟩ := of_decide_eq_true yes
  obtain ⟨f,v,parse,out,_,_,_,atX⟩ := kdata
  obtain ⟨k,g,w,parsed,_,_,_,cover⟩ := CheckpointComputeTrace.bytes_coverage z _ p allowance (accepted z src allowance p i x sel)
  rw [parse] at parsed
  cases parsed
  have recorded (e : Block × Block) (seen : e ∈ (CheckpointSetupFold.bytesCheck z allowance (src.run (answer p)).1).trace p) :
      e ∈ known h ((program z src allowance).trace (answer p)) := by
    apply mem_known.mpr
    refine .inr ⟨(.inl e.1,e.2),?_,rfl⟩
    rw [program,RoK.OracleComp.trace_bind]
    cases source : src.run (answer p) with
    | mk bs site =>
      simp only [RoK.OracleComp.trace_map,RoK.OracleComp.trace_mapQuery]
      rw [source] at seen
      exact List.mem_append_right _ (List.mem_map.mpr ⟨e,seen,rfl⟩)
  simp only [List.mem_append] at cover
  exact ⟨(target i).app,fun e he => recorded e (cover e (.inl (.inl (.inl he)))),f,_,fun e he =>
    recorded e (cover e (.inl (.inl (.inr he)))),atX⟩

open CheckpointAdaptiveRow in
theorem returned (h : CheckpointBlockVisits.History) (z : Seed) (src : Source ι) (target : ι → Target)
    (allowance padding tries : ℕ) (p : Worlds h) (i : ι) (x : Block)
    (bits : CheckpointPresetRetry.Tape padding tries) (q : Equiv.Perm Block)
    (hit : CheckpointPresetRetry.retry h (program z src allowance) (mark z src allowance target)
      padding tries p i x bits = some q) :
    let k : KeyInput := ⟨z,(target i).app⟩
    ∃ f g : FoldClaim k.lane.types,
      CheckpointTargetCheck.read z (src.run (answer p.val)).1 = some ⟨k,f⟩ ∧
      CheckpointTargetCheck.read z (src.run (answer q)).1 = some ⟨k,g⟩ ∧
      (f.witness = g.witness ∨ keySolutionWins 17 (2^19) Params.v1.chainMSIS (List.ofFn z)
        (differenceBytes k (some f.witness) (some g.witness))) := by
  obtain ⟨one,two,_⟩ := CheckpointPresetRetry.returned h _ _ padding tries p i x bits q hit
  obtain ⟨selL,f,v,readL,outL,zeroL,sourceL,pathL,_⟩ := of_decide_eq_true one
  obtain ⟨selR,g,w,readR,outR,zeroR,sourceR,pathR,_⟩ := of_decide_eq_true two
  exact ⟨f,g,readL,readR,CheckpointJoinOffset.zero_replay ⟨z,(target i).app⟩ (target i).pair p.val q _ _
    f g v w allowance readL readR (accepted z src allowance p.val i x selL) (accepted z src allowance q i x selR)
    pathL pathR outL outR zeroL zeroR (sourceL.trans sourceR.symm)⟩

theorem original_deployed_report (h : CheckpointBlockVisits.History) (z : Seed) (src : Source ι) (target : ι → Target)
    (allowance padding tries : ℕ) (p : Worlds h) (i : ι) (x : Block)
    (bits : CheckpointPresetRetry.Tape padding tries) (q : Equiv.Perm Block)
    (hp : p.val = CheckpointDeployedWorld.world)
    (hit : CheckpointPresetRetry.retry h (program z src allowance) (mark z src allowance target)
      padding tries p i x bits = some q) :
    CheckpointTargetCollision.wins z (src.run (answer p.val)).1 := by
  obtain ⟨one,_,_⟩ := CheckpointPresetRetry.returned h _ _ padding tries p i x bits q hit
  have checked := accepted z src allowance p.val i x (of_decide_eq_true one).1
  exact ((CheckpointSetupFold.bytes_value z allowance _).mp (hp ▸ checked)).1

theorem returned_opening (h : CheckpointBlockVisits.History) (z : Seed) (src : Source ι) (target : ι → Target)
    (allowance padding tries : ℕ) (p : Worlds h) (i : ι) (x : Block)
    (bits : CheckpointPresetRetry.Tape padding tries) (q : Equiv.Perm Block)
    (hit : CheckpointPresetRetry.retry h (program z src allowance) (mark z src allowance target)
      padding tries p i x bits = some q) :
    let k : KeyInput := ⟨z,(target i).app⟩
    ∃ (f g : FoldClaim k.lane.types) (v : FramedStateHash.Running),
      CheckpointTargetCheck.read z (src.run (answer p.val)).1 = some ⟨k,f⟩ ∧
      CheckpointTargetCheck.read z (src.run (answer q)).1 = some ⟨k,g⟩ ∧
      evalWithAnswerFn (answers p.val) (CheckpointSetupFold.compute k f) = some v ∧
      (f.witness = g.witness →
        ((k.app.relation (List.ofFn z)).running (f.folds+1) v g.witness ↔
          (target i).pair.offset = 0 ∧ CheckpointInnerPrefix.rowSum k v f.witness = v.e)) := by
  intro k
  obtain ⟨one,two,_⟩ := CheckpointPresetRetry.returned h _ _ padding tries p i x bits q hit
  obtain ⟨selected,f,v,readL,out,_,_,path,_⟩ := of_decide_eq_true one
  obtain ⟨_,g,_,readR,_⟩ := of_decide_eq_true two
  refine ⟨f,g,v,readL,readR,out,?_⟩
  rintro same
  rw [←same]
  exact computed_opening_iff (target i).pair k _ f p.val allowance v readL
    (accepted z src allowance p.val i x selected) path

theorem original_join_cases (h : CheckpointBlockVisits.History) (ref : Worlds h)
    (z : Seed) (src : Source ι) (target : ι → Target)
    (allowance padding tries : ℕ) (p : Worlds h) (i : ι) (x : Block)
    (bits : CheckpointPresetRetry.Tape padding tries) (q : Equiv.Perm Block)
    (preset : (target i).pair.inPreset h)
    (hit : CheckpointPresetRetry.retry h (program z src allowance) (mark z src allowance target)
      padding tries p i x bits = some q) :
    let k : KeyInput := ⟨z,(target i).app⟩
    ∃ (f : FoldClaim k.lane.types) (v : FramedStateHash.Running),
      CheckpointTargetCheck.read z (src.run (answer p.val)).1 = some ⟨k,f⟩ ∧
      evalWithAnswerFn (answers p.val) (CheckpointSetupFold.compute k f) = some v ∧
      (((target i).pair.offset ≠ 0 ∧ k.lane.key.mulVec f.witness ≠ v.cm ∧
        ¬(k.app.relation (List.ofFn z)).running (f.folds+1) v f.witness) ∨
       ((target i).pair.right.length = 90 ∧ v.cm = (target i).pair.incoming ∧
        (List.ofFn f.folded.r).take 2 ≠ (List.ofFn v.r).take 2 ∧
        (List.ofFn v.r).take 2 ∈ CheckpointDigestPreset.earlyCatalogue h ref.val)) := by
  intro k
  obtain ⟨one,_,_⟩ := CheckpointPresetRetry.returned h _ _ padding tries p i x bits q hit
  obtain ⟨selected,f,v,read,out,_,_,paths,_⟩ := of_decide_eq_true one
  refine ⟨f,v,read,out,?_⟩
  by_cases zero : (target i).pair.offset = 0
  · obtain ⟨tail,L,R⟩ := paths
    have shifted := claimed_commitment p.val f.folded v _ _ _ _ _ L R (target i).pair.aligned (target i).pair.early
    change f.folded.cm = v.cm + (target i).pair.offset at shifted
    rw [zero,add_zero] at shifted
    exact .inr (equal_cm_join_challenges h ref.val p.val ref.property k f _ v shifted out preset ⟨tail,L,R⟩)
  · have checked := accepted z src allowance p.val i x selected
    have shifted := (checked_shift (target i).pair k _ f p.val allowance v read checked paths).1
    have iff := computed_opening_iff (target i).pair k _ f p.val allowance v read checked paths
    refine .inl ⟨zero,fun eq => ?_,fun opened => zero (iff.mp opened).1⟩
    exact zero (add_left_cancel (a := v.cm) (shifted.symm.trans (eq.trans (add_zero _).symm)))

theorem rate (h : CheckpointBlockVisits.History) (start : Worlds h) (src : Seed → Source ι)
    (target : Seed → ι → Target) (labels : Finset ι) (queries allowance padding tries : ℕ)
    (bound : ∀ z, (src z).QueryBound queries)
    (catalogue : ∀ z (p : Worlds h) i x, mark z (src z) allowance (target z) i x p.val = true → i ∈ labels)
    (room : h.length + (queries + (allowance+330)) < Params.v1Modulus^5) :
    let calls := queries + (allowance+330)
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, 𝔼 p : Worlds h, 𝔼 bits, CheckpointPresetRetry.failed h (program z (src z) allowance) id
      (mark z (src z) allowance (target z)) padding tries p bits) ≤
      (((P : ℚ)/2^256 + (permEscapeSum (fun k => (2*k+1+Params.v1Modulus^2)*Params.v1Modulus^12) M P calls +
        permEscapeSum (fun _ => P*Params.v1Modulus^12) M P calls) : ℚ) : ℝ) +
      labels.card * (calls * (CheckpointAdaptiveReturn.retryBound padding tries + capLoss (h.length+calls))) := by
  apply CheckpointPresetRetry.seeded
  · exact start
  · intro z
    apply (bound z).bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
    intro pair _
    obtain ⟨bs,site⟩ := pair
    exact ((CheckpointSetupFold.bytes_calls z allowance bs).mapQuery Sum.inl).map
  · exact room
  · intro z p i x _ yes
    exact ⟨catalogue z p i x yes,coverage h z (src z) allowance (target z) p.val i x yes⟩

end ProtogaLattice.Exec.IVC.CheckpointJoinedRetry
