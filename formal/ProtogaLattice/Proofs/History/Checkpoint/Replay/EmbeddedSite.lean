import ProtogaLattice.Proofs.History.Checkpoint.Replay.Adaptive.Row
import ProtogaLattice.Proofs.History.Checkpoint.Block.Match

/-! # Embedded verifier rows selected at a shared final permutation input -/

namespace ProtogaLattice.Exec.IVC.CheckpointEmbeddedSite

open Math Protocols.IVC CheckpointFullOutput LaneCost AdaptiveFoldGame CheckpointPermutation
  CheckpointFinalBlock CheckpointPrefixProjection CheckpointPrefixRow
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
variable (k : KeyInput)
local notation "seed" => List.ofFn k.seed

def digestCollision (i j : Input k.lane.types) : Prop :=
  i.running ≠ j.running ∧ k.lane.xof.digest i.running = k.lane.xof.digest j.running

def atSite (h : Hist Block) (x : Block) (i : Input k.lane.types) (p : Equiv.Perm Block) :=
  let f := embeddedFile k i
  i.key = k.lane.scheme.key ∧ f.folds < 64 ∧ finalInput k.app seed f p = x ∧
    ∀ e ∈ (absorbProgram (tag k.app seed) (beforeF k.app seed f) (RqC.encodeVec i.proof.F)).trace p, e ∈ h

open OracleComp OracleSpec CheckpointBlockExposure CheckpointBlockChronology CheckpointBlockMatch
open HistoryAdaptiveFork.ChosenFile RoK.SelectedCheckpoint

noncomputable abbrev guarded (A : OracleComp Mixed (Option (Submission k.app seed))) :=
  simulateQ (lower k.app seed) (guard k.app seed A)

theorem observed_site (A : OracleComp Mixed (Option (Submission k.app seed))) (p : Equiv.Perm Block)
    (r : Submission k.app seed) (i : Input k.lane.types) (key : i.key = k.lane.scheme.key)
    (index : r.1.folds = i.iteration-1) (running : r.1.running = i.running)
    (freshData : r.1.fresh = i.fresh) (proof : r.1.proof = i.proof)
    (depth : i.iteration-1 < 64) (returned : evalWithAnswerFn (answers p) (simulateQ (lower k.app seed) A) =
      some r)
    (clean : Clean k.app seed (guarded k A) p) :
    let B := guarded k A
    let x := finalInput k.app seed (embeddedFile k i) p
    ∃ s : Site Block (Option (Submission k.app seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} s.before ∧ atSite k s.before x i p ∧
      s.before.length < ((forward B).trace (RoK.PermQuery.answer p)).length := by
  obtain ⟨⟨n,U,u,π,V,v⟩,W⟩ := r
  dsimp only at index running freshData proof
  subst n U u π
  intro B x
  obtain ⟨s,found,old,fresh,logged,_,law⟩ := returned_history k.app seed p A _ returned clean
  have splitLog := (law p old).2.2
  let history := s.before.reverse.map forwardEntry
  have known : RoK.known [] history = s.before := (known_forward s.before []).trans (List.append_nil _)
  have cleanPrefix : ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf (tag k.app seed)}) [] history := by
    change ¬ RoK.TraceEscapes _ [] ((forward B).trace (RoK.PermQuery.answer p)) at clean
    rw [splitLog,RoK.traceEscapes_append] at clean
    exact fun h => clean (Or.inl h)
  have consistent (e) (mem : e ∈ history) : e.2 = RoK.PermQuery.answer p e.1 := by
    apply RoK.OracleComp.eq_of_mem_trace (A := forward B)
    rw [splitLog]
    exact List.mem_append_left _ mem
  have unique := RoK.chainsUnique_known consistent (by simp [RoK.Agrees]) RoK.chainsUnique_nil cleanPrefix
  rw [known] at unique
  refine ⟨s,found,old,fresh,unique,⟨key,depth,rfl,logged⟩,?_⟩
  rw [splitLog]
  simp

def reportsAt (A : OracleComp Mixed (Option (Submission k.app seed))) (p : Equiv.Perm Block)
    (i : Input k.lane.types) (x : Block) : Prop :=
  i.key = k.lane.scheme.key ∧ i.iteration-1 < 64 ∧ finalInput k.app seed (embeddedFile k i) p = x ∧
    Clean k.app seed (guarded k A) p ∧
    ∃ r : Submission k.app seed,
      evalWithAnswerFn (answers p) (simulateQ (lower k.app seed) A) = some r ∧
      r.1.folds = i.iteration-1 ∧ r.1.running = i.running ∧ r.1.fresh = i.fresh ∧ r.1.proof = i.proof

theorem report_site (A : OracleComp Mixed (Option (Submission k.app seed))) (p : Equiv.Perm Block)
    (s : Site Block (Option (Submission k.app seed))) (x : Block)
    (found : (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer p) = .found s)
    (q : Completion s.before) (i : Input k.lane.types) (report : reportsAt k A q.val i x) :
    atSite k s.before x i q.val := by
  obtain ⟨key,depth,input,clean,r,returned,idx,U,u,π⟩ := report
  obtain ⟨t,hit,_,_,_,data,_⟩ := observed_site k A q.val r i key idx U u π depth returned clean
  rw [input] at hit data
  rw [inspect,ite_eq_right (by simp)] at found hit
  have same := Result.found.inj (hit.symm.trans
    (locate_stable (guarded k A) x [] p q.val s found q.property))
  exact same ▸ data

theorem site_fields (h : Hist Block) (x : Block) (p q : Equiv.Perm Block)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (i j : Input k.lane.types) (hi : atSite k h x i p) (hj : atSite k h x j q) :
    (transcript k i = transcript k j ∧ i.proof = j.proof) ∨ digestCollision k i j := by
  obtain ⟨ki,di,xi,li⟩ := hi
  obtain ⟨kj,dj,xj,lj⟩ := hj
  let f := embeddedFile k i
  let g := embeddedFile k j
  have blocks := CheckpointBlockMatch.same_added k.app seed f g p q h unique li lj (xi.trans xj.symm)
  have equal := CheckpointBlockMatch.matching_checkpoints k.app seed f g di dj blocks
  obtain ⟨count,fr,dig⟩ := HistoryCheckpointBytes.same_inputs k.app seed f equal di dj
  have proof := HistoryCheckpointBytes.same_proof k.app seed f g equal
  by_cases same : i.running = j.running
  · change i.iteration-1 = j.iteration-1 at count
    change i.fresh = j.fresh at fr
    exact .inl ⟨by simp only [transcript,ki,kj,count,fr,same], proof⟩
  · exact .inr ⟨same,dig⟩

open CheckpointAdaptiveRow CheckpointBlockLeaf CheckpointRoundCausal Finset Fintype

noncomputable def challenges (i : Input k.lane.types) (q : Equiv.Perm Block) :=
  laneChallenges (LaneReplyFork.withOracle k.lane.xof (leafOracle k.app seed q)) (transcript k i) i.proof

theorem selected_pass (h : Hist Block) (x : Block) (p q : Completion h)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (i j : Input k.lane.types) (hi : atSite k h x i p.val) (hj : atSite k h x j q.val)
    (cm : Fin 17 → RqC Params.v1Modulus 64) (radius : ℕ) (w : Option k.lane.types.RunningWitness)
    (valid : passes k j (challenges k j q.val) cm radius q.val w) :
    passes k i (ch k.app seed (leafOracle k.app seed p.val) (embeddedFile k i)) cm radius q.val w ∨
      digestCollision k i j := by
  rcases site_fields k h x p.val q.val unique i j hi hj with ⟨st,proof⟩ | clash
  · obtain ⟨W,chosen,bound,row,a,c,bad⟩ := valid
    refine .inl ⟨W,chosen,bound,?_,a,c,?_⟩
    · simpa only [verifierRow,st,proof] using row
    · let f := embeddedFile k i
      have file : transcript k i = HistoryFoldCollision.fileStatement k.app seed f := by
        simp only [transcript,HistoryFoldCollision.fileStatement,f,embeddedFile,hi.1]
      have previous := CheckpointBlockWide.original_challenges k.app seed f p.val q.val
        (fun e mem => q.property e (hi.2.2.2 e mem))
      have fields : challenges k j q.val = _ := (show challenges k j q.val =
          ch k.app seed (leafOracle k.app seed q.val) f by
        unfold challenges CheckpointRoundCausal.ch
        rw [←st,←proof,file]
        rfl).trans previous
      rw [fields] at bad
      simpa only [CheckpointPrefixProjection.residual,output,st,proof] using bad
  · exact .inr clash

local notation "Q" => Params.v1Modulus

private theorem rate_of_square (p eps d : ℝ) (err : 0 ≤ eps) (cost : 0 ≤ d)
    (bound : p^2 ≤ p*eps+d) : p ≤ eps + Real.sqrt d := by
  by_contra! tooLarge
  nlinarith [Real.sq_sqrt cost, mul_pos (sub_pos.mpr tooLarge)
    (show 0 < p + Real.sqrt d by linarith [Real.sqrt_nonneg d]), mul_nonneg err (Real.sqrt_nonneg d)]

theorem selected_bound (h : Hist Block) (p : Completion h) (i : Input k.lane.types)
    (unique : RoK.ChainsUnique {Duplex.rootOf (tag k.app seed)} h)
    (cm : Fin 17 → RqC Q 64) (radius : ℕ) (short : radius + radius ≤ Params.v1.chainMSIS)
    (select : Completion h → Input k.lane.types) (pick : Completion h → Option k.lane.types.RunningWitness)
    (returned : Completion h → Prop) :
    let x := finalInput k.app seed (embeddedFile k i) p.val
    (∀ q, returned q → atSite k h x (select q) q.val) →
    atSite k h x i p.val → x ∉ h.map Prod.fst → h.length < Q^16 →
    (𝔼 q : Completion h, flag (returned q ∧
      passes k (select q) (challenges k (select q) q.val) cm radius q.val (pick q))) ≤
      2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ)) +
      Real.sqrt (𝔼 q : Completion h, 𝔼 s : Completion h,
        flag (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (differenceBytes k (pick q) (pick s)))) +
      𝔼 q : Completion h, flag (returned q ∧ digestCollision k i (select q)) := by
  intro x logged hi fresh room
  let fixed (q : Completion h) :=
    passes k i (ch k.app seed (leafOracle k.app seed p.val) (embeddedFile k i)) cm radius q.val (pick q)
  let eps : ℝ := 2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-h.length : ℕ))
  let d := 𝔼 q : Completion h, 𝔼 s : Completion h,
    flag (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (differenceBytes k (pick q) (pick s)))
  have quad : (𝔼 q : Completion h, flag (fixed q))^2 ≤ (𝔼 q : Completion h, flag (fixed q))*eps + d :=
    adaptive_bound k i hi.1 h p cm radius short pick hi.2.2.2 fresh room
  have rate : (𝔼 q : Completion h, flag (fixed q)) ≤ eps + Real.sqrt d := by
    apply rate_of_square _ _ _ (by unfold eps; positivity) _ quad
    apply expect_nonneg
    intro q _
    apply expect_nonneg
    intro s _
    unfold flag
    split <;> norm_num
  apply le_trans _ (add_le_add rate (le_refl _))
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro q _
  by_cases yes : returned q ∧ passes k (select q) (challenges k (select q) q.val) cm radius q.val (pick q)
  · rcases selected_pass k h x p q unique i (select q) hi (logged q yes.1) cm radius (pick q) yes.2 with ok | clash
    · change fixed q at ok
      simp [flag,yes.1,yes.2,ok]
      positivity
    · simp [flag,yes.1,yes.2,clash]
      positivity
  · simp only [flag,yes,ite_false]
    split <;> split <;> norm_num

theorem from_report (A : OracleComp Mixed (Option (Submission k.app seed))) (p : Equiv.Perm Block)
    (i : Input k.lane.types) (x : Block) (report : reportsAt k A p i x)
    (cm : Fin 17 → RqC Q 64) (radius : ℕ) (short : radius + radius ≤ Params.v1.chainMSIS)
    (size : ((forward (guarded k A)).trace (RoK.PermQuery.answer p)).length ≤ Q^16) :
    ∃ s : Site Block (Option (Submission k.app seed)),
      (inspect x (forward (guarded k A)) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      ∀ (select : Completion s.before → Input k.lane.types) (pick : Completion s.before → Option k.lane.types.RunningWitness),
        (𝔼 q : Completion s.before, flag (reportsAt k A q.val (select q) x ∧
          passes k (select q) (challenges k (select q) q.val) cm radius q.val (pick q))) ≤
          2*((1+1/2^171)/5^64)*((Q:ℝ)^16/(Q^16-s.before.length : ℕ)) +
          Real.sqrt (𝔼 q : Completion s.before, 𝔼 t : Completion s.before,
            flag (keySolutionWins 17 (2^19) Params.v1.chainMSIS seed (differenceBytes k (pick q) (pick t)))) +
          𝔼 q : Completion s.before, flag (reportsAt k A q.val (select q) x ∧ digestCollision k i (select q)) := by
  obtain ⟨key,depth,addr,clean,r,returned,idx,U,u,π⟩ := report
  obtain ⟨s,found,old,fresh,unique,data,len⟩ := observed_site k A p r i key idx U u π depth returned clean
  rw [addr] at found fresh data
  refine ⟨s,found,old,fresh,fun select pick => ?_⟩
  let returned (q : Completion s.before) := reportsAt k A q.val (select q) x
  have estimate := selected_bound k s.before ⟨p,old⟩ i unique cm radius short select pick returned
  dsimp only at estimate
  rw [addr] at estimate
  exact estimate (fun q hit => report_site k A p s x found q (select q) hit) data fresh (len.trans_le size)

end ProtogaLattice.Exec.IVC.CheckpointEmbeddedSite
