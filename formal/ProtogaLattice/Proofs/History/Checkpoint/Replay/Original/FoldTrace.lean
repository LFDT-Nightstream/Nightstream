import ProtogaLattice.Proofs.History.Checkpoint.Replay.ComputeTrace

/-! # Physical query order for the original kind-14 fold and decider -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalFoldTrace
open Protocols.IVC AdaptiveFoldGame LaneCost Kind14History CheckpointPermutation CheckpointSetupProjection
  CheckpointChainOrigin CheckpointPresetReturn RoK PermQuery Finset
open scoped Classical BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus
local notation "Q" => Params.v1Modulus

def input (k : KeyInput) (n : ℕ) (p : FinalProof k.lane.types k.lane.types.RunningWitness) :
    FoldClaim k.lane.types := ⟨n-1,p.running,p.fresh,p.proof,p.running,p.decider⟩

noncomputable def inspect (z : Seed) (bs : List Bool) (allowance : ℕ) : RoK.OracleComp Block Block Bool :=
  match Kind14Arguments.decode bs with
  | none => pure false
  | some s =>
    let k := s.key z
    match s.read z with
    | none => pure false
    | some c =>
      match c.proof with
      | none => pure false
      | some p => (fun result => result.elim false (fun v => decide (k.lane.finalCheck c.steps v p.decider))) <$>
        CheckpointSetupFold.limited k (input k c.steps p) allowance

theorem accepted (z : Seed) (bs : List Bool) (s : Submission) (allowance : ℕ)
    (decoded : Kind14Arguments.decode bs = some s) (fits : CheckpointSetupFold.foldCalls (s.key z) ≤ allowance)
    (ok : Kind14Verifier.verifyV1 (s.key z) s.steps s.start s.finish s.file = some ())
    (positive : 0 < s.steps.toNat) : (inspect z bs allowance).run CheckpointDeployedWorld.world = true := by
  let k := s.key z
  have good := ((eligible s z s.steps.toNat).2 ⟨le_rfl,ok⟩).2
  change clearAccepts s.app (List.ofFn z) ((s.read z).getD _) at good
  unfold inspect
  rw [decoded]
  cases read : s.read z with
  | none => simp [read,clearAccepts,LaneIVC.verify] at good
  | some c =>
    rw [read] at good
    have h := (k.lane.verifyAccepts c.steps c.z0 c.zn c.proof).mp good
    have count := ((read_iff s z c).mp read).1
    cases proof : c.proof with
    | none => simp [Scheme.Accepts,proof] at h; omega
    | some p =>
      simp only [Scheme.Accepts,proof] at h
      obtain ⟨_,_,v,out,strict⟩ := h
      simp only [read,proof,RoK.OracleComp.run_map,CheckpointSetupFold.limited_deployed _ _ _ fits]
      change (Option.elim (k.lane.scheme.verify k.lane.scheme.key (c.steps-1) p.running p.fresh p.proof) false _) = true
      rw [out]
      exact decide_eq_true strict

abbrev Producer := RoK.OracleComp (PermQuery Block) Block (List Bool)

noncomputable def program (z : Seed) (A : Producer) (allowance : ℕ) :=
  A.bind fun bs => (inspect z bs allowance).mapQuery (Sum.inl : Block → PermQuery Block)

theorem calls (z : Seed) (A : Producer) (queries allowance : ℕ) (budget : A.QueryBound queries) :
    (program z A allowance).QueryBound (queries + allowance) := by
  apply budget.bind (RoK.OracleComp.Ensures.of_forall (fun _ => trivial) _)
  intro bs _
  apply RoK.OracleComp.QueryBound.mapQuery
  cases decoded : Kind14Arguments.decode bs with
  | none => simp only [inspect,decoded]; exact .pure _ _
  | some s =>
    cases read : s.read z with
    | none => simp only [inspect,decoded,read]; exact .pure _ _
    | some c =>
      cases proof : c.proof with
      | none => simp only [inspect,decoded,read,proof]; exact .pure _ _
      | some p =>
        simp only [inspect,decoded,read,proof]
        exact (CheckpointPairFuel.cutoff_bound allowance _).map

def Unordered (h : History) (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block) : Prop :=
  let bs := A.run (answer p)
  (inspect z bs allowance).run p = true ∧
    ∃ (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
      (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness),
      Kind14Arguments.decode bs = some s ∧ s.read z = some c ∧ c.proof = some proof ∧
      let k := s.key z
      let f := input k c.steps proof
      ¬(foldTrace k f (CheckpointComputeTrace.finalSuffix k f) p).Sublist
        (newForward h ((program z A allowance).trace (answer p)))

theorem accepted_log (h : History) (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block)
    (s : Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (decoded : Kind14Arguments.decode (A.run (answer p)) = some s) (read : s.read z = some c)
    (has : c.proof = some proof) (pass : (inspect z (A.run (answer p)) allowance).run p = true) :
    let k := s.key z
    let f := input k c.steps proof
    ∀ e ∈ (OracleComp.runLog (answers p) (CheckpointSetupFold.compute k f)).map (fun a => (a.1,a.2)),
      e ∈ known h ((program z A allowance).trace (answer p)) := by
  intro k f
  let limited := CheckpointSetupFold.limited k f allowance
  have value : (limited.run p).elim false (fun v => decide (k.lane.finalCheck c.steps v proof.decider)) = true := by
    simpa only [inspect,decoded,read,has,RoK.OracleComp.run_map] using pass
  cases out : limited.run p with
  | none => rw [out] at value; contradiction
  | some v =>
    intro e seen
    rw [←CheckpointComputeTrace.limited_trace k f p allowance v out] at seen
    apply mem_known.mpr
    refine .inr ⟨(.inl e.1,e.2),?_,rfl⟩
    rw [program,RoK.OracleComp.trace_bind,RoK.OracleComp.trace_mapQuery]
    apply List.mem_append_right
    apply List.mem_map.mpr
    refine ⟨e,?_,rfl⟩
    change e ∈ (inspect z (A.run (answer p)) allowance).trace p
    simpa only [inspect,decoded,read,has,RoK.OracleComp.trace_map] using seen

private theorem order_failure (h : History) (z : Seed) (A : Producer) (allowance : ℕ) (p : Equiv.Perm Block)
    (fail : Unordered h z A allowance p) : OrderFailure h z (program z A allowance) p := by
  obtain ⟨pass,s,c,proof,decoded,read,has,unordered⟩ := fail
  let k := s.key z
  let f := input k c.steps proof
  have recorded := accepted_log h z A allowance p s c proof decoded read has pass
  exact ⟨s.app,fun e he => recorded e ((CheckpointComputeTrace.compute_trace k f p).1 e he),f,
      CheckpointComputeTrace.finalSuffix k f,fun e he => recorded e (CheckpointComputeTrace.compute_final_trace k f p e he),unordered⟩

attribute [local irreducible] Unordered OrderFailure

theorem order_rate (h : History) (ref : Equiv.Perm Block) (consistent : Agrees ref h)
    (A : Seed → Producer) (queries allowance : ℕ) (budget : ∀ z, (A z).QueryBound queries) :
    let n := queries + allowance
    let P := (dom h).card
    let M := Fintype.card Block
    (𝔼 z : Seed, (#{p : Equiv.Perm Block | Agrees p h ∧ Unordered h z (A z) allowance p} : ℚ) /
      #{p : Equiv.Perm Block | Agrees p h}) ≤ (P : ℚ)/2^256 +
      (permEscapeSum (fun i => (2*i+1+Q^2)*Q^12) M P n + permEscapeSum (fun _ => P*Q^12) M P n) := by
  apply le_trans _ (fold_order h ref consistent _ _ (fun z => calls z _ queries allowance (budget z)))
  apply expect_le_expect
  intro z _
  apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
  apply Nat.cast_le.mpr
  apply card_le_card
  intro p hp
  obtain ⟨ag,fail⟩ := (mem_filter.mp hp).2
  exact mem_filter.mpr ⟨mem_univ _,ag,order_failure h z _ allowance p fail⟩

end ProtogaLattice.Exec.IVC.CheckpointOriginalFoldTrace
