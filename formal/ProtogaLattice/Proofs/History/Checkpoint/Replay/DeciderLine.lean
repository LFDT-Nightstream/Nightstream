import ProtogaLattice.Proofs.History.Checkpoint.Replay.Adaptive.Stack
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Original.Predecessor

/-! # The final decider equation on equal-witness replay branches -/

namespace ProtogaLattice.Exec.IVC.CheckpointDeciderLine
open LaneCost Protocols.IVC AdaptiveFoldGame HistoryFoldCollision CheckpointPermutation CheckpointOriginalInitial
  CheckpointRoundOrder Kind14History Math Protocols Relations
open scoped BigOperators Classical
attribute [local instance] Circuit.fact_nonSquare_v1

theorem accepted_decider (k : KeyInput) (g : FoldClaim k.lane.types) (bytes : List Bool) (p : Equiv.Perm Block)
    (allowance total : ℕ) (read : readFold k.seed bytes = some ⟨k,g⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true) :
    ∃ bound, laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key bound
      (laneOut k.lane.idx k.lane.bits (fileStatement k.app (List.ofFn k.seed) g) (verifierChallenges k g p) g.proof) g.witness = true := by
  obtain ⟨z,app⟩ := k
  simp only [readFold,Option.bind_eq_bind,Option.bind_eq_some_iff] at read
  obtain ⟨s,dec,c,found,f,has,eq⟩ := read
  split at eq
  · contradiction
  next nz =>
    have accepted := ((CheckpointOriginalVerifier.positive_replay z bytes s allowance total c f p dec found has
      (Nat.pos_of_ne_zero nz)).mp pass).2.2
    obtain ⟨u,out,strict,_⟩ := CheckpointOriginalChallenge.verified z bytes s c f dec found has p allowance accepted
    cases Option.some.inj eq
    rw [computed_output _ _ p u out] at strict
    exact ⟨_,strict.2⟩

private theorem checked_row (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) {bound : ℕ}
    (checked : laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key bound
      (laneOut k.lane.idx k.lane.bits (fileStatement k.app (List.ofFn k.seed) g) (verifierChallenges k g p) g.proof) g.witness = true) :
    let c := verifierChallenges k g p
    let x := c.c.toRq
    let weight := fun j : Fin 1 => RqC.toRq ((sigmaVec 1 c.σ j) + c.αF * c.δ ^ 2 ^ j.val)
    ∑ i : Fin 2, pow weight i * (candidateRow k g p false i + x * candidateRow k g p true i) =
      RqC.toRq (g.proof.F 0 * c.αF) := by
  intro c x weight
  let X := k.lane
  have eqn := ((laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key _ _ _).mp checked).2.2
  simp only [toLaneAcc,laneOut,withTab₂,execVerifier,pointFoldInput,Fin.sum_univ_one,
    zero_add,Fin.val_zero,pow_one] at eqn
  rw [laneCfOf_wtC (by decide : 64 ≤ 64)] at eqn
  simp only [candidateRow,toRqLin_laneToLinC,Bool.false_eq_true,ite_false,ite_true]
  convert eqn using 1
  · apply Finset.sum_congr rfl
    intro i _
    apply congrArg (_ * ·)
    symm
    simp only [Pi.add_apply,Pi.smul_apply,smul_eq_mul,RqC.toRq_add,RqC.toRq_mul]
    have aff := laneStackRow_add_smul Fq2.basis (negaRingTwist Params.v1Modulus 64) (binEquiv 19)
      (X.lay.span.toLayout Params.v1Modulus) (X.dk.cs.toSpec.priv X.dk.cs.pubSet) c.ρ (stackCf X.bits (laneCf (negaCoeffRep Params.v1Modulus 64) (negaCtTwist CheckpointGamma.E 64) X.idx Fq2.basis ((toLaneAcc X.idx X.bits g.running).toLin Fq2.basis (negaRingTwist Params.v1Modulus 64)) c.βlo c.ρ) c.lam) i x
      (RqC.toRq g.running.u) 1 (fun j => RqC.toRq (g.proof.Y0 j)) (fun j => RqC.toRq (g.proof.Y1 j)) (fun j => (g.witness j).toRq) 0
    rw [mul_one] at aff
    rw [smul_zero,add_zero] at aff
    exact aff
  · simp; rfl

private theorem decider_line (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) {bound : ℕ}
    (checked : laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key bound
      (laneOut k.lane.idx k.lane.bits (fileStatement k.app (List.ofFn k.seed) g) (verifierChallenges k g p) g.proof) g.witness = true) :
    let ch := verifierChallenges k g p
    let row := candidateRow k g p
    let mix (b : Bool) := row b 0 + (ch.σ.toRq + ch.αF.toRq * ch.δ.toRq) * row b 1
    mix false - ch.αF.toRq * (g.proof.F 0).toRq + ch.c.toRq * mix true = 0 := by
  intro ch row mix
  have eq := checked_row k g p checked
  simp [Fin.sum_univ_two,Relations.pow,sigmaVec,RqC.toRq_add,RqC.toRq_mul] at eq
  dsimp only [mix,row,ch]
  linear_combination eq


open CheckpointFinalEntry CheckpointFinalBlock CheckpointOriginalChallenge CheckpointFullOutput Finset
local notation "R" => NegaQ Params.v1Modulus 64

structure Equation where
  running : R
  runningSlope : R
  fresh : R
  freshSlope : R

noncomputable def Equation.eval (e : Equation) (a c : R) : R :=
  (e.running + a * e.runningSlope) + c * (e.fresh + a * e.freshSlope)

def Equation.Nonzero (e : Equation) : Prop :=
  (e.running ≠ 0 ∨ e.runningSlope ≠ 0) ∨ (e.fresh ≠ 0 ∨ e.freshSlope ≠ 0)

noncomputable def equation (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Equation :=
  let row := candidateRow k g p
  let ch := verifierChallenges k g p
  ⟨row false 0 + ch.σ.toRq * row false 1, ch.δ.toRq * row false 1 - (g.proof.F 0).toRq,
   row true 0 + ch.σ.toRq * row true 1, ch.δ.toRq * row true 1⟩

theorem checked_equation (k : KeyInput) (g : FoldClaim k.lane.types) (p : Equiv.Perm Block) {bound : ℕ}
    (checked : laneDecide k.lane.lay k.lane.idx k.lane.bits k.lane.dk.cs k.lane.key bound
      (laneOut k.lane.idx k.lane.bits (fileStatement k.app (List.ofFn k.seed) g) (verifierChallenges k g p) g.proof) g.witness = true) :
    let b := p (site k g p)
    (equation k g p).eval (decode (alphaWords b)).toRq (decode (finalWords b)).toRq = 0 := by
  intro b
  obtain ⟨a,c⟩ := final_pair k g p
  change (equation k g p).eval (decode (alphaWords (p (site k g p)))).toRq (decode (finalWords (p (site k g p)))).toRq = 0
  rw [←a,←c]
  unfold Equation.eval equation
  linear_combination decider_line k g p checked

theorem accepted_equation (k : KeyInput) (g : FoldClaim k.lane.types) (bytes : List Bool) (p : Equiv.Perm Block)
    (allowance total : ℕ) (read : readFold k.seed bytes = some ⟨k,g⟩)
    (pass : (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run p = true) :
    let b := p (site k g p)
    (equation k g p).eval (decode (alphaWords b)).toRq (decode (finalWords b)).toRq = 0 := by
  obtain ⟨_,checked⟩ := accepted_decider k g bytes p allowance total read pass
  exact checked_equation k g p checked

theorem Equation.separate (e : Equation) (a c d : R) (unit : IsUnit (c-d))
    (first : e.eval a c = 0) (second : e.eval a d = 0) :
    e.running + a * e.runningSlope = 0 ∧ e.fresh + a * e.freshSlope = 0 := by
  unfold Equation.eval at first second
  have both : (c-d) * (e.fresh + a * e.freshSlope) = 0 := by linear_combination first - second
  have fresh := unit.mul_right_inj.mp (both.trans (mul_zero _).symm)
  exact ⟨by simpa only [fresh,mul_zero,add_zero] using first,fresh⟩

theorem Equation.shared_alpha_kernel (a : R) :
    ∃ e : Equation, e.Nonzero ∧ ∀ c, e.eval a c = 0 := by
  let _ : Nontrivial R := (Nega.cf (ZMod Params.v1Modulus) 64).toEquiv.nontrivial
  refine ⟨⟨-a,1,0,0⟩,.inl (.inr one_ne_zero),?_⟩
  intro c
  simp [Equation.eval]

noncomputable def atom : ℝ := (1+1/2^171)/5^64

set_option maxRecDepth 8192 in
theorem Equation.root (e : Equation) (nz : e.Nonzero) :
    (𝔼 b : Block, if e.eval (decode (alphaWords b)).toRq (decode (finalWords b)).toRq = 0 then (1:ℝ) else 0) ≤ 2*atom := by
  rw [CheckpointPrefixProjection.block_mean (fun a c => if e.eval (decode a).toRq (decode c).toRq = 0 then (1:ℝ) else 0)]
  by_cases running : e.running ≠ 0 ∨ e.runningSlope ≠ 0
  · exact CheckpointFoldResidual.fixed_rows e.running e.runningSlope running (fun a => e.fresh + (decode a).toRq * e.freshSlope)
  have live := nz.resolve_left running
  have cond (a : CheckpointFinalEntry.Words) :
      (𝔼 c : CheckpointFinalEntry.Words, if e.eval (decode a).toRq (decode c).toRq = 0 then (1:ℝ) else 0) ≤
        (if e.fresh + (decode a).toRq * e.freshSlope = 0 then (1:ℝ) else 0) + atom := by
    split
    · refine le_trans ?_ (le_add_of_nonneg_right (show 0 ≤ atom by unfold atom; positivity))
      exact expect_le univ_nonempty (fun _ _ => by split <;> norm_num)
    · rename_i ne
      rw [zero_add]
      exact CheckpointFoldResidual.affine_atom _ _ (.inr ne)
  calc
    _ ≤ _ := expect_le_expect (fun a _ => cond a)
    _ = _ := expect_add_distrib _ _ _
    _ ≤ atom + atom := add_le_add (CheckpointFoldResidual.affine_atom _ _ live) (Fintype.expect_const atom).le
    _ = _ := (two_mul atom).symm


structure SameInputs (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block) : Prop where
  statement : fileStatement k.app (List.ofFn k.seed) f = fileStatement k.app (List.ofFn k.seed) g
  freshClaim : f.proof.Y1 = g.proof.Y1
  runningClaim : f.proof.Y0 = g.proof.Y0
  foldClaim : f.proof.F 0 = g.proof.F 0
  beta : (verifierChallenges k f p).βlo = (verifierChallenges k g q).βlo
  rho : (verifierChallenges k f p).ρ = (verifierChallenges k g q).ρ
  lambda : (verifierChallenges k f p).lam = (verifierChallenges k g q).lam
  sigma : (verifierChallenges k f p).σ = (verifierChallenges k g q).σ
  delta : (verifierChallenges k f p).δ = (verifierChallenges k g q).δ

theorem same_equation (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (fields : SameInputs k f g p q) (w : f.witness = g.witness) : equation k f p = equation k g q := by
  have run : f.running = g.running := congrArg (fun s => s.acc) fields.statement
  simp only [equation,candidateRow,run,w,fields.freshClaim,fields.runningClaim,fields.foldClaim,
    fields.beta,fields.rho,fields.lambda,fields.sigma,fields.delta]

attribute [local irreducible] Params.nega64ChallengeSet verifierChallenges site in
set_option maxRecDepth 8192 in
theorem two_returns (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block) (left right : List Bool)
    (allowance total : ℕ) (readF : readFold k.seed left = some ⟨k,f⟩) (readG : readFold k.seed right = some ⟨k,g⟩)
    (passF : (CheckpointOriginalVerifier.inspect k.seed left allowance total).run p = true)
    (passG : (CheckpointOriginalVerifier.inspect k.seed right allowance total).run q = true)
    (fields : SameInputs k f g p q) (w : f.witness = g.witness)
    (alpha : (verifierChallenges k f p).αF = (verifierChallenges k g q).αF)
    (different : (verifierChallenges k f p).c ≠ (verifierChallenges k g q).c) :
    let e := equation k f p
    let a := (verifierChallenges k f p).αF.toRq
    e.running + a * e.runningSlope = 0 ∧ e.fresh + a * e.freshSlope = 0 := by
  intro e a
  have l := accepted_equation k f left p allowance total readF passF
  have r := accepted_equation k g right q allowance total readG passG
  dsimp only at l r
  rw [←(final_pair k f p).1,←(final_pair k f p).2] at l
  rw [←(final_pair k g q).1,←(final_pair k g q).2,←alpha,←same_equation k f g p q fields w] at r
  apply Equation.separate _ _ _ _ _ l r
  have mem (t : FoldClaim k.lane.types) (v : Equiv.Perm Block) :
      (verifierChallenges k t v).c.toRq ∈ Params.nega64ChallengeSet.C := by
    rw [(final_pair k t v).2]
    exact CheckpointBlockAlpha.decode_mem (finalWords (v (site k t v)))
  exact Params.nega64ChallengeSet.isUnit_sub _ (mem f p) _ (mem g q) (fun eq => different (RqC.toRq_injective eq))

noncomputable def rootLoss (n : ℕ) : ℝ :=
  (2*atom) * ((Params.v1Modulus:ℝ)^16/(Params.v1Modulus^16-n : ℕ))

private theorem Equation.unused_root (e : Equation) (nz : e.Nonzero) (h : Hist Block)
    (room : h.length < Params.v1Modulus^16) :
    (𝔼 b : Unused h, if e.eval (decode (alphaWords b.val)).toRq (decode (finalWords b.val)).toRq = 0
      then (1:ℝ) else 0) ≤ rootLoss h.length := by
  let test (b : Block) := decide (e.eval (decode (alphaWords b)).toRq (decode (finalWords b)).toRq = 0)
  have mass : (𝔼 b : Block, if test b then (1:ℝ) else 0) ≤ 2*atom := by
    simpa only [test,decide_eq_true_eq] using e.root nz
  simpa only [test,decide_eq_true_eq,rootLoss,CheckpointLambdaUniform.block_card,Nat.cast_pow] using
    CheckpointLambdaUniform.restrict_output test _ mass h h.length le_rfl (CheckpointLambdaUniform.block_card.symm ▸ room)

theorem Equation.fresh_root (e : Equation) (nz : e.Nonzero) (h : Hist Block) (x : Block)
    (ref : Completion h) (free : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16) :
    (𝔼 q : Completion h, if e.eval (decode (alphaWords (q.val x))).toRq (decode (finalWords (q.val x))).toRq = 0
      then (1:ℝ) else 0) ≤ rootLoss h.length := by
  let anchor : Unused h := ⟨ref.val x,current_unused free ref⟩
  rw [independent free anchor]
  let : Nonempty (Reference x anchor.val h) := ⟨((split free anchor) ref).1⟩
  apply expect_le Finset.univ_nonempty
  intro r _
  change (𝔼 b : Unused h, if e.eval (decode (alphaWords (replace r.val x b.val x))).toRq
    (decode (finalWords (replace r.val x b.val x))).toRq = 0 then (1:ℝ) else 0) ≤ _
  simp_rw [replace_at]
  exact e.unused_root nz h room

theorem Equation.finite_root (e : Equation) (nz : e.Nonzero) (h : Hist Block) (x : Block)
    (original : Completion h) (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16) (slack : ℕ) :
    let free : Nonempty (Unused h) := ⟨⟨original.val x,current_unused fresh original⟩⟩
    (𝔼 bits, let q := proposal blockCodec h fresh free original (draw blockCodec h free slack bits)
             if e.eval (decode (alphaWords (q.val x))).toRq (decode (finalWords (q.val x))).toRq = 0
             then (1:ℝ) else 0) ≤ rootLoss h.length + 1/2^slack := by
  intro free
  let score (b : Unused h) : ℝ := if e.eval (decode (alphaWords b.val)).toRq (decode (finalWords b.val)).toRq = 0 then 1 else 0
  simp only [proposal_output]
  have bias := draw_bias blockCodec h free slack score (fun b => by dsimp [score]; split <;> norm_num)
    (fun b => by dsimp [score]; split <;> norm_num)
  change (𝔼 bits, score (draw blockCodec h free slack bits)) ≤ _
  have roots : (𝔼 b, score b) ≤ rootLoss h.length := e.unused_root nz h room
  linarith only [(abs_le.mp bias).2,roots]

section
open Protocols.IVC Math AdaptiveFoldGame LaneCost Kind14History CheckpointPermutation
  CheckpointOriginalStack CheckpointOriginalInitial CheckpointRoundOrder CheckpointFinalBlock
  CheckpointOriginalFoldTrace HistoryFoldCollision HistoryAddressPrefixes
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] Params.v1Modulus Kind14RetryProgram.keyWords CheckpointTargetCheck.digest fileStatement RoK.OracleComp.run
noncomputable def beforeClaims (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  stackingPrefix k f p ++ [squeeze "sum/lambda" kindE 3]
noncomputable def sigmaSite (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :=
  CheckpointFinalBlock.input p (tag k.app (List.ofFn k.seed)) (beforeClaims k f p) f.proof.claimBytes

theorem physical_sigma (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) :
    (verifierChallenges k f p).σ = CheckpointFinalEntry.decode (alphaWords (p (sigmaSite k f p))) := by
  let t := tag k.app (List.ofFn k.seed)
  let pre := beforeClaims k f p
  let tr := pre ++ [absorb "sum/claims" f.proof.claimBytes,squeeze "fold/sigma" kindC 1]
  have atReply : (verifierChallenges k f p).σ = sampleChallenge Params.v1Modulus 64 (Duplex.oracle ⟨p⟩ t tr 40) := by
    simp only [verifierChallenges,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,rounds_end,
      pre,tr,beforeClaims,stackingPrefix,statementOps,statement,roundSuffix,Transcript.absorb,squeeze,absorb,
      List.flatMap_def,List.append_assoc]
    rfl
  let tr' := pre ++ [absorb "fold/F" f.proof.claimBytes,squeeze "fold/alpha" kindC 1]
  have ops : tr.map (Duplex.opOf (q := Params.v1Modulus)) = tr'.map Duplex.opOf := by
    simp only [tr,tr',List.map_append,List.map_cons,List.map_nil]; rfl
  have words : Duplex.oracle ⟨p⟩ t tr 40 = Duplex.oracle ⟨p⟩ t tr' 40 := by
    simp only [Duplex.oracle,Duplex.run_eq,ops]
  rw [atReply,words,(requests p t pre f.proof.claimBytes).1 40,List.take_of_length_le (by simp [Circuit.length_bytesOfElems])]
  exact sampleChallenge_elems (by rw [Params.v1Modulus_eq]; decide) _
end

theorem zero_equation_sigma (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (z : ¬(equation k f p).Nonzero) (side : Bool) :
    let row := candidateRow k f p side
    row 0 + (verifierChallenges k f p).σ.toRq * row 1 = 0 := by
  cases side
  · exact Classical.not_not.mp fun ne => z (.inl (.inl ne))
  · exact Classical.not_not.mp fun ne => z (.inr (.inl ne))

open CheckpointOriginalSite in
def FinalMatch (k : KeyInput) (f g : FoldClaim k.lane.types) (p q : Equiv.Perm Block)
    (x : Block) (bytes : List Bool) (allowance total : ℕ) : Prop :=
  readFold k.seed bytes = some ⟨k,g⟩ ∧
  (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true ∧
  site k g q = x ∧ SameInputs k f g p q

open CheckpointOriginalSite in
attribute [local irreducible] equation site readFold rootLoss Report in
set_option maxRecDepth 8192 in
theorem adaptive_final (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block)
    (a : ℕ) (orig : List Bool) (anchor : ReturnsOpening k f f.witness a (site k f p) orig p)
    (zero : f.fresh.1 = 0) (nz : (equation k f p).Nonzero)
    (h : Hist Block) (ref : Completion h) (free : site k f p ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^16)
    (bytes : Completion h → List Bool) (allowance total : ℕ) :
    let matched := fun (q : Completion h) g => FinalMatch k f g p q.val (site k f p) (bytes q) allowance total
    (𝔼 q, if ∃ g, matched q g ∧ Report k f.witness g.witness then (0:ℝ) else 1) ≤
      (𝔼 q, if ∃ g, matched q g then (0:ℝ) else 1) + rootLoss h.length := by
  intro matched
  have rate := (equation k f p).fresh_root nz h (site k f p) ref free room
  refine le_trans ?_ (add_le_add_right rate _)
  rw [←Finset.expect_add_distrib]
  apply Finset.expect_le_expect
  intro q _
  split
  · split_ifs <;> norm_num
  rename_i silent
  split
  next hit =>
    obtain ⟨g,matchG⟩ := hit
    obtain ⟨read,pass,address,fields⟩ := matchG
    have same := (matching_witness k f g f.witness zero a _ orig p anchor (bytes q) allowance total q.val read pass
      fields.statement.symm).resolve_right fun report => silent ⟨g,⟨read,pass,address,fields⟩,report⟩
    have root := accepted_equation k g (bytes q) q.val allowance total read pass
    dsimp only at root
    rw [address,←same_equation k f g p q.val fields same] at root
    rw [ite_eq_left root]
    norm_num
  next => split_ifs <;> norm_num

open RoK SelectedCheckpoint PermQuery CheckpointOriginalFoldTrace CheckpointOriginalSite in
theorem selected_final (h : CheckpointInitialWalk.History) (z : Seed) (A : Producer) (allowance total : ℕ)
    (p : CheckpointInitialAverage.Worlds h) (s : Kind14History.Submission) (c : Claim (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (proof : FinalProof (s.key z).lane.types (s.key z).lane.types.RunningWitness)
    (pass : (CheckpointOriginalFoldTrace.inspect z (A.run (answer p.val)) allowance).run p.val = true)
    (decoded : Kind14Arguments.decode (A.run (answer p.val)) = some s) (read : s.read z = some c) (has : c.proof = some proof)
    (side : Bool) :
    let k := s.key z
    let f := CheckpointOriginalFoldTrace.input k c.steps proof
    let x := site k f p.val
    let row := candidateRow k f p.val side
    f.fresh.1 = 0 → (∃ i, row i ≠ 0) →
    ∀ cp, (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found cp → cp.before.length < Params.v1Modulus^16 →
      let matched := fun (q : Completion cp.before) g =>
        FinalMatch k f g p.val q.val x ((cp.next (q.val x)).run (answer q.val)) allowance total
      (row 1 ≠ 0 ∧ row 0 + (decode (alphaWords (p.val (sigmaSite k f p.val)))).toRq * row 1 = 0) ∨
      (𝔼 q, if ∃ g, matched q g ∧ Report k f.witness g.witness then (0:ℝ) else 1) ≤
        (𝔼 q, if ∃ g, matched q g then (0:ℝ) else 1) + rootLoss cp.before.length := by
  intro k f x row zero live cp found room matched
  by_cases nz : (equation k f p.val).Nonzero
  · right
    obtain ⟨agrees,free⟩ : Agrees p.val cp.before ∧ x ∉ cp.before.map Prod.fst := by
      unfold SelectedCheckpoint.inspect at found
      split at found
      · simp only [RoK.OracleComp.run_pure'] at found
        cases found
      next fresh =>
        obtain ⟨old,unseen,_⟩ := located x A h p.val p.property fresh cp found
        exact ⟨old,unseen⟩
    have anchor : ReturnsOpening k f f.witness allowance x (A.run (answer p.val)) p.val :=
      ⟨pass,s,c,proof,decoded,read,has,rfl,rfl,rfl,rfl,rfl⟩
    exact adaptive_final k f p.val allowance _ anchor zero nz cp.before ⟨p.val,agrees⟩ free room _ allowance total
  · left
    have hidden : row 0 + (verifierChallenges k f p.val).σ.toRq * row 1 = 0 := zero_equation_sigma k f p.val nz side
    refine ⟨?_,(physical_sigma k f p.val) ▸ hidden⟩
    intro vanished
    rw [vanished,mul_zero,add_zero] at hidden
    obtain ⟨i,ne⟩ := live
    fin_cases i
    · exact ne hidden
    · exact ne vanished

open CheckpointPrefixRow CheckpointParentTarget CheckpointCollisionPrefix in
theorem original_aligned_file (k : LaneCost.KeyInput)
    (root : Claim k.lane.types k.lane.types.RunningWitness) (x y : HashInput k.lane.types)
    (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness) (w : k.lane.types.FreshWitness)
    (source : CheckpointReachedAccumulator.fromOpening k root x y f W w)
    (safe : x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus)
    (domain : (spongePair k.lane x y).domain = .accumulator) (later : 2 ≤ x.iteration)
    (depth : root.steps ≤ 64) (live : liveWitness k W = W)
    (cm : x.running.cm = y.running.cm) (aligned : Aligned k x.running y.running) :
    let inp := ((k.app.relation (List.ofFn k.seed)).read w).1
    let s := submission k inp W
    Kind14Verifier.verifyV1 k s.steps s.start s.finish s.file = some () ↔
      target k x.running = target k y.running ∧
      ∀ j : Fin (2^19), j.val < (Kind14Verifier.liveWidth k).val → Exec.RqC.infNorm (W j) ≤ inp.iteration * 128 := by
  have criterion := CheckpointOriginalPredecessor.file_iff k root x y f W w source safe domain later depth live
  obtain ⟨_,_,_,_,run,_,_,opened,_,_⟩ := source
  obtain ⟨r,u,μ,K,lam,β⟩ := aligned
  have row := saved_row_iff k f y.running W w opened (run ▸ r) (run ▸ u) (run ▸ μ) (run ▸ K) (run ▸ lam) (run ▸ β)
  dsimp only at criterion ⊢
  rw [←run] at row
  rw [criterion, row, and_iff_right cm]

private theorem running_of_commitment (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (opened : (k.lane.key.map RqC.toRq).mulVec (fun j => RqC.toRq (W j)) = (fun i => (f.running.cm i).toRq))
    (small : ∀ j, RqC.infNorm (W j) ≤ v1LaneGamma f.folds) :
    (k.app.relation (List.ofFn k.seed)).running f.folds f.running W ↔
      CheckpointInnerPrefix.rowSum k f.running W = f.running.e := by
  have cm : k.lane.key.mulVec W = f.running.cm := by
    funext i
    apply RqC.toRq_injective
    rw [← RqC.commit_eq_mulVec,RqC.toRq_commit]
    exact congrFun opened i
  change laneDecide _ _ _ _ _ _ f.running W = true ↔ _
  simp only [laneDecide,Bool.and_eq_true,withTab,decide_eq_true_eq,List.all_eq_true,List.mem_finRange,true_implies]
  exact ⟨fun h => h.1.2,fun row => ⟨⟨cm,row⟩,small⟩⟩

open CheckpointOriginalChallenge CheckpointOriginalSite CheckpointFinalBlock OracleComp in
theorem equal_witness_inner (k : KeyInput) (f g : FoldClaim k.lane.types) (q : Equiv.Perm Block)
    (u : k.lane.types.Running)
    (accepted : f.Accepted k.lane.scheme (k.app.relation (List.ofFn k.seed)))
    (replayed : evalWithAnswerFn (CheckpointPermutation.answers q) (CheckpointSetupFold.compute k g) = some u)
    (opened : (k.app.relation (List.ofFn k.seed)).running (g.folds+1) u g.witness)
    (statement : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f)
    (saved : g.witness = f.witness)
    (distinct : (verifierChallenges k f CheckpointDeployedWorld.world).c ≠ (verifierChallenges k g q).c) :
    f.fresh.1 = 0 ∧ ((k.app.relation (List.ofFn k.seed)).running f.folds f.running f.witness ↔
      CheckpointInnerPrefix.rowSum k f.running f.witness = f.running.e) := by
  have left := inner_bounded k f f _ ((CheckpointSetupFold.deployed k f).trans accepted.1) accepted.2 rfl
  have right := inner_bounded k f g q replayed opened statement
  rw [saved] at right
  rw [final_reply,final_reply] at distinct
  obtain ⟨zero,commit⟩ := commitments_of_bounded k f f.witness _ _ left right distinct
  refine ⟨zero,running_of_commitment k f f.witness commit ?_⟩
  have valid := accepted.2
  change laneDecide _ _ _ _ _ (v1LaneGamma (f.folds+1)) _ _ = true at valid
  simp only [laneDecide,Bool.and_eq_true,withTab,decide_eq_true_eq,List.all_eq_true,List.mem_finRange,true_implies] at valid
  intro j
  exact (valid.2 j).trans (by unfold v1LaneGamma; omega)

open Exec LaneCost Protocols.IVC AdaptiveFoldGame CheckpointPermutation CheckpointOriginalSite CheckpointFinalBlock in
theorem equal_witness_running_iff (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (m n : ℕ) (x y : Block) (bs cs : List Bool) (p q : Equiv.Perm Block)
    (original : ReturnsOpening k f W m x bs p) (alternate : ReturnsOpening k f W n y cs q)
    (distinct : CheckpointFinalEntry.decode (finalWords (p x)) ≠ CheckpointFinalEntry.decode (finalWords (q y))) :
    (k.app.relation (List.ofFn k.seed)).running f.folds f.running W ↔
      CheckpointInnerPrefix.rowSum k f.running W = f.running.e := by
  have opened := (CheckpointOriginalSite.equal_witness_commitments k f W m n x y bs cs p q original alternate distinct).2
  obtain ⟨pass,s,c,r,decoded,read,has,_,_,_,saved,_⟩ := original
  obtain ⟨_,_,strict,_⟩ := CheckpointOriginalChallenge.verified k.seed bs s c r decoded read has p m pass
  have depth := strict.1
  change c.steps ≤ 64 at depth
  have decider := strict.2
  simp only [laneDecide,Bool.and_eq_true,withTab,decide_eq_true_eq,List.all_eq_true,List.mem_finRange,true_implies] at decider
  apply running_of_commitment k f W opened
  intro j
  have small := decider.2 j
  rw [saved] at small
  change RqC.infNorm (W j) ≤ c.steps * 128 * (2-1) at small
  unfold v1LaneGamma
  rw [Params.v1_bounds.2.2.2.1]
  omega

open Exec LaneCost Protocols.IVC AdaptiveFoldGame CheckpointPermutation CheckpointOriginalSite CheckpointFinalBlock in
theorem equal_witness_reference_target (k : KeyInput) (f : FoldClaim k.lane.types) (W : k.lane.types.RunningWitness)
    (target : RqC Params.v1Modulus 64) (wrong : CheckpointInnerPrefix.rowSum k f.running W ≠ target)
    (m n : ℕ) (x y : Block) (bs cs : List Bool) (p q : Equiv.Perm Block)
    (original : ReturnsOpening k f W m x bs p) (alternate : ReturnsOpening k f W n y cs q) :
    let g := { f with running := { f.running with e := target } }
    ReturnsOpening k g W m x bs p ∧ ReturnsOpening k g W n y cs q ∧
      ¬ (k.app.relation (List.ofFn k.seed)).running g.folds g.running W := by
  intro g
  have left : ReturnsOpening k g W m x bs p := by simpa only [g,ReturnsOpening] using original
  have right : ReturnsOpening k g W n y cs q := by simpa only [g,ReturnsOpening] using alternate
  refine ⟨left,right,?_⟩
  intro valid
  change laneDecide _ _ _ _ _ _ g.running W = true at valid
  simp only [laneDecide,Bool.and_eq_true,decide_eq_true_eq,withTab] at valid
  exact wrong valid.1.2

open Exec LaneCost Protocols.IVC AdaptiveFoldGame CheckpointPermutation CheckpointFinalBlock CheckpointOriginalInitial
  CheckpointOriginalChallenge HistoryFoldCollision Kind14History in
theorem equal_witness_full_replay (k : KeyInput) (f g : FoldClaim k.lane.types) (bs cs : List Bool)
    (m n t u : ℕ) (p q : Equiv.Perm Block)
    (readF : readFold k.seed bs = some ⟨k,f⟩) (readG : readFold k.seed cs = some ⟨k,g⟩)
    (passF : (CheckpointOriginalVerifier.inspect k.seed bs m t).run p = true)
    (passG : (CheckpointOriginalVerifier.inspect k.seed cs n u).run q = true)
    (statement : fileStatement k.app (List.ofFn k.seed) g = fileStatement k.app (List.ofFn k.seed) f)
    (saved : g.witness = f.witness)
    (distinct : CheckpointFinalEntry.decode (finalWords (p (site k f p))) ≠
      CheckpointFinalEntry.decode (finalWords (q (site k g q)))) :
    (k.app.relation (List.ofFn k.seed)).running f.folds f.running f.witness ↔
      CheckpointInnerPrefix.rowSum k f.running f.witness = f.running.e := by
  have original := matching_return k f f bs m t p readF passF rfl
  have alternate := matching_return k f g cs n u q readG passG statement
  rw [saved] at alternate
  exact equal_witness_running_iff k f f.witness m n _ _ bs cs p q original alternate distinct

end ProtogaLattice.Exec.IVC.CheckpointDeciderLine
