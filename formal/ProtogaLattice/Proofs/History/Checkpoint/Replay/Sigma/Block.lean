import ProtogaLattice.Proofs.History.Checkpoint.Address.AbsorbedSite
import ProtogaLattice.Proofs.History.Checkpoint.Block.Prior
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Ring.Causal
import ProtogaLattice.Proofs.History.Checkpoint.Replay.Initial.Fork

/-! # First exposure and compatible prior challenges at the shared sigma/delta block -/

namespace ProtogaLattice.Exec.IVC.CheckpointSigmaBlock
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressPrefixes
  CheckpointFinalBlock CheckpointPermutation CheckpointBlockChronology CheckpointBlockExposure
  OracleSpec OracleComp RoK.SelectedCheckpoint
variable (a : Application) (seed : List UInt8) (f : File a seed)
local notation "Q" => Params.v1Modulus
noncomputable def absorbedOps := CheckpointValueAddress.addr a seed f ++ [absorb "sum/claims" f.proof.claimBytes]
noncomputable def program := CheckpointAbsorbedSite.program a seed (absorbedOps a seed) f
noncomputable def rawInput := CheckpointAbsorbedSite.inputAt a seed (absorbedOps a seed) f

theorem program_eq : program a seed f =
    absorbProgram (tag a seed) (CheckpointValueAddress.addr a seed f) f.proof.claimBytes := by
  simp only [program,CheckpointAbsorbedSite.program,absorbedOps,absorbProgram,List.map_append,List.map_cons,List.map_nil]
  rfl

theorem input_eq (p : Equiv.Perm Block) : rawInput a seed f p =
    input p (tag a seed) (CheckpointValueAddress.addr a seed f) f.proof.claimBytes := by
  change ((program a seed f).run p).1.block = _
  rw [program_eq,input,absorbed,Duplex.run_eq]
  rfl

def afterClaims (Fbytes : List UInt8) : Transcript :=
  [squeeze "fold/sigma" kindC 1,squeeze "fold/delta" kindC 1,absorb "fold/F" Fbytes,squeeze "fold/alpha" kindC 1,LaneFinalFork.request]

theorem file_ops : HistoryAdaptiveFork.checkpoint a seed f = absorbedOps a seed f ++ afterClaims (RqC.encodeVec f.proof.F) := by
  unfold HistoryAdaptiveFork.checkpoint
  rw [CheckpointObserved.final_ops]
  simp [absorbedOps,afterClaims,blocks,CheckpointValueAddress.addr,CheckpointValueAddress.appendValues,CheckpointRound.addr,
    CheckpointRound.extend,HistoryReplayGammaLimit.address,LaneGammaFork.before,LaneGammaFork.request,Transcript.squeeze,StackProof.valueBytes,
    HistoryAddressPrefixes.squeeze,List.append_assoc,StackProof.roundBytes,LaneFinalFork.request]

theorem file_prefix (p : Equiv.Perm Block) (n : ℕ) :
    (program a seed f).trace p <+: rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)) := by
  exact CheckpointAbsorbedSite.file_prefix a seed (absorbedOps a seed) f
    (fun g => afterClaims (RqC.encodeVec g.proof.F)) (file_ops a seed) p n

theorem query (p : Equiv.Perm Block) (n : ℕ) : (rawInput a seed f p,p (rawInput a seed f p)) ∈
    rawTrace a seed p (.inl (HistoryAdaptiveFork.checkpoint a seed f,n)) := by
  change _ ∈ (RoK.Duplex.run (r := Duplex.rate) (Duplex.rootOf (tag a seed)) ((HistoryAdaptiveFork.checkpoint a seed f).map Duplex.opOf)).trace p
  rw [file_ops,input_eq]
  have old := CheckpointBlockCoverage.request_trace p (tag a seed) (CheckpointValueAddress.addr a seed f) f.proof.claimBytes
    [squeeze "fold/delta" kindC 1,absorb "fold/F" (RqC.encodeVec f.proof.F),squeeze "fold/alpha" kindC 1,LaneFinalFork.request]
  simp only [absorbedOps,afterClaims,List.map_append,List.map_cons,List.map_nil] at old ⊢
  exact old

theorem returned_site (a : Application) (seed : List UInt8) (p : Equiv.Perm Block)
    (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r) :
    let B := simulateQ (lower a seed) (guard a seed A)
    let x := rawInput a seed r.1 p
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) := by
  exact CheckpointAbsorbedSite.returned_site a seed (absorbedOps a seed) (query a seed) p A r returned

open RoK HistoryCheckpointBytes
attribute [local irreducible] CheckpointValueAddress.addr Duplex.rootOf in
theorem accepted_history (a : Application) (seed : List UInt8) (p : Equiv.Perm Block)
    (A : OracleComp Mixed (Option (Submission a seed))) (r : Submission a seed)
    (returned : evalWithAnswerFn (answers p) (simulateQ (lower a seed) A) = some r)
    (accepted : checkedUnder a seed (LaneReplyFork.withOracle (a.lane seed).xof
      (Duplex.oracle ⟨p⟩ (tag a seed))) r.1 r.2) :
    let B := simulateQ (lower a seed) (guard a seed (verified a seed A))
    let x := rawInput a seed r.1 p
    let pp := tag a seed
    let tr := (program a seed r.1).trace p
    ¬ RoK.TraceEscapes (RoK.capEsc {Duplex.rootOf pp}) [] ((forward B).trace (RoK.PermQuery.answer p)) →
    ∃ s : Site Block (Option (Submission a seed)),
      (inspect x (forward B) []).run (RoK.PermQuery.answer p) = .found s ∧
      RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ (∀ e ∈ tr, e ∈ s.before) ∧
      (s.next (p x)).run (RoK.PermQuery.answer p) = some r ∧
      ∀ q : Equiv.Perm Block, RoK.Agrees q s.before →
        rawInput a seed r.1 q = x ∧
        evalWithAnswerFn (answers q) B = (s.next (q x)).run (RoK.PermQuery.answer q) ∧
        (forward B).trace (RoK.PermQuery.answer q) =
          s.before.reverse.map forwardEntry ++ (.inl x,q x) :: (s.next (q x)).trace (RoK.PermQuery.answer q) := by
  exact CheckpointAbsorbedSite.accepted_history a seed (absorbedOps a seed)
    (fun g => afterClaims (RqC.encodeVec g.proof.F)) (file_ops a seed) (query a seed) p A r returned accepted


open CheckpointBlockMatch
noncomputable def blocksAt := CheckpointAbsorbedSite.blocksAt a seed (absorbedOps a seed) f

theorem same_blocks (g : File a seed) (p q : Equiv.Perm Block)
    (h : List (Block × Block)) (unique : RoK.ChainsUnique {Duplex.rootOf (tag a seed)} h)
    (left : ∀ e ∈ (program a seed f).trace p, e ∈ h)
    (right : ∀ e ∈ (program a seed g).trace q, e ∈ h)
    (same : rawInput a seed f p = rawInput a seed g q) : blocksAt a seed f = blocksAt a seed g := by
  exact CheckpointAbsorbedSite.same_blocks a seed (absorbedOps a seed) f g p q h unique left right same

attribute [local irreducible] CheckpointValueAddress.addr Duplex.rootOf in
theorem compatible_blocks (a : Application) (seed : List UInt8) (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (site : (inspect (rawInput a seed r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput a seed r.1 p = rawInput a seed t.1 q) :
    blocksAt a seed r.1 = blocksAt a seed t.1 := by
  exact CheckpointAbsorbedSite.compatible_blocks a seed (absorbedOps a seed)
    (fun g => afterClaims (RqC.encodeVec g.proof.F)) (file_ops a seed) (query a seed)
    A p q r t s one two cleanP cleanQ site agree same

open CheckpointFileSchedule
theorem matching_claims (g : File a seed) (hf : f.folds < 64) (hg : g.folds < 64)
    (same : blocksAt a seed f = blocksAt a seed g) : absorbedOps a seed f = absorbedOps a seed g := by
  exact CheckpointAbsorbedSite.matching_ops a seed (absorbedOps a seed) f
    (fun g => afterClaims (RqC.encodeVec g.proof.F)) (file_ops a seed) g (fun _ _ => rfl) hf hg same

theorem sigma_address (g : File a seed) (same : absorbedOps a seed f = absorbedOps a seed g) :
    CheckpointRingFork.addr a seed .sigma f = CheckpointRingFork.addr a seed .sigma g := by
  simpa only [absorbedOps,CheckpointRingFork.addr,List.append_assoc,List.cons_append,List.nil_append] using
    congrArg (· ++ [squeeze "fold/sigma" kindC 1]) same

theorem file_challenges (p : Equiv.Perm Block) :
    let H := Duplex.oracle ⟨⇑p⟩ (tag a seed)
    let c := CheckpointRoundCausal.ch a seed H f
    let out := p (rawInput a seed f p)
    c.σ = CheckpointFinalEntry.decode (alphaWords out) ∧ c.δ = CheckpointFinalEntry.decode (finalWords out) := by
  intro H c out
  let pre := CheckpointValueAddress.addr a seed f
  let tr := pre ++ [absorb "sum/claims" f.proof.claimBytes,squeeze "fold/sigma" kindC 1]
  have sig := CheckpointRingFork.challenge a seed H .sigma f
  have delta : c.δ = sampleChallenge Q 64 (H (tr ++ [squeeze "fold/delta" kindC 1]) 40) := by
    simp only [c,CheckpointRoundCausal.ch,laneChallenges,LaneReplyFork.withOracle_reads,Transcript.squeeze,
      HistoryAddressPrefixes.rounds_end,Transcript.absorb,pre,tr,CheckpointValueAddress.addr,CheckpointValueAddress.appendValues, CheckpointRound.addr,CheckpointRound.extend,
      HistoryReplayGammaLimit.address,LaneGammaFork.before,LaneGammaFork.request,StackProof.valueBytes,
      HistoryAddressPrefixes.squeeze,HistoryAddressPrefixes.absorb,List.append_assoc]
    rfl
  let tr' := pre ++ [absorb "fold/F" f.proof.claimBytes,squeeze "fold/alpha" kindC 1]
  have equal {u v : Transcript} (ops : u.map (Duplex.opOf (q := Q)) = v.map Duplex.opOf) :
      H u 40 = H v 40 := by
    simp only [H,Duplex.oracle,Duplex.run_eq,ops]
  have first : H tr 40 = H tr' 40 := equal (by simp only [tr,tr',List.map_append,List.map_cons,List.map_nil]; rfl)
  have last : H (tr ++ [squeeze "fold/delta" kindC 1]) 40 = H (tr' ++ [LaneFinalFork.request]) 40 :=
    equal (by simp only [tr,tr',List.map_append,List.map_cons,List.map_nil]; rfl)
  obtain ⟨firstRead,lastRead⟩ := requests p (tag a seed) pre f.proof.claimBytes
  have decode (w : Words) : sampleChallenge Q 64 ((Duplex.bytesOfElems (List.ofFn w)).take 40) = CheckpointFinalEntry.decode w := by
    rw [List.take_of_length_le (by simp [Circuit.length_bytesOfElems])]
    exact sampleChallenge_elems (by decide) _
  change c.σ = sampleChallenge Q 64 (H tr 40) at sig
  rw [sig,delta,first,last]
  change sampleChallenge Q 64 (Duplex.oracle _ _ tr' 40) = _ ∧ sampleChallenge Q 64 (Duplex.oracle _ _ (tr' ++ [LaneFinalFork.request]) 40) = _
  rw [firstRead 40,lastRead 40,decode,decode]
  simp only [out,input_eq,pre,and_self]

theorem compatible_sigma (a : Application) (seed : List UInt8) (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (site : (inspect (rawInput a seed r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput a seed r.1 p = rawInput a seed t.1 q) :
    CheckpointRingFork.addr a seed .sigma r.1 = CheckpointRingFork.addr a seed .sigma t.1 := by
  obtain ⟨_,ok⟩ := (verified_row a seed p A r).mp one
  obtain ⟨_,ok'⟩ := (verified_row a seed q A t).mp two
  exact sigma_address a seed r.1 t.1 (matching_claims a seed r.1 t.1
    (accepted_index a seed r.1 ok) (accepted_index a seed t.1 ok')
    (compatible_blocks a seed A p q r t s one two cleanP cleanQ site agree same))

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressPrefixes
  CheckpointFinalBlock CheckpointPermutation CheckpointBlockChronology CheckpointBlockExposure CheckpointBlockMatch
  CheckpointRoundCausal CheckpointBlockLeaf OracleSpec OracleComp RoK.SelectedCheckpoint

variable (a : Application) (seed : List UInt8) (f : File a seed)
theorem round_in_claims (i : Fin 25) : CheckpointRound.addr a seed f i <+: absorbedOps a seed f := by
  have all : f.proof.roundBytes.take ((24 : Fin 25).val+1) = f.proof.roundBytes :=
    List.take_of_length_le (by simp [StackProof.roundBytes])
  have take : f.proof.roundBytes.take (i.val+1) <+: f.proof.roundBytes := List.take_prefix ..
  have ext := (take.map roundOps).flatten
  have inc : CheckpointRound.addr a seed f i <+: CheckpointRound.addr a seed f 24 := by
    obtain ⟨tail,ht⟩ := ext
    exact ⟨tail,by simp only [CheckpointRound.addr,CheckpointRound.extend,all,List.append_assoc,ht]⟩
  exact inc.trans ((List.prefix_append _ _).trans (List.prefix_append _ _))

theorem beta_in_claims : CheckpointInitialFork.addr a seed .beta f <+: absorbedOps a seed f := by
  have h : CheckpointInitialFork.addr a seed .beta f <+: HistoryReplayGammaLimit.address a seed f := by
    rw [← CheckpointInitialFork.gamma]
    exact ⟨[CheckpointInitialFork.Point.gamma.request],by simp only [CheckpointInitialFork.addr,CheckpointInitialFork.Point.ops,List.append_assoc]; rfl⟩
  exact (h.trans (List.prefix_append _ _)).trans (round_in_claims a seed f 24)

theorem fields_of_prefix (g : File a seed) (p q : Equiv.Perm Block)
    (key : CheckpointRingFork.addr a seed .sigma f = CheckpointRingFork.addr a seed .sigma g)
    (logged : ∀ e ∈ (program a seed f).trace p, q e.1 = e.2) :
    let c := ch a seed (leafOracle a seed p) f
    let d := ch a seed (leafOracle a seed q) g
    c.βlo = d.βlo ∧ c.ρ = d.ρ ∧ c.lam = d.lam := by
  intro c d
  let H := leafOracle a seed p
  let G := leafOracle a seed q
  have earlier (tr : Transcript) (n : ℕ) (incl : tr <+: absorbedOps a seed f) : H tr n = G tr n :=
    (CheckpointBlockPrior.earlier_reply (tag a seed) tr (absorbedOps a seed f) incl p q logged n).symm
  obtain ⟨value,_,_⟩ := CheckpointRingCausal.compatible a seed .sigma f g key
  obtain ⟨roundKey,_,_⟩ := CheckpointValueAddress.compatible a seed f g value
  obtain ⟨gamma,ms⟩ := CheckpointRound.compatible a seed f g 24 roundKey
  have full (z : File a seed) : z.proof.roundBytes.take ((24 : Fin 25).val+1) = z.proof.roundBytes :=
    List.take_of_length_le (by simp [StackProof.roundBytes])
  rw [full,full] at ms
  have shared (i : Fin 25) : CheckpointRound.addr a seed f i = CheckpointRound.addr a seed g i := by
    simp only [CheckpointRound.addr,gamma,ms]
  have beta : CheckpointInitialFork.addr a seed .beta f = CheckpointInitialFork.addr a seed .beta g := by
    rw [← CheckpointInitialFork.gamma,← CheckpointInitialFork.gamma] at gamma
    simpa only [CheckpointInitialFork.addr,List.append_left_inj] using gamma
  refine ⟨?_,?_,?_⟩
  · change CheckpointInitialFork.draw a seed .beta H f = CheckpointInitialFork.draw a seed .beta G g
    rw [CheckpointInitialFork.challenge,CheckpointInitialFork.challenge,← beta,earlier _ _ (beta_in_claims a seed f)]
  · funext i
    change (laneChallenges _ _ _).ρ i = (laneChallenges _ _ _).ρ i
    rw [CheckpointRound.verifier_challenge,CheckpointRound.verifier_challenge,← shared i]
    exact congrArg _ (earlier _ 16 (round_in_claims a seed f i))
  · change (ch a seed H f).lam = (ch a seed G g).lam
    rw [CheckpointValueAddress.challenge,CheckpointValueAddress.challenge,← value,earlier _ _ (List.prefix_append _ _)]

theorem physical_prior (A : OracleComp Mixed (Option (Submission a seed)))
    (p q : Equiv.Perm Block) (r t : Submission a seed) (s : Site Block (Option (Submission a seed)))
    (one : evalWithAnswerFn (answers p) (simulateQ (lower a seed) (verified a seed A)) = some r)
    (two : evalWithAnswerFn (answers q) (simulateQ (lower a seed) (verified a seed A)) = some t)
    (cleanP : Clean a seed (guardedRun a seed A) p) (cleanQ : Clean a seed (guardedRun a seed A) q)
    (site : (inspect (rawInput a seed r.1 p) (forward (guardedRun a seed A)) []).run (RoK.PermQuery.answer p) = .found s)
    (agree : RoK.Agrees q s.before) (same : rawInput a seed r.1 p = rawInput a seed t.1 q) :
    let c := ch a seed (leafOracle a seed p) r.1
    let d := ch a seed (leafOracle a seed q) t.1
    c.βlo = d.βlo ∧ c.ρ = d.ρ ∧ c.lam = d.lam := by
  obtain ⟨got,ok⟩ := (verified_row a seed p A r).1 one
  obtain ⟨s',hit,_,_,logged,_,_⟩ := CheckpointSigmaBlock.accepted_history a seed p A r got ok cleanP
  have eq : s' = s := Result.found.inj (hit.symm.trans site)
  subst s'
  exact fields_of_prefix a seed r.1 t.1 p q (compatible_sigma a seed A p q r t s one two cleanP cleanQ site agree same)
    (fun e he => agree e (logged e he))

end ProtogaLattice.Exec.IVC.CheckpointSigmaBlock
