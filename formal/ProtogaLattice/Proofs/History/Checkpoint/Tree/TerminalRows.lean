import ProtogaLattice.Proofs.History.Checkpoint.Tree.Prefix

/-! # All three final submissions on every sum-check branch -/

namespace ProtogaLattice.Exec.IVC.CheckpointTerminalRows
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision HistoryAddressResume HistoryByteSubmission HistoryJointOracle
  CheckpointSupport CheckpointRoundCausal CheckpointFinalEntry OracleComp

variable (a : Application) (seed : List UInt8)

theorem challenges (H : Oracle) (f : File a seed) (x : Words) :
    ch a seed (CheckpointFinalFork.replace H (HistoryAdaptiveFork.checkpoint a seed f) x) f =
      {ch a seed H f with c := decode x} := by
  let X := (a.lane seed).xof
  let Y := LaneReplyFork.withOracle X H
  let st := fileStatement a seed f
  let addr := HistoryAdaptiveFork.checkpoint a seed f
  let G := CheckpointFinalFork.replace H addr x
  let bytes := CheckpointFinalFork.bytes x
  have len : bytes.length = 40 := by simp [bytes,CheckpointFinalFork.bytes,Circuit.length_bytesOfElems]
  let w : Fin 40 → UInt8 := fun i => bytes[i.val]'(len.symm ▸ i.isLt)
  have pack : List.ofFn w = bytes := by
    apply List.ext_getElem
    · exact (List.length_ofFn.trans len.symm)
    · intro i hi hj
      rw [List.getElem_ofFn]
  let F := LaneFinalFork.fork Y (LaneFinalFork.before Y st f.proof) w
  have atAddr : LaneFinalFork.before Y st f.proof ++ [LaneFinalFork.request] = addr := by
    change _ = LaneFinalFork.before X st f.proof ++ _
    rw [CheckpointObserved.final_ops,CheckpointObserved.final_ops]
    rfl
  let A := HistoryChallengeSchedule.run X st f.proof
  have equal : evalWithAnswerFn (answer G) A = evalWithAnswerFn (answer F.toFS.oracle) A := by
    apply evalWithAnswerFn_eq_of_forall_mem_runLog
    intro e mem
    have obs : e.1 ∈ HistoryFileSchedule.reads a seed f := by
      change _ ∈ HistoryChallengeSchedule.chart X st f.proof
      rw [HistoryChallengeSchedule.chart,← HistoryChallengeSchedule.run_addresses X st f.proof G (fun _ _ => [])]
      exact List.mem_map.mpr ⟨e,mem,rfl⟩
    change G e.1.1 e.1.2 = F.toFS.oracle e.1.1 e.1.2
    simp only [F,LaneFinalFork.fork_oracle,LaneFinalFork.program,LaneReplyFork.program,Y,LaneReplyFork.withOracle_reads,
      show LaneFinalFork.before (LaneReplyFork.withOracle X H) st f.proof ++ [LaneFinalFork.request] = addr from atAddr,
      G,CheckpointFinalFork.replace,CheckpointEntryRetry.replaceEntry]
    by_cases hit : e.1.1 = addr
    · have member : (addr,40) ∈ HistoryFileSchedule.reads a seed f := List.mem_of_getElem? (CheckpointFinalFork.request a seed f)
      have eq := List.inj_on_of_nodup_map (HistoryFileSchedule.schedule a seed f).1 obs member hit
      have width : e.1.2 = 40 := congrArg Prod.snd eq
      simp only [hit,width,ite_true,pack,List.take_append_of_le_length (le_of_eq len.symm)]
      rfl
    · simp [hit]
  have orig := HistoryChallengeSchedule.run_eq (LaneReplyFork.withOracle X G) st f.proof
  rw [LaneReplyFork.withOracle_reads] at orig
  have replay := HistoryChallengeSchedule.run_eq F st f.proof
  have target := LaneFinalFork.challenges Y st f.proof w
  rw [pack,show sampleChallenge Params.v1Modulus 64 bytes = decode x from sampleChallenge_elems (by decide) x] at target
  exact orig.symm.trans (equal.trans (replay.trans target))

attribute [local instance] Circuit.fact_nonSquare_v1

attribute [local irreducible] ch
theorem pair (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n) (r s : Submission a seed) (x : Words)
    (hit : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some (r,x,s)) :
    let G := CheckpointFinalFork.replace H (HistoryAdaptiveFork.checkpoint a seed r.1) x
    (r.1.running ≠ s.1.running ∧ (a.lane seed).xof.digest r.1.running = (a.lane seed).xof.digest s.1.running) ∨
      (r.1.running = s.1.running ∧ r.1.proof = s.1.proof ∧ ch a seed G s.1 = {ch a seed H r.1 with c := decode x} ∧
       polynomial a seed G s.1 = polynomial a seed H r.1) := by
  intro G
  obtain ⟨hr,hs,atRequest,_⟩ := CheckpointFinalFork.row_evidence a seed id A H n xs r s x hit
  obtain ⟨idx,fresh,digest⟩ := HistoryCheckpointBytes.same_inputs a seed r.1 atRequest.symm
    (CheckpointTreeRows.depth a seed H r hr) (CheckpointTreeRows.depth a seed G s hs)
  by_cases run : r.1.running = s.1.running
  · have proof := HistoryCheckpointBytes.same_proof a seed r.1 s.1 atRequest.symm
    have st : fileStatement a seed r.1 = fileStatement a seed s.1 := by simp only [fileStatement,idx,fresh,run,id_eq]
    have same : ch a seed G s.1 = ch a seed G r.1 := by simp only [ch,st,proof]
    have challenge := same.trans (challenges a seed H r.1 x)
    exact Or.inr ⟨run,proof,challenge,by simp only [polynomial,challenge,run,proof]; unfold laneRoundPolys; rfl⟩
  · exact Or.inl ⟨run,digest⟩

open CheckpointTreePrefix (Branch)
open CheckpointRoundTree (Schedule Tree)
open CheckpointDistinct (Three)
open CheckpointFoldTree (Certified first)
open CheckpointTreeRows (rootFile)

noncomputable def terminal (H : Oracle) : (ss : Schedule) → Tree (Three (Submission a seed)) ss → Branch ss →
    Oracle × Three (Submission a seed)
  | [],p,_ => (H,p)
  | s::ss,(l,y,r),(right,b) =>
    if right then terminal (CheckpointReportFork.replace H (CheckpointRound.addr a seed (rootFile a seed ss l) s.1) y) ss r b
    else terminal H ss l b

theorem located (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle) (ss : Schedule)
    (tr : Tree (Three (Submission a seed)) ss) (b : Branch ss) (cert : Certified a seed id A H n xs ys ss tr) :
    let (G,p) := terminal a seed H ss tr b
    (G,(first p).1) = CheckpointTreePrefix.leaf a seed H ss tr b ∧ Certified a seed id A G n xs ys [] p := by
  induction ss generalizing H with
  | nil => exact ⟨rfl,cert⟩
  | cons s ss ih =>
    obtain ⟨l,y,r⟩ := tr
    obtain ⟨side,b⟩ := b
    cases side
    · exact ih H l b cert.1
    · exact ih _ r b cert.2.1

inductive Choice | original | firstRetry | secondRetry

noncomputable def row (H : Oracle) (p : Three (Submission a seed)) : Choice → Oracle × File a seed
  | .original => (H,(first p).1)
  | .firstRetry => (CheckpointFinalFork.replace H (HistoryAdaptiveFork.checkpoint a seed (first p).1) p.1.2.1,p.1.2.2.1)
  | .secondRetry => (CheckpointFinalFork.replace H (HistoryAdaptiveFork.checkpoint a seed (first p).1) p.2.1,p.2.2.1)

def DigestCollision (f g : File a seed) := f.running ≠ g.running ∧
  (a.lane seed).xof.digest f.running = (a.lane seed).xof.digest g.running

theorem pair_prefix (H : Oracle) (A : Submitter a seed) (n : ℕ) (xs : Retry.Tape Words n) (r s : Submission a seed) (x : Words)
    (hit : (evalWithAnswerFn (answer H) (CheckpointFinalFork.fork a seed id A n xs)).1 = some (r,x,s)) :
    let G := CheckpointFinalFork.replace H (HistoryAdaptiveFork.checkpoint a seed r.1) x
    DigestCollision a seed r.1 s.1 ∨ ((ch a seed H r.1).ρ = (ch a seed G s.1).ρ ∧
      polynomial a seed H r.1 = polynomial a seed G s.1) := by
  intro G
  rcases pair a seed H A n xs r s x hit with col | ⟨_,_,same,poly⟩
  · exact Or.inl col
  · exact Or.inr ⟨by rw [same],poly.symm⟩

theorem row_prefix (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle)
    (p : Three (Submission a seed)) (c : Choice) (cert : Certified a seed id A H n xs ys [] p) :
    let f := (first p).1
    let z := row a seed H p c
    DigestCollision a seed f z.2 ∨ ((ch a seed H f).ρ = (ch a seed z.1 z.2).ρ ∧
      polynomial a seed H f = polynomial a seed z.1 z.2) := by
  rcases p with ⟨⟨r,x,s⟩,y,u⟩
  obtain ⟨p,q,_⟩ := CheckpointDistinct.returned_pairs a seed id A H n xs ys r s u x y cert
  cases c with
  | original => exact Or.inr ⟨rfl,rfl⟩
  | firstRetry =>
    exact pair_prefix a seed H A n xs r s x p
  | secondRetry =>
    exact pair_prefix a seed H A n ys r u y q

theorem all_messages (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle) (ss : Schedule)
    (cs : CheckpointRoundTree.Coins ss) (tr : Tree (Three (Submission a seed)) ss)
    (ordered : ss.Pairwise (fun x y => x.1 < y.1))
    (hit : evalWithAnswerFn (answer H) (CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr) :
    let atBranch := terminal a seed H ss tr
    (CheckpointTreePrefix.Collision a seed ss tr ∨ ∃ b c, let (K,p) := atBranch b
      DigestCollision a seed (first p).1 (row a seed K p c).2) ∨
      ∃ msg : (i : Fin 25) → (Fin i.val → CheckpointGamma.E) → Polynomial CheckpointGamma.E,
        ∀ (b : Branch ss) (c : Choice) (i : Fin 25), let (K,p) := atBranch b
          let z := row a seed K p c
          msg i (Fin.take i i.isLt.le (ch a seed z.1 z.2).ρ) = polynomial a seed z.1 z.2 i := by
  intro atBranch
  rcases CheckpointTreePrefix.messages a seed A n xs ys H ss cs tr ordered hit with collision | ⟨msg,matchRoot⟩
  · exact Or.inl (Or.inl collision)
  by_cases col : ∃ b c, DigestCollision a seed (first (atBranch b).2).1 (row a seed (atBranch b).1 (atBranch b).2 c).2
  · exact Or.inl (Or.inr col)
  refine Or.inr ⟨msg,fun b c i => ?_⟩
  obtain ⟨root,localCert⟩ := located a seed A n xs ys H ss tr b (CheckpointFoldTree.certified a seed id A H n xs ys ss cs tr hit)
  have eq := (row_prefix a seed A n xs ys (atBranch b).1 (atBranch b).2 c localCert).resolve_left (fun h => col ⟨b,c,h⟩)
  have orig := matchRoot b i
  rw [← root] at orig
  exact (congrArg (fun v => msg i (Fin.take i i.isLt.le v)) eq.1.symm).trans (orig.trans (congrFun eq.2 i))

end ProtogaLattice.Exec.IVC.CheckpointTerminalRows
