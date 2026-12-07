import ProtogaLattice.Proofs.History.Checkpoint.Block.Work
import ProtogaLattice.Proofs.History.Checkpoint.Block.Prior

/-! # Primitive-call budgets for the checked file transcript and guard -/

namespace ProtogaLattice.Exec.IVC.CheckpointVerifierBudget
open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision
  CheckpointPermutation CheckpointBlockWork CheckpointBlockExposure HistoryAddressResume
  HistoryAddressPrefixes OracleSpec OracleComp
local notation "Q" => Params.v1Modulus

theorem appendBudget {α β : Type} {P : OracleComp Mixed α} {K : α → OracleComp Mixed β} {m n : ℕ}
    (left : MixedBound P m) (right : ∀ v, MixedBound (K v) n) :
    MixedBound (P >>= K) (m+n) := by
  apply isQueryBound_bind (· + ·) _ _ left right
  · intro t x y b h
    exact ⟨by omega,by omega⟩
  · intro t x y b h
    exact ⟨by omega,by omega⟩

theorem monoBudget {α : Type} (P : OracleComp Mixed α) {m n : ℕ}
    (budget : MixedBound P m) (le : m ≤ n) : MixedBound P n := by
  induction P using OracleComp.inductionOn generalizing m n with
  | pure v => exact isQueryBound_pure ..
  | query_bind t next ih =>
    obtain ⟨cost,more⟩ := (isQueryBound_query_bind_iff ..).mp budget
    apply (isQueryBound_query_bind_iff ..).mpr
    exact ⟨cost.trans le,fun u => ih u (more u) (Nat.sub_le_sub_right le _)⟩

theorem mapBudget {α β : Type} (P : OracleComp Mixed α) (f : α → β) (n : ℕ) :
    MixedBound (f <$> P) n ↔ MixedBound P n := isQueryBound_map_iff ..

abbrev Request := HistoryAddressResume.Spec.Domain
def listCost (qs : List Request) := (qs.map fun q => callBound (.inl q)).sum

theorem staticBudget {α : Type} (P : OracleComp HistoryAddressResume.Spec α)
    (qs : List Request) (unique : qs.Nodup)
    (fixed : ∀ H : Request → List UInt8, (runLog (answers H) P).map (fun e => e.1) = qs) :
    MixedBound (simulateQ byteCalls P) (listCost qs) := by
  classical
  induction P using OracleComp.inductionOn generalizing qs with
  | pure v =>
    rw [simulateQ_pure]
    exact isQueryBound_pure ..
  | query_bind t next ih =>
    have first := fixed (fun _ => [])
    rw [runLog_query_bind,List.map_cons] at first
    subst qs
    let tail := (runLog (answers (fun _ => [])) (next [])).map fun e => e.1
    have disjoint : t ∉ tail := (List.nodup_cons.mp unique).1
    have same (u : List UInt8) (H : Request → List UInt8) :
        (runLog (answers H) (next u)).map (fun e => e.1) = tail := by
      let G := fun q => if q=t then u else H q
      have log := fixed G
      rw [runLog_query_bind,List.map_cons,List.cons.injEq] at log
      change _ ∧ (runLog (answers G) (next (G t))).map (fun e => e.1) = tail at log
      have ht : G t = u := ite_eq_left rfl
      rw [ht] at log
      have eq : runLog (answers G) (next u) = runLog (answers H) (next u) := by
        apply runLog_eq_of_forall_mem_runLog
        intro e he
        have out : e.1 ∈ tail := log.2 ▸ List.mem_map_of_mem he
        have ne : e.1 ≠ t := fun claimed => disjoint (claimed ▸ out)
        exact ite_eq_right ne
      exact (congrArg (List.map fun e => e.1) eq).symm.trans log.2
    rw [simulateQ_bind,simulateQ_spec_query]
    change MixedBound (liftM (Mixed.query (.inl t)) >>= fun u => simulateQ byteCalls (next u))
      (callBound (.inl t) + listCost tail)
    apply (isQueryBound_query_bind_iff ..).mpr
    refine ⟨Nat.le_add_right _ _,fun u => ?_⟩
    rw [Nat.add_sub_cancel_left]
    exact ih u tail (List.nodup_cons.mp unique).2 (same u)

variable (a : Application) (seed : List UInt8)

theorem check_exact (row : Submission a seed) :
    MixedBound (simulateQ byteCalls (HistoryJointOracle.check a seed row))
      (listCost (HistoryFileSchedule.reads a seed row.1)) := by
  unfold HistoryJointOracle.check
  rw [simulateQ_map,mapBudget]
  apply staticBudget
  · exact List.Nodup.of_map Prod.fst (HistoryFileSchedule.schedule a seed row.1).1
  · intro H
    exact HistoryChallengeSchedule.run_addresses (a.lane seed).xof (fileStatement a seed row.1) row.1.proof
      (fun tr n => H (tr,n)) (fun _ _ => [])

theorem direct_lift_budget {α : Type} (P : RoK.OracleComp Block Block α) (n : ℕ)
    (bound : P.QueryBound n) : MixedBound (simulateQ direct (lift P)) n := by
  induction bound with
  | pure v n => exact isQueryBound_pure ..
  | @query t next n more ih =>
    rw [lift,simulateQ_bind,simulateQ_spec_query]
    apply (isQueryBound_query_bind_iff ..).mpr
    change 1 ≤ n+1 ∧ ∀ u, MixedBound _ (n+1-1)
    exact ⟨by omega,fun u => ih u⟩

theorem read_direct_budget (q : Request) :
    MixedBound (simulateQ direct (read a seed q)) (callBound (.inl q)) := by
  unfold CheckpointPermutation.read
  rw [simulateQ_map,mapBudget]
  exact direct_lift_budget _ _ (RoK.Duplex.queryBound_run _ _)


def spongeWords {F : Type} : RoK.SpongeOp F → ℕ
  | .absorb xs => xs.length
  | .squeeze n => n

def opWords (o : Op) := spongeWords (Duplex.opOf (q := Q) o)

def words (tr : Transcript) := (tr.map opWords).sum

theorem words_append (l r : Transcript) : words (l ++ r) = words l + words r := by
  simp only [words,List.map_append,List.sum_append]

theorem absorb_words (label : String) (bytes : List UInt8) :
    opWords (absorb label bytes) = (bytes.length+7)/8 := by
  simp only [opWords,absorb,Duplex.opOf,spongeWords,Duplex.elemsOfBytes,List.length_map,List.length_range]

theorem absorb_calls_le {r : ℕ} (i : Fin (r+1)) (n : ℕ) :
    (RoK.Duplex.absorbCalls i n).2 ≤ n := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [RoK.Duplex.absorbCalls]
    split
    · simpa using Nat.succ_le_succ (ih (RoK.Duplex.succPos 0))
    · exact (ih _).trans (Nat.le_succ n)

theorem squeeze_calls_le {r : ℕ} (i : Fin (r+1) × Fin (r+1)) (n : ℕ) :
    (RoK.Duplex.squeezeCalls i n).2 ≤ n := by
  induction n generalizing i with
  | zero => rfl
  | succ n ih =>
    rw [RoK.Duplex.squeezeCalls]
    split
    · simpa using Nat.succ_le_succ (ih (0,RoK.Duplex.succPos 0))
    · exact (ih _).trans (Nat.le_succ n)

theorem callsFrom_le {F : Type} {r : ℕ} (i : Fin (r+1) × Fin (r+1)) (ops : List (RoK.SpongeOp F)) :
    RoK.Duplex.callsFrom i ops ≤ (ops.map spongeWords).sum := by
  induction ops generalizing i with
  | nil => rfl
  | cons o os ih =>
    refine Nat.add_le_add ?_ (ih _)
    cases o with
    | absorb xs => exact absorb_calls_le i.1 xs.length
    | squeeze n => exact squeeze_calls_le i n

theorem callBound_words (tr : Transcript) (n : ℕ) : callBound (.inl (tr,n)) ≤ words tr := by
  exact (callsFrom_le (0, Fin.last Duplex.rate) (tr.map (Duplex.opOf (q := Q)))).trans_eq
    (congrArg List.sum List.map_map)

theorem prefix_words {tr full : Transcript} (mem : tr <+: full) : words tr ≤ words full := by
  obtain ⟨tail,rfl⟩ := mem
  rw [words_append]
  omega

def rowCost (a : Application) (seed : List UInt8) := 1981 + 2 * (a.lane seed).dk.cs.w

theorem statement_words (f : File a seed) :
    words (laneStatementTranscript (a.lane seed).xof.digest (fileStatement a seed f)) ≤
      1097 + 2 * (a.lane seed).dk.cs.w := by
  let X := a.lane seed
  have pp : (fileStatement a seed f).pp.length = 32 := by
    simp only [fileStatement,Circuit.length_bytesOfElems,List.length_ofFn]
  have digest : (X.xof.digest f.running).length = 32 := by
    change (Duplex.bytesOfElems (Duplex.hash (q := Q) _ _ _ 4)).length = 32
    rw [Circuit.length_bytesOfElems,length_hash]
  have state : (encodeFn (fun u : Fin Q => wordBytes 8 u.val) (X.dk.cs.w + X.dk.cs.w) f.fresh.2).length =
      8 * (X.dk.cs.w + X.dk.cs.w) := by
    rw [Circuit.encodeFn_wordBytes,Circuit.length_bytesOfElems,List.length_ofFn]
  unfold laneStatementTranscript laneStatementAbsorbs
  change words (([("pgl/pp",(fileStatement a seed f).pp),("pgl/index",wordBytes 8 f.folds),
    ("acc/digest",X.xof.digest f.running),("fresh/cm",RqC.encodeVec f.fresh.1)] ++
    (if X.dk.cs.w = 0 then [] else [("pgl/state",encodeFn (fun u : Fin Q => wordBytes 8 u.val)
      (X.dk.cs.w + X.dk.cs.w) f.fresh.2)])).foldl (fun tr p => tr.absorb p.1 p.2) []) ≤ _
  have append (tr : Transcript) (label : String) (bytes : List UInt8) :
      tr.absorb label bytes = tr ++ [absorb label bytes] := rfl
  have single (label : String) (bytes : List UInt8) :
      words [absorb label bytes] = (bytes.length+7)/8 := by
    change opWords (absorb label bytes) + 0 = _
    rw [Nat.add_zero,absorb_words]
  split
  all_goals
    simp only [List.append_nil,List.foldl_append,List.foldl_cons,List.foldl_nil,append,List.nil_append,
      words_append,single,pp,length_wordBytes,digest,RqC.length_encodeVec,state]
    change _ ≤ 1097 + 2 * X.dk.cs.w
    omega

theorem round_words (msgs : List (List UInt8)) (sizes : ∀ m ∈ msgs, m.length = 128) :
    words (msgs.map roundOps).flatten = 18 * msgs.length := by
  induction msgs with
  | nil => rfl
  | cons m ms ih =>
    have len := sizes m (by simp)
    have block : words (roundOps m) = 18 := by
      change opWords (absorb "sum/round" m) + 2 = _
      rw [absorb_words,len]
    simp only [List.map_cons,List.flatten_cons,words_append,ih (fun r h => sizes r (by simp [h])),
      block,List.length_cons]
    omega

theorem proof_words (f : File a seed) :
    words (blocks (ℓ₂ := 3) f.proof).flatten = 884 := by
  have sizes : ∀ m ∈ f.proof.roundBytes, m.length = 128 := by
    intro m mem
    change m ∈ (List.ofFn fun i : Fin 6 => encodeRound (f.proof.lo i)) ++
      (List.ofFn fun i : Fin 19 => encodeRound (f.proof.hi i)) at mem
    simp only [List.mem_append,List.mem_ofFn] at mem
    rcases mem with ⟨i,rfl⟩ | ⟨i,rfl⟩ <;> exact length_encodeRound _
  have cnt : f.proof.roundBytes.length = 25 := by simp [StackProof.roundBytes]
  have pre : words [squeeze "sum/alpha" kindE 25,squeeze "sum/beta" kindE 6,squeeze "sum/gamma" kindE 1] = 64 := rfl
  have val : opWords (absorb "sum/values" f.proof.valueBytes) = 24 := by
    rw [absorb_words,StackProof.valueBytes,List.length_append,length_encodeRound,length_encodeRound]
  have claim : opWords (absorb "sum/claims" f.proof.claimBytes) = 256 := by
    rw [absorb_words,StackProof.claimBytes,List.length_append,RqC.length_encodeVec,RqC.length_encodeVec]
  have fold : opWords (absorb "fold/F" (RqC.encodeVec f.proof.F)) = 64 := by
    rw [absorb_words,RqC.length_encodeVec]
  have endWords : words [absorb "sum/values" f.proof.valueBytes,squeeze "sum/lambda" kindE 3,
      absorb "sum/claims" f.proof.claimBytes,squeeze "fold/sigma" kindC 1,squeeze "fold/delta" kindC 1,
      absorb "fold/F" (RqC.encodeVec f.proof.F),squeeze "fold/alpha" kindC 1,squeeze "fold/c" kindC 1] = 370 := by
    change opWords (absorb "sum/values" f.proof.valueBytes) + (6 +
      (opWords (absorb "sum/claims" f.proof.claimBytes) + (5 + (5 +
      (opWords (absorb "fold/F" (RqC.encodeVec f.proof.F)) + (5 + (5 + 0))))))) = _
    rw [val,claim,fold]
  unfold blocks
  rw [List.flatten_append,words_append,List.flatten_append,words_append,round_words _ sizes,cnt]
  simp only [List.flatten_cons,List.flatten_nil,List.cons_append,List.nil_append,pre,endWords]

theorem checkpoint_words (f : File a seed) :
    words (HistoryAdaptiveFork.checkpoint a seed f) ≤ rowCost a seed := by
  rw [HistoryAdaptiveFork.checkpoint,CheckpointObserved.final_ops,words_append,proof_words,rowCost]
  have bound := statement_words a seed f
  omega

theorem verified_file_budget (row : Submission a seed) :
    MixedBound (simulateQ byteCalls (HistoryJointOracle.check a seed row)) (33 * rowCost a seed) := by
  apply monoBudget _ (check_exact a seed row)
  unfold listCost
  have all : ∀ q ∈ (HistoryFileSchedule.reads a seed row.1).map (fun q => callBound (.inl q)),
      q ≤ rowCost a seed := by
    intro q h
    obtain ⟨entry,mem,rfl⟩ := List.mem_map.mp h
    exact (callBound_words entry.1 entry.2).trans
      ((prefix_words (CheckpointBlockPrior.scheduled_prefix a seed row.1 entry.1 entry.2 mem)).trans
        (checkpoint_words a seed row.1))
  have sum_bound (xs : List ℕ) (all : ∀ q ∈ xs, q ≤ rowCost a seed) :
      xs.sum ≤ xs.length * rowCost a seed := by
    induction xs with
    | nil => simp
    | cons q qs ih =>
      have first := all q (by simp)
      have rest := ih (fun r h => all r (by simp [h]))
      simp only [List.sum_cons,List.length_cons,Nat.add_mul,one_mul]
      omega
  simpa only [List.length_map,(HistoryFileSchedule.schedule a seed row.1).2.1] using sum_bound _ all


theorem verified_budget (P : OracleComp Mixed (Option (Submission a seed))) (S : ℕ) (bound : MixedBound P S) :
    MixedBound (CheckpointBlockExposure.verified a seed P) (S + 33 * rowCost a seed) := by
  unfold CheckpointBlockExposure.verified
  apply appendBudget bound
  intro out
  cases out with
  | none => exact isQueryBound_pure ..
  | some row =>
    exact appendBudget (verified_file_budget a seed row) (n := 0) (fun b => by cases b <;> exact isQueryBound_pure ..)

attribute [local irreducible] CheckpointPermutation.read callBound in

theorem guard_budget (P : OracleComp Mixed (Option (Submission a seed))) (S : ℕ) (bound : MixedBound P S) :
    MixedBound (CheckpointPermutation.guard a seed P) (S + 2 * rowCost a seed) := by
  unfold CheckpointPermutation.guard
  apply appendBudget bound
  intro out
  cases out with
  | none => exact isQueryBound_pure ..
  | some row =>
    let q := (HistoryAdaptiveFork.checkpoint a seed row.1,40)
    have cost : callBound (.inl q) ≤ rowCost a seed :=
      (callBound_words q.1 q.2).trans (checkpoint_words a seed row.1)
    change MixedBound (liftM (Mixed.query (.inl q)) >>= fun seen =>
      simulateQ direct (read a seed q) >>= fun recomputed =>
        pure (if seen = recomputed then some row else none)) (2 * rowCost a seed)
    apply (isQueryBound_query_bind_iff ..).mpr
    refine ⟨cost.trans (by omega),fun seen => ?_⟩
    let finish (recomputed : List UInt8) : Option (Submission a seed) :=
      if seen = recomputed then some row else none
    let program := simulateQ direct (read a seed q)
    have mapped : MixedBound (finish <$> program) (callBound (.inl q)) :=
      (mapBudget program finish (callBound (.inl q))).mpr (read_direct_budget a seed q)
    have after : MixedBound (program >>= fun recomputed => pure (finish recomputed)) (callBound (.inl q)) :=
      (bind_pure_comp finish program).symm ▸ mapped
    exact monoBudget _ after (Nat.le_sub_of_add_le (by simpa only [Nat.two_mul] using Nat.add_le_add cost cost))

theorem guarded_verified_budget (P : OracleComp Mixed (Option (Submission a seed))) (S : ℕ) (bound : MixedBound P S) :
    MixedBound (CheckpointPermutation.guard a seed (CheckpointBlockExposure.verified a seed P)) (S + 35 * rowCost a seed) := by
  have h := guard_budget a seed _ _ (verified_budget a seed P S bound)
  rwa [show S + 33 * rowCost a seed + 2 * rowCost a seed = S + 35 * rowCost a seed by omega] at h

end ProtogaLattice.Exec.IVC.CheckpointVerifierBudget
