import ProtogaLattice.Proofs.History.Checkpoint.Tree.TerminalRows

/-! # One interactive prover for the full transcripts recorded in an ordered fork tree -/

namespace ProtogaLattice.Exec.IVC.CheckpointTreeStrategy

open AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile HistoryFoldCollision CheckpointSupport HistoryByteSubmission HistoryAddressResume
  HistoryJointOracle OracleComp CheckpointRoundCausal CheckpointTerminalRows
open CheckpointTreePrefix (Branch leaf Collision)
open CheckpointRoundTree (Schedule Tree Coins)
open CheckpointFoldTree (Certified first)
open CheckpointTreeRows (rootFile)
open CheckpointDistinct (Three)
open CheckpointFinalEntry (Words)

variable (a : Application) (seed : List UInt8)

theorem separate (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle) (ss : Schedule)
    (tr : Tree (Three (Submission a seed)) ss) (b c : Branch ss)
    (ord : ss.Pairwise (fun i j => i.1 < j.1)) (cert : Certified a seed id A H n xs ys ss tr) :
    let l := leaf a seed H ss tr b
    let r := leaf a seed H ss tr c
    Collision a seed ss tr ∨ ((ch a seed l.1 l.2).ρ = (ch a seed r.1 r.2).ρ → b = c) := by
  induction ss generalizing H with
  | nil => exact Or.inr fun _ => by cases b; cases c; rfl
  | cons s ss ih =>
    rcases tr with ⟨l,y,r⟩
    rcases b with ⟨b,bs⟩
    rcases c with ⟨c,cs⟩
    obtain ⟨later,order⟩ := List.pairwise_cons.mp ord
    obtain ⟨lc,rc,compat⟩ := cert
    let f := rootFile a seed ss l
    let g := rootFile a seed ss r
    let G := CheckpointReportFork.replace H (CheckpointRound.addr a seed f s.1) y
    have apart (bs cs : Branch ss) :
        Collision a seed (s::ss) (l,y,r) ∨ (ch a seed (leaf a seed H ss l bs).1 (leaf a seed H ss l bs).2).ρ ≠
          (ch a seed (leaf a seed G ss r cs).1 (leaf a seed G ss r cs).2).ρ := by
      exact (CheckpointTreePrefix.across a seed A n xs ys H s ss l r y bs cs later ⟨lc,rc,compat⟩).imp_right
        fun h eq => h.2.2.2.2.2.2 (congrFun eq s.1)
    cases b <;> cases c
    · exact (ih H l bs cs order lc).imp (CheckpointTreePrefix.left_collision a seed s ss l r y)
        fun h eq => congrArg (false,·) (h eq)
    · exact (apart bs cs).imp_right fun ne eq => (ne eq).elim
    · exact (apart cs bs).imp_right fun ne eq => (ne eq.symm).elim
    · rcases ih G r bs cs order rc with collision | h
      · have cap := (CheckpointTreeRows.readback a seed H A n xs ys ss l lc).2.1
        have cap' := (CheckpointTreeRows.readback a seed G A n xs ys ss r rc).2.1
        have eq := (CheckpointRound.compatible a seed g f s.1 compat.1).1
        have dg := (CheckpointGammaFork.same_inputs a seed f g eq.symm cap cap').2.2
        exact Or.inl (CheckpointTreePrefix.right_collision a seed s ss l r y dg collision)
      · exact Or.inr fun eq => congrArg (true,·) (h eq)

attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] ch polynomial CheckpointFinalEntry.decode

noncomputable def value (H : Oracle) (p : Three (Submission a seed)) : Choice → RqC Params.v1Modulus 64
  | .original => sampleChallenge Params.v1Modulus 64 (H (HistoryAdaptiveFork.checkpoint a seed (first p).1) 40)
  | .firstRetry => CheckpointFinalEntry.decode p.1.2.1
  | .secondRetry => CheckpointFinalEntry.decode p.2.1

theorem injective_choice {V : Type} (v : Choice → V) (nx : v .firstRetry ≠ v .original)
    (ny : v .secondRetry ≠ v .original) (xy : v .firstRetry ≠ v .secondRetry) : Function.Injective v := by
  intro c d eq
  cases c <;> cases d
  · rfl
  · exact (nx eq.symm).elim
  · exact (ny eq.symm).elim
  · exact (nx eq).elim
  · rfl
  · exact (xy eq).elim
  · exact (ny eq).elim
  · exact (xy eq.symm).elim
  · rfl

theorem distinct (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle)
    (p : Three (Submission a seed)) (cert : Certified a seed id A H n xs ys [] p) : Function.Injective (value a seed H p) := by
  rcases p with ⟨⟨r,x,s⟩,y,u⟩
  obtain ⟨p,q,xy⟩ := CheckpointDistinct.returned_pairs a seed id A H n xs ys r s u x y cert
  have hx := (CheckpointFinalFork.retained a seed id A H n xs r s x p).2.2.2
  have hy := (CheckpointFinalFork.retained a seed id A H n ys r u y q).2.2.2
  apply injective_choice
  · simpa only [value,first,id_eq] using hx
  · simpa only [value,first,id_eq] using hy
  · simpa only [value,first] using xy

theorem metadata (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (H : Oracle)
    (p : Three (Submission a seed)) (c : Choice) (cert : Certified a seed id A H n xs ys [] p)
    (safe : ¬ DigestCollision a seed (first p).1 (row a seed H p c).2) :
    let z := row a seed H p c
    z.2.proof = (first p).1.proof ∧ (ch a seed z.1 z.2).c = value a seed H p c := by
  rcases p with ⟨⟨r,x,s⟩,y,u⟩
  obtain ⟨p,q,_⟩ := CheckpointDistinct.returned_pairs a seed id A H n xs ys r s u x y cert
  cases c with
  | original =>
    simp only [row,value,first]
    unfold ch
    exact ⟨True.intro,CheckpointFinalEntry.value a seed H r.1⟩
  | firstRetry =>
    obtain ⟨_,proof,h,_⟩ := (CheckpointTerminalRows.pair a seed H A n xs r s x p).resolve_left safe
    exact ⟨proof.symm,by simp only [row,value,first]; rw [h]⟩
  | secondRetry =>
    obtain ⟨_,proof,h,_⟩ := (CheckpointTerminalRows.pair a seed H A n ys r u y q).resolve_left safe
    exact ⟨proof.symm,by simp only [row,value,first]; rw [h]⟩

def witness (p : Three (Submission a seed)) : Choice → HistoryCheckpointGame.W a seed
  | .original => (first p).2
  | .firstRetry => p.1.2.2.2
  | .secondRetry => p.2.2.2

variable (H : Oracle) (ss : Schedule) (tr : Tree (Three (Submission a seed)) ss)
abbrev Index (ss : Schedule) := Branch ss × Choice

noncomputable def observed (k : Index ss) :=
  let t := terminal a seed H ss tr k.1
  row a seed t.1 t.2 k.2

noncomputable def path (k : Index ss) : InteractiveGame.Path :=
  let z := observed a seed H ss tr k
  stackTuple (ch a seed z.1 z.2)

noncomputable def answers (π : CheckpointFinalEntry.Proof) (poly : Fin 25 → Polynomial CheckpointGamma.E)
    (w : Fin (2^19) → RqC Params.v1Modulus 64) : InteractiveGame.Transcript :=
  ⟨poly,π.v1,π.v0,(fun i => RqC.toRq (π.Y1 i)),(fun i => RqC.toRq (π.Y0 i)),
    (fun i => RqC.toRq (π.F i)),0,⟨(fun i => RqC.toRq (w i)),1⟩⟩

noncomputable def record (k : Index ss) : InteractiveGame.Transcript :=
  let t := terminal a seed H ss tr k.1
  let z := observed a seed H ss tr k
  answers z.2.proof (polynomial a seed z.1 z.2) (witness a seed t.2 k.2)

def CollisionFound := Collision a seed ss tr ∨ ∃ b c, let t := terminal a seed H ss tr b
  DigestCollision a seed (first t.2).1 (row a seed t.1 t.2 c).2

theorem identify (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n)
    (ord : ss.Pairwise (fun i j => i.1 < j.1)) (cert : Certified a seed id A H n xs ys ss tr)
    (safe : ¬ CollisionFound a seed H ss tr) :
    (∀ k l : Index ss, (path a seed H ss tr k).1.1.1.2.2.2 = (path a seed H ss tr l).1.1.1.2.2.2 → k.1 = l.1) ∧
    Function.Injective (path a seed H ss tr) := by
  let atB := terminal a seed H ss tr
  have localCert b : Certified a seed id A (atB b).1 n xs ys [] (atB b).2 :=
    (located a seed A n xs ys H ss tr b cert).2
  have no (b c) : ¬ DigestCollision a seed (first (atB b).2).1 (row a seed (atB b).1 (atB b).2 c).2 :=
    fun col => safe (Or.inr ⟨b,c,col⟩)
  have same (k : Index ss) :
      (path a seed H ss tr k).1.1.1.2.2.2 =
        (ch a seed (leaf a seed H ss tr k.1).1 (leaf a seed H ss tr k.1).2).ρ := by
    rw [← (located a seed A n xs ys H ss tr k.1 cert).1]
    exact ((row_prefix a seed A n xs ys (atB k.1).1 (atB k.1).2 k.2 (localCert k.1)).resolve_left (no k.1 k.2)).1.symm
  have branch (k l : Index ss) (eq : (path a seed H ss tr k).1.1.1.2.2.2 = (path a seed H ss tr l).1.1.1.2.2.2) :
      k.1 = l.1 :=
    ((separate a seed A n xs ys H ss tr k.1 l.1 ord cert).resolve_left (fun h => safe (Or.inl h)))
      ((same k).symm.trans (eq.trans (same l)))
  refine ⟨branch,?_⟩
  rintro ⟨b,c⟩ ⟨d,e⟩ eq
  obtain rfl := branch (b,c) (d,e) (congrArg (fun z => z.1.1.1.2.2.2) eq)
  have val (k : Choice) := (metadata a seed A n xs ys (atB b).1 (atB b).2 k (localCert b) (no b k)).2
  have last := congrArg (fun z : InteractiveGame.Path => z.2.2.2) eq
  have cv := RqC.toRq_injective last
  have ce := distinct a seed A n xs ys (atB b).1 (atB b).2 (localCert b) ((val c).symm.trans (cv.trans (val e)))
  exact congrArg (b,·) ce

theorem assemble {I : Type} (p : I → InteractiveGame.Path) (π : I → CheckpointFinalEntry.Proof)
    (poly : I → Fin 25 → Polynomial CheckpointGamma.E) (w : I → Fin (2^19) → RqC Params.v1Modulus 64)
    (inject : Function.Injective p)
    (eqProof : ∀ k l, (p k).1.1.1.2.2.2 = (p l).1.1.1.2.2.2 → π k = π l)
    (msg : (i : Fin 25) → (Fin i.val → CheckpointGamma.E) → Polynomial CheckpointGamma.E)
    (round : ∀ k i, poly k i = msg i (Fin.take i i.isLt.le (p k).1.1.1.2.2.2)) :
    ∃ pr : InteractiveGame.Strategy, ∀ k, InteractiveGame.transcript pr (p k) = answers (π k) (poly k) (w k) := by
  let t k := answers (π k) (poly k) (w k)
  have agree : InteractiveGame.PrefixConsistent p t := by
    constructor
    · intro i k l eq
      exact (round k i).trans ((congrArg (msg i) (congrArg (fun v => v.2.2.2) eq)).trans (round l i).symm)
    · intro k l eq
      exact congrArg (fun z : CheckpointFinalEntry.Proof => (z.v1,z.v0)) (eqProof k l (congrArg (fun v => v.2.2.2) eq))
    · intro k l eq
      exact congrArg (fun z : CheckpointFinalEntry.Proof => ((fun i => RqC.toRq (z.Y1 i)),fun i => RqC.toRq (z.Y0 i)))
        (eqProof k l (congrArg (fun v => v.1.2.2.2) eq))
    · intro k l eq
      exact congrArg (fun z : CheckpointFinalEntry.Proof => fun i => RqC.toRq (z.F i))
        (eqProof k l (congrArg (fun v => v.1.1.1.2.2.2) eq))
    · intro k l _; rfl
    · intro k l eq; rw [inject eq]
  let fallback : InteractiveGame.Transcript := ⟨0,0,0,0,0,0,0,⟨0,1⟩⟩
  exact (InteractiveGame.strategy_iff p t fallback).mpr agree
theorem strategy (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (cs : Coins ss)
    (ord : ss.Pairwise (fun i j => i.1 < j.1))
    (hit : evalWithAnswerFn (answer H) (CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr) :
    CollisionFound a seed H ss tr ∨ ∃ pr : InteractiveGame.Strategy, ∀ k : Index ss,
      InteractiveGame.transcript pr (path a seed H ss tr k) = record a seed H ss tr k := by
  classical
  by_cases col : CollisionFound a seed H ss tr
  · exact Or.inl col
  right
  have cert := CheckpointFoldTree.certified a seed id A H n xs ys ss cs tr hit
  obtain ⟨branch,inject⟩ := identify a seed H ss tr A n xs ys ord cert col
  obtain ⟨msg,matched⟩ := (all_messages a seed A n xs ys H ss cs tr ord hit).resolve_left col
  let obs := observed a seed H ss tr
  let p := path a seed H ss tr
  have proof (k : Index ss) :
      (obs k).2.proof = (first (terminal a seed H ss tr k.1).2).1.proof := by
    have localCert := (located a seed A n xs ys H ss tr k.1 cert).2
    exact (metadata a seed A n xs ys _ _ k.2 localCert (fun h => col (Or.inr ⟨k.1,k.2,h⟩))).1
  have eqProof (k l : Index ss) (eq : (p k).1.1.1.2.2.2 = (p l).1.1.1.2.2.2) :
      (obs k).2.proof = (obs l).2.proof := (proof k).trans ((branch k l eq) ▸ (proof l).symm)
  apply assemble (path a seed H ss tr) _ _ _ inject eqProof msg
  exact fun k i => (matched k.1 k.2 i).symm


theorem row_checked (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (K : Oracle)
    (t : Three (Submission a seed)) (c : Choice) (cert : Certified a seed id A K n xs ys [] t) :
    let z := row a seed K t c
    evalWithAnswerFn (answer z.1) (check a seed (z.2,witness a seed t c)) = true := by
  rcases t with ⟨⟨r,x,s⟩,y,u⟩
  obtain ⟨p,q,_⟩ := CheckpointDistinct.returned_pairs a seed id A K n xs ys r s u x y cert
  cases c with
  | original => exact (CheckpointFinalFork.row_evidence a seed id A K n xs r s x p).1
  | firstRetry => exact (CheckpointFinalFork.row_evidence a seed id A K n xs r s x p).2.1
  | secondRetry => exact (CheckpointFinalFork.row_evidence a seed id A K n ys r u y q).2.1

theorem accepted_record (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (k : Index ss)
    (cert : Certified a seed id A H n xs ys ss tr) :
    let z := observed a seed H ss tr k
    InteractiveGame.Replay.checks seed ⟨a,z.2.folds,z.2.running,z.2.fresh⟩ (path a seed H ss tr k) (record a seed H ss tr k) := by
  let t := terminal a seed H ss tr k.1
  let z := observed a seed H ss tr k
  let X := a.lane seed
  let w := witness a seed t.2 k.2
  let Y := LaneReplyFork.withOracle X.xof z.1
  let st := fileStatement a seed z.2
  have ok := row_checked a seed A n xs ys t.1 t.2 k.2 (located a seed A n xs ys H ss tr k.1 cert).2
  obtain ⟨out,verify,opened⟩ := (checked_row a seed z.1 (z.2,w)).1 ok
  have rel := (laneDecide_iff X.lay X.idx X.bits X.dk.cs X.key (v1LaneGamma (z.2.folds+1)) out.1 w).mp opened
  have spec := laneFsVerify_laneStepAccepts (b := 2) (by decide : 64 ≤ 64) X.lay Y X.dk.cs X.L X.idx X.bits
    st (encodeStackProof z.2.proof) (Math.negaNorm Params.v1Modulus 64) (X.key.map RqC.toRq)
    (v1LaneGamma (z.2.folds+1)) (fun j => RqC.toRq (w j))
  obtain ⟨cap,π,decoded,checks⟩ := spec.mp ⟨out,verify,rel⟩
  obtain rfl := Option.some.inj ((decodeStackProof_encodeStackProof (by decide : Params.v1Modulus ≤ 2^64) z.2.proof).symm.trans decoded)
  let pr : InteractiveGame.Strategy := z.2.proof.toSpec (polynomial a seed z.1 z.2) (fun i => RqC.toRq (w i))
  change InteractiveGame.Replay.checks seed _ _ (InteractiveGame.transcript pr (path a seed H ss tr k))
  apply (InteractiveGame.Replay.check_eq seed ⟨a,z.2.folds,z.2.running,z.2.fresh⟩ pr _).mpr
  refine ⟨cap,?_⟩
  dsimp only [pr,path]
  unfold polynomial ch
  exact checks

noncomputable def report (k : Index ss) : CheckpointTreeRows.Row a seed :=
  let t := terminal a seed H ss tr k.1
  ((observed a seed H ss tr k).2,(RqC.toRq (value a seed t.1 t.2 k.2),fun i => RqC.toRq (witness a seed t.2 k.2 i)))

theorem membership (k : Index ss) :
    report a seed H ss tr k ∈ evalWithAnswerFn (answer H) (CheckpointTreeRows.collect a seed ss tr) := by
  induction ss generalizing H with
  | nil =>
    obtain ⟨⟨r,x,s⟩,y,u⟩ := tr
    obtain ⟨b,c⟩ := k
    cases c
    · exact List.mem_cons_self ..
    · exact List.mem_cons_of_mem _ (List.mem_cons_self ..)
    · exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
  | cons s ss ih =>
    obtain ⟨l,y,r⟩ := tr
    obtain ⟨⟨side,b⟩,c⟩ := k
    let G := CheckpointReportFork.replace H (CheckpointRound.addr a seed (rootFile a seed ss l) s.1) y
    have join : evalWithAnswerFn (answer H) (CheckpointTreeRows.collect a seed (s::ss) (l,y,r)) =
        evalWithAnswerFn (answer H) (CheckpointTreeRows.collect a seed ss l) ++ evalWithAnswerFn (answer G) (CheckpointTreeRows.collect a seed ss r) := by
      simp only [CheckpointTreeRows.collect,evalWithAnswerFn_bind,evalWithAnswerFn_pure,CheckpointGammaRun.simulate]
      rfl
    rw [join,List.mem_append]
    cases side
    · exact Or.inl (ih H l (b,c))
    · exact Or.inr (ih G r (b,c))

theorem occurs_branch (g : File a seed) (occ : CheckpointTreePrefix.Occurs a seed ss tr g) :
    ∃ b : Branch ss, (first (terminal a seed H ss tr b).2).1 = g := by
  induction ss generalizing H with
  | nil => exact ⟨(),occ⟩
  | cons s ss ih =>
    obtain ⟨l,y,r⟩ := tr
    rcases occ with left | right
    · obtain ⟨b,h⟩ := ih H l left
      exact ⟨(false,b),h⟩
    · obtain ⟨b,h⟩ := ih (CheckpointReportFork.replace H (CheckpointRound.addr a seed (rootFile a seed ss l) s.1) y) r right
      exact ⟨(true,b),h⟩

theorem original_strategy (A : Submitter a seed) (n : ℕ) (xs ys : Retry.Tape Words n) (cs : Coins ss)
    (ord : ss.Pairwise (fun i j => i.1 < j.1))
    (hit : evalWithAnswerFn (answer H) (CheckpointFoldTree.build a seed id A n xs ys ss cs) = some tr)
    (miss : CheckpointTreeRows.recover a seed (rootFile a seed ss tr)
      (evalWithAnswerFn (answer H) (CheckpointTreeRows.collect a seed ss tr)) = none) :
    let f := rootFile a seed ss tr
    ∃ pr : InteractiveGame.Strategy, ∀ k : Index ss,
      InteractiveGame.transcript pr (path a seed H ss tr k) = record a seed H ss tr k ∧
        InteractiveGame.accepts seed ⟨a,f.folds,f.running,f.fresh⟩ pr (path a seed H ss tr k) := by
  intro f
  have cert := CheckpointFoldTree.certified a seed id A H n xs ys ss cs tr hit
  obtain ⟨_,ob⟩ := CheckpointTreeRows.outcome a seed H A n xs ys ss cs tr hit
  change (match CheckpointTreeRows.recover a seed f _ with | some v => ValidFor a seed f (some v) | none => CheckpointTreeRows.Obstruction a seed f _) at ob
  rw [miss] at ob
  obtain ⟨_,_,_,_,_,_,line⟩ := ob
  have run (k : Index ss) : f.running = (observed a seed H ss tr k).2.running := (line _ (membership a seed H ss tr k)).1
  have primary (b : Branch ss) : f.running = (first (terminal a seed H ss tr b).2).1.running := run (b,.original)
  have no : ¬ CollisionFound a seed H ss tr := by
    rintro (⟨g,occ,ne,_⟩ | ⟨b,c,ne,_⟩)
    · obtain ⟨b,eq⟩ := occurs_branch a seed H ss tr g occ
      exact ne ((primary b).trans (congrArg (·.running) eq))
    · exact ne ((primary b).symm.trans (run (b,c)))
  obtain ⟨pr,same⟩ := (strategy a seed H ss tr A n xs ys cs ord hit).resolve_left no
  refine ⟨pr,fun k => ⟨same k,?_⟩⟩
  let z := observed a seed H ss tr k
  have inputs := ((CheckpointTreeRows.readback a seed H A n xs ys ss tr cert).2.2.1 _ (membership a seed H ss tr k)).1
  have idx : f.folds = z.2.folds := congrArg Prod.fst inputs
  have fresh : f.fresh = z.2.fresh := congrArg (fun v => v.2.1) inputs
  rw [idx,fresh,run k]
  apply (InteractiveGame.Replay.check_eq seed _ _ _).mp
  rw [same]
  exact accepted_record a seed H ss tr A n xs ys k cert

end ProtogaLattice.Exec.IVC.CheckpointTreeStrategy
