import ProtogaLattice.Proofs.History.Checkpoint.Replay.SelectionLaw

/-! # Transcript prefixes preserved by checkpoint replay -/

namespace ProtogaLattice.Exec.IVC.CheckpointReplayPrefix
open RoK SelectedCheckpoint PermQuery CheckpointFullOutput CheckpointPermutation CheckpointOriginalFoldTrace
open PermutationCheckpoint

theorem locate_again {S α : Type} [DecidableEq S] (x : S) (a : Program S α) (h : PermutationCheckpoint.History S)
    (p q : Equiv.Perm S) (s : Site S α) (found : (locate x a h).run (answer p) = .found s)
    (saved : Agrees q s.before) : (locate x a h).run (answer q) = .found s ∧ Agrees q h := by
  induction a generalizing h with
  | pure => cases found
  | query t next ih =>
    cases t with
    | inl y =>
      by_cases eq : y = x
      · subst y
        simp [locate] at found
        subst s
        exact ⟨by simp [locate],saved⟩
      · simp only [locate,ite_eq_right eq,OracleComp.run,answer] at found ⊢
        obtain ⟨ret,hist⟩ := ih (p y) _ found
        obtain ⟨old,ans⟩ := (agrees_reveal_cons (t := Sum.inl y)).mp hist
        rw [show q y = p y from ans]
        exact ⟨ret,old⟩
    | inr y =>
      simp only [locate,OracleComp.run,answer] at found ⊢
      by_cases eq : p.symm y = x
      · simp [eq] at found
      · simp [eq] at found
        obtain ⟨ret,hist⟩ := ih (p.symm y) _ found
        obtain ⟨old,ans⟩ := (agrees_reveal_cons (t := Sum.inr y)).mp hist
        simp only [show q.symm y = p.symm y from ans,ite_eq_right eq]
        exact ⟨ret,old⟩

open CheckpointStatementVisit CheckpointSelectionLaw AdaptiveFoldGame.Kind14History AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
open scoped Classical

private theorem selected_again (choose : List Bool → Equiv.Perm Block → Option Block)
    (A : Producer) (h : Hist Block) (p : Completion h) (x : Block) (early : Site Block (List Bool)) (trials : ℕ)
    (found : (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found early)
    (bits : Retry.Tape (Completion early.before) trials) (q : Completion early.before)
    (selected : (sample choose x early trials bits).1 = some q) :
    (SelectedCheckpoint.inspect x A h).run (answer q.val) = .found early ∧ choose (A.run (answer q.val)) q.val = some x := by
  unfold SelectedCheckpoint.inspect at found
  split at found
  · cases found
  next fresh =>
    have loc := (SelectedCheckpoint.located x A h p.val p.property fresh early found).2.2 q.val q.property
    have chosen := CheckpointStatementVisit.returned _ x early trials bits q selected
    rw [←loc.1] at chosen
    have earlyFound : (SelectedCheckpoint.inspect x A h).run (answer q.val) = .found early := by
      simpa only [SelectedCheckpoint.inspect,ite_eq_right fresh] using (locate_again x A h p.val q.val early found q.property).1
    exact ⟨earlyFound,chosen⟩

open CheckpointOriginalStack CheckpointOriginalInitial CheckpointDeciderLine LaneCost Protocols.IVC in
theorem sigma_keeps_stacking (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer)
    (h : Hist Block) (p : Completion h) (x y : Block) (early late : Site Block (List Bool)) (allowance total trials : ℕ)
    (found : (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found early)
    (bits : Retry.Tape (Completion early.before) trials) (q : Completion early.before)
    (selected : (sample (address .stacking acceptsApp z allowance total) x early trials bits).1 = some q)
    (last : address .sigma acceptsApp z allowance total (A.run (answer q.val)) q.val = some y)
    (ordered : ¬ Unordered h z A allowance q.val)
    (sigma : (SelectedCheckpoint.inspect y A h).run (answer q.val) = .found late) :
    ∀ e ∈ (x,q.val x) :: early.before, e ∈ late.before := by
  obtain ⟨stack,chosen⟩ := selected_again _ A h p x early trials found bits q selected
  obtain ⟨k,f,read,ok,pass,eq⟩ := (address_iff ..).mp chosen
  have seed := readFold_seed read
  subst z
  have addr := (address_iff .sigma acceptsApp k.seed allowance total _ q.val (sigmaSite k f q.val)).mpr ⟨k,f,read,ok,pass,rfl⟩
  rw [addr] at last
  rw [←Option.some.inj last] at sigma
  change (stackingState k f q.val).block = x at eq
  subst x
  have tracePrefix : (stackingCalls k f q.val).trace q.val ++ [((stackingState k f q.val).block,q.val (stackingState k f q.val).block)] <+:
      (CheckpointTerminalSigma.calls k f q.val).trace q.val := by
    simpa only [CheckpointTerminalSigma.calls,CheckpointTerminalSigma.ops,beforeClaims,List.append_assoc,
      List.cons_append,List.nil_append] using through_stacking k f q.val [HistoryAddressPrefixes.absorb "sum/claims" f.proof.claimBytes]
  have logged := (CheckpointSelectedSumcheck.checked_trace k f h A allowance total q.val _ _
    (CheckpointTerminalSigma.through_query k f q.val).sublist read pass).2.2 ordered late sigma
  have reply := logged ((stackingState k f q.val).block,q.val (stackingState k f q.val).block) (tracePrefix.mem (by simp))
  exact List.cons_subset.mpr ⟨reply,includes_sigma _ _ A h q.val early late stack sigma (List.mem_map_of_mem reply)⟩

theorem final_keeps_sigma (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (A : Producer)
    (h : Hist Block) (p : Completion h) (x y : Block) (early late : Site Block (List Bool)) (allowance total trials : ℕ)
    (found : (SelectedCheckpoint.inspect x A h).run (answer p.val) = .found early)
    (bits : Retry.Tape (Completion early.before) trials) (q : Completion early.before)
    (selected : (sample (address .sigma acceptsApp z allowance total) x early trials bits).1 = some q)
    (last : address .final acceptsApp z allowance total (A.run (answer q.val)) q.val = some y)
    (ordered : ¬ Unordered h z A allowance q.val)
    (finalSite : (SelectedCheckpoint.inspect y A h).run (answer q.val) = .found late) :
    ∀ e ∈ early.before, e ∈ late.before := by
  obtain ⟨earlyFound,chosen⟩ := selected_again _ A h p x early trials found bits q selected
  have ok := mt (reversed_unordered acceptsApp z A h q.val allowance total) ordered
  unfold reversed at ok
  simp only [chosen,last,finalSite,decide_eq_true_eq,not_not] at ok
  exact includes_sigma x y A h q.val early late earlyFound finalSite ok

end ProtogaLattice.Exec.IVC.CheckpointReplayPrefix
