import ProtogaLattice.Proofs.History.Checkpoint.Replay.Pair.Round

/-! # Recovering a checked binding report from an original round crossing -/

namespace ProtogaLattice.Exec.IVC.CheckpointOriginalCrossing
open CheckpointFinalBlock CheckpointBlockMatch CheckpointBlockLeaf AdaptiveFoldGame HistoryAdaptiveFork.ChosenFile CheckpointBlockChosen CheckpointBlockWork CheckpointBlockVisit
  CheckpointPairCertificate CheckpointPairProgram CheckpointReplayResidual CheckpointPairRound CheckpointPermutation
  CheckpointReplayMatch CheckpointPhysicalReport CheckpointFullOutput CheckpointBlockExposure RoK.SelectedCheckpoint
  CheckpointNestedBlock Finset Fintype
open scoped Classical BigOperators

variable (a : Application) (seed : List UInt8) (j : Fin 25) (A : Producer a seed) (slack n L : ℕ)
  (tape : Retry.Tape (Coin slack) n) (x : Block) (h : Hist Block)

noncomputable abbrev address (v : Reading a seed) (p : World) := CheckpointRoundBlock.rawInput a seed j v.original.1 p

noncomputable def child (p : World) : Option (Reading a seed) :=
  ((attemptPair a seed A slack n L tape).run p).filter fun v => decide (
    Clean a seed (guardedRun a seed A) p ∧
    CheckpointRealRound.Crosses a seed (leafOracle a seed p) v.original.1 (recovered a seed v) j ∧
    ∃ s : Site Block (Option (Row a seed)), (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s ∧ s.before = h)

noncomputable def root (q : World) (v : Reading a seed) (y : Block) : Bool :=
  let d := difference a seed j q v
  decide (d ≠ 0 ∧ d.eval (CheckpointRoundUniform.scalar y) = 0)

theorem old_root (p q : World) (v u : Reading a seed) (x : Block) (old : address a seed j v p = x)
    (eqn : difference a seed j p v = difference a seed j q u)
    (cross : CheckpointRealRound.Crosses a seed (leafOracle a seed p) v.original.1 (recovered a seed v) j) :
    root a seed j q u (p x) = true := by
  have scalar := CheckpointRoundBlock.file_challenge a seed j v.original.1 p
  change _ = CheckpointRoundUniform.scalar (p (address a seed j v p)) at scalar
  rw [old] at scalar
  change difference a seed j p v ≠ 0 ∧ _ at cross
  apply decide_eq_true
  rw [←eqn,←scalar]
  exact cross

variable {x h} (fresh : x ∉ h.map Prod.fst)

noncomputable abbrev trial :=
  CheckpointFullTrial.run (address a seed j) (root a seed j) fresh (child a seed j A slack n L tape x h)

noncomputable def wire (p : CheckpointFullOutput.Completion h) (k padding : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin padding) k) :=
  (trial a seed j A slack n L tape fresh p k padding bits).bind fun r => report a seed r.1 r.2.2

theorem produces (p : CheckpointFullOutput.Completion h) (k padding : ℕ) (bits : Retry.Tape (CheckpointFullTrial.Coin padding) k)
    (v u : Reading a seed) (q : World) (hit : trial a seed j A slack n L tape fresh p k padding bits = some (v,q,u)) :
    ∃ b, wire a seed j A slack n L tape fresh p k padding bits = some b ∧ checkBytes a seed b = true := by
  obtain ⟨one,two,old,new,agree,noRoot⟩ := CheckpointFullTrial.run_result (address a seed j) (root a seed j)
    fresh _ p k padding bits v u q hit
  simp only [child,Option.filter_eq_some_iff,decide_eq_true_eq] at one two
  obtain ⟨hv,clean,cross,s,site,rfl⟩ := one
  obtain ⟨hu,cleanQ,_⟩ := two
  rw [←old] at site
  rcases transfer a seed j p.val q v u A slack n L tape tape hv hu clean cleanQ s site agree (old.trans new.symm) with eqn | ⟨b,rep,ok⟩
  · rw [old_root a seed j p.val q v u x old eqn cross] at noRoot
    contradiction
  · exact ⟨b,by simp only [wire,hit,Option.bind_some,rep],ok⟩

theorem original_loss (p₀ : CheckpointFullOutput.Completion h) (k padding N : ℕ) (size : h.length ≤ N)
    (room : N < Params.v1Modulus^16) :
    (𝔼 p : CheckpointFullOutput.Completion h, win (CheckpointFullTrial.readAt (address a seed j) x
      (child a seed j A slack n L tape x h) p.val)) -
      (𝔼 p : CheckpointFullOutput.Completion h, 𝔼 bits, win (wire a seed j A slack n L tape fresh p k padding bits)) ≤
      1/((k:ℝ)+1) + k*(1/2^padding) + CheckpointRoundUniform.rootLoss N := by
  have pass := CheckpointFullTrial.fixed_rate (address a seed j) (root a seed j) fresh
    (child a seed j A slack n L tape x h) p₀ k padding (CheckpointRoundUniform.rootLoss N)
    (by unfold CheckpointRoundUniform.rootLoss; positivity) (by
      intro q v _
      simpa only [root,CheckpointFullRetry.flag,decide_eq_true_eq] using
        CheckpointPairRound.root_mass a seed j q.val v h N size room)
  have same (p : CheckpointFullOutput.Completion h) (bits) :
      win (wire a seed j A slack n L tape fresh p k padding bits) = win (trial a seed j A slack n L tape fresh p k padding bits) := by
    cases result : trial a seed j A slack n L tape fresh p k padding bits with
    | none => simp only [wire,result,Option.bind_none]; rfl
    | some t =>
      obtain ⟨b,hit,_⟩ := produces a seed j A slack n L tape fresh p k padding bits t.1 t.2.2 t.2.1 result
      rw [hit]; rfl
  simp_rw [same]
  exact pass

open CheckpointStageCharge

noncomputable def reached : Meter a seed := fun x _ h _ _ p =>
  win (CheckpointFullTrial.readAt (address a seed j) x (child a seed j A slack n L tape x h) p.val)

noncomputable def reports (k padding : ℕ) : Meter a seed := fun _ _ _ fresh _ p =>
  𝔼 bits, win (wire a seed j A slack n L tape fresh p k padding bits)

theorem reports_le (k padding : ℕ) (x cont h fresh fits p) :
    reports a seed j A slack n L tape k padding x cont h fresh fits p ≤
      reached a seed j A slack n L tape x cont h fresh fits p := by
  apply expect_le univ_nonempty
  intro bits _
  cases res : trial a seed j A slack n L tape fresh p k padding bits with
  | none =>
    simp only [wire,res,Option.bind_none,win,Option.isSome_none,Bool.false_eq_true,ite_false,reached]
    split <;> norm_num
  | some t =>
    obtain ⟨one,_,old,_⟩ := CheckpointFullTrial.run_result (address a seed j) (root a seed j)
      fresh _ p k padding bits _ _ _ res
    have yes := (CheckpointFullTrial.accepted (address a seed j) x _ p.val t.1).mpr ⟨one,old⟩
    simp only [reached,yes,win,Option.isSome_some,ite_true]
    split <;> norm_num

noncomputable def crossing (p : World) : ℝ :=
  if ∃ v, (attemptPair a seed A slack n L tape).run p = some v ∧ Clean a seed (guardedRun a seed A) p ∧
    CheckpointRealRound.Crosses a seed (leafOracle a seed p) v.original.1 (recovered a seed v) j then 1 else 0

theorem crossing_le_reached (N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) (p : World) :
    crossing a seed j A slack n L tape p ≤ measured a seed (CheckpointRoundBlock.rawInput a seed j) A
      (reached a seed j A slack n L tape) p := by
  unfold crossing
  split
  next yes =>
    obtain ⟨v,hv,clean,cross⟩ := yes
    have raw := (support a seed p A slack n tape v (uncapped a seed A slack n L p tape v hv)).2.2.2.1
    have checked := CheckpointFixedRow.verified_output a seed p A _ raw
    obtain ⟨got,ok⟩ := (verified_row a seed p A _).mp checked
    obtain ⟨s,site,agree,fresh,_⟩ := CheckpointRoundBlock.accepted_history a seed j p A v.original got ok clean
    let x := address a seed j v p
    change (inspect x (scanProgram a seed A) []).run (RoK.PermQuery.answer p) = .found s at site
    have len := found_length x (checkedProgram a seed A) [] p s N (mixed_bound a seed _ N budget)
      (by simpa only [inspect,List.map_nil,List.not_mem_nil,ite_false] using site)
    simp only [List.length_nil,zero_add] at len
    have fits := len.trans_lt room
    have live : RoK.Agrees p s.before ∧ x ∉ s.before.map Prod.fst ∧ s.before.length < Params.v1Modulus^5 := ⟨agree,fresh,fits⟩
    have hit : child a seed j A slack n L tape x s.before p = some v := by
      apply Option.filter_eq_some_iff.mpr
      exact ⟨hv,decide_eq_true ⟨clean,cross,s,site,rfl⟩⟩
    have atX := (CheckpointFullTrial.accepted (address a seed j) x _ p v).mpr ⟨hit,rfl⟩
    unfold measured
    change ¬ escape a seed A p at clean
    simp only [raw,ite_eq_right clean,←show x = CheckpointRoundBlock.rawInput a seed j v.original.1 p from rfl,
      site,dite_eq_left live,reached,atX,win,Option.isSome_some,ite_true,le_refl]
  next =>
    unfold measured
    dsimp only
    cases (scanProgram a seed A).run (RoK.PermQuery.answer p) with
    | none => exact le_rfl
    | some row =>
      dsimp only
      split
      · exact le_rfl
      · split
        next s =>
          split
          · unfold reached win; split <;> norm_num
          · exact le_rfl
        exact le_rfl

theorem adaptive (k padding N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, crossing a seed j A slack n L tape p) ≤
      N*(1/((k:ℝ)+1) + k*(1/2^padding) + CheckpointRoundUniform.rootLoss N) +
      𝔼 p, measured a seed (CheckpointRoundBlock.rawInput a seed j) A (reports a seed j A slack n L tape k padding) p := by
  let before := reached a seed j A slack n L tape
  let after := reports a seed j A slack n L tape k padding
  have bound := retained a seed (CheckpointRoundBlock.rawInput a seed j) A before after _ (fun _ => rfl)
    (reports_le a seed j A slack n L tape k padding) _ (by unfold CheckpointRoundUniform.rootLoss; positivity)
    N budget room (fun x _ h fresh _ live size => original_loss a seed j A slack n L tape fresh live.some k padding N size
      (room.trans_le (Nat.pow_le_pow_right (by decide : 0 < Params.v1Modulus) (by decide : 5 ≤ 16))))
  have le := Finset.expect_le_expect (s := univ) (fun p _ => crossing_le_reached a seed j A slack n L tape N budget room p)
  dsimp only [before,after] at bound
  linarith only [bound,le]

noncomputable def anyCrossing (p : World) : ℝ :=
  if ∃ v, (attemptPair a seed A slack n L tape).run p = some v ∧ Clean a seed (guardedRun a seed A) p ∧
    CheckpointReplayRound.RoundRoot a seed p v then 1 else 0

theorem all_rounds (k padding N : ℕ) (budget : MixedBound (CheckpointPermutation.guard a seed (verified a seed A)) N)
    (room : N < Params.v1Modulus^5) :
    (𝔼 p : World, anyCrossing a seed A slack n L tape p) ≤
      25*(N*(1/((k:ℝ)+1) + k*(1/2^padding) + CheckpointRoundUniform.rootLoss N)) +
      ∑ j : Fin 25, 𝔼 p, measured a seed (CheckpointRoundBlock.rawInput a seed j) A
        (reports a seed j A slack n L tape k padding) p := by
  calc
    _ ≤ 𝔼 p : World, ∑ j : Fin 25, crossing a seed j A slack n L tape p := by
      apply expect_le_expect
      intro p _
      have pos (j : Fin 25) : 0 ≤ crossing a seed j A slack n L tape p := by unfold crossing; split <;> norm_num
      unfold anyCrossing
      split
      next yes =>
        obtain ⟨v,hv,clean,j,ne,eq⟩ := yes
        have cross : CheckpointRealRound.Crosses a seed (leafOracle a seed p) v.original.1 (recovered a seed v) j :=
          ⟨sub_ne_zero.mpr ne,by simp only [CheckpointRealRound.discrepancy,Polynomial.eval_sub,sub_eq_zero]; exact eq⟩
        have one : crossing a seed j A slack n L tape p = 1 := ite_eq_left ⟨v,hv,clean,cross⟩
        exact one.ge.trans (single_le_sum (fun i _ => pos i) (mem_univ j))
      next => exact sum_nonneg fun i _ => pos i
    _ = _ := expect_sum_comm ..
    _ ≤ ∑ j : Fin 25, (N*(1/((k:ℝ)+1) + k*(1/2^padding) + CheckpointRoundUniform.rootLoss N) +
        𝔼 p, measured a seed (CheckpointRoundBlock.rawInput a seed j) A (reports a seed j A slack n L tape k padding) p) :=
      sum_le_sum fun j _ => adaptive a seed j A slack n L tape k padding N budget room
    _ = _ := by rw [sum_add_distrib]; simp

end ProtogaLattice.Exec.IVC.CheckpointOriginalCrossing
