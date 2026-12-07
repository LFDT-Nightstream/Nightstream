import ProtogaLattice.Proofs.History.Checkpoint.Replay.Selected.Sigma

/-! # Visits to the selected statement checkpoint -/

namespace ProtogaLattice.Exec.IVC.CheckpointStatementVisit
open CheckpointBlockVisits CheckpointPermutation AdaptiveFoldGame.HistoryAdaptiveFork.ChosenFile
  CheckpointFullOutput CheckpointOriginalFoldTrace CheckpointOriginalInitial CheckpointDeciderLine CheckpointRoundOrder
  RoK.PermQuery Finset
open scoped Classical BigOperators
attribute [local irreducible] Params.v1Modulus
set_option maxRecDepth 8192

noncomputable def stats (accept : Accept (List Bool)) (tries : ℕ) (work : Bool) : Measure (List Bool) :=
  fun x next h _ _ p =>
    let test := fun q : Completion h => accept x next h q.val
    if test p then
      if work then (𝔼 bits, ((Retry.search test tries bits).2 : ℝ))
      else (𝔼 bits, Retry.miss (fun _ => false) (Retry.search test tries bits).1)
    else 0

theorem local_mean (accept : Accept (List Bool)) (tries : ℕ) (work : Bool) (x : Block) (next : Block → Run (List Bool))
    (h : CheckpointBlockVisits.History) (fresh : x ∉ h.map Prod.fst) (room : h.length < Params.v1Modulus^5)
    [Nonempty (Completion h)] :
    (𝔼 p, stats accept tries work x next h fresh room p) ≤ if work then 1 else 1/((tries:ℝ)+1) := by
  let test := fun q : Completion h => accept x next h q.val
  let r := Retry.rejects test
  have lo : 0 ≤ r := Finset.expect_nonneg (fun _ _ => by split <;> norm_num)
  have hi : r ≤ 1 := (Finset.expect_le_expect (g := fun _ => (1:ℝ)) (fun _ _ => by split <;> norm_num)).trans (Fintype.expect_const _).le
  have weigh (y : ℝ) : (𝔼 p, if test p then y else 0) = (1-r)*y := by
    have each (p : Completion h) : (if test p then y else 0) = (1-(if test p then (0:ℝ) else 1))*y := by split <;> simp_all
    simp_rw [each]
    rw [←Finset.expect_mul,Finset.expect_sub_distrib,Fintype.expect_const]
    rfl
  unfold stats
  change (𝔼 p, if test p then _ else 0) ≤ _
  cases work
  · change (𝔼 p, if test p then (𝔼 xs, Retry.miss (fun _ => false) (Retry.search test tries xs).1) else 0) ≤ 1/((tries:ℝ)+1)
    have bad : Retry.badMass test (fun _ => false) = 0 := by simp [Retry.badMass,Retry.miss]
    rw [Retry.failure,bad,zero_mul,add_zero,weigh]
    exact HistoryJointOracle.weighted_exhaustion lo hi tries
  · change (𝔼 p, if test p then (𝔼 xs, ((Retry.search test tries xs).2 : ℝ)) else 0) ≤ 1
    rw [Retry.cost,weigh]
    exact (HistoryJointOracle.weighted_retries (p := 1-r) (by linarith) lo le_rfl (e := 0) le_rfl tries).2

theorem reached (accept : Accept (List Bool)) (tries : ℕ) (work : Bool)
    (A : Run (List Bool)) (h : CheckpointBlockVisits.History) (ref : Completion h) (N : ℕ) (bound : A.QueryBound N)
    (room : h.length + N < Params.v1Modulus^5) :
    (𝔼 p, charges (stats accept tries work) A h p) ≤ N * (if work then 1 else 1/((tries:ℝ)+1)) := by
  apply charges_bound (stats accept tries work) (if work then 1 else 1/((tries:ℝ)+1)) (by split <;> positivity) (h.length+N) room _ A h ref N bound le_rfl
  intro x next hist fresh fits live _
  exact local_mean accept tries work x next hist fresh fits

open RoK.SelectedCheckpoint LaneCost AdaptiveFoldGame.Kind14History Protocols.IVC
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local irreducible] readFold CheckpointOriginalVerifier.inspect sigmaSite

inductive Stage where
  | initial
  | round (j : Fin 25)
  | stacking
  | sigma
  | final

noncomputable def Stage.site (stage : Stage) (k : KeyInput) (f : FoldClaim k.lane.types) (p : Equiv.Perm Block) : Block :=
  match stage with
  | .initial => (initialState k f p).block
  | .round j => CheckpointFirstSumcheck.address k f p j
  | .stacking => (CheckpointOriginalStack.stackingState k f p).block
  | .sigma => sigmaSite k f p
  | .final => CheckpointOriginalChallenge.site k f p

noncomputable def address (stage : Stage) (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (allowance total : ℕ) (bytes : List Bool)
    (p : Equiv.Perm Block) : Option Block := do
  let ⟨k,f⟩ ← readFold z bytes
  if acceptsApp k.app && (CheckpointOriginalVerifier.inspect z bytes allowance total).run p then
    some (stage.site k f p)
  else none

theorem address_iff (stage : Stage) (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : Seed) (allowance total : ℕ)
    (bytes : List Bool) (p : Equiv.Perm Block) (x : Block) :
    address stage acceptsApp z allowance total bytes p = some x ↔
      ∃ (k : KeyInput) (f : FoldClaim k.lane.types), readFold z bytes = some ⟨k,f⟩ ∧ acceptsApp k.app = true ∧
        (CheckpointOriginalVerifier.inspect z bytes allowance total).run p = true ∧
        stage.site k f p = x := by
  unfold address
  rw [Option.bind_eq_bind,Option.bind_eq_some_iff]
  constructor
  · rintro ⟨⟨k,f⟩,rd,h⟩
    dsimp only at h
    split at h
    next good => exact ⟨k,f,rd,(Bool.and_eq_true_iff.mp good).1,(Bool.and_eq_true_iff.mp good).2,Option.some.inj h⟩
    next => contradiction
  · rintro ⟨k,f,rd,ok,yes,eq⟩
    exact ⟨⟨k,f⟩,rd,by simp only [ok,yes,Bool.and_self,ite_true,eq]⟩

theorem same_key_return (stage : Stage) (k : KeyInput) (acceptsApp : AdaptiveFoldGame.Application → Bool)
    (only : ∀ a, acceptsApp a = true → a = k.app) (bytes : List Bool) (x : Block)
    (q : Equiv.Perm Block) (allowance total : ℕ) (hit : address stage acceptsApp k.seed allowance total bytes q = some x) :
    ∃ g, readFold k.seed bytes = some ⟨k,g⟩ ∧ (CheckpointOriginalVerifier.inspect k.seed bytes allowance total).run q = true ∧
      stage.site k g q = x := by
  obtain ⟨l,f,read,allowed,pass,site⟩ := (address_iff ..).mp hit
  have seed := readFold_seed read
  have app := only _ allowed
  have same : l = k := by cases l; cases k; congr
  subst l
  exact ⟨f,read,pass,site⟩

variable (choose : List Bool → Equiv.Perm Block → Option Block)

noncomputable def accepts : Accept (List Bool) :=
  fun x next _ q => decide (choose ((next (q x)).run (answer q)) q = some x)

noncomputable def sample (x : Block) (cp : Site Block (List Bool)) (tries : ℕ)
    (tape : Retry.Tape (Completion cp.before) tries) :=
  Retry.search (fun (q : Completion cp.before) => accepts choose x cp.next cp.before q.val) tries tape

theorem returned (x : Block) (cp : Site Block (List Bool)) (tries : ℕ)
    (tape : Retry.Tape (Completion cp.before) tries) (q : Completion cp.before)
    (hit : (sample choose x cp tries tape).1 = some q) :
    choose ((cp.next (q.val x)).run (answer q.val)) q.val = some x :=
  of_decide_eq_true (CheckpointBlockChosen.search_read (fun (v : Completion cp.before) => accepts choose x cp.next cp.before v.val) tries tape q hit)

noncomputable def unavailable (A : Producer) (h : Hist Block) (p : Completion h) : ℝ :=
  match choose (A.run (answer p.val)) p.val with
  | none => 0
  | some x => match (inspect x A h).run (answer p.val) with
    | .found _ => 0
    | _ => 1

noncomputable def selected (A : Producer) (h : Hist Block) (tries : ℕ) (work : Bool) (p : Completion h) : ℝ :=
  match choose (A.run (answer p.val)) p.val with
  | none => 0
  | some x => match (inspect x A h).run (answer p.val) with
    | .found cp => if work then 𝔼 bits, ((sample choose x cp tries bits).2 : ℝ)
      else 𝔼 bits, Retry.miss (fun _ => false) (sample choose x cp tries bits).1
    | _ => if work then 0 else 1

private theorem positive (accept : Accept (List Bool)) (tries : ℕ) (work : Bool) :
    ∀ x next h fresh fits p, 0 ≤ stats accept tries work x next h fresh fits p := by
  intro x next h fresh fits p
  dsimp only [stats]
  split
  · split
    · exact expect_nonneg (fun _ _ => Nat.cast_nonneg _)
    · apply expect_nonneg
      intro bits _
      unfold Retry.miss
      split <;> norm_num
  · exact le_rfl

theorem selected_bound (A : Producer) (h : Hist Block) (ref : Completion h) (N tries : ℕ) (work : Bool)
    (bound : A.QueryBound N) (room : h.length+N < Params.v1Modulus^5) :
    (𝔼 p, selected choose A h tries work p) ≤
      (𝔼 p, if work then (0:ℝ) else unavailable choose A h p) + N * (if work then 1 else 1/((tries:ℝ)+1)) := by
  let m := stats (accepts choose) tries work
  apply le_trans _ (add_le_add_right (reached (accepts choose) tries work A h ref N bound room) _)
  rw [←expect_add_distrib]
  apply expect_le_expect
  intro p _
  have pos := positive (accepts choose) tries work
  have nn := CheckpointBlockChosen.charges_nonneg m pos A h p
  unfold selected unavailable
  cases orig : choose (A.run (answer p.val)) p.val with
  | none => simp only [ite_self,zero_add]; exact nn
  | some x =>
    cases found : (RoK.SelectedCheckpoint.inspect x A h).run (answer p.val) with
    | previous | inverse | absent => cases work <;> simpa [found] using nn
    | found cp =>
      have fresh : x ∉ h.map Prod.fst := by intro old; simp [RoK.SelectedCheckpoint.inspect,old] at found
      have loc : (locate x A h).run (answer p.val) = .found cp := by simpa [RoK.SelectedCheckpoint.inspect,fresh] using found
      obtain ⟨old,free,same⟩ := located x A h p.val p.property fresh cp loc
      obtain ⟨size,cost⟩ := CheckpointPresetRetry.located_cost m pos x A h p cp old N bound loc
      have yes : accepts choose x cp.next cp.before p.val = true :=
        decide_eq_true (((same p.val old).1) ▸ orig)
      have fits := size.trans_lt room
      simp only [atQuery,dite_eq_left free,dite_eq_left fits,m,stats,yes,ite_true] at cost
      simpa only [found,sample,ite_self,zero_add] using cost

theorem physical (stage : Stage) (acceptsApp : AdaptiveFoldGame.Application → Bool) (z : AdaptiveFoldGame.Kind14History.Seed)
    (A : Producer) (h : Hist Block) (ref : Completion h) (queries allowance total tries : ℕ)
    (budget : A.QueryBound queries) (room : h.length+queries < Params.v1Modulus^5) :
    let choose := address stage acceptsApp z allowance total
    (𝔼 p, selected choose A h tries false p) ≤ (𝔼 p, unavailable choose A h p) + queries / ((tries : ℝ)+1) ∧
    (𝔼 p, selected choose A h tries true p) ≤ queries := by
  intro choose
  constructor
  · simpa only [Bool.false_eq_true,ite_false,div_eq_mul_inv,one_mul] using selected_bound choose A h ref queries tries false budget room
  · simpa only [ite_true,Finset.expect_const_zero,zero_add,mul_one] using selected_bound choose A h ref queries tries true budget room

end ProtogaLattice.Exec.IVC.CheckpointStatementVisit
