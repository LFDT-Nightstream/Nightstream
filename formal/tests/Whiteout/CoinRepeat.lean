import tests.Whiteout.CoinErase

/-! # Adaptive stopping loops with one selected reply per search on a shared table -/

namespace Whiteout.CoinRepeat
open ProtogaLattice.RoK Whiteout.Privacy Whiteout.Retry
open Whiteout.FiatShamir hiding inspect
noncomputable section

run_cmd do
  for m in [`LawNonce,`CoinErase,`PrivateLaw] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {K V X Y : Type} {q r b : ℕ}

private theorem commute (a : Game X) (g : Game Y) (f : X → Y → ℝ) :
    a.mean (fun x => g.mean (f x)) = g.mean (fun y => a.mean fun x => f x y) := by
  simp only [Game.mean,Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => mul_left_comm _ _ _

private theorem mixed [Fintype X] (g : Game Y) (f h : X → Y → ℝ) {c : ℝ}
    (le : ∀ y, |average (fun x => f x y) - average (fun x => h x y)| ≤ c) :
    |average (fun x => g.mean (f x)) - average (fun x => g.mean (h x))| ≤ c := by
  rw [switch,switch]
  exact (g.mean_error (e := fun _ => c) le).trans_eq (g.mean_const c)

private theorem chain {t : OracleComp K Reply X} {s : X → OracleComp K Reply Y}
    (ht : t.QueryBound q) (hs : ∀ v, (s v).QueryBound r) : (t.bind s).QueryBound (q+r) :=
  ht.bind (OracleComp.Ensures.of_forall (P := fun _ => True) (fun _ => trivial) t)
    (fun v _ => hs v)

private abbrev SearchPlan (K V : Type) (q : ℕ) :=
  {p : V → OracleComp K Reply V // ∀ v, (p v).QueryBound q}

private abbrev Observer (K V : Type) (q : ℕ) :=
  {p : V → OracleComp K Reply ℝ // ∀ v, (p v).QueryBound q ∧ Test (p v).run}

variable (addr : V → Nonce → K) (active : V → Bool)
    (step : V → Attempt Ticket → OracleComp K Reply V)
    (aux : ∀ v x, (step v x).QueryBound r)

private def askNext {m : ℕ} (i : Nonce) (p : SearchPlan K V (r+m)) : SearchPlan K V (r+(m+1)) :=
  ⟨fun v => .query (addr v i) fun a =>
    if (raw a).1 then p.1 v else step v (.success (i,(raw a).2)), by
    intro v
    apply OracleComp.QueryBound.query
    intro a
    split
    · exact p.2 v
    · exact (aux v _).mono (Nat.le_add_right _ _)⟩

private def plans : (m : ℕ) → Game (SearchPlan K V (r+m)) :=
  Nat.rec (motive := fun m => Game (SearchPlan K V (r+m)))
    (Game.pure ⟨fun v => step v .fatal, fun v => aux v .fatal⟩)
    fun _ rest => Game.uniform fun i => rest.map (askNext addr step aux i)

private def advance (p : SearchPlan K V q) (v : V) : OracleComp K Reply V :=
  if active v then p.1 v else .pure v

private theorem advance_bound (p : SearchPlan K V q) (v : V) : (advance active p v).QueryBound q := by
  delta advance
  split
  · exact p.2 v
  · exact .pure _ _

private def follow (v : V) (x : Attempt Ticket) (tail : V → OracleComp K Reply ℝ) :=
  (step v x).bind tail

private theorem plan_mean (m : ℕ) (tail : V → OracleComp K Reply ℝ) (v : V) (ω : Table K) :
    (plans addr step aux m).mean (fun p => (tail ((p.1 v).run ω)).run ω) =
      realOnce addr (fun u x => follow step u x tail) m v ω := by
  induction m with
  | zero =>
    change (Game.pure (⟨fun u => step u .fatal,fun u => aux u .fatal⟩ :
        SearchPlan K V r)).mean _ = ((step v .fatal).bind tail).run ω
    rw [Game.mean_pure,OracleComp.run_bind]
  | succ m ih =>
    change (Game.uniform fun i => (plans addr step aux m).map
      (askNext addr step aux i)).mean _ = average fun i =>
        inspect (fun u x => follow step u x tail)
          (realOnce addr (fun u x => follow step u x tail) m) i v (ω (addr v i)) ω
    rw [Game.mean_uniform]
    apply congrArg average
    funext i
    simp only [Game.map,Game.mean_bind,Game.mean_pure]
    change (plans addr step aux m).mean (fun p => (tail ((if (raw (ω (addr v i))).1 then
      p.1 v else step v (.success (i,(raw (ω (addr v i))).2))).run ω)).run ω) = _
    delta inspect
    by_cases fail : (raw (ω (addr v i))).1 = true
    · simpa only [ite_eq_left fail] using ih
    · simp only [ite_eq_right fail,Game.mean_const,follow,OracleComp.run_bind]

variable [DecidableEq K]

private def overrideAt (k : K) (a : Reply) (p : OracleComp K Reply X) :=
  OracleComp.rec (motive := fun _ => OracleComp K Reply X) (fun x => .pure x)
    (fun i _ ih => .query i fun u => ih (if i = k then a else u)) p

private theorem override_bound (k : K) (a : Reply) {p : OracleComp K Reply X}
    (bound : p.QueryBound q) : (overrideAt k a p).QueryBound q := by
  induction bound with
  | pure x q => exact .pure x q
  | query h ih => exact .query fun u => ih _

private theorem override_run (k : K) (a : Reply) (p : OracleComp K Reply X) (ω : Table K) :
    (overrideAt k a p).run ω = p.run (Function.update ω k a) := by
  induction p with
  | pure x => rfl
  | query i h ih =>
    change (overrideAt k a (h (if i = k then a else ω i))).run ω =
      (h (Function.update ω k a i)).run (Function.update ω k a)
    rw [ih,Function.update_apply]

private def resumeSearch (tail : Observer K V b) (x : Attempt Ticket) (v : V) :=
  if active v then
    match x with
    | .success t => overrideAt (addr v t.1) (respond t) (follow step v x tail.1)
    | _ => follow step v x tail.1
  else tail.1 v

omit [DecidableEq K] in
private theorem follow_test (tail : Observer K V b) (x : Attempt Ticket) (v : V) :
    Test (follow step v x tail.1).run := by
  intro ω
  simp only [follow,OracleComp.run_bind]
  exact (tail.2 _).2 _

private def prepend (tail : Observer K V b) (x : Attempt Ticket) : Observer K V (r+b) :=
  ⟨resumeSearch addr active step tail x, by
    intro v
    have bound : (follow step v x tail.1).QueryBound (r+b) :=
      chain (aux v x) (fun u => (tail.2 u).1)
    have test := follow_test step tail x v
    delta resumeSearch
    split
    · cases x with
      | success t =>
        refine ⟨override_bound _ _ bound, fun ω => ?_⟩
        rw [override_run]
        exact test _
      | fatal | retryable => exact ⟨bound,test⟩
    · exact ⟨(tail.2 v).1.mono (Nat.le_add_left _ _),(tail.2 v).2⟩⟩

private def gated (tail : Observer K V b) (v : V) (x : Attempt Ticket) :=
  if active v then follow step v x tail.1 else OracleComp.pure 0

omit [DecidableEq K] in
private theorem gated_zero (tail : Observer K V b) (v : V) (stop : ¬ active v = true)
    (ω : Table K) (m : ℕ) :
    realOnce addr (gated active step tail) m v ω = 0 := by
  induction m with
  | zero =>
    change (gated active step tail v .fatal).run ω = 0
    rw [gated,ite_eq_right stop]
    rfl
  | succ m ih =>
    change average (fun i => inspect (gated active step tail)
      (realOnce addr (gated active step tail) m) i v (ω (addr v i)) ω) = 0
    delta inspect
    simp only [ih,gated,ite_eq_right stop,OracleComp.run_pure',ite_self,
      average,Finset.sum_const_zero,zero_div]

omit [DecidableEq K] in
private theorem gated_real (tail : Observer K V b) (v : V) (go : active v = true)
    (ω : Table K) (m : ℕ) :
    realOnce addr (gated active step tail) m v ω =
      realOnce addr (fun u x => follow step u x tail.1) m v ω := by
  induction m with
  | zero =>
    change (gated active step tail v .fatal).run ω = _
    rw [gated,ite_eq_left go]
    rfl
  | succ m ih =>
    change average (fun i => inspect (gated active step tail)
      (realOnce addr (gated active step tail) m) i v (ω (addr v i)) ω) = average (fun i =>
      inspect (fun u x => follow step u x tail.1)
        (realOnce addr (fun u x => follow step u x tail.1) m) i v (ω (addr v i)) ω)
    apply congrArg average
    funext i
    delta inspect
    rw [ih,gated,ite_eq_left go]

private theorem gated_diff (tail : Observer K V b) (v : V) (ω : Table K) (m : ℕ) :
    (plans addr step aux m).mean (fun p => (tail.1 ((advance active p v).run ω)).run ω) -
      (search m).mean (fun x => (resumeSearch addr active step tail x v).run ω) =
    realOnce addr (gated active step tail) m v ω -
      (search m).mean (release addr (gated active step tail) v ω) := by
  by_cases go : active v = true
  · simp only [advance,ite_eq_left go,plan_mean,gated_real addr active step tail v go]
    congr 2
    funext x
    delta release
    cases x <;> simp only [resumeSearch,gated,ite_eq_left go,override_run]
  · have eq : release addr (gated active step tail) v ω = fun _ => 0 := by
      funext x
      delta release gated
      rw [ite_eq_right go]
      rfl
    rw [eq,gated_zero addr active step tail v go]
    simp only [advance,resumeSearch,ite_eq_right go,OracleComp.run_pure',Game.mean_const,sub_self]

private theorem same_diff [Fintype X] {f g h k : X → ℝ}
    (eq : ∀ x, f x - g x = h x - k x) :
    average f - average g = average h - average k := by
  simp only [average,← sub_div,← Finset.sum_sub_distrib]
  exact congrArg (fun c : ℝ => c / Fintype.card X) (Finset.sum_congr rfl fun x _ => eq x)

private theorem front [Fintype K] (injective : ∀ v, Function.Injective (addr v)) (m : ℕ)
    (prior : OracleComp K Reply V) (bound : prior.QueryBound q) (tail : Observer K V b) :
    |average (fun ω => (plans addr step aux m).mean fun p =>
        (tail.1 ((advance active p (prior.run ω)).run ω)).run ω) -
      average (fun ω => (search m).mean fun x =>
        (resumeSearch addr active step tail x (prior.run ω)).run ω)| ≤
      (m : ℝ) * (q + ((r+b : ℕ) : ℝ) + m) / 2^256 := by
  rw [same_diff (fun ω => gated_diff addr active step aux tail (prior.run ω) ω m)]
  apply only_selected addr _ prior injective bound
  · intro v x
    delta gated
    split
    · exact chain (aux v x) (fun u => (tail.2 u).1)
    · exact .pure _ _
  · intro v x
    delta gated
    split
    · exact follow_test step tail x v
    · exact fun _ => ⟨le_rfl,zero_le_one⟩

private def realLoop (m : ℕ) (finish : Observer K V b) : ℕ → V → Table K → ℝ :=
  Nat.rec (motive := fun _ => V → Table K → ℝ) (fun v => (finish.1 v).run)
    fun _ more v ω =>
      (plans addr step aux m).mean fun p => more ((advance active p v).run ω) ω

private def queryBudget (r b : ℕ) : ℕ → ℕ := Nat.rec b fun _ t => r+t

private theorem cost (n : ℕ) : queryBudget r b n = n*r + b := by
  induction n with
  | zero => simp [queryBudget]
  | succ n ih =>
    change r + queryBudget r b n = _
    rw [ih,Nat.succ_mul]
    omega

private def suffix (m : ℕ) (finish : Observer K V b) :
    (n : ℕ) → Game (Observer K V (queryBudget r b n)) :=
  Nat.rec (motive := fun n => Game (Observer K V (queryBudget r b n))) (Game.pure finish)
    fun _ rest => rest.bind fun tail => (search m).map (prepend addr active step aux tail)

private def selectedLoop (m : ℕ) (finish : Observer K V b) (n : ℕ) (v : V) (ω : Table K) :=
  (suffix addr active step aux m finish n).mean fun tail => (tail.1 v).run ω

private theorem unfold_selected (m : ℕ) (finish : Observer K V b) (n : ℕ) (v : V) (ω : Table K) :
    selectedLoop addr active step aux m finish (n+1) v ω =
      (suffix addr active step aux m finish n).mean fun tail =>
        (search m).mean fun x => (resumeSearch addr active step tail x v).run ω := by
  change ((suffix addr active step aux m finish n).bind fun tail =>
    (search m).map (prepend addr active step aux tail)).mean (fun t => (t.1 v).run ω) = _
  simp only [Game.mean_bind,Game.map,Game.mean_pure]
  rfl

private theorem selected_step (m : ℕ) (finish : Observer K V b) (n : ℕ) (v : V) (ω : Table K) :
    selectedLoop addr active step aux m finish (n+1) v ω =
      if active v then
        (search m).mean fun x =>
          let ω' := match x with
            | .success t => Function.update ω (addr v t.1) (respond t)
            | _ => ω
          selectedLoop addr active step aux m finish n ((step v x).run ω') ω'
      else selectedLoop addr active step aux m finish n v ω := by
  rw [unfold_selected]
  by_cases go : active v = true
  · rw [ite_eq_left go,commute]
    apply congrArg (search m).mean
    funext x
    cases x <;> simp only [resumeSearch,ite_eq_left go,override_run,follow,
      OracleComp.run_bind,selectedLoop]
  · simp only [resumeSearch,ite_eq_right go,Game.mean_const,selectedLoop]

omit [DecidableEq K] in
private theorem real_step (m : ℕ) (finish : Observer K V b) (n : ℕ) (v : V) (ω : Table K) :
    realLoop addr active step aux m finish (n+1) v ω =
      if active v then realOnce addr (fun u x => (step u x).bind fun y =>
        .pure (realLoop addr active step aux m finish n y ω)) m v ω
      else realLoop addr active step aux m finish n v ω := by
  change (plans addr step aux m).mean (fun p =>
    realLoop addr active step aux m finish n ((advance active p v).run ω) ω) = _
  by_cases go : active v = true
  · simp only [advance,ite_eq_left go]
    exact plan_mean addr step aux m
      (fun y => .pure (realLoop addr active step aux m finish n y ω)) v ω
  · simp only [advance,ite_eq_right go,OracleComp.run_pure',Game.mean_const]

private theorem stopped (m : ℕ) (finish : Observer K V b) (n : ℕ) (v : V)
    (stop : active v = false) (ω : Table K) :
    realLoop addr active step aux m finish n v ω = (finish.1 v).run ω ∧
    selectedLoop addr active step aux m finish n v ω = (finish.1 v).run ω := by
  induction n with
  | zero => exact ⟨rfl,Game.mean_pure finish (fun t => (t.1 v).run ω)⟩
  | succ n ih =>
    rw [real_step,selected_step,stop]
    exact ih

variable [Fintype K]

private theorem history (injective : ∀ v, Function.Injective (addr v))
    (m : ℕ) (finish : Observer K V b) (n : ℕ)
    (prior : OracleComp K Reply V) (bound : prior.QueryBound q) :
    |average (fun ω => realLoop addr active step aux m finish n (prior.run ω) ω) -
      average (fun ω => selectedLoop addr active step aux m finish n (prior.run ω) ω)| ≤
      (n : ℝ) * m * (q + (b : ℝ) + n * (r + (m : ℝ))) / 2^256 := by
  induction n generalizing prior q with
  | zero =>
    have eq (ω : Table K) : selectedLoop addr active step aux m finish 0 (prior.run ω) ω =
        realLoop addr active step aux m finish 0 (prior.run ω) ω :=
      Game.mean_pure finish (fun t => (t.1 (prior.run ω)).run ω)
    rw [funext eq,sub_self,abs_zero,Nat.cast_zero,zero_mul,zero_mul,zero_div]
  | succ n ih =>
    let u := fun (ω : Table K) (p : SearchPlan K V (r+m)) =>
      (advance active p (prior.run ω)).run ω
    let g := plans addr step aux m
    let h := suffix addr active step aux m finish n
    have first := mixed g
      (fun ω p => realLoop addr active step aux m finish n (u ω p) ω)
      (fun ω p => selectedLoop addr active step aux m finish n (u ω p) ω)
      (c := (n : ℝ) * m * (((q+(r+m) : ℕ) : ℝ) + (b : ℝ) + n * (r + (m : ℝ))) / 2^256)
      (fun p => by
        have hp := ih (prior.bind (advance active p)) (chain bound (advance_bound active p))
        simp only [OracleComp.run_bind] at hp
        exact hp)
    have second := mixed h
      (fun ω tail => g.mean fun p => (tail.1 (u ω p)).run ω)
      (fun ω tail => (search m).mean fun x =>
        (resumeSearch addr active step tail x (prior.run ω)).run ω)
      (fun tail => front addr active step aux injective m prior bound tail)
    have middle (ω : Table K) :
        g.mean (fun p => selectedLoop addr active step aux m finish n (u ω p) ω) =
        h.mean (fun tail => g.mean fun p => (tail.1 (u ω p)).run ω) :=
      commute g h fun p tail => (tail.1 (u ω p)).run ω
    rw [funext middle] at first
    have finishEq := funext fun ω =>
      unfold_selected addr active step aux m finish n (prior.run ω) ω
    rw [finishEq]
    refine ((abs_sub_le _ _ _).trans (add_le_add first second)).trans ?_
    rw [← add_div,cost]
    apply div_le_div_of_nonneg_right _ (by positivity)
    push_cast
    linarith [show 0 ≤ (n : ℝ) * m * m by positivity]

private theorem thirty_two (injective : ∀ v, Function.Injective (addr v))
    (finish : Observer K V b) (prior : OracleComp K Reply V) (bound : prior.QueryBound q) :
    |average (fun ω => realLoop addr active step aux 256 finish 32 (prior.run ω) ω) -
      average (fun ω => selectedLoop addr active step aux 256 finish 32 (prior.run ω) ω)| ≤
      8192 * (q + (b : ℝ) + 32 * (r + (256 : ℝ))) / 2^256 := by
  refine (history addr active step aux injective 256 finish 32 prior bound).trans ?_
  norm_num

private abbrev RetryState (X Y : Type) := X × Whiteout.Execution.Recorded Y ℕ

private def start (v : X) : RetryState X Y := (v,⟨.retryable,0⟩)

private def retrying (v : RetryState X Y) : Bool :=
  match v.2.outcome with
  | .retryable => true
  | _ => false

variable (attempt : X → ℕ → Ticket → OracleComp K Reply (X × Attempt Y))

private def record (v : RetryState X Y) (x : Attempt Ticket) :
    OracleComp K Reply (RetryState X Y) :=
  match x with
  | .success t => (fun y : X × Attempt Y => (y.1,⟨y.2,v.2.visible + 1⟩)) <$>
      attempt v.1 v.2.visible t
  | .fatal => .pure (v.1,⟨.fatal,v.2.visible + 1⟩)
  | .retryable => .pure (v.1,⟨.retryable,v.2.visible + 1⟩)

omit [DecidableEq K] [Fintype K] in
private theorem record_bound (limit : ∀ v i t, (attempt v i t).QueryBound r)
    (v : RetryState X Y) (x : Attempt Ticket) : (record attempt v x).QueryBound r := by
  cases x with
  | success t => exact (limit _ _ t).map
  | fatal | retryable => exact .pure _ _

private theorem retries (address : RetryState X Y → Nonce → K)
    (injective : ∀ v, Function.Injective (address v))
    (limit : ∀ v i t, (attempt v i t).QueryBound r)
    (finish : Observer K (RetryState X Y) b)
    (prior : OracleComp K Reply X) (bound : prior.QueryBound q) :
    |average (fun ω => realLoop address retrying (record attempt) (record_bound attempt limit)
        256 finish 32 (start (prior.run ω)) ω) -
      average (fun ω => selectedLoop address retrying (record attempt) (record_bound attempt limit)
        256 finish 32 (start (prior.run ω)) ω)| ≤
      8192 * (q + (b : ℝ) + 32 * (r + (256 : ℝ))) / 2^256 := by
  have h := thirty_two address retrying (record attempt) (record_bound attempt limit)
    injective finish (start <$> prior) bound.map
  simp only [OracleComp.run_map] at h
  exact h

end
end Whiteout.CoinRepeat
