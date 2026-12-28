import tests.Whiteout.CoinRepeat
import tests.Whiteout.PrivateAttempts
import tests.Whiteout.CoinAddress
import tests.Whiteout.CoinSelected

/-! # Retaining only the accepted ticket after counted retries -/

namespace Whiteout.CoinForget
open ProtogaLattice.RoK Whiteout.Privacy Whiteout.Retry Whiteout.FiatShamir
noncomputable section

run_cmd do
  for m in [`LawNonce,`PrivateLaw,`PrivateAttempts,`CoinOracle,`CoinSearch,`CoinErase,`CoinRepeat] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

variable {K V Y C : Type} {b q : ℕ}
private abbrev Result (Y : Type) := Counted (Ticket × Y)
private abbrev State (V Y C : Type) := (V × List C) × Result Y

variable (addr : V → C → ℕ → Nonce → K) (coins : Game C) (accept : V → C → Ticket → Option Y)
    (post : Observer K (V × Result Y) b)

private def tapes : ℕ → Game (List C) :=
  Nat.rec (motive := fun _ => Game (List C)) (Game.pure [])
    fun _ rest => coins.bind fun c => rest.map (List.cons c)

private def outcome (v : V) (c : C) (x : Attempt Ticket) : Attempt (Ticket × Y) :=
  match x with
  | .fatal => .fatal
  | .retryable => .retryable
  | .success t => match accept v c t with
    | none => .retryable
    | some y => .success (t,y)

private def trial (m : ℕ) (v : V) :=
  (search m).bind fun x => coins.map fun c => outcome accept v c x

private def fresh (v : V) (cs : List C) (k : ℕ) : State V Y C := ((v,cs),⟨.retryable,k⟩)

private def move (s : State V Y C) (x : Attempt Ticket) : OracleComp K Reply (State V Y C) :=
  match s.1.2 with
  | [] => .pure s
  | c :: cs => .pure ((s.1.1,cs),⟨outcome accept s.1.1 c x,s.2.visible + 1⟩)

private theorem move_bound (s : State V Y C) (x : Attempt Ticket) :
    (move (K := K) accept s x).QueryBound 0 := by
  delta move
  split <;> exact .pure _ _

attribute [local instance] Game.finite

private def seed : C := by
  classical
  have hn : Nonempty coins.tape := by
    by_contra h
    have : IsEmpty coins.tape := not_nonempty_iff.mp h
    have e := coins.coins.total
    simp at e
  exact coins.out (Classical.choice hn)

private def address (s : State V Y C) := addr s.1.1 (s.1.2.headD (seed coins)) s.2.visible

private def observe : Observer K (State V Y C) b :=
  ⟨fun s => post.1 (s.1.1,s.2),fun _ => post.2 _⟩

private def continueWith (v : V) (k : ℕ) (ω : Table K) (z : ℝ) (a : Attempt (Ticket × Y)) :=
  match a with
  | .retryable => z
  | .fatal => (post.1 (v,⟨.fatal,k+1⟩)).run ω
  | .success t => (post.1 (v,⟨.success t,k+1⟩)).run ω

private theorem contraction (v : V) (k : ℕ) (ω : Table K) (z z' : ℝ) (a : Attempt (Ticket × Y)) :
    |continueWith post v k ω z a - continueWith post v k ω z' a| ≤ |z-z'| := by
  cases a <;> simp [continueWith,abs_nonneg]

variable [DecidableEq K]

private def writeAt (v : V) (c : C) (k : ℕ) (ω : Table K) (x : Attempt Ticket) :=
  match x with
  | .success t => Function.update ω (addr v c k t.1) (respond t)
  | _ => ω

private def paths (m n : ℕ) (v : V) (k : ℕ) (ω : Table K) (cs : List C) :=
  selectedLoop (address addr coins) retrying (move accept) (move_bound accept) m (observe post)
    n (fresh v cs k) ω

private def allWrites (m n : ℕ) (v : V) (k : ℕ) (ω : Table K) :=
  (tapes coins n).mean (paths addr coins accept post m n v k ω)

private theorem one_path (m n : ℕ) (v : V) (k : ℕ) (ω : Table K) (c : C) (cs : List C) :
    paths addr coins accept post m (n+1) v k ω (c :: cs) =
      (search m).mean fun x =>
        let u := writeAt addr v c k ω x
        continueWith post v k u (paths addr coins accept post m n v (k+1) u cs) (outcome accept v c x) := by
  delta paths
  rw [selected_step,ite_eq_left (by rfl)]
  apply congrArg (search m).mean
  funext x
  let u := writeAt addr v c k ω x
  change selectedLoop (address addr coins) retrying (move accept) (move_bound accept) m (observe post)
    n ((v,cs),⟨outcome accept v c x,k+1⟩) u = _
  cases e : outcome accept v c x with
  | retryable => rfl
  | fatal | success _ =>
    exact (stopped _ _ _ _ _ _ _ _ rfl _).2

private def branch (m : ℕ) (v : V) (k : ℕ) (ω : Table K) (rest : C → Attempt Ticket → ℝ) :=
  (search m).mean fun x => coins.mean fun c =>
    continueWith post v k (writeAt addr v c k ω x) (rest c x) (outcome accept v c x)

private theorem all_step (m n : ℕ) (v : V) (k : ℕ) (ω : Table K) :
    allWrites addr coins accept post m (n+1) v k ω =
    branch addr coins accept post m v k ω (fun c x =>
      allWrites addr coins accept post m n v (k+1) (writeAt addr v c k ω x)) := by
  change (coins.bind fun c => (tapes coins n).map (List.cons c)).mean
    (paths addr coins accept post m (n+1) v k ω) = _
  simp only [Game.mean_bind,Game.map,Game.mean_pure,one_path]
  delta branch
  rw [commute (search m) coins]
  apply congrArg coins.mean
  funext c
  rw [commute (tapes coins n) (search m)]
  apply congrArg (search m).mean
  funext x
  cases outcome accept v c x <;> simp only [continueWith,Game.mean_const,allWrites]

variable (key : V → ℕ → Ticket → Y → K)
    (agree : ∀ v c k t y, accept v c t = some y → key v (k+1) t y = addr v c k t.1)

private def reported (v : V) (s : Result Y) : OracleComp K Reply ℝ :=
  match s.outcome with
  | .success (t,y) =>
    overrideAt (key v s.visible t y) (respond t) (post.1 (v,s))
  | _ => post.1 (v,s)

private theorem reported_test (v : V) (s : Result Y) :
    (reported post key v s).QueryBound b ∧ Test (reported post key v s).run := by
  have h := post.2 (v,s)
  delta reported
  split
  · refine ⟨override_bound _ _ h.1, fun ω => ?_⟩
    rw [override_run]
    exact h.2 _
  · exact h

private def seen (v : V) (k : ℕ) (ω : Table K) (s : Result Y) :=
  (reported post key v ⟨s.outcome,k+s.visible⟩).run ω

private def accepted (m n : ℕ) (v : V) (k : ℕ) (ω : Table K) :=
  (inner (trial coins accept m v) n).mean (seen post key v k ω)

include agree in
private theorem resume_law (m n : ℕ) (v : V) (k : ℕ) (ω : Table K) (x : Attempt Ticket) (c : C) :
    (resume (inner (trial coins accept m v) n) (outcome accept v c x)).mean
      (seen post key v k ω) =
    continueWith post v k (writeAt addr v c k ω x)
      (accepted coins accept post key m n v (k+1) ω) (outcome accept v c x) := by
  have again : (resume (inner (trial coins accept m v) n) .retryable).mean
      (seen post key v k ω) = accepted coins accept post key m n v (k+1) ω := by
    simp only [resume,Game.map,Game.mean_bind,Game.mean_pure,accepted]
    apply congrArg (inner (trial coins accept m v) n).mean
    funext s
    delta seen
    delta bump
    dsimp only
    rw [show k+(s.visible+1) = k+1+s.visible by omega]
  cases x with
  | fatal => exact Game.mean_pure _ _
  | retryable => exact again
  | success t =>
    cases e : accept v c t with
    | none => simpa only [outcome,e,continueWith] using again
    | some y =>
      simp only [outcome,e,resume,Game.mean_pure,seen,reported,
        override_run,continueWith,writeAt,agree v c k t y e]

include agree in
private theorem accepted_step (m n : ℕ) (v : V) (k : ℕ) (ω : Table K) :
    accepted coins accept post key m (n+1) v k ω =
    branch addr coins accept post m v k ω
      (fun _ _ => accepted coins accept post key m n v (k+1) ω) := by
  let g := trial coins accept m v
  change (g.bind (resume (inner g n))).mean (seen post key v k ω) = _
  rw [Game.mean_bind]
  dsimp only [g,trial]
  simp only [Game.mean_bind,Game.map,Game.mean_pure]
  exact congrArg (search m).mean (funext fun x =>
    congrArg coins.mean (funext fun c => resume_law addr coins accept post key agree m n v k ω x c))

private theorem ticket_gap (v : V) (k : ℕ) (c : C) (ω : Table K)
    (injective : Function.Injective (addr v c k))
    (p : OracleComp K Reply ℝ) (bound : p.QueryBound b) (test : Test p.run) :
    average (fun t : Ticket =>
      |p.run (Function.update ω (addr v c k t.1) (respond t)) - p.run ω|) ≤
      (b : ℝ) / 2^256 := by
  obtain ⟨_,sensitive⟩ := post_stable (addr v c k) injective p bound test
  rw [split_average,transpose (fun i t =>
    |p.run (Function.update ω (addr v c k i) (respond (i,t))) - p.run ω|)]
  apply avg_ceiling
  intro t
  have h := sensitive ω (respond (Classical.arbitrary Nonce,t))
  rw [nonce_card,Nat.cast_pow,Nat.cast_ofNat] at h
  exact h

private theorem ticket_mean (m n : ℕ) (v : V) (k : ℕ) (c : C) (ω : Table K)
    (injective : Function.Injective (addr v c k)) :
    average (fun t : Ticket =>
      |accepted coins accept post key m n v (k+1) (Function.update ω (addr v c k t.1) (respond t)) -
       accepted coins accept post key m n v (k+1) ω|) ≤ (b : ℝ) / 2^256 := by
  let g := inner (trial coins accept m v) n
  let f := fun (t : Ticket) s =>
    |seen post key v (k+1) (Function.update ω (addr v c k t.1) (respond t)) s -
      seen post key v (k+1) ω s|
  refine (avg_le (g := fun t => g.mean (f t)) (fun t => g.mean_error fun s => le_rfl)).trans ?_
  rw [switch g f]
  refine (g.mono (h := fun _ => (b : ℝ) / 2^256) ?_).trans_eq (g.mean_const _)
  intro s
  have h := reported_test post key v ⟨s.outcome,k+1+s.visible⟩
  exact ticket_gap addr v k c ω injective _ h.1 h.2

private theorem search_error (m n : ℕ) (v : V) (k : ℕ) (c : C) (ω : Table K)
    (injective : Function.Injective (addr v c k)) :
    (search m).mean (fun x =>
      |accepted coins accept post key m n v (k+1) (writeAt addr v c k ω x) -
       accepted coins accept post key m n v (k+1) ω|) ≤ (b : ℝ) / 2^256 := by
  rw [law]
  let f := accepted coins accept post key m n v (k+1)
  change (1/2:ℝ)^m * |f ω - f ω| + (1-(1/2:ℝ)^m) *
    average (fun t : Ticket => |f (Function.update ω (addr v c k t.1) (respond t)) - f ω|) ≤ _
  rw [sub_self,abs_zero,mul_zero,zero_add]
  refine (mul_le_of_le_one_left ?_ (sub_le_self _ (by positivity))).trans
    (ticket_mean addr coins accept post key m n v k c ω injective)
  exact div_nonneg (Finset.sum_nonneg fun _ _ => abs_nonneg _) (Nat.cast_nonneg _)

private theorem branch_error (m : ℕ) (v : V) (k : ℕ) (ω : Table K)
    (a d : C → Attempt Ticket → ℝ) {z : ℝ}
    (bound : ∀ c, (search m).mean (fun x => |a c x - d c x|) ≤ z) :
    |branch addr coins accept post m v k ω a - branch addr coins accept post m v k ω d| ≤ z := by
  delta branch
  rw [commute (search m) coins,commute (search m) coins]
  refine (coins.mean_error (e := fun _ => z) ?_).trans_eq (coins.mean_const _)
  intro c
  exact ((search m).mean_error (fun x => contraction post v k _ _ _ _)).trans (bound c)

include agree in
private theorem forget (injective : ∀ v c k, Function.Injective (addr v c k))
    (m n : ℕ) (v : V) (k : ℕ) (ω : Table K) :
    |allWrites addr coins accept post m n v k ω -
      accepted coins accept post key m n v k ω| ≤ (n : ℝ) * b / 2^256 := by
  induction n generalizing k ω with
  | zero =>
    have eq : allWrites addr coins accept post m 0 v k ω =
        accepted coins accept post key m 0 v k ω := by
      change (Game.pure []).mean (paths addr coins accept post m 0 v k ω) =
        (Game.pure (⟨.retryable,0⟩ : Result Y)).mean (seen post key v k ω)
      rw [Game.mean_pure,Game.mean_pure]
      exact Game.mean_pure (observe post) (fun t => (t.1 (fresh v [] k)).run ω)
    rw [eq,sub_self,abs_zero,Nat.cast_zero,zero_mul,zero_div]
  | succ n ih =>
    rw [all_step,accepted_step addr coins accept post key agree]
    let a := fun c x => allWrites addr coins accept post m n v (k+1) (writeAt addr v c k ω x)
    let d := fun c x => accepted coins accept post key m n v (k+1) (writeAt addr v c k ω x)
    let e := fun (_ : C) (_ : Attempt Ticket) => accepted coins accept post key m n v (k+1) ω
    have first := branch_error addr coins accept post m v k ω a d (fun c =>
      ((search m).mono (h := fun _ => (n : ℝ) * b / 2^256)
        (fun x => ih (k+1) (writeAt addr v c k ω x))).trans_eq ((search m).mean_const _))
    have second := branch_error addr coins accept post m v k ω d e
      (fun c => search_error addr coins accept post key m n v k c ω (injective v c k))
    refine ((abs_sub_le _ _ _).trans (add_le_add first second)).trans_eq ?_
    rw [Nat.cast_succ,add_mul,one_mul,add_div]

private def runReal (m n : ℕ) (v : V) (ω : Table K) :=
  (tapes coins n).mean fun cs =>
    realLoop (address addr coins) retrying (move accept) (move_bound accept) m (observe post)
      n (fresh v cs 0) ω

variable [Fintype K]

include agree in
private theorem compare (injective : ∀ v c k, Function.Injective (addr v c k)) (m n : ℕ)
    (prior : OracleComp K Reply V) (bound : prior.QueryBound q) :
    |average (fun ω => runReal addr coins accept post m n (prior.run ω) ω) -
      average (fun ω => accepted coins accept post key m n (prior.run ω) 0 ω)| ≤
    (n : ℝ) * m * (q + (b : ℝ) + n * m) / 2^256 + n * (b : ℝ) / 2^256 := by
  have first :
      |average (fun ω => runReal addr coins accept post m n (prior.run ω) ω) -
        average (fun ω => allWrites addr coins accept post m n (prior.run ω) 0 ω)| ≤
        (n : ℝ) * m * (q + (b : ℝ) + n * m) / 2^256 := by
    apply mixed (tapes coins n)
    intro cs
    let f := fun v : V => fresh (Y := Y) v cs 0
    have h := history (address addr coins) retrying (move accept) (move_bound accept)
      (fun s => injective _ _ _) m (observe post) n (f <$> prior) bound.map
    simp only [OracleComp.run_map,Nat.cast_zero,zero_add] at h
    exact h
  exact (abs_sub_le _ _ _).trans (add_le_add first (avg_gap fun ω =>
    forget addr coins accept post key agree injective m n (prior.run ω) 0 ω))

include agree in
private theorem counted (injective : ∀ v c k, Function.Injective (addr v c k))
    (prior : OracleComp K Reply V) (bound : prior.QueryBound q) :
    |average (fun ω => runReal addr coins accept post 256 32 (prior.run ω) ω) -
      average (fun ω => (inner (trial coins accept 256 (prior.run ω)) 32).mean fun s =>
        (reported post key (prior.run ω) s).run ω)| ≤
      (8192 * (q + (b : ℝ) + 8192) + 32 * b) / 2^256 := by
  have eq (v : V) (ω : Table K) : accepted coins accept post key 256 32 v 0 ω =
      (inner (trial coins accept 256 v) 32).mean fun s => (reported post key v s).run ω := by
    apply congrArg (inner (trial coins accept 256 v) 32).mean
    funext s
    simp only [seen,Nat.zero_add]
  have h := compare addr coins accept post key agree injective 256 32 prior bound
  rw [funext (fun ω => eq (prior.run ω) ω)] at h
  refine h.trans_eq ?_
  norm_num [add_div]

run_cmd do
  for m in [`CoinSelected,`CoinAddress,`LawJoint,`LawGeometry,`PrivateCompletion] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open scoped Classical

private theorem inner_congr {X : Type} {g h : Game (Attempt X)}
    (same : ∀ f, g.mean f = h.mean f) (n : ℕ) (f : Counted X → ℝ) :
    (inner g n).mean f = (inner h n).mean f := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    change (g.bind (resume (inner g n))).mean f = (h.bind (resume (inner h n))).mean f
    rw [Game.mean_bind,Game.mean_bind,same]
    apply congrArg h.mean
    funext x
    cases x with
    | fatal | success _ => rfl
    | retryable =>
      simp only [resume,Game.map,Game.mean_bind,Game.mean_pure]
      exact ih _

private def clip (cap : Ticket → Finset Y) (sample : V → C → Ticket → Option Y)
    (v : V) (c : C) (t : Ticket) : Option Y :=
  match sample v c t with
  | none => none
  | some y => if y ∈ cap t then some y else none

private theorem response_law (cap : Ticket → Finset Y) (sample : V → C → Ticket → Option Y)
    (out : V → Ticket → Game (Option Y))
    (realize : ∀ v t f, coins.mean (fun c => f (sample v c t)) = (out v t).mean f)
    (m : ℕ) (v : V) (f : Attempt (Ticket × Y) → ℝ) :
    (trial coins (clip cap sample) m v).mean f = (attempt (search m) cap (out v)).mean f := by
  delta trial attempt
  rw [Game.mean_bind,Game.mean_bind]
  apply congrArg (search m).mean
  funext x
  cases x with
  | fatal | retryable => simp only [Game.map,Game.mean_bind,Game.mean_pure,outcome,Game.mean_const]
  | success t =>
    simp only [Game.map,Game.mean_bind,Game.mean_pure]
    rw [← realize]
    apply congrArg coins.mean
    funext c
    simp only [outcome,clip,retain]
    cases sample v c t with
    | none => rfl
    | some y =>
      by_cases h : y ∈ cap t <;> simp only [h,ite_true,ite_false]

variable (build : V → C → ℕ → Nonce → Prefix)
    (rebuild : V → Out 1280 → Answer → Prefix) (pad : V → Out 1280)
    (extra : V → Selected → Whiteout.Native.ExtRing)

private def typed (v : V) (c : C) (k : ℕ) (i : Nonce) : Key := some (build v c k i)

private def restored (v : V) (k : ℕ) (t : Ticket) (p : LiftResponse) : Key :=
  some (rebuild v (pad v) (answer t p (extra v ⟨.success (t,p),k⟩)))

private def plain (v : V) (s : Selected) (ω : Oracle) : View :=
  (pad v,⟨match s.outcome with
    | .fatal => .fatal
    | .retryable => .retryable
    | .success (t,p) =>
      let a := answer t p (extra v s)
      .success (a,rebuild v (pad v) a,ω),s.visible⟩)

variable (watch : Observer Key (V × Selected) b) (see : V → View → ℝ)
    (reads : ∀ v s ω, (watch.1 (v,s)).run ω = see v (plain rebuild pad extra v s ω))

include reads in
private theorem joint_report (v : V) (s : Selected) (ω : Oracle) :
    (reported watch (restored rebuild pad extra) v s).run ω =
      (report ω (rebuild v) (pad v) s (extra v s)).mean (see v) := by
  rcases s with ⟨a,k⟩
  delta report reported
  rw [Game.mean_pure]
  cases a with
  | fatal | retryable => simp only [reads,plain]
  | success p =>
    rcases p with ⟨t,y⟩
    simp only [override_run,reads,plain,program,restored]

include reads in
private theorem joint (keep : OracleLabel.Label → Finset LiftResponse)
    (sample : V → C → Ticket → Option LiftResponse)
    (out : V → Ticket → Game (Option LiftResponse))
    (realize : ∀ v t f, coins.mean (fun c => f (sample v c t)) = (out v t).mean f)
    (written : ∀ v c k i, lastNonce (build v c k i) = i)
    (sameAddress : ∀ v c k t p, clip (capped keep) sample v c t = some p →
      rebuild v (pad v) (answer t p (extra v ⟨.success (t,p),k+1⟩)) = build v c k t.1)
    (prior : OracleComp Key Reply V) (bound : prior.QueryBound q) :
    |average (fun ω => runReal (typed build) coins (clip (capped keep) sample) watch
        256 32 (prior.run ω) ω) -
      average (fun ω => (inner (attempt (search 256) (capped keep) (out (prior.run ω))) 32).mean
        fun s => (report ω (rebuild (prior.run ω)) (pad (prior.run ω)) s
          (extra (prior.run ω) s)).mean (see (prior.run ω)))| ≤
      (8192 * (q + (b : ℝ) + 8192) + 32 * b) / 2^256 := by
  have inj (v : V) (c : C) (k : ℕ) : Function.Injective (typed build v c k) := by
    intro i j e
    exact (written v c k i).symm.trans
      ((congrArg lastNonce (Option.some.inj e)).trans (written v c k j))
  have h := counted (typed build) coins (clip (capped keep) sample) watch
    (restored rebuild pad extra) (fun v c k t p h => congrArg some (sameAddress v c k t p h))
    inj prior bound
  have eq (v : V) (ω : Oracle) :
      (inner (trial coins (clip (capped keep) sample) 256 v) 32).mean
        (fun s => (reported watch (restored rebuild pad extra) v s).run ω) =
      (inner (attempt (search 256) (capped keep) (out v)) 32).mean
        (fun s => (report ω (rebuild v) (pad v) s (extra v s)).mean (see v)) := by
    rw [inner_congr (response_law coins (capped keep) sample out realize 256 v)]
    apply congrArg (inner (attempt (search 256) (capped keep) (out v)) 32).mean
    funext s
    exact joint_report rebuild pad extra watch see reads v s ω
  rw [funext (fun ω => eq (prior.run ω) ω)] at h
  exact h

end
end Whiteout.CoinForget
