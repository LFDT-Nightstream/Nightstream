import tests.Whiteout.CoinSearch

/-! # Releasing only the selected work reply to a bounded continuation -/

namespace Whiteout.CoinErase
open ProtogaLattice.RoK Whiteout.Forking Whiteout.Privacy Whiteout.FiatShamir Whiteout.Retry
noncomputable section

run_cmd do
  for m in [`LawNonce,`CoinOracle,`CoinHistory,`CoinSearch] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

private theorem avg_le {X : Type} [Fintype X] {f g : X → ℝ} (h : ∀ x, f x ≤ g x) :
    average f ≤ average g :=
  div_le_div_of_nonneg_right (Finset.sum_le_sum fun x _ => h x) (Nat.cast_nonneg _)

private theorem avg_ceiling {X : Type} [Fintype X] [Nonempty X] {f : X → ℝ} {c : ℝ}
    (h : ∀ x, f x ≤ c) : average f ≤ c :=
  (avg_le (g := fun _ => c) h).trans_eq (average_fixed c)

private theorem avg_gap {X : Type} [Fintype X] [Nonempty X] {f g : X → ℝ} {c : ℝ}
    (h : ∀ x, |f x - g x| ≤ c) : |average f - average g| ≤ c :=
  (average_error (e := fun _ => c) h).trans_eq (average_fixed c)

private abbrev Table (K : Type) := K → Reply

variable {K V N : Type} [DecidableEq K] [Fintype N] (index : N → K)

private structure Stable (b : ℕ) (f : Table K → ℝ) : Prop where
  test : Test f
  change : ∀ ω a, average (fun n =>
    |f (Function.update ω (index n) a) - f ω|) ≤ (b : ℝ) / Fintype.card N

private theorem post_stable (injective : Function.Injective index) (p : OracleComp K Reply ℝ)
    {b : ℕ} (bound : p.QueryBound b) (test : Test p.run) : Stable index b p.run := by
  refine ⟨test, ?_⟩
  intro ω a
  let seen := fun n => if index n ∈ visited p ω then (1 : ℝ) else 0
  refine le_trans (b := average seen) (avg_le ?_) ?_
  · intro n
    dsimp only [seen]
    split
    · exact abs_sub_le_iff.mpr
        ⟨(sub_le_self _ (test _).1).trans (test _).2,
         (sub_le_self _ (test _).1).trans (test _).2⟩
    · next h => rw [unchanged p ω _ a h,sub_self,abs_zero]
  · let hit := Finset.univ.filter fun n => index n ∈ visited p ω
    have size : hit.card ≤ b :=
      (Finset.card_le_card_of_injOn index (fun _ h => (Finset.mem_filter.mp h).2)
        injective.injOn).trans (visited_le p ω bound)
    unfold average
    dsimp only [seen]
    rw [← Finset.sum_filter,Finset.sum_const,nsmul_eq_mul,mul_one]
    exact div_le_div_of_nonneg_right (Nat.cast_le.mpr size) (Nat.cast_nonneg _)

private theorem probe_stable [DecidableEq N] (injective : Function.Injective index) {b : ℕ}
    (f : Reply → Table K → ℝ) (good : ∀ a, Stable index b (f a)) (i : N) :
    Stable index (b+1) (fun ω => f (ω (index i)) ω) := by
  refine ⟨fun ω => (good _).test ω, ?_⟩
  intro ω a
  let c := ω (index i)
  let d := fun n => |f c (Function.update ω (index n) a) - f c ω|
  let e := fun n => d n + if n = i then (1 : ℝ) else 0
  refine (avg_le (g := e) ?_).trans ?_
  · intro n
    dsimp only [e]
    split
    · exact le_trans (b := (1 : ℝ)) (abs_sub_le_iff.mpr
        ⟨(sub_le_self _ ((good _).test _).1).trans ((good _).test _).2,
         (sub_le_self _ ((good _).test _).1).trans ((good _).test _).2⟩)
        (le_add_of_nonneg_left (abs_nonneg _))
    · next h => rw [Function.update_of_ne (injective.ne (Ne.symm h)),add_zero]
  · have eq : average e = average d + 1 / Fintype.card N := by
      unfold average
      dsimp only [e]
      rw [Finset.sum_add_distrib,add_div]
      rw [Fintype.sum_ite_eq' i (fun _ => (1 : ℝ))]
    rw [eq,Nat.cast_succ,add_div]
    exact add_le_add_left ((good c).change ω a) _

private theorem avg_stable [Nonempty N] {b : ℕ} (f : N → Table K → ℝ)
    (good : ∀ n, Stable index b (f n)) :
    Stable index b (fun ω => average fun n => f n ω) := by
  refine ⟨fun ω => test_average (fun n => (good n).test ω), ?_⟩
  intro ω a
  let e := fun n i => |f i (Function.update ω (index n) a) - f i ω|
  refine (avg_le (g := fun n => average (e n)) fun n =>
    average_error (fun i => le_rfl)).trans ?_
  rw [transpose e]
  exact avg_ceiling fun i => (good i).change ω a

variable (addr : V → Nonce → K) (post : V → Attempt Ticket → OracleComp K Reply ℝ)

private def inspect (more : V → Table K → ℝ) (n : Nonce) (v : V)
    (a : Reply) (ω : Table K) :=
  if (raw a).1 then more v ω else (post v (.success (n,(raw a).2))).run ω

private def realOnce : ℕ → V → Table K → ℝ :=
  Nat.rec (motive := fun _ => V → Table K → ℝ) (fun v => (post v .fatal).run)
    fun _ more v ω => average fun n => inspect post more n v (ω (addr v n)) ω

private theorem real_stable (injective : ∀ v, Function.Injective (addr v)) {r : ℕ}
    (aux : ∀ v x, (post v x).QueryBound r) (test : ∀ v x, Test (post v x).run)
    (m : ℕ) (v : V) : Stable (addr v) (r + m) (realOnce addr post m v) := by
  induction m with
  | zero => exact post_stable (addr v) (injective v) _ (aux v .fatal) (test _ _)
  | succ m ih =>
    apply avg_stable (addr v) (fun n ω =>
      inspect post (realOnce addr post m) n v (ω (addr v n)) ω)
    intro i
    apply probe_stable (addr v) (injective v) (inspect post (realOnce addr post m) i v)
    intro a
    by_cases fail : (raw a).1 = true
    · have eq : inspect post (realOnce addr post m) i v a = realOnce addr post m v :=
        funext fun _ => ite_eq_left fail
      rw [eq]
      exact ih
    · have eq : inspect post (realOnce addr post m) i v a =
          (post v (.success (i,(raw a).2))).run := funext fun _ => ite_eq_right fail
      rw [eq]
      exact post_stable (addr v) (injective v) _
        ((aux v _).mono (Nat.le_add_right _ _)) (test _ _)

private def release (v : V) (ω : Table K) (x : Attempt Ticket) : ℝ :=
  (post v x).run (match x with
    | .success t => Function.update ω (addr v t.1) (respond t)
    | _ => ω)

private def single (m : ℕ) (v : V) (ω : Table K) :=
  (search m).mean (release addr post v ω)

private def one (more : V → Table K → ℝ) (n : Nonce) (v : V) (ω : Table K) (a : Reply) :=
  if (raw a).1 then more v ω else release addr post v ω (.success (n,(raw a).2))

private theorem single_step (m : ℕ) (v : V) (ω : Table K) :
    single addr post (m+1) v ω =
      average fun n => average fun a => one addr post (single addr post m) n v ω a := by
  change (Game.uniform fun n => Game.uniform (choose (search m) n)).mean (release addr post v ω) = _
  rw [Game.mean_uniform]
  apply congrArg average
  funext n
  rw [Game.mean_uniform]
  apply congrArg average
  funext a
  delta choose one
  split
  · rfl
  · exact Game.mean_pure _ _

private theorem erase (more : V → Table K → ℝ) (v : V) (ω : Table K) {b : ℕ}
    (stable : Stable (addr v) b (more v)) :
    |average (fun n => average fun a =>
        inspect post more n v a (Function.update ω (addr v n) a)) -
      average (fun n => average fun a => one addr post more n v ω a)| ≤
      (b : ℝ) / Fintype.card Nonce := by
  rw [transpose (fun n a => inspect post more n v a (Function.update ω (addr v n) a)),
    transpose (fun n a => one addr post more n v ω a)]
  apply avg_gap
  intro a
  refine le_trans (average_error ?_) (stable.change ω a)
  intro n
  delta inspect one
  cases bit : (raw a).1 with
  | true =>
    rw [ite_eq_left rfl,ite_eq_left rfl]
  | false =>
    rw [ite_eq_right (by decide : false ≠ true),ite_eq_right (by decide : false ≠ true)]
    change |(post v (.success (n,(raw a).2))).run (Function.update ω (addr v n) a) -
      (post v (.success (n,(raw a).2))).run (Function.update ω (addr v n)
        (respond (n,(raw a).2)))| ≤ _
    rw [← reply_saved n a bit,sub_self,abs_zero]
    exact abs_nonneg _

variable [Fintype K] (prior : OracleComp K Reply V)

private theorem rotate (f : Table K → Nonce → Reply → ℝ) :
    average (fun ω => average (fun n => average (f ω n))) =
    average (fun n => average (fun a => average fun ω => f ω n a)) := by
  rw [transpose (fun ω n => average (f ω n))]
  apply congrArg average
  funext n
  exact transpose fun ω a => f ω n a

private theorem resume_gap (m : ℕ) {c : ℝ}
    (ih : |average (fun ω => realOnce addr post m (prior.run ω) ω) -
      average (fun ω => single addr post m (prior.run ω) ω)| ≤ c) :
    |average (fun ω => average fun n => average fun a =>
        one addr post (realOnce addr post m) n (prior.run ω) ω a) -
      average (fun ω => single addr post (m+1) (prior.run ω) ω)| ≤ c := by
  have eq : (fun ω => single addr post (m+1) (prior.run ω) ω) =
      (fun ω => average fun n => average fun a =>
        one addr post (single addr post m) n (prior.run ω) ω a) :=
    funext fun ω => single_step addr post m (prior.run ω) ω
  rw [eq,rotate (fun ω n a => one addr post (realOnce addr post m) n (prior.run ω) ω a),
    rotate (fun ω n a => one addr post (single addr post m) n (prior.run ω) ω a)]
  apply avg_gap
  intro n
  apply avg_gap
  intro a
  by_cases fail : (raw a).1 = true
  · simp only [one,ite_eq_left fail]
    exact ih
  · simp only [one,ite_eq_right fail,sub_self,abs_zero]
    exact (abs_nonneg _).trans ih

private theorem compare (injective : ∀ v, Function.Injective (addr v))
    {q r : ℕ} (bound : prior.QueryBound q)
    (aux : ∀ v x, (post v x).QueryBound r) (test : ∀ v x, Test (post v x).run) (m : ℕ) :
    |average (fun ω => realOnce addr post m (prior.run ω) ω) -
      average (fun ω => single addr post m (prior.run ω) ω)| ≤
      (m : ℝ) * (q + (r : ℝ) + m) / Fintype.card Nonce := by
  induction m with
  | zero =>
    have empty (ω : Table K) : single addr post 0 (prior.run ω) ω =
        realOnce addr post 0 (prior.run ω) ω :=
      Game.mean_pure Attempt.fatal (release addr post (prior.run ω) ω)
    rw [funext empty,sub_self,abs_zero,Nat.cast_zero,zero_mul,zero_div]
  | succ m ih =>
    let more := realOnce addr post m
    let branch := inspect post more
    have stable := real_stable addr post injective aux test m
    have range (n : Nonce) (v : V) (a : Reply) (ω : Table K) :
        0 ≤ branch n v a ω ∧ branch n v a ω ≤ 1 := by
      dsimp only [branch,inspect]
      split
      · exact (stable v).test ω
      · exact test _ _ _
    have first := nonce prior (fun n v => addr v n) injective bound branch range
    rw [transpose (fun n ω => branch n (prior.run ω) (ω (addr (prior.run ω) n)) ω),
      transpose (fun n ω => average fun a =>
        branch n (prior.run ω) a (Function.update ω (addr (prior.run ω) n) a))] at first
    have second := avg_gap fun ω =>
      erase addr post more (prior.run ω) ω (stable (prior.run ω))
    have third := resume_gap addr post prior m ih
    have joined := (abs_sub_le _ _ _).trans (add_le_add first second)
    refine ((abs_sub_le _ _ _).trans (add_le_add joined third)).trans ?_
    rw [← add_div,← add_div]
    apply div_le_div_of_nonneg_right _ (Nat.cast_nonneg _)
    push_cast
    linarith [Nat.cast_nonneg (α := ℝ) m]

private theorem only_selected (injective : ∀ v, Function.Injective (addr v))
    {q r : ℕ} (bound : prior.QueryBound q)
    (aux : ∀ v x, (post v x).QueryBound r) (test : ∀ v x, Test (post v x).run) (m : ℕ) :
    |average (fun ω => realOnce addr post m (prior.run ω) ω) -
      average (fun ω => (search m).mean (release addr post (prior.run ω) ω))| ≤
      (m : ℝ) * (q + (r : ℝ) + m) / 2^256 := by
  have h := compare addr post prior injective bound aux test m
  rw [nonce_card,Nat.cast_pow,Nat.cast_ofNat] at h
  exact h

end
end Whiteout.CoinErase
