import tests.Whiteout.CoinHistory
import tests.Whiteout.LawNonce

/-! # First passing work reply on a shared oracle table -/

namespace Whiteout.CoinSearch
open ProtogaLattice.RoK Whiteout.Privacy Whiteout.FiatShamir Whiteout.Retry
noncomputable section

run_cmd do
  for m in [`LawNonce,`CoinOracle,`CoinHistory] do
    let ns := Lean.mkPrivateNameCore (`tests.Whiteout ++ m) (`Whiteout ++ m)
    let hidden := if m == `LawNonce then [`programmed] else []
    Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns hidden :: s.openDecls }

private theorem nonce_card : Fintype.card Nonce = 2^256 := by
  have byte : Fintype.card UInt8 = 256 := by
    simpa using Fintype.card_congr (Equiv.ofBijective UInt8.toFin
      ⟨fun _ _ => UInt8.toFin_inj.mp, fun v => ⟨UInt8.ofFin v,rfl⟩⟩)
  change Fintype.card (List.Vector UInt8 32) = _
  rw [Fintype.card_congr (Equiv.vectorEquivFin UInt8 32), Fintype.card_fun,
    Fintype.card_fin, byte]
  rfl

private abbrev State (V : Type) := V × Option Ticket

private def result (x : Option Ticket) : Attempt Ticket :=
  (x.map Attempt.success).getD .fatal

private def first (n : Nonce) (x : Option Ticket) (r : Reply) : Option Ticket :=
  match x with
  | some t => some t
  | none => if (raw r).1 then none else some (n,(raw r).2)

variable {K V : Type} (addr : V → Nonce → K)

private def keyAt (n : Nonce) (s : State V) := addr s.1 n

private def step (n : Nonce) (s : State V) (r : Reply) :
    OracleComp K Reply (State V) :=
  .pure (s.1,first n s.2 r)

variable [DecidableEq K]

private theorem projection (f : Attempt Ticket → ℝ) (m : ℕ) (v : V) (ω : K → Reply)
    (x : Option Ticket) :
    programmed (keyAt addr) step (fun s _ => f (result s.2)) m (v,x) ω =
    (match x with
    | none => (search m).mean f
    | some t => f (.success t)) := by
  induction m generalizing ω x with
  | zero =>
    cases x with
    | none => exact (Game.mean_pure _ _).symm
    | some => rfl
  | succ m ih =>
    change average (fun n => average fun r =>
      programmed (keyAt addr) step (fun s _ => f (result s.2)) m (v,first n x r)
        (Function.update ω (addr v n) r)) = _
    cases x with
    | some t =>
      change _ = f (.success t)
      rw [← average_fixed (X := Nonce) (f (.success t))]
      apply congrArg average
      funext n
      rw [← average_fixed (X := Reply) (f (.success t))]
      apply congrArg average
      funext r
      exact ih _ (some t)
    | none =>
      change _ = (Game.uniform fun n => Game.uniform (choose (search m) n)).mean f
      rw [Game.mean_uniform]
      apply congrArg average
      funext n
      rw [Game.mean_uniform]
      apply congrArg average
      funext r
      rw [ih]
      delta choose
      rw [first]
      split_ifs
      · rfl
      · exact (Game.mean_pure _ _).symm

private theorem search_law (f : Attempt Ticket → ℝ) (m : ℕ) (v : V) (ω : K → Reply) :
    programmed (keyAt addr) step (fun s _ => f (result s.2)) m (v,none) ω =
      (search m).mean f :=
  projection addr f m v ω none

private abbrev Tape := List (Nonce × Reply)

private def tapeMean : ℕ → (Tape → ℝ) → ℝ :=
  Nat.rec (motive := fun _ => (Tape → ℝ) → ℝ) (fun f => f []) fun _ rest f =>
    average fun n => average fun r => rest fun tail => f ((n,r) :: tail)

private def execute (v : V) (x : Option Ticket) (ω : K → Reply) (tape : Tape) :=
  tape.foldl (fun s p =>
    (first p.1 s.1 p.2,Function.update s.2 (addr v p.1) p.2)) (x,ω)

private theorem tape_law (see : State V → (K → Reply) → ℝ) (m : ℕ) (v : V)
    (x : Option Ticket) (ω : K → Reply) :
    programmed (keyAt addr) step see m (v,x) ω =
      tapeMean m fun tape =>
        let last := execute addr v x ω tape
        see (v,last.1) last.2 := by
  induction m generalizing x ω with
  | zero => rfl
  | succ m ih =>
    change average (fun n => average fun r =>
        programmed (keyAt addr) step see m (v,first n x r)
          (Function.update ω (addr v n) r)) =
      average (fun n => average fun r => tapeMean m fun tape =>
        let last := execute addr v x ω ((n,r) :: tape)
        see (v,last.1) last.2)
    apply congrArg average
    funext n
    apply congrArg average
    funext r
    exact ih _ _

private theorem reply_saved (n : Nonce) (r : Reply) (passed : (raw r).1 = false) :
    r = respond (n,(raw r).2) := by
  have inj : Function.Injective raw :=
    (OracleLabel.fromBytes_bijective.comp OracleLabel.ofOctets_bijective).1
  apply inj
  rw [passing_reply]
  exact Prod.ext passed rfl

private theorem retains (v : V) (injective : Function.Injective (addr v))
    (tape : Tape) (distinct : (tape.map Prod.fst).Nodup)
    (x : Option Ticket) (ω : K → Reply)
    (saved : ∀ t, x = some t → t.1 ∉ tape.map Prod.fst ∧ ω (addr v t.1) = respond t) :
    ∀ t, (execute addr v x ω tape).1 = some t →
      (execute addr v x ω tape).2 (addr v t.1) = respond t := by
  induction tape generalizing x ω with
  | nil =>
    intro t selected
    exact (saved t selected).2
  | cons p tail ih =>
    rcases p with ⟨n,r⟩
    rw [List.map_cons, List.nodup_cons] at distinct
    refine ih distinct.2 (first n x r) (Function.update ω (addr v n) r) ?_
    intro t chosen
    cases x with
    | some u =>
      have h := saved t chosen
      rw [List.map_cons,List.mem_cons,not_or] at h
      exact ⟨h.1.2,(Function.update_of_ne (injective.ne h.1.1) _ _).trans h.2⟩
    | none =>
      cases e : (raw r).1 with
      | true => rw [first,e,ite_eq_left rfl] at chosen; contradiction
      | false =>
        rw [first,e,ite_eq_right (by decide : false ≠ true)] at chosen
        cases Option.some.inj chosen
        exact ⟨distinct.1,(Function.update_self _ _ _).trans (reply_saved n r e)⟩

private theorem selected_reply (v : V) (injective : Function.Injective (addr v))
    (tape : Tape) (distinct : (tape.map Prod.fst).Nodup) (ω : K → Reply) (t : Ticket)
    (chosen : (execute addr v none ω tape).1 = some t) :
    (execute addr v none ω tape).2 (addr v t.1) = respond t :=
  retains addr v injective tape distinct none ω (fun _ h => nomatch h) t chosen

variable [Fintype K]

private theorem table_bound (m : ℕ) (injective : ∀ v, Function.Injective (addr v))
    (prior : OracleComp K Reply V) {q : ℕ} (limit : prior.QueryBound q)
    (see : State V → (K → Reply) → ℝ) (test : ∀ s ω, 0 ≤ see s ω ∧ see s ω ≤ 1) :
    |average (fun ω => genuine (keyAt addr) step see m (prior.run ω,none) ω) -
      average (fun ω => programmed (keyAt addr) step see m (prior.run ω,none) ω)| ≤
      (m : ℝ) * ((q : ℝ) + m) / 2^256 := by
  let start : V → State V := fun v => (v,none)
  have bound := pure_history (keyAt addr) (fun n s r => (s.1,first n s.2 r)) see
    (fun s => injective s.1) test m (start <$> prior) limit.map
  dsimp only at bound
  rw [nonce_card] at bound
  rw [Nat.cast_pow, Nat.cast_ofNat] at bound
  simp only [OracleComp.run_map] at bound
  exact bound

private theorem full_table (injective : ∀ v, Function.Injective (addr v))
    (prior : OracleComp K Reply V) {q : ℕ} (limit : prior.QueryBound q)
    (see : State V → (K → Reply) → ℝ) (test : ∀ s ω, 0 ≤ see s ω ∧ see s ω ≤ 1) :
    |average (fun ω => genuine (keyAt addr) step see 256 (prior.run ω,none) ω) -
      average (fun ω => programmed (keyAt addr) step see 256 (prior.run ω,none) ω)| ≤
      256 * ((q : ℝ) + 256) / 2^256 := by
  have h := table_bound addr 256 injective prior limit see test
  rw [show ((256 : ℕ) : ℝ) = 256 by norm_num] at h
  exact h

private theorem projected_bound (injective : ∀ v, Function.Injective (addr v))
    (prior : OracleComp K Reply V) {q : ℕ} (limit : prior.QueryBound q)
    (f : Attempt Ticket → ℝ) (test : Test f) :
    |average (fun ω => genuine (keyAt addr) step (fun s _ => f (result s.2))
        256 (prior.run ω,none) ω) - (search 256).mean f| ≤
      256 * ((q : ℝ) + 256) / 2^256 := by
  have bound := full_table addr injective prior limit (fun s _ => f (result s.2))
    (fun _ _ => test _)
  have projected : (fun ω => programmed (keyAt addr) step (fun s _ => f (result s.2))
      256 (prior.run ω,none) ω) = (fun _ : K → Reply => (search 256).mean f) :=
    funext fun ω => search_law addr f 256 (prior.run ω) ω
  rw [projected,average_fixed] at bound
  exact bound

end
end Whiteout.CoinSearch
