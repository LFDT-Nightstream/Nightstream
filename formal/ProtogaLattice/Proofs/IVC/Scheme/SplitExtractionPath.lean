import ProtogaLattice.Proofs.IVC.Scheme.Lemma17

/-!
# Replay of the reverse extraction path for a split final proof

HyperNova Appendix H.3, Lemma 18, and DR-018. The split decider supplies the final
pair of witnesses. Each subsequent response belongs to the preceding fold reached
by the earlier responses.
-/

namespace ProtogaLattice.Protocols.IVC.Pending

variable {T : Types} {P : Type} (S : Scheme T) (R : Relations T)

/-- At each pending fold, consume a valid response for that accepted fold. A finished
extraction consumes no further responses. -/
def ValidResponses : Pending T → List (T.RunningWitness × T.FreshWitness ⊕ T.Break) → Prop
  | _, [] => True
  | .done _, _ :: _ => False
  | .fold i z0 zi ws f, o :: rest =>
    f.Accepted S R ∧ f.Extracted R o ∧ ValidResponses
      ((Pending.fold i z0 zi ws f).advance S R o) rest

theorem path_of_good (hC : S.CircuitSound R) (c : Claim T P) (k : ℕ) (pending : Pending T)
    (good : pending.Good S R k c)
    (openings : ∀ f : FoldClaim T, f.folds < k → f.Accepted S R → ∃ o, f.Extracted R o) :
    ∃ (responses : List (T.RunningWitness × T.FreshWitness ⊕ T.Break)) (result : Extraction T),
      responses.length ≤ k ∧ ValidResponses S R pending responses ∧
      responses.foldl (Pending.advance S R) pending = .done result ∧ result.Valid S R c := by
  induction k generalizing pending with
  | zero =>
    cases pending with
    | done e => exact ⟨[],e,Nat.le_refl _,trivial,rfl,good⟩
    | fold i _ _ _ _ => exact False.elim (by have := good.1; have := good.2.1; omega)
  | succ k ih =>
    cases pending with
    | done e => exact ⟨[],e,Nat.zero_le _,trivial,rfl,good⟩
    | fold i z0 zi ws f =>
      have accepted := good.2.2.2.2.1
      obtain ⟨o,extracted⟩ := openings f (by have := good.2.1; have := good.2.2.2.1; omega) accepted
      have next := good_advance (o := o) hC good (by rintro _ _ _ _ _ eq; cases eq; exact extracted)
      obtain ⟨rest,result,length,valid,replay,terminal⟩ :=
        ih _ next (fun g bound => openings g (Nat.lt_succ_of_lt bound))
      exact ⟨o :: rest,result,Nat.succ_le_succ length,⟨accepted,extracted,valid⟩,replay,terminal⟩

/-- For a nonempty claim the split decider supplies the last step. The response list replays the remaining
reverse extraction and ends in a valid history, a state-hash collision, or a break. -/
theorem split_path (hC : S.CircuitSound R)
    (ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness) (c : Claim T P)
    (accepted : S.AcceptsSplit (fun n U u p => R.running (n - 1) U (ext n U u p).1 ∧
      R.fresh u (ext n U u p).2) c)
    (openings : ∀ f : FoldClaim T, f.folds < c.steps - 1 → f.Accepted S R → ∃ o, f.Extracted R o) :
    ∃ (responses : List (T.RunningWitness × T.FreshWitness ⊕ T.Break)) (result : Extraction T),
      responses.length ≤ c.steps - 1 ∧ ValidResponses S R (startSplit S R ext c) responses ∧
      responses.foldl (Pending.advance S R) (startSplit S R ext c) = .done result ∧ result.Valid S R c :=
  path_of_good S R hC c (c.steps - 1) _ (good_startSplit hC accepted (by omega)) openings

/-- For a one-step split claim, the decider's own witnesses yield the application
witness or the two colliding preimages found during the first advance. -/
theorem split_one (hC : S.CircuitSound R)
    (ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness) (c : Claim T P)
    (accepted : S.AcceptsSplit (fun n U u p => R.running (n - 1) U (ext n U u p).1 ∧
      R.fresh u (ext n U u p).2) c) (one : c.steps = 1) :
    (∃ w, startSplit S R ext c = .done (.history [w]) ∧ (Extraction.history [w]).Valid S R c) ∨
    ∃ x y, startSplit S R ext c = .done (.collision x y) ∧ x ≠ y ∧ S.hash x = S.hash y := by
  have good := good_startSplit (k := 0) hC accepted one.le
  cases path : startSplit S R ext c with
  | fold i z0 zi ws f =>
    rw [path] at good
    exact False.elim (by have := good.1; have := good.2.1; omega)
  | done result =>
    rw [path] at good
    cases result with
    | history ws =>
      have len : ws.length = 1 := good.1.trans one
      obtain ⟨w,rfl⟩ := List.length_eq_one_iff.mp len
      exact Or.inl ⟨w,rfl,good⟩
    | collision x y => exact Or.inr ⟨x,y,rfl,good⟩
    | broken b =>
      cases hp : c.proof with
      | none => simp [startSplit,hp] at path
      | some proof =>
        simp only [startSplit,hp,advance] at path
        split_ifs at path <;> cases path

end ProtogaLattice.Protocols.IVC.Pending
