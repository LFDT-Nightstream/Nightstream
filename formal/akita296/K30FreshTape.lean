import K30FreshSampling

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder

namespace Sampling

variable {K : Type} [Field K] {m n : ℕ}

open NightstreamFPrime.Spec.RandomOracle

variable {Addr Out : Type}

def logged (t : Tree Addr (Wire K m) K Out) (rev : List (Addr ⊕ Wire K m)) :=
  t.observe (fun qs x => .done (x, qs)) rev

omit [Field K] in
theorem logged_bound {t : Tree Addr (Wire K m) K Out} {q : ℕ} (bound : t.Bounded q) :
    (logged t []).Bounded q :=
  t.observe_bound _ bound (n := 0) (fun _ _ => .done _ _) []

variable [DecidableEq K] (decode : Cube m → Option Addr) (h : Addr → Ticket)

theorem ticket_log (t : Tree Addr (Wire K m) K Out) (rev : List (Addr ⊕ Wire K m))
    (s : Frame K m) (coins : ℕ → K) :
    let d := diagonal K decode h
    let p := compile decode (logged t rev) s (visible s.active d) coins
    ∃ qs, (p.run h).2 = rev.reverse ++ qs ∧ p.queries h = s.basis.access decode qs := by
  dsimp only
  induction t generalizing rev s coins with
  | done out => exact ⟨[], (List.append_nil _).symm, rfl⟩
  | ticket p next ih =>
    obtain ⟨qs, res, order⟩ := ih (h p) (.inl p :: rev) s (coins ∘ Nat.succ)
    refine ⟨.inl p :: qs, ?_, ?_⟩
    · simpa only [logged, Tree.observe, compile, OracleComp.run, List.reverse_cons,
        List.append_assoc, List.singleton_append] using res
    · exact congrArg (List.cons p) order
  | extra z next ih =>
    rw [logged, Tree.observe, compile]
    let _ : DecidableEq (Cube m) := @LinearOrder.toDecidableEq (Cube m) (cubeOrder m)
    have active : (s.basis.pivot z).toFinset ∪ s.active = (s.extend z).active := by
      ext i
      simp [Frame.extend]
    rw [(probe_visible decode (s.basis.pivot z) s.active h _).1,
      (probe_visible decode (s.basis.pivot z) s.active h _).2, active]
    let d := visible (s.extend z).active (diagonal K decode h)
    have nextLog (y : K) (u : Frame K m) (ba : u.basis = s.basis.next z)
        (act : u.active = (s.extend z).active) :
        let p := compile decode (logged (next y) (.inr z :: rev)) u d (coins ∘ Nat.succ)
        ∃ qs, (p.run h).2 = rev.reverse ++ qs ∧
          ((s.basis.pivot z).bind decode).toList ++ p.queries h =
            s.basis.access decode qs := by
      obtain ⟨qs, res, order⟩ := ih y (.inr z :: rev) u (coins ∘ Nat.succ)
      rw [act] at res order
      rw [ba] at order
      refine ⟨.inr z :: qs, ?_, ?_⟩
      · simpa only [List.reverse_cons, List.append_assoc, List.singleton_append] using res
      · exact congrArg (List.append _) order
    cases s.pivot z with
    | none => exact nextLog _ (s.extend z) rfl rfl
    | some ij =>
      obtain ⟨i, j⟩ := ij
      exact nextLog _ (s.insert z i j (coins 0)) rfl rfl

theorem access (t : Tree Addr (Wire K m) K Out) (coins : Fin n → K) :
    let p := sampler decode (logged t []) coins
    p.queries h = (Basis.empty K m).access decode (p.run h).2 := by
  obtain ⟨qs, eq, order⟩ := ticket_log decode h t [] (Frame.empty K m) (pad coins)
  have vac : visible (Frame.empty K m).active (diagonal K decode h) = 0 := by
    funext i
    simp [Frame.empty, visible]
  rw [vac, List.reverse_nil, List.nil_append] at eq
  rw [vac, ← eq] at order
  exact order

theorem original [Fintype K] {t : Tree Addr (Wire K m) K Out} {q : ℕ}
    (bound : t.Bounded q) (f : Out → List (Addr ⊕ Wire K m) → ℝ) :
    (𝔼 M,
      let view := evaluate M (diagonal K decode h)
      f (t.run h view) (t.queries h view)) =
      𝔼 coins : Fin q → K,
        let o := (sampler decode (logged t []) coins).run h
        f o.1 o.2 := by
  simpa only [logged, Tree.observe_run, List.reverse_nil, List.nil_append, Tree.run] using
    distribution decode h (logged_bound bound) (fun x => f x.1 x.2)

end Sampling

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.logged
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.logged_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.ticket_log
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.access
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Sampling.original
