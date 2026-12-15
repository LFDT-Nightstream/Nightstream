import K30FreshNonceAdaptive
import K30FreshLift

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 1024

namespace ProtogaLattice.Akita.K30.Fresh

open Exec Exec.IVC Exec.IVC.AdaptiveFoldGame Math Relations Protocols Protocols.IVC
open scoped Matrix
attribute [local instance] Circuit.fact_nonSquare_v1

noncomputable section

namespace Arithmetic

open Classical
open scoped BigOperators

attribute [local instance] cubeOrder pointSpace
attribute [local irreducible] Application.lane Fresh.encode Tree.gather

namespace Nonce

open ChangeLane Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof (Value × Link) K m)
    (b : Model r Root Proof (Value × Link) (D.acc 0))
    (P : Local.Pcs Root Proof Link) (c : Fin 4) (s : Seed)

abbrev Plan (r : Change.Programs) (c : Fin 4) (s : Seed) (K : Type) (m : ℕ) :=
  BaseFold r c s × Unmix.Vector × Curve.State K m

abbrev Prepare (Root Proof Link K : Type) (m : ℕ) (r : Change.Programs) (c : Fin 4) (s : Seed) :=
  Domain.Prover (PCS.Tag Root (Value × Link)) (Proof × Proof) K m (Plan r c s K m)

variable (t : Prepare Root Proof Link K m r c s) (n : Value)

def issue (i : Plan r c s K m) : Local.Algorithm D :=
  Local.prove D (wrap P n) (s, c) (key (app r s c) (List.ofFn s)) i.2.1 i.2.2

def attach : FoldProgram D b c s :=
  Tree.observe (fun _ i => Tree.observe (fun _ u => .done (u.map (extend D b c s i.1)))
    (issue D P c s n i) []) t []

theorem attach_bound {q : ℕ} (count : t.Bounded q) :
    (attach D b P c s t n).Bounded (q + (2 ^ 29 + (32 * m + 1))) :=
  Tree.observe_bound _ t count (fun _ _ =>
    Tree.observe_bound _ _ (Local.bounded ..) (n := 0) (fun _ _ => .done _ _) []) []

variable (h : H Root Proof (Value × Link)) (M : Randomness K m)

theorem attach_run :
    let V := D.oracle M h
    let i := t.run h V
    let u := issue D P c s n i
    let g := attach D b P c s t n
    g.run h V = (Local.output D u h M).map (extend D b c s i.1) ∧
    g.queries h V = t.queries h V ++ Local.packetLog D u h M := by
  simp only [attach, Tree.observe_run, Tree.observe_log, Tree.run, Tree.queries,
    Local.output, Local.packetLog, List.append_nil, and_self]

variable [DecidableEq K]

def preserved : Prop :=
  let V := D.oracle M h
  let i := t.run h V
  let A := key (app r s c) (List.ofFn s)
  baseAccepted r c s i.1 → solves A (baseImage r c s i.1) i.2.1 → Curve.accepts V i.2.2 →
    let g := attach D b P c s t n
    ∃ f, g.run h V = some f ∧ Lane.project D b c s f = i.1 ∧ f.running.2 = i.2.2 ∧
      f.folded.2 ≠ none ∧ f.Accepted (verifier D b c s) (relationsAt D b c s h M) ∧
      Lane.read D b c s (g.queries h V) f = i.2.1

theorem preserve (reg : b.pcs s c = wrap P 0)
    (ok : keeps D P (s, c) (key (app r s c) (List.ofFn s)) t (fun i => i.2.1) h M n) :
    preserved D b P c s t n h M := by
  intro baseValid known prior
  let i := t.run h (D.oracle M h)
  obtain ⟨u, out, image, old, nonempty, valid, read⟩ :=
    ok known.1 i.2.2 M [] prior (by simp [clean])
  have same : u.image = baseImage r c s i.1 := image.trans known.2
  obtain ⟨result, log⟩ := attach_run D b P c s t n h M
  rw [← reg] at valid read
  simp only [List.append_nil, same] at read
  refine ⟨extend D b c s i.1 u, ?_, project_extend D b c s i.1 u, old, nonempty,
    extend_accepted D b c s i.1 h M baseValid u same valid, ?_⟩
  · rw [result]
    change (Local.output D (issue D P c s n i) h M).map _ = _
    exact congrArg (Option.map (extend D b c s i.1)) out
  · rw [log]
    exact read

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype K]

theorem adaptive_attach {q : ℕ} (reg : b.pcs s c = wrap P 0) (small : m ≤ 3 * 2 ^ 16)
    (count : t.Bounded q) (budget : q + (2 ^ 29 + (32 * m + 1)) + 16 ≤ 2 ^ 40) :
    (𝔼 a, 𝔼 N, 𝔼 k, if ¬ preserved D b P c s t k a N then (1 : ℝ) else 0) ≤ 21 / 2 ^ 28 := by
  refine le_trans ?_ (adaptive_read D P (s, c) (key (app r s c) (List.ofFn s))
    t (fun i => i.2.1) small count (by omega))
  refine Finset.expect_le_expect fun a _ => Finset.expect_le_expect fun N _ =>
    Finset.expect_le_expect fun k _ => ?_
  split
  next bad =>
    rw [ite_eq_left (fun ok => bad (preserve D b P c s t k a N reg ok))]
  next => positivity

end Nonce

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.Plan
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.Prepare
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.issue
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.attach
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.attach_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.attach_run
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.preserved
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.preserve
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.adaptive_attach
