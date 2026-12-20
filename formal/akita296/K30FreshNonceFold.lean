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

def supplied : Prop :=
  let i := t.run h (D.oracle M h)
  solves (key (app r s c) (List.ofFn s)) (baseImage r c s i.1) i.2.1

def returned : Prop :=
  let V := D.oracle M h
  let i := t.run h V
  let g := attach D b P c s t n
  ∃ f, g.run h V = some f ∧ Lane.project D b c s f = i.1 ∧
    Lane.read D b c s (g.queries h V) f = i.2.1 ∧ validOpening D b c s f i.2.1

theorem returns (reg : b.pcs s c = wrap P 0)
    (matchInput : supplied D c s t h M)
    (tickets : available D P (s, c) (key (app r s c) (List.ofFn s)) t (fun i => i.2.1) h M n) :
    returned D b P c s t n h M := by
  let A := key (app r s c) (List.ofFn s)
  let V := D.oracle M h
  let i := t.run h V
  let u := Local.proof D (wrap P n) (s, c) A i.2.1 i.2.2 h M
  obtain ⟨result, log⟩ := attach_run D b P c s t n h M
  refine ⟨extend D b c s i.1 u, ?_, project_extend D b c s i.1 u, ?_, matchInput⟩
  · rw [result]
    change (Local.output D (Local.prove D (wrap P n) (s, c) A i.2.1 i.2.2) h M).map _ = _
    rw [Local.run]
    rfl
  · have read := read_on D P (s, c) A i.2.1 n h i.2.2 M matchInput.1 tickets.2
      (t.queries h V) [] tickets.1 (by simp [clean])
    simp only [List.append_nil] at read
    rw [log]
    change Local.recover D (b.pcs s c) (s, c) A _ (baseImage r c s i.1)
      (Local.receipt (wrap P n) (s, c) A i.2.1 h) = _
    have ok : A *ᵥ i.2.1 = baseImage r c s i.1 := matchInput.2
    rw [← ok, reg]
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

variable {Ω : Type} [Fintype Ω] [Nonempty Ω]
    (row : Seed → Local.Pcs Root Proof Link) (prep : ∀ a, Ω → Prepare Root Proof Link K m r c a)

def submit (a : Seed) (w : Ω × Value) : FoldProgram D b c a :=
  attach D b (row a) c a (prep a w.1) w.2

private theorem sameSpace {α : Type} {i j : Fintype α} {f g : α → ℝ}
    (le : ∀ a, f a ≤ g a) :
    (𝔼 a ∈ @Finset.univ α i, f a) ≤ 𝔼 a ∈ @Finset.univ α j, g a := by
  rw [Subsingleton.elim i j]
  exact Finset.expect_le_expect fun a _ => le a

def readLoss : Event Root Proof (Value × Link) K m (Ω × Value) := fun w H N =>
  let p := prep w.1 w.2.1
  supplied D c w.1 p H N ∧ ¬ returned D b (row w.1) c w.1 p w.2.2 H N

theorem readLoss_le {q : ℕ} (reg : ∀ a, b.pcs a c = wrap (row a) 0)
    (small : m ≤ 3 * 2 ^ 16) (count : ∀ a ω, (prep a ω).Bounded q) :
    probability (readLoss D b c row prep) ≤ (q : ℝ) / 2 ^ 64 + 5 / 2 ^ 28 := by
  unfold probability
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_le Finset.univ_nonempty fun a _ => ?_
  rw [← Finset.univ_product_univ, Finset.expect_product]
  refine Finset.expect_le Finset.univ_nonempty fun ω _ => ?_
  refine le_trans ?_ (available_le D (row a) (a, c) (key (app r a c) (List.ofFn a)) (prep a ω)
    (fun i => i.2.1) small (count a ω))
  rw [Finset.expect_comm]
  refine sameSpace fun H => ?_
  rw [Finset.expect_comm]
  refine sameSpace fun N => sameSpace fun k => ?_
  split
  next fail =>
    exact le_of_eq (ite_eq_left (fun ready => fail.2
      (returns D b (row a) c a (prep a ω) k H N (reg a) fail.1 ready))).symm
  next => positivity

theorem missed {q : ℕ} (reg : ∀ a, b.pcs a c = wrap (row a) 0)
    (small : m ≤ 3 * 2 ^ 16) (count : ∀ a ω, (prep a ω).Bounded q) :
    probability (fun (w : Seed × Ω × Value) H N =>
      supplied D c w.1 (prep w.1 w.2.1) H N ∧
      foldMiss D b c (submit D b c row prep) w H N) ≤
      (q : ℝ) / 2 ^ 64 + 5 / 2 ^ 28 := by
  refine le_trans (probability_mono ?_) (readLoss_le D b c row prep reg small count)
  rintro ⟨a, ω, k⟩ H N ⟨ok, f, out, _, miss⟩
  refine ⟨ok, ?_⟩
  rintro ⟨g, run, _, read, exactRead⟩
  have eq : f = g := Option.some.inj (out.symm.trans run)
  subst f
  apply miss
  change validOpening D b c a g (Lane.read D b c a
    ((attach D b (row a) c a (prep a ω) k).queries H (D.oracle N H)) g)
  rw [read]
  exact exactRead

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
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.supplied
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.returned
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.returns
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.submit
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.readLoss
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.readLoss_le
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Nonce.missed
