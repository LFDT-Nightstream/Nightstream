import K30FreshBatch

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

attribute [local instance] cubeOrder pointSpace
attribute [local irreducible] Application.lane

namespace Batch

open ChangeLane Lane

variable {Root Proof Link K : Type} {m : ℕ} [Field K] {r : Change.Programs}
    (D : Setup Root Proof Link K m) (b : Model r Root Proof Link (D.acc 0))
    {Ω : Type}

def layout (m : ℕ) : Position × Fin (32 * m + 1) ≃ Fin (8 * (32 * m + 1)) :=
  (Equiv.prodCongr (@finProdFinEquiv 4 2) (Equiv.refl _)).trans finProdFinEquiv

abbrev Records := Position → Option (Local.Record D)

variable (s : Seed)

def packet (out : Results D b s) (i : Position) : Local.Packet D :=
  ((base D b i.1 s).choose 2 i.2.val (admitted D b i.1 s (out i.1))).map
    (Local.present D b i.1 s)

def point (out : Results D b s) (j : Fin (8 * (32 * m + 1))) : Wire K m :=
  let ij := (layout m).symm j
  match packet D b s out ij.1 with
  | none => 0
  | some u => Local.readCurve D u ij.2

def records (xs : Local.Transcript Root Proof Link K m) (out : Results D b s)
    (reply : Fin (8 * (32 * m + 1)) → K) : Records D :=
  fun i => (packet D b s out i).map fun u => ⟨xs, u, fun j => reply (layout m (i, j))⟩

variable (t : Program D b s)

def monitor := Tree.observe (fun xs out =>
  Tree.sample (point D b s out) (records D b s xs out)) t []

theorem monitor_bound {q : ℕ} (count : t.Bounded q) :
    (monitor D b s t).Bounded (q + 8 * (32 * m + 1)) :=
  Tree.observe_bound _ _ count (fun _ _ => Tree.sample_bound _ _) []

theorem original_prefix (h : H Root Proof Link) (V : Wire K m → K) :
    (t.queries h V).IsPrefix ((monitor D b s t).queries h V) := by
  rw [monitor, Tree.observe_log]
  exact ⟨_, rfl⟩

variable (p : Family D b Ω) (w : Seed × Ω) (h : H Root Proof Link) (M : Randomness K m)

theorem record_at (i : Position) :
    (monitor D b w.1 (p w.1 w.2)).run h (D.oracle M h) i =
    (reporter D b i.1 w.1 i.2 (lane D b p i.1 w.1 w.2)).run h (D.oracle M h) := by
  obtain ⟨out, log⟩ := lane_run D b p w h (D.oracle M h) i.1
  rw [monitor, Tree.observe_run, Tree.sample_run, List.reverse_nil, List.nil_append,
    reporter, Local.monitor_run, Local.result, local_log, log, Local.output,
    localTurn, Tree.observe_run, Tree.run, out]
  let z := (p w.1 w.2).run h (D.oracle M h)
  let xs := (p w.1 w.2).queries h (D.oracle M h)
  change records D b w.1 xs z _ i = (packet D b w.1 z i).map _
  simp only [records, point, Equiv.symm_apply_apply]
  cases packet D b w.1 z i with
  | none => rfl
  | some u =>
    simp only [Option.map_some, Option.some.injEq, Local.readCurve, xs]
    unfold Curve.honest
    rfl

variable [DecidableEq K]

def flagged (out : Records D) : Prop :=
  ∃ i : Position, Local.notice D (b.pcs s i.1) (s, i.1)
    (key (app r s i.1) (List.ofFn s)) (out i)

theorem flagged_iff :
    flagged D b w.1 ((monitor D b w.1 (p w.1 w.2)).run h (D.oracle M h)) ↔
      reported D b p w h M := by
  unfold flagged reported
  refine exists_congr fun i => ?_
  rw [record_at]
  rfl

def draw (q : ℕ) (coins : Fin (q + 8 * (32 * m + 1)) → K) :=
  Sampling.sampler D.decode (monitor D b s t) coins

theorem draw_bound {q : ℕ} (count : t.Bounded q) (coins : Fin (q + 8 * (32 * m + 1)) → K) :
    (draw D b s t q coins).QueryBound (q + 8 * (32 * m + 1)) :=
  Sampling.sampler_bound D.decode (monitor_bound D b s t count) coins

variable [Fintype K] [Finite Root] [Finite Proof] [Finite Link] [Fintype Ω]

def rate (q : ℕ) : ℝ :=
  𝔼 x : Seed × Ω, 𝔼 a : H Root Proof Link, 𝔼 coins,
    if flagged D b x.1 ((draw D b x.1 (p x.1 x.2) q coins).run a) then (1 : ℝ) else 0

theorem rate_eq {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q) :
    rate D b p q = probability (reported D b p) := by
  refine Finset.expect_congr rfl fun x _ => Finset.expect_congr rfl fun a _ => ?_
  refine (Sampling.distribution D.decode a (monitor_bound D b x.1 (p x.1 x.2) (count x.1 x.2))
    (fun out => if flagged D b x.1 out then (1 : ℝ) else 0)).symm.trans ?_
  exact Finset.expect_congr rfl fun N _ => if_congr (flagged_iff D b p x a N) rfl rfl

theorem finite_reduction [Nonempty Ω] {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q)
    (budget : q + 16 ≤ 2 ^ 40) :
    probability (lost D b p) ≤ rate D b p q + 1 / 2 ^ 23 := by
  rw [rate_eq D b p count]
  exact reduction D b p count budget

theorem bound [Nonempty Ω] {q : ℕ} (count : ∀ s ω, (p s ω).Bounded q)
    (budget : q + 16 ≤ 2 ^ 40) (cap : rate D b p q ≤ 5 / 2 ^ 23) :
    probability (lost D b p) ≤ 6 / 2 ^ 23 ∧ probability (lost D b p) < 1 / 2 ^ 20 := by
  have h := (finite_reduction D b p count budget).trans (add_le_add cap le_rfl)
  exact ⟨h.trans (by norm_num), h.trans_lt (by norm_num)⟩

end Batch

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.layout
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.Records
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.packet
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.point
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.records
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.monitor
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.monitor_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.original_prefix
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.record_at
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.flagged
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.flagged_iff
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.draw
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.draw_bound
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.rate
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.rate_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.finite_reduction
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Batch.bound
