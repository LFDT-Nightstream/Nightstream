import Batteries.Tactic.OpenPrivate
import W24CreateTranscript

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 750000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.HeaderReplay

open Exec
open Exec.Memory (F fieldModulus)
open private initial batch Batch sample words from W24CreateTranscript
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "E" => Fq2 fieldModulus 2
local notation "S" => Duplex.State fieldModulus

@[ext] structure Trace (counts : Fin 2 → ℕ) where
  alpha : (g : Fin 2) → Fin (counts g) → E
  gamma : Fin 2 → E
  beta : Fin 2 → E
  fresh : (g : Fin 2) → Fin (counts g) → E
  omega : E
  mu : E
  main : Fin 24 → E

variable {counts : Fin 2 → ℕ} {k : ℕ}

abbrev Tails (counts : Fin 2 → ℕ) := (g : Fin 2) → Fin (counts g) → Fin 7 → E

def Trace.coeff (d : Trace counts) (f : Tails counts) (g : Fin 2) :=
  (Factored.scan (fun i => Factored.freshRow (d.alpha g i) (d.fresh g i) (f g i)) 0).1

noncomputable def Trace.scalar (d : Trace counts) (a : Fin k → Fin 5 → E) (m : Fin 24 → Fin 2 → E) :=
  (Factored.scan (fun i => Factored.scalarRow (d.main i) (m i))
    (IVC.DirectFresh.combinedClaim a d.omega d.mu)).1

structure Matches (d d' : Trace counts) (f f' : Tails counts)
    (a a' : Fin k → Fin 5 → E) (m m' : Fin 24 → Fin 2 → E) : Prop where
  alpha : ∀ g, (∀ h : Fin 2, h.val < g.val → d.coeff f h = d'.coeff f' h) → d.alpha g = d'.alpha g
  gamma : ∀ g, (∀ h : Fin 2, h.val < g.val → d.coeff f h = d'.coeff f' h) → d.gamma g = d'.gamma g
  beta : ∀ g, (∀ h : Fin 2, h.val < g.val → d.coeff f h = d'.coeff f' h) → d.beta g = d'.beta g
  fresh : ∀ g, (∀ h : Fin 2, h.val < g.val → d.coeff f h = d'.coeff f' h) →
    ∀ i : Fin (counts g), (∀ j : Fin (counts g), j.val ≤ i.val → d.coeff f g j = d'.coeff f' g j) →
      d.fresh g i = d'.fresh g i
  omega : (∀ h, d.coeff f h = d'.coeff f' h) → a = a' → d.omega = d'.omega
  mu : (∀ h, d.coeff f h = d'.coeff f' h) → a = a' → d.mu = d'.mu
  main : (∀ h, d.coeff f h = d'.coeff f' h) → a = a' →
    ∀ i : Fin 24, (∀ j : Fin 24, j.val ≤ i.val → d.scalar a m j = d'.scalar a' m' j) →
      d.main i = d'.main i

private theorem prefix_eq {n d : ℕ} {x y : Fin n → Fin (d + 1) → E} (s : S)
    (i : Fin n) (h : ∀ j : Fin n, j.val ≤ i.val → x j = y j) :
    (replay x s).1 i = (replay y s).1 i := by
  induction n generalizing s with
  | zero => exact i.elim0
  | succ n ih =>
    cases i using Fin.cases with
    | zero => simp only [replay, Fin.cons_zero, h 0 le_rfl]
    | succ i =>
      simp only [replay, Fin.cons_succ, h 0 (Nat.zero_le _)]
      exact ih _ i (fun j hj => h j.succ (Nat.succ_le_succ hj))

variable {n : ℕ}

private def rows (s : S) (t : Fin n → Fin 7 → E) :=
  let b := batch s t
  (Factored.scan (fun i => Factored.freshRow (Batch.alpha b i) (Batch.rho b i) (t i)) 0).1

private def startRounds (n : ℕ) (s : S) := (sample (sample (Circuit.squeezeVs s (2 * n)).2).2).2

private theorem batch_scan (s : S) (t : Fin n → Fin 7 → E) :
    replay (rows s t) (startRounds n s) = (Batch.rho (batch s t), Batch.state (batch s t)) :=
  (freshRounds_scan (Batch.alpha (batch s t)) t (startRounds n s)).1

private theorem state_eq {s s' : S} {t t' : Fin n → Fin 7 → E}
    (hs : s = s') (h : rows s t = rows s' t') :
    Batch.state (batch s t) = Batch.state (batch s' t') := by
  subst s'
  have eq := congrArg (fun x => (replay x (startRounds n s)).2) h
  rw [batch_scan, batch_scan] at eq
  exact eq

private theorem rho_eq {s s' : S} {t t' : Fin n → Fin 7 → E}
    (hs : s = s') (i : Fin n) (h : ∀ j : Fin n, j.val ≤ i.val → rows s t j = rows s' t' j) :
    Batch.rho (batch s t) i = Batch.rho (batch s' t') i := by
  subst s'
  have eq := prefix_eq (startRounds n s) i h
  rw [batch_scan, batch_scan] at eq
  exact eq

private def start (s : S) (f : Tails counts) (g : Fin 2) : S :=
  if g = 0 then s else Batch.state (batch s (f 0))

private def finish (s : S) (f : Tails counts) (a : Fin k → Fin 5 → E) : S :=
  (List.ofFn a).foldl (fun u row => Circuit.absorbS u (words row))
    (Batch.state (batch (start s f 1) (f 1)))

private def trace (s : S) (f : Tails counts) (a : Fin k → Fin 5 → E) (m : Fin 24 → Fin 2 → E) :
    Trace counts :=
  let b := fun g => batch (start s f g) (f g)
  let (ω, u) := sample (finish s f a)
  let (μ, v) := sample u
  ⟨fun g => Batch.alpha (b g), fun g => Batch.gamma (b g),
    fun g => Batch.beta (b g), fun g => Batch.rho (b g),
    ω, μ, (scalarRounds m a ω μ v).1⟩

private theorem trace_eq (runs : Fin k → List F) (w : ByteArray) (f : Tails counts)
    (a : Fin k → Fin 5 → E) (m : Fin 24 → Fin 2 → E) (v : E) :
    (replayCreate counts Trace.mk runs w f a m v).1 = trace (initial counts runs w) f a m := by
  apply Trace.ext
  all_goals first | rfl | (funext g; fin_cases g <;> rfl)

attribute [local irreducible] Factored.scan replay

private theorem scalar_scan (s : S) (f : Tails counts)
    (a : Fin k → Fin 5 → E) (m : Fin 24 → Fin 2 → E) :
    (replay ((trace s f a m).scalar a m) (sample (sample (finish s f a)).2).2).1 =
      (trace s f a m).main := by
  have eq := (scalarRounds_scan m a (sample (finish s f a)).1 (sample (sample (finish s f a)).2).1
    (sample (sample (finish s f a)).2).2).1
  exact congrArg Prod.fst eq

private theorem matches_trace (s : S) (f f' : Tails counts)
    (a a' : Fin k → Fin 5 → E) (m m' : Fin 24 → Fin 2 → E) :
    Matches (trace s f a m) (trace s f' a' m') f f' a a' m m' := by
  let d := trace s f a m
  let d' := trace s f' a' m'
  have begin_eq (g : Fin 2) (prior : ∀ h : Fin 2, h.val < g.val → d.coeff f h = d'.coeff f' h) :
      start s f g = start s f' g := by
    unfold start
    split
    · rfl
    · exact state_eq (t := f 0) (t' := f' 0) (s := s) rfl (prior 0 (by omega))
  have end_eq (both : ∀ h, d.coeff f h = d'.coeff f' h) (same : a = a') :
      finish s f a = finish s f' a' := by
    unfold finish
    rw [same, state_eq (t := f 1) (t' := f' 1) (begin_eq 1 fun h _ => both h) (both 1)]
  constructor
  · intro g prior
    exact congrArg (fun u => Batch.alpha (batch u (f g))) (begin_eq g prior)
  · intro g prior
    exact congrArg (fun u => Batch.gamma (batch u (f g))) (begin_eq g prior)
  · intro g prior
    exact congrArg (fun u => Batch.beta (batch u (f g))) (begin_eq g prior)
  · intro g prior i before
    exact rho_eq (t := f g) (t' := f' g) (begin_eq g prior) i before
  · intro both same
    exact congrArg (fun u => (sample u).1) (end_eq both same)
  · intro both same
    exact congrArg (fun u => (sample (sample u).2).1) (end_eq both same)
  · intro both same i before
    rw [← scalar_scan, ← scalar_scan, end_eq both same]
    exact prefix_eq _ i before

theorem consistent (counts : Fin 2 → ℕ) (runs : Fin k → List F) {w w' : ByteArray}
    (hw : w = w') (f f' : Tails counts) (a a' : Fin k → Fin 5 → E)
    (m m' : Fin 24 → Fin 2 → E) (v v' : E) :
    Matches (replayCreate counts Trace.mk runs w f a m v).1
      (replayCreate counts Trace.mk runs w' f' a' m' v').1 f f' a a' m m' := by
  rw [hw, trace_eq, trace_eq]
  exact matches_trace _ _ _ _ _ _ _

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.HeaderReplay

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Native.HeaderReplay.consistent
