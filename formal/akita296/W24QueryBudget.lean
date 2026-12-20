import W24ShortRun

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.Run

variable {K R M D A : Type}

/-- One counter shared by challenge and terminal digest calls on every branch. -/
inductive Total : Run K R M D A → ℕ → Prop
  | done (out : A) (n : ℕ) : Total (.done out) n
  | challenge (key : K) (next : R → Run K R M D A) (n : ℕ)
      (each : ∀ r, Total (next r) n) : Total (.challenge key next) (n + 1)
  | digest (key : M) (next : D → Run K R M D A) (n : ℕ)
      (each : ∀ d, Total (next d) n) : Total (.digest key next) (n + 1)

variable {p : Run K R M D A} {n m q d : ℕ}

theorem Total.separate (h : p.Total n) : p.Bound n n := by
  induction h with
  | done => exact .done _ _ _
  | challenge key next n _ ih =>
    exact .challenge key next n (n + 1) fun r => (ih r).mono le_rfl (Nat.le_succ n)
  | digest key next n _ ih =>
    exact .digest key next (n + 1) n fun r => (ih r).mono (Nat.le_succ n) le_rfl

theorem Total.length_le (h : p.Total n) (fs : K → R) (hash : M → D) :
    (p.trace fs hash).length ≤ n := by
  induction h with
  | done => exact Nat.zero_le _
  | challenge key _ _ _ ih => exact Nat.succ_le_succ (ih (fs key))
  | digest key _ _ _ ih => exact Nat.succ_le_succ (ih (hash key))

theorem Bound.total (lim : p.Bound q d) : p.Total (q + d) := by
  induction lim with
  | done => exact .done _ _
  | challenge _ _ _ _ _ ih =>
    rw [Nat.succ_add]
    exact .challenge _ _ _ ih
  | digest _ _ _ _ _ ih => exact .digest _ _ _ ih

theorem Total.mono (h : p.Total n) (le : n ≤ m) : p.Total m := by
  induction h generalizing m with
  | done => exact .done _ _
  | challenge key next _ _ ih =>
    cases m with
    | zero => contradiction
    | succ m => exact .challenge key next m fun r => ih r (Nat.le_of_succ_le_succ le)
  | digest key next _ _ ih =>
    cases m with
    | zero => contradiction
    | succ m => exact .digest key next m fun r => ih r (Nat.le_of_succ_le_succ le)

variable (p : Run K R M D A) (fallback : A) (n : ℕ)

/-- Return the fallback just before the first query beyond the shared budget. -/
def cutoff (p : Run K R M D A) (fallback : A) (n : ℕ) : Run K R M D A :=
  match p, n with
  | .done out, _ => .done out
  | .challenge _ _, 0 | .digest _ _, 0 => .done fallback
  | .challenge key next, k + 1 => .challenge key fun r => (next r).cutoff fallback k
  | .digest key next, k + 1 => .digest key fun d => (next d).cutoff fallback k

theorem cutoff_total : (p.cutoff fallback n).Total n := by
  induction p generalizing n with
  | done => rw [cutoff]; exact .done _ _
  | challenge key next ih =>
    cases n with
    | zero => rw [cutoff]; exact .done _ _
    | succ n => rw [cutoff]; exact .challenge _ _ _ fun r => ih r n
  | digest key next ih =>
    cases n with
    | zero => rw [cutoff]; exact .done _ _
    | succ n => rw [cutoff]; exact .digest _ _ _ fun d => ih d n

variable (fs : K → R) (hash : M → D)

theorem trace_cutoff :
    (p.cutoff fallback n).trace fs hash = (p.trace fs hash).take n := by
  induction p generalizing n with
  | done => simp [cutoff, trace]
  | challenge _ _ ih | digest _ _ ih =>
    cases n <;> simp [cutoff, trace, ih]

theorem eval_cutoff :
    (p.cutoff fallback n).eval fs hash =
      if (p.trace fs hash).length ≤ n then p.eval fs hash else fallback := by
  induction p generalizing n with
  | done => simp [cutoff, trace, eval]
  | challenge _ _ ih | digest _ _ ih =>
    cases n <;> simp [cutoff, trace, eval, ih]

theorem cutoff_exact (paid : (p.trace fs hash).length ≤ n) :
    (p.cutoff fallback n).eval fs hash = p.eval fs hash ∧
    (p.cutoff fallback n).trace fs hash = p.trace fs hash := by
  rw [eval_cutoff, ite_eq_left paid, trace_cutoff, List.take_of_length_le paid]
  exact ⟨rfl, rfl⟩

end NightstreamFPrime.Spec.Compression.Akita.Digest.Run

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.Total.separate
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.Total.length_le
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.Bound.total
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.Total.mono
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.cutoff_total
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.trace_cutoff
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.eval_cutoff
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.cutoff_exact
