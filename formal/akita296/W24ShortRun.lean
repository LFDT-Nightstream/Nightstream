import W24AdaptivePass
import NightstreamFPrime.Spec.Compression.Akita.Replay.VerifierRun

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.Run

variable {K R M D A B : Type}

def follow (p : Run K R M D A) (f : A → Run K R M D B) : Run K R M D B :=
  match p with
  | .done out => f out
  | .challenge a k => .challenge a fun x => (k x).follow f
  | .digest m k => .digest m fun d => (k d).follow f

theorem eval_follow (p : Run K R M D A) (f : A → Run K R M D B) (fs : K → R) (hash : M → D) :
    (p.follow f).eval fs hash = (f (p.eval fs hash)).eval fs hash := by
  induction p with
  | done => rfl
  | challenge a _ ih => exact ih (fs a)
  | digest m _ ih => exact ih (hash m)

theorem trace_follow (p : Run K R M D A) (f : A → Run K R M D B) (fs : K → R) (hash : M → D) :
    (p.follow f).trace fs hash = p.trace fs hash ++ (f (p.eval fs hash)).trace fs hash := by
  induction p with
  | done => rfl
  | challenge a _ ih => exact congrArg (Sum.inl a :: ·) (ih (fs a))
  | digest m _ ih => exact congrArg (Sum.inr m :: ·) (ih (hash m))

theorem Bound.follow {p : Run K R M D A} {f : A → Run K R M D B} {u v r s : ℕ}
    (hp : p.Bound u v) (hf : ∀ x, (f x).Bound r s) : (p.follow f).Bound (u + r) (v + s) := by
  induction hp with
  | done x u v => exact (hf x).mono (Nat.le_add_left r u) (Nat.le_add_left s v)
  | challenge a _ _ _ _ ih =>
    rw [Nat.succ_add]
    exact .challenge _ _ _ _ ih
  | digest m _ _ _ _ ih =>
    rw [Nat.succ_add]
    exact .digest _ _ _ _ ih

end NightstreamFPrime.Spec.Compression.Akita.Digest.Run

namespace ProtogaLattice.Akita.Fresh24.Adaptive.Run

open NightstreamFPrime.Spec.Compression.Akita
variable {K R M D A : Type}

def challenges : Adaptive.Run K (fun _ => R) A → Digest.Run K R M D A
  | .done out => .done out
  | .query a k => .challenge a fun x => challenges (k x)

theorem eval_challenges (p : Adaptive.Run K (fun _ => R) A) (fs : K → R) (hash : M → D) :
    p.challenges.eval fs hash = p.run fs := by
  induction p with
  | done => rfl
  | query a _ ih => exact ih (fs a)

theorem trace_challenges (p : Adaptive.Run K (fun _ => R) A) (fs : K → R) (hash : M → D) :
    p.challenges.trace fs hash = (p.queries fs).map Sum.inl := by
  induction p with
  | done => rfl
  | query a _ ih => exact congrArg (Sum.inl a :: ·) (ih (fs a))

theorem Bound.challenges {p : Adaptive.Run K (fun _ => R) A} {q : ℕ} (h : p.Bound q) :
    (p.challenges (M := M) (D := D)).Bound q 0 := by
  induction h with
  | done => exact .done _ _ _
  | query a _ _ _ ih => exact .challenge _ _ _ _ ih

end ProtogaLattice.Akita.Fresh24.Adaptive.Run

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.eval_follow
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.trace_follow
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.Run.Bound.follow
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.eval_challenges
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.trace_challenges
#audit_axioms ProtogaLattice.Akita.Fresh24.Adaptive.Run.Bound.challenges
