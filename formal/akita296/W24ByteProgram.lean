import W24ByteOracle

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

variable {M K R D A B : Type} (e : Encoding M)

theorem encode_eval (q : Run K R M D A) (fs : K → R) (hash : ByteArray → D) :
    (encode e q).eval fs hash = q.eval fs (hash ∘ e.pack) := by
  induction q with
  | done => rfl
  | challenge k _ ih => exact ih (fs k)
  | digest m _ ih => exact ih (hash (e.pack m))

theorem encode_trace (q : Run K R M D A) (fs : K → R) (hash : ByteArray → D) :
    (encode e q).trace fs hash = (q.trace fs (hash ∘ e.pack)).map (Sum.map id e.pack) := by
  induction q with
  | done => rfl
  | challenge k _ ih => exact congrArg (Sum.inl k :: ·) (ih (fs k))
  | digest m _ ih => exact congrArg (Sum.inr (e.pack m) :: ·) (ih (hash (e.pack m)))

theorem supply_encode (q : Run K R M D A) (c : Cache D) (t : ℕ → D) :
    supply e (encode e q) c t = q := by
  induction q generalizing c with
  | done => rfl
  | challenge k next ih =>
    rw [encode, supply]
    exact congrArg (Run.challenge k) (funext fun r => ih r c)
  | digest m next ih =>
    rw [encode, supply, e.left]
    exact congrArg (Run.digest m) (funext fun d => ih d (store c (e.pack m) d))

theorem covered_encode (q : Run K R M D A) (n : ℕ) : covered e (encode e q) n := by
  induction q with
  | done => trivial
  | challenge _ _ ih => exact ih
  | digest m _ ih =>
    rw [encode, covered, e.left]
    exact ih

variable (p : Run K R ByteArray D A) (f : A → Run K R M D B) (c : Cache D) (t : ℕ → D) {n : ℕ}

theorem supply_total (h : p.Total n) : (supply e p c t).Total n := by
  induction h generalizing c t with
  | done => exact .done _ _
  | challenge _ _ _ _ ih => exact .challenge _ _ _ fun r => ih r c t
  | digest x _ n _ ih =>
    rw [supply]
    cases e.read x with
    | some m => exact .digest m _ n fun d => ih d (store c x d) t
    | none =>
      let d := (c x).getD (t 0)
      exact (ih d (store c x d) (fun i => t (i + 1))).mono (Nat.le_succ n)

theorem covered_follow_of_le (h : p.Total n) {budget : ℕ} (le : n ≤ budget) :
    covered e (p.follow (fun x => encode e (f x))) budget := by
  induction h generalizing budget with
  | done a _ => exact covered_encode e (f a) budget
  | challenge _ _ n _ ih => exact fun r => ih r ((Nat.le_succ n).trans le)
  | digest x _ n _ ih =>
    rw [Run.follow, covered]
    cases e.read x with
    | none => exact ⟨by omega, fun d => ih d (by omega)⟩
    | some _ => exact fun d => ih d ((Nat.le_succ n).trans le)

theorem covered_follow (h : p.Total n) :
    covered e (p.follow (fun x => encode e (f x))) n :=
  covered_follow_of_le e p f h le_rfl

theorem supply_follow :
    supply e (p.follow (fun x => encode e (f x))) c t = (supply e p c t).follow f := by
  induction p generalizing c t with
  | done a => exact supply_encode e (f a) c t
  | challenge k _ ih =>
    rw [Run.follow, supply, supply, Run.follow]
    exact congrArg (Run.challenge k) (funext fun r => ih r c t)
  | digest x _ ih =>
    rw [Run.follow, supply, supply]
    cases e.read x with
    | none =>
      let d := (c x).getD (t 0)
      exact ih d (store c x d) (fun i => t (i + 1))
    | some m =>
      exact congrArg (Run.digest m) (funext fun d => ih d (store c x d) t)

end NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.encode_eval
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.encode_trace
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.supply_encode
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.covered_encode
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.supply_total
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.covered_follow_of_le
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.covered_follow
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.supply_follow
