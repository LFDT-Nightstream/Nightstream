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

variable (p : Run K R ByteArray D A) (outside : ByteArray → D)

theorem supply_total {n : ℕ} (h : p.Total n) : (supply e outside p).Total n := by
  induction h with
  | done => exact .done _ _
  | challenge _ _ _ _ ih => exact .challenge _ _ _ ih
  | digest x _ n _ ih =>
    rw [supply]
    cases e.read x with
    | some m => exact .digest m _ n ih
    | none => exact (ih (outside x)).mono (Nat.le_succ n)

def project : K ⊕ ByteArray → Option (K ⊕ M)
  | .inl k => some (.inl k)
  | .inr x => (e.read x).map Sum.inr

theorem supply_eval (fs : K → R) (hash : M → D) :
    (supply e outside p).eval fs hash = p.eval fs (combined e outside hash) := by
  induction p with
  | done => rfl
  | challenge _ _ ih => exact ih _
  | digest x _ ih =>
    cases h : e.read x <;> simp only [supply, Run.eval, combined, h] <;> exact ih _

theorem supply_trace (fs : K → R) (hash : M → D) :
    (supply e outside p).trace fs hash =
      (p.trace fs (combined e outside hash)).filterMap (project e) := by
  induction p with
  | done => rfl
  | challenge k _ ih =>
    simp only [supply, Run.trace, List.filterMap_cons, project, ih]
  | digest x _ ih =>
    cases h : e.read x <;>
      simp only [supply, Run.trace, List.filterMap_cons, project, h, Option.map, ih, combined]

theorem reachable_follow [Fintype R] [Fintype D] (f : A → Run K R M D B) :
    reachable e (p.follow (fun x => encode e (f x))) = reachable e p := by
  induction p with
  | done a =>
    rw [Run.follow, reachable]
    generalize f a = q
    induction q with
    | done => rfl
    | challenge _ _ ih => ext; simp [encode, reachable, ih]
    | digest _ _ ih => ext; simp [encode, reachable, e.left, ih]
  | challenge _ _ ih => simp only [Run.follow, reachable, ih]
  | digest _ _ ih => simp only [Run.follow, reachable, ih]

end NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.encode_eval
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.encode_trace
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.supply_total
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.supply_eval
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.supply_trace
#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Digest.ByteOracle.reachable_follow
