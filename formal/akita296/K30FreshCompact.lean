import K30FreshAgreement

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

namespace Compact

variable {K : Type} [Field K] {m : ℕ} {Root Proof : Type}
    {nodes : Fin 17 ↪ K} {samples : Fin (32 * m + 1) ↪ K}
    (P : Seal K m nodes samples) (address : Point Root Proof → Wire K m)
    (challenge : Curve.State K m → (Fin 16 → Point Root Proof) → P.Root → K)
    (V : Oracle Root Proof → Wire K m → K)
    (valid : ∀ h p, V h (address p) = 1 ↔ h p = 0)
    (low : ∀ h, AlongCurves m (V h))
    (a : Curve.State K m) (qs : Fin 16 → Point Root Proof)

def targets (a : Curve.State K m) : Fin 17 → K :=
  Fin.cases (a.map Prod.snd |>.getD 1) (fun _ => 1)

theorem targets_eq (i : Fin 17) :
    targets a i = (Curve.claims address a qs i).2 := by
  cases a <;> cases i using Fin.cases <;> rfl

def output (cert : P.Certificate) : Curve.State K m :=
  some (Curve.path address nodes a qs (challenge a qs cert.root), cert.value)

def update (prev : Curve.State K m) (keys : List (Point Root Proof)) (cert : P.Certificate) :
    Option (Curve.State K m) :=
  if len : keys.length = 16 then
    let points := Curve.batch keys len
    if P.checks (challenge prev points cert.root) (targets prev) cert then
      some (output P address challenge prev points cert)
    else none
  else none

def honest (h : Oracle Root Proof) : P.Certificate :=
  let y := Curve.honest address nodes samples (V h) a qs
  P.certify (challenge a qs (P.commit y)) y

def advance (h : Oracle Root Proof) (prev : Curve.State K m) (keys : List (Point Root Proof)) :
    P.Certificate × Curve.State K m :=
  if len : keys.length = 16 then
    let points := Curve.batch keys len
    let cert := honest P address challenge V prev points h
    (cert, output P address challenge prev points cert)
  else (P.certify 0 0, none)

include valid low in
theorem true_at_nodes (h : Oracle Root Proof) :
    let y := Curve.honest address nodes samples (V h) a qs
    targets a = (fun i => (Curve.fit samples y).eval (nodes i)) ↔
      Curve.accepts (V h) a ∧ ∀ i, h (qs i) = 0 := by
  dsimp only
  rw [← Curve.claims_iff address V valid a qs h]
  rw [funext_iff]
  apply forall_congr'
  intro i
  rw [targets_eq address a qs i, Curve.honest_eval address nodes samples a qs _ (low h),
    Curve.path_node]
  exact eq_comm

include valid low in
theorem complete (h : Oracle Root Proof) (prev : Curve.State K m)
    (keys : List (Point Root Proof)) (len : keys.length = 16)
    (old : Curve.accepts (V h) prev) (paid : ∀ p ∈ keys, h p = 0) :
    let next := advance P address challenge V h prev keys
    update P address challenge prev keys next.1 = some next.2 ∧ Curve.accepts (V h) next.2 := by
  let points := Curve.batch keys len
  let y := Curve.honest address nodes samples (V h) prev points
  let cert := honest P address challenge V prev points h
  have eq := (true_at_nodes (nodes := nodes) (samples := samples) address V valid low
    prev points h).mpr ⟨old, (Curve.batch_all keys len _).mp paid⟩
  have ok : P.checks (challenge prev points cert.root) (targets prev) cert := by
    rw [eq]
    exact P.complete _ y
  simp only [advance, update, dite_eq_left len]
  refine ⟨ite_eq_left ok, ?_⟩
  exact (Curve.honest_eval address nodes samples prev points (V h) (low h)
    (challenge prev points (P.commit y))).symm

def accumulator (binding : ∀ h p, V h (address p) = 1 ↔ h p = 0)
    (degree : ∀ h, AlongCurves m (V h)) : Accumulator Root Proof where
  State := Curve.State K m
  Hint := P.Certificate
  empty := none
  update _ := update P address challenge
  accepts h := Curve.accepts (V h)
  init _ := trivial
  advance := advance P address challenge V
  complete := complete P address challenge V binding degree

variable (h : Oracle Root Proof) (u : Update (accumulator P address challenge V valid low))

def conflict : Prop :=
  ∃ len : u.queries.length = 16,
    P.conflict (Curve.honest address nodes samples (V h) u.prior (Curve.batch u.queries len))
      (targets u.prior) u.hint

def agreement : Prop :=
  ∃ len : u.queries.length = 16,
    let points := Curve.batch u.queries len
    P.agreement (Curve.honest address nodes samples (V h) u.prior points)
      (challenge u.prior points u.hint.root) u.hint.root u.hint.opening

theorem invalid_report (bad : invalid (accumulator P address challenge V valid low) h u) :
    conflict P address challenge V valid low h u ∨
      agreement P address challenge V valid low h u := by
  rcases u with ⟨prev, keys, cert, next⟩
  change Curve.State K m at prev next
  change P.Certificate at cert
  rcases bad with ⟨step, accepted, fail⟩
  change update P address challenge prev keys cert = some next at step
  unfold update at step
  split at step
  · rename_i len
    dsimp only at step
    split at step
    · rename_i ok
      obtain rfl := Option.some.inj step
      let points := Curve.batch keys len
      let y := Curve.honest address nodes samples (V h) prev points
      let x := challenge prev points cert.root
      have matchAt : cert.value = (Curve.fit samples y).eval x :=
        Eq.symm ((Curve.honest_eval address nodes samples prev points (V h) (low h) x).trans
          accepted)
      have wrong : targets prev ≠ fun i => (Curve.fit samples y).eval (nodes i) := by
        intro equal
        have truth := (true_at_nodes (nodes := nodes) (samples := samples)
          address V valid low prev points h).mp equal
        exact fail ⟨truth.1, (Curve.batch_all keys len _).mpr truth.2⟩
      rcases P.dispute y x (targets prev) cert ok matchAt wrong with fixed | single
      · exact .inl ⟨len, fixed⟩
      · exact .inr ⟨len, single⟩
    · contradiction
  · contradiction

end Compact

end Arithmetic

end
end ProtogaLattice.Akita.K30.Fresh

#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.targets
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.targets_eq
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.output
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.update
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.honest
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.advance
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.true_at_nodes
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.complete
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.accumulator
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.conflict
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.agreement
#audit_axioms ProtogaLattice.Akita.K30.Fresh.Arithmetic.Compact.invalid_report
