import K30ChangeCompactAnswers

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1000000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

private theorem prefix_answers {K R M H X Raw Y : Type} (p : Digest.Run K R M H X)
    (project : X → Raw) (verify : Raw → Digest.Run K R M H Y)
    {fs other : K → R} {hash : M → H}
    (same : ((p.map project).follow verify).answered fs hash =
      ((p.map project).follow verify).answered other hash) :
    p.answered fs hash = p.answered other hash := by
  induction p with
  | done => rfl
  | challenge point next ih =>
    simp only [Digest.Run.map, Digest.Run.follow, Digest.Run.answered, List.cons.injEq,
      Sum.inl.injEq, Prod.mk.injEq, true_and] at same
    rw [Digest.Run.answered, Digest.Run.answered, same.1]
    rw [same.1] at same
    exact congrArg _ (ih (other point) same.2)
  | digest msg next ih =>
    simp only [Digest.Run.map, Digest.Run.follow, Digest.Run.answered, List.cons.injEq,
      true_and] at same
    exact congrArg (List.cons _) (ih (hash msg) same)

theorem prefix_law {D : Deployment} {M Raw X Y : Type} [Finite M]
    (cfg : Compact.Config D M Raw Y) (p : Compact.Experiment D M Compact.TypedReply X)
    (project : X → Raw) (hash : Compact.Hash) (score : X → Prop) :
    (𝔼 table : Key D M → Compact.TypedReply, 𝔼 aux : Compact.Oracle D M,
      if score (p.eval (Compact.simulated cfg (p.map project) hash table aux) hash)
      then (1 : ℝ) else 0) =
    𝔼 fs : Compact.Oracle D M, if score (p.eval fs hash) then (1 : ℝ) else 0 := by
  refine oracle_law Compact.resolve (fun point => Compact.projection point.base)
    (back := Compact.back hash) hash (Compact.resolves hash) Compact.fibres
    (Compact.check cfg (p.map project)) [] (by simp)
    (fun fs => if score (p.eval fs hash) then (1 : ℝ) else 0) ?_
  intro fs other same
  rw [Digest.Run.eval_congr (prefix_answers p project (Compact.verify cfg) same)]

end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.prefix_law
