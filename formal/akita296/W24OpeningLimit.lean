import W24OpeningSampler

set_option autoImplicit false
set_option maxRecDepth 6144
set_option maxHeartbeats 950000

namespace ProtogaLattice.Akita.Fresh24.W24.Opening

open NightstreamFPrime.Spec.Compression.Akita
open W24Link (Coord Path)
open ProtogaLattice.Exec
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

def time (q : ℕ) (fees : Lazy.StreamFees) :=
  fees.setup + 1 + ((fees.request + 1) * cap q + (fees.output + 1))

namespace Engine

variable {Wire : Type} {s : SetupVector} {f : Format Wire} {accept : Path E Wire → Prop}
  (x : Engine f s accept) (prover : Prover Wire Coord 568) (q : ℕ) (fees : Lazy.StreamFees)

abbrev Observation := Path E Wire × Option (x.Cert ⊕ Break s)

def select (o : Option x.Observation) : Option (Break s) :=
  o.bind fun obs => obs.2.bind Sum.getRight?

def limited := Lazy.limit (cap q) (x.request prover (2 ^ 47))

def observed (raw : Fin (2 ^ 110) → Raw.Word) : Option x.Observation :=
  (Raw.lookup Raw.slot fees.request (x.limited prover q) (fun _ => none) (2 ^ 110) raw).result.join

def action (raw : Fin (2 ^ 110) → Raw.Word) : Steps (Option (Break s)) :=
  Steps.reserve (fun _ =>
    (Raw.lookup Raw.slot fees.request (x.limited prover q) (fun _ => none)
      (2 ^ 110) raw).bind fun out => Steps.paid fees.output (fun _ => x.select out.join)) fees.setup

theorem action_within (raw : Fin (2 ^ 110) → Raw.Word) :
    (x.action prover q fees raw).Within (x.select (x.observed prover q fees raw)) (time q fees) := by
  unfold action time
  refine Steps.reserve_within _ ?_
  have price := Raw.lookup_cost Raw.slot fees.request
    (Lazy.limit_bound (cap q) (x.request prover (2 ^ 47))) (fun _ => none) raw
  refine Steps.Within.bind (a := _) ⟨rfl, price⟩ ?_
  exact Steps.paid_within _ _

def hit (o : Option x.Observation) : ℝ :=
  if ∃ z, x.select o = some z ∧ Held s z then 1 else 0

theorem failure_stopped [Finite Wire] (bounded : prover.QueryBound q) (enough : q ≤ 2 ^ 21) :
    x.failure prover (2 ^ 47) ≤ 22 / 2 ^ 18 +
      𝔼 raw, x.hit (x.observed prover q fees raw) := by
  have range : Raw.Valid x.hit := by intro o; unfold hit; split <;> norm_num
  have move := Lazy.ideal_le_stream (x.request prover (2 ^ 47))
    (fits enough).2 (fits enough).1 x.hit range
  have raw := Raw.transfer Raw.slot fees.request (x.request prover (2 ^ 47)) (cap q)
    (Raw.tape_law Moments.filtered64 Moments.filtered128) x.hit range
  have limit : (𝔼 σ, (((x.request prover (2 ^ 47)).queries σ).length : ℝ)) / cap q ≤ 1 / 2 ^ 14 := by
    refine (div_le_div_of_nonneg_right (x.expected_requests prover bounded _) (by positivity)).trans ?_
    rw [cap, Nat.cast_mul, Nat.cast_pow, Nat.cast_ofNat]
    have pos : (0 : ℝ) < requests q := by unfold requests executions; positivity
    exact le_of_eq (by field_simp)
  have eq : x.kernel prover (2 ^ 47) =
      𝔼 σ, x.hit (some ((x.request prover (2 ^ 47)).run σ)) := by
    refine (Fintype.expect_equiv (x.flatten (2 ^ 47)) _ _ fun σ => ?_).symm
    exact congrArg (fun o => x.hit (some o)) (x.reads prover bounded σ).1
  refine (x.failure_bound prover bounded enough).trans ?_
  rw [eq]
  refine (add_le_add le_rfl (move.trans (add_le_add limit raw))).trans ?_
  unfold observed limited
  exact le_of_eq (by ring)

end Engine
end
end ProtogaLattice.Akita.Fresh24.W24.Opening

#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.action_within
#audit_axioms ProtogaLattice.Akita.Fresh24.W24.Opening.Engine.failure_stopped
