import NightstreamFPrime.Spec.Compression.Akita.Key20Tower

/-! Adapted from SuperNeo #296 at 68b0b0d, Akita/Extract/Tower.lean.
The direct create suffix starts with fixed weights and has three trace levels. -/

namespace Whiteout.WChain
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract
open NightstreamFPrime.Spec.Checkpoint
open NightstreamFPrime.Spec.Compression.Lib (mle)
attribute [local instance low] Classical.propDecidable

variable {E : Type} [Field E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot]
  [Algebra Zq E] [Degree2 E]

variable {count : ℕ} {B : Batch (Fin count)} {S₁ : Shape} {O₁ : OpeningShape S₁}
  {fold₁ : Descriptor} {S₂ : Shape}
  {O₂ : OpeningShape S₂} {fold₂ : Descriptor} {S₃ : Shape} {O₃ : OpeningShape S₃}
  {fold₃ : Descriptor} {S₄ : Shape} {O₄ : OpeningShape S₄} {fold₄ : Descriptor} {S₅ : Shape}
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {β : ∀ g, Module.Basis (Fin (B.planes g)) Zq E}
  {key : (g : Fin count) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin count → ℕ}
  {β₁ : Module.Basis (Fin O₁.planes) Zq E} {key₁ : Key S₁} {openKey₁ : OpeningKey O₁}
  {weight₁ : ℕ} {key₂ : Key S₂}
  {openKey₂ : OpeningKey O₂} {weight₂ : ℕ} {key₃ : Key S₃} {openKey₃ : OpeningKey O₃}
  {weight₃ : ℕ} {key₄ : Key S₄} {openKey₄ : OpeningKey O₄} {weight₄ : ℕ}
  {route₂ route₃ route₄ routeL : Route}
  (accept : Prefix Wire (Option Coord → Slot) total → Prop)
  (T₀ : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
    (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
    B.Witness B.Weak Wire Coord Slot (Option (List E × E)) Table)
  (T₁ : Tier (Fin S₁.blocks) (fun _ => Rq O₁.carrierDegree) (Claim O₁ E)
    (LevelBreak key₁ openKey₁ (2 * (2 * weight₁) * fold₁.sourceBound S₁)) (Witness O₁ fold₁)
    (Weak O₁) Wire Coord Slot (Option (List E × E × E)) Table)
  (T₂ : Tier (Fin S₂.blocks) (fun _ => Rq S₂.innerDegree) (TraceClaim O₂ E)
    (route₂.Break key₂ openKey₂ weight₂ (fold₂.sourceBound S₂)) (Witness O₂ fold₂)
    (Weak O₂) Wire Coord Slot (Option (List E × E × E)) Table)
  (T₃ : Tier (Fin S₃.blocks) (fun _ => Rq S₃.innerDegree) (TraceClaim O₃ E)
    (route₃.Break key₃ openKey₃ weight₃ (fold₃.sourceBound S₃)) (Witness O₃ fold₃)
    (Weak O₃) Wire Coord Slot (Option (List E × E × E)) Table)
  (T₄ : Tier (Fin S₄.blocks) (fun _ => Rq S₄.innerDegree) (TraceClaim O₄ E)
    (route₄.Break key₄ openKey₄ weight₄ (fold₄.sourceBound S₄)) (Witness O₄ fold₄)
    (Weak O₄) Wire Coord Slot (Option (List E × E × E)) Table)
  (L : Terminal S₅ E Wire Coord Slot total routeL) (m₂ m₃ m₄ m₅ : ℕ)

private noncomputable def chain₁ :=
  T₁.over accept (tower₃ accept T₂ T₃ T₄ L m₃ m₄ m₅)
    (fun inner => flatten (E := E) (unpackTable S₂.innerDegree m₂
      (tableOf ((tower₃ accept T₂ T₃ T₄ L m₃ m₄ m₅).witness inner))))
    (fun inner other => Sum.inl (route₂.collide key₂ openKey₂ weight₂ (fold₂.sourceBound S₂)
      ((tower₃ accept T₂ T₃ T₄ L m₃ m₄ m₅).witness inner)
      ((tower₃ accept T₂ T₃ T₄ L m₃ m₄ m₅).witness other)))

private noncomputable def chain₀ :=
  T₀.over accept (chain₁ accept T₁ T₂ T₃ T₄ L m₂ m₃ m₄ m₅)
    (fun inner => tableOf ((chain₁ accept T₁ T₂ T₃ T₄ L m₂ m₃ m₄ m₅).witness inner))
    (fun inner other => Sum.inl (Tier.collide key₁ openKey₁
      (2 * (2 * weight₁) * fold₁.sourceBound S₁)
      ((chain₁ accept T₁ T₂ T₃ T₄ L m₂ m₃ m₄ m₅).witness inner)
      ((chain₁ accept T₁ T₂ T₃ T₄ L m₂ m₃ m₄ m₅).witness other)))

set_option maxHeartbeats 2400000 in
private theorem chain_suffix {blocks : ℕ} (card : Fintype.card B.Block = blocks)
    (valid₀ : T₀.Valid) (valid₁ : T₁.Valid) (valid₂ : T₂.Valid)
    (valid₃ : T₃.Valid) (valid₄ : T₄.Valid)
    (packed₁ : T₁.method = packing β₁ key₁ openKey₁ weight₁)
    (traced₂ : T₂.method = traceOn key₂ openKey₂ weight₂ route₂)
    (traced₃ : T₃.method = traceOn key₃ openKey₃ weight₃ route₃)
    (traced₄ : T₄.method = traceOn key₄ openKey₄ weight₄ route₄)
    (next₁ : T₁.start = T₀.finish)
    (next₂ : T₂.start = T₁.finish) (next₃ : T₃.start = T₂.finish) (next₄ : T₄.start = T₃.finish)
    (next₅ : L.start = T₄.finish) (fits : L.start < total)
    (quarter₂ : 4 * m₂ = S₂.innerDegree)
    (quarter₃ : 4 * m₃ = S₃.innerDegree) (quarter₄ : 4 * m₄ = S₄.innerDegree)
    (quarter₅ : 4 * m₅ = S₅.innerDegree)
    (uniform₀ : ∀ wire challenge table other,
      bare (T₀.check wire challenge table) = bare (T₀.check wire challenge other))
    (passes₀ : ∀ (table : Table) r2 v, v = mle r2 (lifted E table) →
      T₀.passes table (some (r2, v)))
    (uniform₁ : ∀ wire challenge table other,
      bare (T₁.check wire challenge table) = bare (T₁.check wire challenge other))
    (passes₁ : ∀ (table : Table) ρ θ v, v = θ * mle ρ (packed table) →
      T₁.passes table (some (ρ, θ, v)))
    (uniform₂ : ∀ wire challenge table other,
      bare (T₂.check wire challenge table) = bare (T₂.check wire challenge other))
    (passes₂ : ∀ (table : Table) ρ θ v, v = θ * mle ρ (packed table) →
      T₂.passes table (some (ρ, θ, v)))
    (uniform₃ : ∀ wire challenge table other,
      bare (T₃.check wire challenge table) = bare (T₃.check wire challenge other))
    (passes₃ : ∀ (table : Table) ρ θ v, v = θ * mle ρ (packed table) →
      T₃.passes table (some (ρ, θ, v)))
    (uniform₄ : ∀ wire challenge table other,
      bare (T₄.check wire challenge table) = bare (T₄.check wire challenge other))
    (passes₄ : ∀ (table : Table) ρ θ v, v = θ * mle ρ (packed table) →
      T₄.passes table (some (ρ, θ, v)))
    (injective : Function.Injective L.block) (units : UnitDifferences L.family)
    (challenges : routeL.Challenges L.weight L.family)
    (commit₁ : Wire → S₁.Payload) (commit₂ : Wire → S₂.Payload)
    (commit₃ : Wire → S₃.Payload) (commit₄ : Wire → S₄.Payload)
    (stateOf : Wire → Fin S₅.blocks → Fin S₅.innerRank → Rq S₅.innerDegree)
    (linked₀ : ∀ point, accept point → T₀.Linked T₁ commit₁ point)
    (linked₁ : ∀ point, accept point → T₁.TraceLinked T₂ quarter₂ commit₂ point)
    (linked₂ : ∀ point, accept point → T₂.TraceLinked T₃ quarter₃ commit₃ point)
    (linked₃ : ∀ point, accept point → T₃.TraceLinked T₄ quarter₄ commit₄ point)
    (linked₄ : ∀ point, accept point → Terminal.Linked T₄ L quarter₅ stateOf point)
    (passed : ∀ point, accept point → L.Passed point) :
    Tier.Suffix accept T₀.start T₀.Opens
      (chain₀ accept T₀ T₁ T₂ T₃ T₄ L m₂ m₃ m₄ m₅)
      (T₀.levelError + (T₁.levelError + (T₂.levelError + (T₃.levelError +
        (T₄.levelError + L.termError)))))
      (blocks + 1 + (S₁.blocks + 1 + (S₂.blocks + 1 + (S₃.blocks + 1 +
        (S₄.blocks + 1 + S₅.blocks)))))
      (2 * (blocks + 1) * (2 * (S₁.blocks + 1) * (2 * (S₂.blocks + 1) *
        (2 * (S₃.blocks + 1) * (2 * (S₄.blocks + 1) * (S₅.blocks + 1)))))) := by
  have ends₀ := T₀.finish_eq
  have ends₁ := T₁.finish_eq
  have ends₂ := T₂.finish_eq
  have ends₃ := T₃.finish_eq
  have ends₄ := T₄.finish_eq
  have level₄ := Terminal.suffix_linked valid₄ ⟨injective, fits, passed⟩ next₅ units challenges
    quarter₅ stateOf uniform₄ passes₄ linked₄
  have level₃ := Tier.suffix_push_route valid₃ traced₄ next₄ quarter₄ commit₄ (by omega)
    uniform₃ passes₃ linked₃ Sum.inl (fun _ found => found) level₄
  have level₂ := Tier.suffix_push_route valid₂ traced₃ next₃ quarter₃ commit₃ (by omega)
    uniform₂ passes₂ linked₂ Sum.inl (fun _ found => found) level₃
  have level₁ := Tier.suffix_push_route valid₁ traced₂ next₂ quarter₂ commit₂ (by omega)
    uniform₁ passes₁ linked₁ Sum.inl (fun _ found => found) level₂
  have level₀ := Tier.suffix_push card valid₀ packed₁ next₁ commit₁ (by omega) uniform₀ passes₀
    linked₀ Sum.inl
    (fun solution found => by
      show T₁.method.broken solution
      rw [packed₁]
      exact found)
    level₁
  exact level₀

end Whiteout.WChain
