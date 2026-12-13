import NightstreamFPrime.Spec.Compression.Akita.Extract.OffTower
import tests.Meta.AxiomAudit

/-! W24's Akita extraction tower, adapted from SuperNeo #296 at
`68b0b0d553297d83f1b6fbdd4216a032ce5f9e89` (Apache-2.0).
`Extract.off₃` already composes one packing and three trace tiers. The setup-prefix tier
links directly to that suffix. The theorem requires the typed verifier links at every step. -/

set_option autoImplicit false

namespace NightstreamFPrime.Spec.Compression.Akita.Extract.FreshTower

open scoped BigOperators
open NightstreamFPrime.Spec.Compression.Lib (mle)
open NightstreamFPrime.Spec.Checkpoint

local instance : Fact (Nat.Prime fieldModulus) := ⟨FieldPrime.fieldModulus_natPrime⟩

attribute [local instance low] Classical.propDecidable

variable {E : Type} [Field E] [Fintype E]
  {Slot : Type} [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E]
  [DecidableEq E] [Algebra Zq E] [Degree2 E]
  {B : Batch (Fin 1)} {B₁ : Batch (Fin 2)} {S₂ : Shape} {O₂ : OpeningShape S₂} {fold₂ : Descriptor} {S₃ : Shape}
  {O₃ : OpeningShape S₃} {fold₃ : Descriptor} {S₄ : Shape} {O₄ : OpeningShape S₄}
  {fold₄ : Descriptor} {S₅ : Shape} {O₅ : OpeningShape S₅} {fold₅ : Descriptor} {S₆ : Shape}
  {Wire Coord : Type} [Fintype Coord] [DecidableEq Coord] {total : ℕ}
  {β : ∀ g, Module.Basis (Fin (B.planes g)) Zq E}
  {key : (g : Fin 1) → Key (B.shape g)} {openKey : B.OpenKey} {mass : Fin 1 → ℕ}
  {β₁ : ∀ g, Module.Basis (Fin (B₁.planes g)) Zq E} {key₁ : (g : Fin 2) → Key (B₁.shape g)}
  {openKey₁ : B₁.OpenKey} {mass₁ : Fin 2 → ℕ}
  {β₂ : Module.Basis (Fin O₂.planes) Zq E} {key₂ : Key S₂}
  {openKey₂ : OpeningKey O₂} {weight₂ : ℕ} {key₃ : Key S₃} {openKey₃ : OpeningKey O₃}
  {weight₃ : ℕ} {key₄ : Key S₄} {openKey₄ : OpeningKey O₄} {weight₄ : ℕ} {key₅ : Key S₅}
  {openKey₅ : OpeningKey O₅} {weight₅ : ℕ} {route₃ route₄ route₅ routeL : Route}
  (accept : Prefix Wire (Option Coord → Slot) total → Prop)
  (T₀ : Tier B.Block (fun b => Rq (B.carrierDegree b.1)) (B.Claim E)
    (B.LevelBreak key openKey fun g => 2 * (2 * mass g) * (B.fold g).sourceBound (B.shape g))
    B.Witness B.Weak Wire Coord Slot (Option ((List E × E) × (List E × E))) Table)
  (T₁ : Tier B₁.Block (fun b => Rq (B₁.carrierDegree b.1)) (B₁.Claim E)
    (B₁.LevelBreak key₁ openKey₁
      fun g => 2 * (2 * mass₁ g) * (B₁.fold g).sourceBound (B₁.shape g))
    B₁.Witness B₁.Weak Wire Coord Slot (Option (List E × E)) Table)
  (T₂ : Tier (Fin S₂.blocks) (fun _ => Rq O₂.carrierDegree) (Claim O₂ E)
    (LevelBreak key₂ openKey₂ (2 * (2 * weight₂) * fold₂.sourceBound S₂)) (Witness O₂ fold₂)
    (Weak O₂) Wire Coord Slot (Option (List E × E × E)) Table)
  (T₃ : Tier (Fin S₃.blocks) (fun _ => Rq S₃.innerDegree) (TraceClaim O₃ E)
    (route₃.Break key₃ openKey₃ weight₃ (fold₃.sourceBound S₃)) (Witness O₃ fold₃)
    (Weak O₃) Wire Coord Slot (Option (List E × E × E)) Table)
  (T₄ : Tier (Fin S₄.blocks) (fun _ => Rq S₄.innerDegree) (TraceClaim O₄ E)
    (route₄.Break key₄ openKey₄ weight₄ (fold₄.sourceBound S₄)) (Witness O₄ fold₄)
    (Weak O₄) Wire Coord Slot (Option (List E × E × E)) Table)
  (T₅ : Tier (Fin S₅.blocks) (fun _ => Rq S₅.innerDegree) (TraceClaim O₅ E)
    (route₅.Break key₅ openKey₅ weight₅ (fold₅.sourceBound S₅)) (Witness O₅ fold₅)
    (Weak O₅) Wire Coord Slot (Option (List E × E × E)) Table)
  (L : Terminal S₆ E Wire Coord Slot total routeL) (m₃ m₄ m₅ m₆ : ℕ)
  (read : Reader Wire) (commit : Wire → (g : Fin 1) → (B.shape g).Payload)
  (value : Wire → Fin 1 → E) (place : Wire → Fin 1 → List E)
  (commits : Wire → (g : Fin 2) → (B₁.shape g).Payload) (values : Wire → Fin 2 → E)
  (places : Wire → Fin 2 → List E) (flat : Table)

/-- The checkpoint structure of the level 1 with two groups over the packing level 2. -/
noncomputable def off₁ :=
  T₁.over accept (off₃ accept T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆)
    (fun inner => tableOf ((off₃ accept T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆).witness inner))
    (fun inner other => Sum.inl (Tier.collide key₂ openKey₂
      (2 * (2 * weight₂) * fold₂.sourceBound S₂)
      ((off₃ accept T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆).witness inner)
      ((off₃ accept T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆).witness other)))

/-- The checkpoint structure of the batching stage of the two claims of Akita (136), at the stage
after the checks of the root fold, over the level 1. A first certificate has a certified
decommitment of the commitment of each group, the table `flat` for the group of the setup prefix,
and the claim of each group for its table. -/
noncomputable def offBoundary :=
  (claimsRoot (Coord := Coord) (Slot := Slot) (total := total) T₀.finish read values
      places).segment.over accept (off₁ accept T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆)
    (fun inner => Batch.tablesOf ((off₁ accept T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆).witness inner))
    (fun inner other => Sum.inl (Batch.collide key₁ openKey₁
      (fun g => 2 * (2 * mass₁ g) * (B₁.fold g).sourceBound (B₁.shape g))
      ((off₁ accept T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆).witness inner)
      ((off₁ accept T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆).witness other)))
    fun point opening =>
      ((∃ ω, opening = some ω ∧ ∀ g, (ω.certified g).Opens (2 * mass₁ g)
        ((B₁.fold g).sourceBound (B₁.shape g)) (key₁ g) (commits (point.wire T₀.finish) g)
        ((B₁.shape g).decode (ω.certified g).source)) ∧ Batch.tablesOf opening 0 = flat) ∧
      (fun g => mle (places ((point.take T₀.finish).wire T₀.finish) g)
        (lifted E (Batch.tablesOf opening g))) = values ((point.take T₀.finish).wire T₀.finish)

/-- The checkpoint structure of the offloaded root fold over the batching stage of the level 1.
Its successor source is the table of the witness group of the level 1. -/
noncomputable def off₀ :=
  T₀.over accept (offBoundary accept T₀ T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆ read commits values
      places flat)
    (fun inner => Batch.tablesOf ((offBoundary accept T₀ T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆ read
      commits values places flat).witness inner) 1)
    (fun inner other => Sum.inl (Batch.groupBreak key₁ openKey₁
      (fun g => 2 * (2 * mass₁ g) * (B₁.fold g).sourceBound (B₁.shape g)) 1
      (groupCollide 1 (key₁ 1) _
        ((offBoundary accept T₀ T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆ read commits values places
          flat).witness inner)
        ((offBoundary accept T₀ T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆ read commits values places
          flat).witness other))))

/-- The single W group has coefficient one. Its first indexed draw is the fold challenge. -/
noncomputable def directRoot :=
  { off₀ accept T₀ T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆ read commits values places flat with
    relation := OpensAt T₀.start commit value place key mass }

variable {accept T₀ T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆ read commit value place commits values places flat}

def SingletonClaim (claim : B.Claim E) (payload : (g : Fin 1) → (B.shape g).Payload)
    (value : E) (place : List E) : Prop :=
  claim.payload = payload ∧ claim.weight = (fun _ => 1) ∧ claim.value = value ∧
    ∀ g, ∃ block position pack tail,
      (B.shape g).blocks ≤ 2 ^ block.length ∧ (B.shape g).blockLength = 2 ^ position.length ∧
      (B.opening g).stride = 2 ^ pack.length ∧ B.carrierDegree g = 2 ^ tail.length ∧
      claim.point g = Point.ofSegments (B.opening g) block position pack tail ∧
      place = pack ++ (tail ++ (position ++ block))

variable (T₀ commit value place) in
def SingletonLinked (point : Prefix Wire (Option Coord → Slot) total) : Prop :=
  let wire := point.wire T₀.start
  SingletonClaim (T₀.claim wire) (commit wire) (value wire 0) (place wire 0)

omit [Fintype E] [Fintype Slot] [Nonempty Slot] [FieldSlot Slot E] [DecidableEq E] [Degree2 E]
  [Fintype Coord] [DecidableEq Coord] in
private theorem singletonOpens {point : Prefix Wire (Option Coord → Slot) total} {opening : Option B.Weak}
    (packed : T₀.method = Batch.method β key openKey mass)
    (linked : SingletonLinked T₀ commit value place point) (opened : T₀.Opens point opening) :
    OpensAt T₀.start commit value place key mass point opening := by
  obtain ⟨ω, rfl, weak⟩ := opened
  rw [packed] at weak
  obtain ⟨payload, weight, value', geometry⟩ := linked
  refine ⟨⟨ω, rfl, fun g => ?_⟩, ?_⟩
  · rw [← congrFun payload g]
    exact (weak.groups g).certified
  · funext g
    fin_cases g
    obtain ⟨block, position, pack, tail, blocks, length, stride, degree, placed, listed⟩ := geometry 0
    have planes : (B.opening 0).partialPlane (fun column => ω.partials ⟨0, column⟩) =
        fun i t => contract (β 0) ((T₀.claim (point.wire T₀.start)).point 0) t
          (gadget (B.shape 0).sourceBase ((ω.certified 0).source i)) :=
      funext fun i => funext fun t => (weak.groups 0).planes i t
    have row := weak.value
    unfold Batch.scalar at row
    change (∑ g, (T₀.claim (point.wire T₀.start)).weight g * Akita.scalar (β g)
      ((T₀.claim (point.wire T₀.start)).point g)
      ((B.opening g).partialPlane fun column => ω.partials ⟨g, column⟩)) =
      (T₀.claim (point.wire T₀.start)).value at row
    rw [Fin.sum_univ_one, weight, one_mul, planes, placed,
      scalar_contract_eq_mle (β 0) block position pack tail blocks length stride degree, value'] at row
    rw [← listed] at row
    rw [Prefix.wire_take le_rfl]
    exact row

variable (T₀ T₁ T₂ T₃ T₄ T₅ L read commit value place commits values places) in
/-- The singleton root and the two-claim batching stage for the registered prefix and next witness. -/
def offLinks (registry : (B₁.shape 0).Payload) (commit₁ : Wire → (B₁.shape 1).Payload)
    (commit₂ : Wire → S₂.Payload)
    (quarter₃ : 4 * m₃ = S₃.innerDegree) (quarter₄ : 4 * m₄ = S₄.innerDegree)
    (quarter₅ : 4 * m₅ = S₅.innerDegree) (quarter₆ : 4 * m₆ = S₆.innerDegree)
    (commit₃ : Wire → S₃.Payload) (commit₄ : Wire → S₄.Payload) (commit₅ : Wire → S₅.Payload)
    (stateOf : Wire → Fin S₆.blocks → Fin S₆.innerRank → Rq S₆.innerDegree)
    (point : Prefix Wire (Option Coord → Slot) total) : Prop :=
  SingletonLinked T₀ commit value place point ∧
    T₀.Offloaded commits values places registry commit₁ point ∧
    (T₀.finish < point.rest.length ∧
      RootLinked T₁ T₀.finish commits values places
        ((claimsRoot (Coord := Coord) (Slot := Slot) (total := total) T₀.finish read values
          places).weights point) point) ∧
    T₁.Linked T₂ commit₂ point ∧
    T₂.TraceLinked T₃ quarter₃ commit₃ point ∧ T₃.TraceLinked T₄ quarter₄ commit₄ point ∧
    T₄.TraceLinked T₅ quarter₅ commit₅ point ∧ Terminal.Linked T₅ L quarter₆ stateOf point ∧
    L.Passed point

omit [FieldSlot Slot E] in
/-- The batching root over an offloaded root fold, the level 1 with the group of the setup prefix
and the group of the witness, one packing level, three trace levels and the terminal is a suffix
from the stage `start` (Akita Proposition 10.44, Theorem 10.46 and Lemma 9.1). The stage errors
are `1/|E|` for the weights of the two-group batching stage, `Σ_b p_b + Σ_j ε_j` for each level and
`B_term·p_term` for the terminal. `valid`, `packed`, `pinned`, `traced`, `uniform` and `passes`
are the conditions of the step lemmas on each level: the method of the level 1 is `Batch.method`
with the condition `Batch.Pinned` of its group 0 for the commitment `registry` and the table
`flat`, and a final claim of the root fold is true for a table `w` when `v_W = w̃(r_2)` and
`s_{ρ_S}` is the value of `flat` at `ρ_S`. `links`: the verifier accepts only with `offLinks`. -/
theorem singletonTower_suffix {blocks blocks₁ : ℕ} (card : Fintype.card B.Block = blocks)
    (card₁ : Fintype.card B₁.Block = blocks₁)
    (valid₀ : T₀.Valid) (valid₁ : T₁.Valid) (valid₂ : T₂.Valid)
    (valid₃ : T₃.Valid) (valid₄ : T₄.Valid) (valid₅ : T₅.Valid)
    (fair₁ : ∃ decode : (Coord → Slot) → Fin 2 → E, Fair decode)
    (packed₀ : T₀.method = Batch.method β key openKey mass)
    {registry : (B₁.shape 0).Payload}
    {fix : B₁.Weak → B₁.Claim E → B₁.LevelBreak key₁ openKey₁
      fun g => 2 * (2 * mass₁ g) * (B₁.fold g).sourceBound (B₁.shape g)}
    (pinned₁ : T₁.method =
      (Batch.method β₁ key₁ openKey₁ mass₁).pinned (Batch.Pinned 0 registry flat) fix)
    (packed₂ : T₂.method = packing β₂ key₂ openKey₂ weight₂)
    (traced₃ : T₃.method = traceOn key₃ openKey₃ weight₃ route₃)
    (traced₄ : T₄.method = traceOn key₄ openKey₄ weight₄ route₄)
    (traced₅ : T₅.method = traceOn key₅ openKey₅ weight₅ route₅)
    (next₁ : T₁.start = T₀.finish + 1)
    (next₂ : T₂.start = T₁.finish) (next₃ : T₃.start = T₂.finish)
    (next₄ : T₄.start = T₃.finish) (next₅ : T₅.start = T₄.finish) (next₆ : L.start = T₅.finish)
    (fits : L.start < total)
    (quarter₃ : 4 * m₃ = S₃.innerDegree) (quarter₄ : 4 * m₄ = S₄.innerDegree)
    (quarter₅ : 4 * m₅ = S₅.innerDegree) (quarter₆ : 4 * m₆ = S₆.innerDegree)
    (uniform₀ : ∀ wire challenge table other,
      bare (T₀.check wire challenge table) = bare (T₀.check wire challenge other))
    (passes₀ : ∀ (table : Table) r2 v ρ s, v = mle r2 (lifted E table) →
      s = mle ρ (lifted E flat) → T₀.passes table (some ((r2, v), (ρ, s))))
    (uniform₁ : ∀ wire challenge table other,
      bare (T₁.check wire challenge table) = bare (T₁.check wire challenge other))
    (passes₁ : ∀ (table : Table) r2 v, v = mle r2 (lifted E table) →
      T₁.passes table (some (r2, v)))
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
    (uniform₅ : ∀ wire challenge table other,
      bare (T₅.check wire challenge table) = bare (T₅.check wire challenge other))
    (passes₅ : ∀ (table : Table) ρ θ v, v = θ * mle ρ (packed table) →
      T₅.passes table (some (ρ, θ, v)))
    (injective : Function.Injective L.block) (units : UnitDifferences L.family)
    (challenges : routeL.Challenges L.weight L.family)
    (commit₁ : Wire → (B₁.shape 1).Payload)
    (commit₂ : Wire → S₂.Payload) (commit₃ : Wire → S₃.Payload) (commit₄ : Wire → S₄.Payload)
    (commit₅ : Wire → S₅.Payload)
    (stateOf : Wire → Fin S₆.blocks → Fin S₆.innerRank → Rq S₆.innerDegree)
    (links : ∀ point, accept point →
      offLinks T₀ T₁ T₂ T₃ T₄ T₅ L read commit value place commits values places registry
        commit₁ commit₂ quarter₃ quarter₄ quarter₅ quarter₆ commit₃ commit₄ commit₅
        stateOf point) :
    Tier.Suffix accept T₀.start (OpensAt T₀.start commit value place key mass)
      (directRoot accept T₀ T₁ T₂ T₃ T₄ T₅ L m₃ m₄ m₅ m₆ read commit value place commits values places flat)
      (T₀.levelError + (1 / Fintype.card E / 2 ^ Root.rootBits 2 +
        (T₁.levelError + (T₂.levelError + (T₃.levelError + (T₄.levelError + (T₅.levelError + L.termError)))))))
      (blocks + 1 + (1 + (blocks₁ + 1 + (S₂.blocks + 1 + (S₃.blocks + 1 +
        (S₄.blocks + 1 + (S₅.blocks + 1 + S₆.blocks)))))))
      (2 * (blocks + 1) * (2 * (2 * (blocks₁ + 1) * (2 * (S₂.blocks + 1) * (2 * (S₃.blocks + 1) *
        (2 * (S₄.blocks + 1) * (2 * (S₅.blocks + 1) * (S₆.blocks + 1)))))))) := by
  have ends₀ := T₀.finish_eq
  have ends₁ := T₁.finish_eq
  have ends₂ := T₂.finish_eq
  have ends₃ := T₃.finish_eq
  have ends₄ := T₄.finish_eq
  have ends₅ := T₅.finish_eq
  have level₅ := Terminal.suffix_linked valid₅ ⟨injective, fits, fun point accepted =>
    (links point accepted).2.2.2.2.2.2.2.2⟩ next₆ units challenges quarter₆ stateOf uniform₅
    passes₅ fun point accepted => (links point accepted).2.2.2.2.2.2.2.1
  have level₄ := Tier.suffix_push_route valid₄ traced₅ next₅ quarter₅ commit₅ (by omega)
    uniform₄ passes₄ (fun point accepted => (links point accepted).2.2.2.2.2.2.1) Sum.inl
    (fun _ found => found) level₅
  have level₃ := Tier.suffix_push_route valid₃ traced₄ next₄ quarter₄ commit₄ (by omega)
    uniform₃ passes₃ (fun point accepted => (links point accepted).2.2.2.2.2.1) Sum.inl
    (fun _ found => found) level₄
  have level₂ := Tier.suffix_push_route valid₂ traced₃ next₃ quarter₃ commit₃ (by omega)
    uniform₂ passes₂ (fun point accepted => (links point accepted).2.2.2.2.1) Sum.inl
    (fun _ found => found) level₃
  have level₁ := Tier.suffix_push card₁ valid₁ packed₂ next₂ commit₂ (by omega) uniform₁ passes₁
    (fun point accepted => (links point accepted).2.2.2.1) Sum.inl
    (fun solution found => by
      show T₂.method.broken solution
      rw [packed₂]
      exact found)
    level₂
  have boundary := root_suffix_pinned (β := β₁) T₀.finish read values places fair₁ next₁
    (by omega) commits (fun opening => Batch.tablesOf opening 0 = flat)
    (fun point opening accepted opens => by
      obtain ⟨ω, rfl, opens⟩ := opens
      rw [pinned₁] at opens
      obtain ⟨_, _, _, _, _, _, _, _, _, registered, _⟩ := (links point accepted).2.1
      have payload := congrFun (links point accepted).2.2.1.2.1 0
      exact ⟨⟨ω, rfl, opens.1⟩, opens.2 (payload.trans registered)⟩)
    (fun point accepted => (links point accepted).2.2.1) Sum.inl
    (fun solution found => by
      show T₁.method.broken solution
      rw [pinned₁]
      exact found)
    level₁
  have level₀ := Tier.suffix_push_offloaded card valid₀ (by omega) flat uniform₀ passes₀ commits
    values places registry commit₁ (fun point accepted => (links point accepted).2.1) key₁ mass₁
    (fun solution => Sum.inl (Batch.groupBreak key₁ openKey₁
      (fun g => 2 * (2 * mass₁ g) * (B₁.fold g).sourceBound (B₁.shape g)) 1 solution))
    (fun solution found => by
      show T₁.method.broken (Batch.groupBreak key₁ openKey₁ _ 1 solution)
      rw [pinned₁]
      show (Option.map _ solution).isSome
      rwa [Option.isSome_map])
    boundary
  refine ⟨?_, ?_, ?_, level₀.protocol, fun _ _ => Iff.rfl, level₀.errorSum, level₀.loopCount, level₀.treeSize⟩
  · intro inner held
    obtain ⟨yes, open_⟩ := level₀.opened inner held
    exact ⟨yes, singletonOpens packed₀ (links _ yes).1 open_⟩
  · intro point opening opened
    obtain ⟨decommitment, values'⟩ := opened
    exact ⟨by simpa only [Prefix.wire_take le_rfl] using decommitment,
      by simpa only [Prefix.wire_take le_rfl] using values'⟩
  · have lawful := level₀.lawfulFrom
    cases lawful
    constructor <;> assumption

#audit_axioms NightstreamFPrime.Spec.Compression.Akita.Extract.FreshTower.singletonTower_suffix

end NightstreamFPrime.Spec.Compression.Akita.Extract.FreshTower
