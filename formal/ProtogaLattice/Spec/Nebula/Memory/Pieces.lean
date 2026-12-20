import ProtogaLattice.Proofs.Nebula.Memory.Link

/-!
# Memory boundaries between linked execution pieces
-/


namespace ProtogaLattice.Protocols.Memory

open Finset ProtogaLattice.Protocols.IVC

/-- Two extracted one-step witnesses with the same boundary form one valid run. The boundary is
an equality of the complete state digest; collision handling remains in `attests_or_collision`. -/
theorem twoPieces_validRun {T : Types} (S : Scheme T) (z0 mid zn : T.State)
    (a b : T.Witness) (ha : S.valid z0 a) (hab : S.step z0 a = mid)
    (hb : S.valid mid b) (hbn : S.step mid b = zn) :
    S.ValidRun z0 [a, b] ∧ [a, b].foldl S.step z0 = zn := by
  subst mid
  simp [Scheme.ValidRun, ha, hb, hbn]

/-- The original whole-run memory theorem applies to two linked extracted pieces. -/
theorem twoPieces_attests {E Digest σ W : Type} [CommRing E] {T : Types} (S : Scheme T)
    {ctx : Context E Digest} {app : Application ctx.plan.toGeometry σ}
    {binding : StateBinding E Digest σ W T.State} {n : ℕ}
    {read : T.Witness → MemoryStep σ W Digest} {Reach : Carry E Digest → Prop} {startWords : W}
    (valid : ctx.plan.Valid) (ref : Refines ctx app binding n S.valid S.step read Reach)
    (startDecode : binding.decode startWords = startCarry ctx)
    {z0 mid zn : T.State} {a b : T.Witness} {m : MemoryClaim σ W Digest}
    (ha : S.valid z0 a) (hab : S.step z0 a = mid)
    (hb : S.valid mid b) (hbn : S.step mid b = zn)
    (checks : ClaimChecks ctx binding startWords n [a, b].length z0 zn m) :
    Attests ctx app (m.statement ([a, b].length * n)) (runOf read [a, b]) ∨
      RunStateCollision read binding (m.initial, startWords) [a, b] (m.final, m.finalWords) ∨
      RunCollision ctx (runOf read [a, b]) m.segments ∨
      ∃ k < m.segments, BadChallenge ctx (segmentView ctx (runOf read [a, b]) k) := by
  obtain ⟨run, reach⟩ := twoPieces_validRun S z0 mid zn a b ha hab hb hbn
  exact attests_or_collision S valid ref startDecode run reach checks

/-- A trusted memory relation and whole logical run claim. -/
structure PieceMemoryData (E Digest σ W : Type) [CommRing E] (T : Types) where
  scheme : Scheme T
  ctx : Context E Digest
  app : Application ctx.plan.toGeometry σ
  binding : StateBinding E Digest σ W T.State
  n : ℕ
  read : T.Witness → MemoryStep σ W Digest
  Reach : Carry E Digest → Prop
  startWords : W
  initial : T.State
  final : T.State
  claim : MemoryClaim σ W Digest
  planValid : ctx.plan.Valid
  refines : Refines ctx app binding n scheme.valid scheme.step read Reach
  startDecode : binding.decode startWords = startCarry ctx

/-- One logical run extracted as two consecutive one-step pieces under this relation. -/
structure TwoPieceMemory (E Digest σ W : Type) [CommRing E] (T : Types)
    extends PieceMemoryData E Digest σ W T where
  midpoint : T.State
  first : T.Witness
  second : T.Witness
  firstValid : scheme.valid initial first
  firstEnd : scheme.step initial first = midpoint
  secondValid : scheme.valid midpoint second
  secondEnd : scheme.step midpoint second = final
  checks : ClaimChecks ctx binding startWords n [first, second].length initial final claim

/-- The interleaving is one extracted one-step run. -/
structure OnePieceMemory (E Digest σ W : Type) [CommRing E] (T : Types)
    extends PieceMemoryData E Digest σ W T where
  witness : T.Witness
  stepValid : scheme.valid initial witness
  stepEnd : scheme.step initial witness = final
  checks : ClaimChecks ctx binding startWords n [witness].length initial final claim

/-- The whole memory statement, with the original collision and bad-challenge alternatives. -/
def PieceMemoryOutcome {E Digest σ W : Type} [CommRing E] {T : Types}
    (d : PieceMemoryData E Digest σ W T) (ws : List T.Witness) : Prop :=
  Attests d.ctx d.app (d.claim.statement (ws.length * d.n)) (runOf d.read ws) ∨
    RunStateCollision d.read d.binding (d.claim.initial, d.startWords) ws (d.claim.final, d.claim.finalWords) ∨
    RunCollision d.ctx (runOf d.read ws) d.claim.segments ∨
    ∃ k < d.claim.segments, BadChallenge d.ctx (segmentView d.ctx (runOf d.read ws) k)

/-- A two-piece extraction gives the original whole-run memory statement or its original errors. -/
theorem TwoPieceMemory.attests {E Digest σ W : Type} [CommRing E] {T : Types}
    (p : TwoPieceMemory E Digest σ W T) :
    PieceMemoryOutcome p.toPieceMemoryData [p.first, p.second] := by
  exact twoPieces_attests p.scheme p.planValid p.refines p.startDecode
    p.firstValid p.firstEnd p.secondValid p.secondEnd p.checks

/-- A one-piece extraction gives the interleaving's original whole-run memory statement or errors. -/
theorem OnePieceMemory.attests {E Digest σ W : Type} [CommRing E] {T : Types}
    (p : OnePieceMemory E Digest σ W T) : PieceMemoryOutcome p.toPieceMemoryData [p.witness] := by
  have run : p.scheme.ValidRun p.initial [p.witness] := ⟨p.stepValid, trivial⟩
  have reach : [p.witness].foldl p.scheme.step p.initial = p.final := by simpa using p.stepEnd
  exact attests_or_collision p.scheme p.planValid p.refines p.startDecode run reach p.checks

/-- Five extracted ordered runs compose into two whole WASM runs and one interleaving run. -/
theorem fiveFreshMemory {E₀ D₀ σ₀ W₀ E₁ D₁ σ₁ W₁ E₂ D₂ σ₂ W₂ : Type}
    [CommRing E₀] [CommRing E₁] [CommRing E₂] {T₀ T₁ T₂ : Types}
    (w₀ : TwoPieceMemory E₀ D₀ σ₀ W₀ T₀) (w₁ : TwoPieceMemory E₁ D₁ σ₁ W₁ T₁)
    (interleaving : OnePieceMemory E₂ D₂ σ₂ W₂ T₂) :
    PieceMemoryOutcome w₀.toPieceMemoryData [w₀.first, w₀.second] ∧
    PieceMemoryOutcome w₁.toPieceMemoryData [w₁.first, w₁.second] ∧
    PieceMemoryOutcome interleaving.toPieceMemoryData [interleaving.witness] :=
  ⟨w₀.attests, w₁.attests, interleaving.attests⟩

/-- The error alternatives already present in the original memory theorem. -/
def PieceMemoryError {E Digest σ W : Type} [CommRing E] {T : Types}
    (d : PieceMemoryData E Digest σ W T) (ws : List T.Witness) : Prop :=
  RunStateCollision d.read d.binding (d.claim.initial, d.startWords) ws (d.claim.final, d.claim.finalWords) ∨
    RunCollision d.ctx (runOf d.read ws) d.claim.segments ∨
    ∃ k < d.claim.segments, BadChallenge d.ctx (segmentView d.ctx (runOf d.read ws) k)

/-- All logical runs attest, or one of their original memory errors occurs. -/
def FiveAttestsOrError {E₀ D₀ σ₀ W₀ E₁ D₁ σ₁ W₁ E₂ D₂ σ₂ W₂ : Type}
    [CommRing E₀] [CommRing E₁] [CommRing E₂] {T₀ T₁ T₂ : Types}
    (w₀ : TwoPieceMemory E₀ D₀ σ₀ W₀ T₀) (w₁ : TwoPieceMemory E₁ D₁ σ₁ W₁ T₁)
    (interleaving : OnePieceMemory E₂ D₂ σ₂ W₂ T₂) : Prop :=
    (Attests w₀.ctx w₀.app (w₀.claim.statement (2 * w₀.n)) (runOf w₀.read [w₀.first, w₀.second]) ∧
     Attests w₁.ctx w₁.app (w₁.claim.statement (2 * w₁.n)) (runOf w₁.read [w₁.first, w₁.second]) ∧
     Attests interleaving.ctx interleaving.app (interleaving.claim.statement interleaving.n)
       (runOf interleaving.read [interleaving.witness])) ∨
    PieceMemoryError w₀.toPieceMemoryData [w₀.first, w₀.second] ∨
    PieceMemoryError w₁.toPieceMemoryData [w₁.first, w₁.second] ∨
    PieceMemoryError interleaving.toPieceMemoryData [interleaving.witness]

/-- All three logical runs attest, or one of their original memory errors occurs. -/
theorem fiveFreshJoint {E₀ D₀ σ₀ W₀ E₁ D₁ σ₁ W₁ E₂ D₂ σ₂ W₂ : Type}
    [CommRing E₀] [CommRing E₁] [CommRing E₂] {T₀ T₁ T₂ : Types}
    (w₀ : TwoPieceMemory E₀ D₀ σ₀ W₀ T₀) (w₁ : TwoPieceMemory E₁ D₁ σ₁ W₁ T₁)
    (interleaving : OnePieceMemory E₂ D₂ σ₂ W₂ T₂) :
    FiveAttestsOrError w₀ w₁ interleaving := by
  obtain ⟨h₀, h₁, h₂⟩ := fiveFreshMemory w₀ w₁ interleaving
  rcases h₀ with h₀ | e₀
  · rcases h₁ with h₁ | e₁
    · rcases h₂ with h₂ | e₂
      · exact Or.inl ⟨h₀, h₁, by simpa using h₂⟩
      · exact Or.inr (Or.inr (Or.inr e₂))
    · exact Or.inr (Or.inr (Or.inl e₁))
  · exact Or.inr (Or.inl e₀)

/-- A common tape space with five failure sets has the union bound. -/
theorem fiveFailureCard {Ω : Type} [DecidableEq Ω] (bad : Fin 5 → Finset Ω) :
    (Finset.univ.biUnion bad).card ≤ ∑ i, (bad i).card := by
  exact Finset.card_biUnion_le

/-- If each piece has the same cardinal bound on one common tape space, the union loses a factor five. -/
theorem fiveFailureUniform {Ω : Type} [DecidableEq Ω] (bad : Fin 5 → Finset Ω)
    (bound : ℕ) (h : ∀ i, (bad i).card ≤ bound) :
    (Finset.univ.biUnion bad).card ≤ 5 * bound := by
  calc
    (Finset.univ.biUnion bad).card ≤ ∑ i, (bad i).card := fiveFailureCard bad
    _ ≤ ∑ _i : Fin 5, bound := Finset.sum_le_sum fun i _ => h i
    _ = 5 * bound := by simp

/-- A common-tape extraction gives the joint logical outcome outside the five failure sets, whose
union is at most five times an individual cardinal bound. This assumes a joint extraction on that
common tape; the per-run v1 theorem does not construct one here. -/
theorem fiveFreshExtractedAndBound {Ω : Type} [DecidableEq Ω]
    {E₀ D₀ σ₀ W₀ E₁ D₁ σ₁ W₁ E₂ D₂ σ₂ W₂ : Type}
    [CommRing E₀] [CommRing E₁] [CommRing E₂] {T₀ T₁ T₂ : Types}
    (bad : Fin 5 → Finset Ω) (bound : ℕ) (hb : ∀ i, (bad i).card ≤ bound)
    (w₀ : ∀ t, t ∉ Finset.univ.biUnion bad → TwoPieceMemory E₀ D₀ σ₀ W₀ T₀)
    (w₁ : ∀ t, t ∉ Finset.univ.biUnion bad → TwoPieceMemory E₁ D₁ σ₁ W₁ T₁)
    (interleaving : ∀ t, t ∉ Finset.univ.biUnion bad → OnePieceMemory E₂ D₂ σ₂ W₂ T₂) :
    (∀ t (ht : t ∉ Finset.univ.biUnion bad), FiveAttestsOrError (w₀ t ht) (w₁ t ht) (interleaving t ht)) ∧
      (Finset.univ.biUnion bad).card ≤ 5 * bound := by
  exact ⟨fun t ht => fiveFreshJoint (w₀ t ht) (w₁ t ht) (interleaving t ht), fiveFailureUniform bad bound hb⟩

end ProtogaLattice.Protocols.Memory
