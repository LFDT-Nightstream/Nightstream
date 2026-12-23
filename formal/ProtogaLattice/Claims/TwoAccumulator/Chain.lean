import ProtogaLattice.Proofs.Folding.Lane.TwoSlotChainHonest

/-! # The two-slot run on the lane cube: extraction over light and refresh folds, and the honest tree -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

/-- DR-020, section 5. Write `γ(d) = γ_max + (cap − d) T (b − 1)`. Take an accepted tree of a
two-slot run, a valid rewinding strategy, `K` digits at the radix that reach at most `γ_max`,
and a final check whose bound is at most `γ(d)` at every depth up to the cap. Every break of a
light node that folds a slot at depth `d` is `0` or a Module-SIS solution at norm `6 T γ(d +
1)`, and every break of a refresh node is `0` or a solution at norm `8 T γ(0)`. If every break
is `0`, both slots at every node open in `LaneAccRel` with bound `γ` of their depth, and every
fresh opening is in `CCSFreshRelLane` with bound `b − 1` for its node's commitment and public
values. No bound depends on the run's length. -/
theorem chain_extract {q : ℕ} [Fact (Nat.Prime q)] {R : Type*}
    {E : Type*} [CommRing R] [Algebra (ZMod q) R] [Field E] [Algebra (ZMod q) E]
    {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K : ℕ} (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (hN :
      ∀ (x : R) (B : ℕ), C.N.norm x ≤ B ↔ ∀ (i : Fin D), cabs ((C.cr.rep x).coeff ↑i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ C.grid.card) (hα : t + 1 ≤ C.grid.card) (hS3 : 3 ≤ C.S.card)
    (hSK : K + 1 ≤ C.S.card) (hSd : max (2 * C.b) (C.cs.degree + 1) < C.S.card)
    (hR : (C.b - 1) * ∑ j ∈ Finset.range K, C.radix ^ j ≤ C.γmax)
    (hfin : ∀ d ≤ C.cap, C.γfin d ≤ C.γmax + (C.cap - d) * Ch.T * (C.b - 1))
    {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} (hst : C.ValidStrategy st)
    (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Protocols.TwoSlot.Schedule)
    (insts : Protocols.TwoSlot.CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) :
    C.Accepts sch insts tr →
      C.CollOK st (fun d => 6 * Ch.T * (C.γmax + (C.cap - (d + 1)) * Ch.T * (C.b - 1)))
          (8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1))) h sch insts tr ∧
        (C.AllZero st h sch insts tr →
          C.AccOK st (fun d => C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) h sch insts tr ∧
            C.FreshOK st h sch insts tr) :=
  Protocols.TwoSlotChain.extract C hN hb hDM hK hn Ch hgrid hσ hα hS3 hSK hSd hR hfin hst tr h sch
    insts

/-- `chain_extract` as one alternative. Under its conditions an accepted tree has a node, on some
branch of the grids, whose break is a Module-SIS solution at norm `8 T γ(0)` for the key, or at
every node each slot's extracted witness is in `LaneAccRel` with bound `γ(d)` of its depth and
every fresh opening is in `CCSFreshRelLane` with bound `b − 1`. -/
theorem chain_dichotomy {q : ℕ} [Fact (Nat.Prime q)]
    {R : Type*} {E : Type*} [CommRing R] [Algebra (ZMod q) R] [Field E] [Algebra (ZMod q) E]
    {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K : ℕ} (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (hN :
      ∀ (x : R) (B : ℕ), C.N.norm x ≤ B ↔ ∀ (i : Fin D), cabs ((C.cr.rep x).coeff ↑i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ C.grid.card) (hα : t + 1 ≤ C.grid.card) (hS3 : 3 ≤ C.S.card)
    (hSK : K + 1 ≤ C.S.card) (hSd : max (2 * C.b) (C.cs.degree + 1) < C.S.card)
    (hR : (C.b - 1) * ∑ j ∈ Finset.range K, C.radix ^ j ≤ C.γmax)
    (hfin : ∀ d ≤ C.cap, C.γfin d ≤ C.γmax + (C.cap - d) * Ch.T * (C.b - 1))
    {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} (hst : C.ValidStrategy st)
    (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Protocols.TwoSlot.Schedule)
    (insts : Protocols.TwoSlot.CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (hA : C.Accepts sch insts tr) :
    C.SomeMSIS st (fun _ => 8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1)))
        (8 * Ch.T * (C.γmax + C.cap * Ch.T * (C.b - 1))) h sch insts tr ∨
      C.AccOK st (fun d => C.γmax + (C.cap - d) * Ch.T * (C.b - 1)) h sch insts tr ∧
        C.FreshOK st h sch insts tr :=
  Protocols.TwoSlotChain.extract_dichotomy C hN hb hDM hK hn Ch hgrid hσ hα hS3 hSK hSd hR hfin
    hst tr h sch insts hA

/-- `chain_extract` at `T = 128`, `b = 2`, radix `3`, cap `64` and `γ_max = (3^K − 1) / 2`, with the
final check's bound at most `Params.TwoSlot.gamma K d` at every depth `d ≤ 64`. Every break of
an accepted tree is `0` or a Module-SIS solution at norm `Params.TwoSlot.lightNode K d` at a
light node that folds a slot at depth `d`, and at `Params.TwoSlot.refreshNode K` at a refresh
node. Every break is also `0` or a solution at `Params.TwoSlot.refreshNode K`. If every break is
`0`, each slot at every node opens with bound `Params.TwoSlot.gamma K` of its depth and every
fresh opening is valid. -/
theorem chain_norms {q : ℕ} [Fact (Nat.Prime q)]
    {R : Type*} {E : Type*} [CommRing R] [Algebra (ZMod q) R] [Field E] [Algebra (ZMod q) E]
    {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K : ℕ} (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (hN :
      ∀ (x : R) (B : ℕ), C.N.norm x ≤ B ↔ ∀ (i : Fin D), cabs ((C.cr.rep x).coeff ↑i) ≤ B)
    (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet C.N)
    (hgrid : C.grid ⊆ Ch.C) (hσ : ν ≤ C.grid.card) (hα : t + 1 ≤ C.grid.card) (hS3 : 3 ≤ C.S.card)
    (hSK : K + 1 ≤ C.S.card) (hSd : max (2 * C.b) (C.cs.degree + 1) < C.S.card)
    (hT : Ch.T = Params.TwoSlot.expansion) (hb : C.b = 2) (hradix : C.radix = 3)
    (hcap : C.cap = Params.TwoSlot.cap) (hγ : C.γmax = Params.TwoSlot.digitRange K)
    (hfin : ∀ d ≤ Params.TwoSlot.cap, C.γfin d ≤ Params.TwoSlot.gamma K d)
    {st : TwoSlotStrategy R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K} (hst : C.ValidStrategy st)
    (tr : TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K)
    (h : List (TwoSlotTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)) (sch : Protocols.TwoSlot.Schedule)
    (insts : Protocols.TwoSlot.CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (hA : C.Accepts sch insts tr) :
    C.CollOK st (Params.TwoSlot.lightNode K) (Params.TwoSlot.refreshNode K) h sch insts tr ∧
      C.CollOK st (fun _ => Params.TwoSlot.refreshNode K) (Params.TwoSlot.refreshNode K) h sch
          insts tr ∧
        (C.AllZero st h sch insts tr →
          C.AccOK st (Params.TwoSlot.gamma K) h sch insts tr ∧ C.FreshOK st h sch insts tr) :=
  Protocols.TwoSlotChain.extract_params C hN hDM hK hn Ch hgrid hσ hα hS3 hSK hSd hT hb hradix
    hcap hγ hfin hst tr h sch insts hA

/-- DR-020, sections 3 and 5. Write `limit(d) = (K + 1 + d) T (b − 1)`. Let `split` give, for every
witness of norm at most `(b − 1) ∑_{j < K} radix^j`, children of norm at most `b − 1` that
recombine to it. Let `limit(cap)` be at most that norm and the final check's bound at least
`limit(d)` at every depth `d ≤ cap`. From a schedule state within the cap and slots whose
witnesses are in `LaneAccRel` with bound `limit` of their depths, the verifier accepts the
honest prover's tree at every node, for every list of fresh inputs in `CCSFreshRelLane` with
bound `b − 1`. -/
theorem honest_tree_accepted {q : ℕ} [Fact (Nat.Prime q)]
    {R : Type*} {E : Type*} [CommRing R] [Algebra (ZMod q) R] [Field E] [Algebra (ZMod q) E]
    {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K : ℕ} (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)
    (hN :
      ∀ (x : R) (B : ℕ), C.N.norm x ≤ B ↔ ∀ (i : Fin D), cabs ((C.cr.rep x).coeff ↑i) ≤ B)
    (hb : 1 ≤ C.b) (hDM : D ≤ M) (hK : 0 < K) (Ch : ChallengeSet C.N) (hgrid : C.grid ⊆ Ch.C)
    {split : (Fin m → R) → Fin K → Fin m → R}
    (hsplit :
      ∀ (w : Fin m → R),
        C.N.vecNorm w ≤ (C.b - 1) * ∑ j ∈ Finset.range K, C.radix ^ j →
          recomb C.radix (split w) = w ∧
            ∀ (j : Fin K), C.N.vecNorm (split w j) ≤ C.b - 1)
    (hlim : (K + 1 + C.cap) * Ch.T * (C.b - 1) ≤ (C.b - 1) * ∑ j ∈ Finset.range K, C.radix ^ j)
    (hfin : ∀ d ≤ C.cap, (K + 1 + d) * Ch.T * (C.b - 1) ≤ C.γfin d)
    (fr : List (((Fin ℓz → Bool) → ZMod q) × (Fin m → R))) (sch : Protocols.TwoSlot.Schedule)
    (insts : Protocols.TwoSlot.CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (ws : Protocols.TwoSlot.CircuitKind → Fin m → R) :
    sch.within C.cap →
      (∀ (k : Protocols.TwoSlot.CircuitKind),
          LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
            ((K + 1 + sch.depths.get k) * Ch.T * (C.b - 1)) (insts k) (ws k)) →
        (∀ f ∈ fr,
            CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.1 (C.b - 1) (C.A.mulVec f.2)
              f.2) →
          C.Accepts sch insts (C.honestTree split fr sch insts ws) :=
  Protocols.TwoSlotChain.honestTree_accepts C hN hb hDM hK Ch hgrid hsplit hlim hfin fr sch insts
    ws

end ProtogaLattice.Claims.TwoAccumulator
