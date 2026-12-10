import ProtogaLattice.Proofs.Folding.Lane.Slots
import tests.V1.LaneRun

/-!
# DR-038: v1's chain with one slot per circuit, its extraction at `κ = 17`

Decision record: `paper/decisions/DR-038-incremental-memory.md`, Route A's item 2. The chain keeps
one accumulator per circuit (`Proofs.Folding.Lane.Slots`), every circuit's CCS of `F'`'s shape over
one key. Each `def … : Prop` states one claim, and the `theorem` after it proves it from the
library.

* `LaneSlotExtraction`: extraction backwards over a chain of `k` slots, `SlotChain.extract` over
  any ring setting. At every node whose subtrees have only zero collisions, every collision is `0`
  or a solution of `MSIS_{6Tγ}` for the bound of its slot's children; if every collision is `0`,
  every slot's extracted witness is in `LaneAccRel` with bound `γ_max + L_i T (b − 1)` for `L_i`
  folds into slot `i`, and every fresh opening is valid.
* `V1LaneSlotChain`: `SlotChain.extract` at v1, `T = 128`, `b = 2`, `ν = 2` rows and `t = 1`. With
  at most `64` folds into each slot, a node needs `MSIS_{6T(8192 + 128 j)}` for `j` folds into its
  slot below it, at most `12484608`, within the chain's bound `16777216`. Each slot's witness has
  `V1LaneFoldChain`'s bound for its own depth, whatever the other slots' depths.

A refresh is not a node of the chain here, so each slot stays within `64` folds (DR-038, item 1).
-/

namespace ProtogaLattice.Tests.LaneSlots

open Finset Fintype ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
  ProtogaLattice.Protocols ProtogaLattice.Params

universe u

/-- Extraction backwards over a chain of `k` slots on the lane cube, over any ring with a
coefficient representation and a norm that is the largest centred coefficient. Setting: a chain
(`SlotChain`), `1 ≤ b`, `D ≤ M`, `ν ≤ 2^t` stacked rows, the grid inside the challenge set `C`
with at least `ν` and `t + 1` elements, `S` with at least `3` elements and more than
`max(2b, deg_j + 1)` for every slot's CCS, and a strategy whose choices lie in the grids with
`c ≠ c'`. For every tree with `Ls i` folds into slot `i` accepted from the instances `insts`:
`CollOK` at the bound `γ_max + L' T (b − 1)` of a node's slot's children, for `L'` folds into that
slot below it, and if every collision is `0`, every slot's extracted witness is in `LaneAccRel` for
its CCS at its input's carried point and multipliers with bound `γ_max + L_i T (b − 1)`, and every
fresh opening of every node is in `CCSFreshRelLane` for its slot's CCS with bound `b − 1`
(`FreshOK`). -/
def LaneSlotExtraction : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (R E : Type u) [CommRing R] [Algebra (ZMod q) R] [Field E]
    [Algebra (ZMod q) E] (k D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t : ℕ)
    (C : SlotChain q R E k D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ) (Ch : ChallengeSet C.N)
    (st : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂) → StackPick R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂),
    (∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) → 1 ≤ C.b → D ≤ M →
    ν ≤ 2 ^ t → C.grid ⊆ Ch.C → ν ≤ #C.grid → t + 1 ≤ #C.grid → 3 ≤ #C.S →
    (∀ j, max (2 * C.b) ((C.cs j).degree + 1) < #C.S) → C.ValidStrategy st →
    ∀ (Ls : Fin k → ℕ) (tr : SlotTree q R E k κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t Ls)
      (h : List (StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂))
      (insts : Fin k → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t),
      C.Accepts insts tr →
      C.CollOK st (fun j => 6 * Ch.T * (C.γmax + j * Ch.T * (C.b - 1))) h insts tr ∧
        (C.AllZero st h insts tr →
          (∀ i, LaneAccRel C.bE C.rt C.pos C.lay C.N C.A ((C.cs i).priv C.P)
              (C.γmax + Ls i * Ch.T * (C.b - 1)) (insts i) (slotExt C st h insts tr i)) ∧
            C.FreshOK st h insts tr)

theorem laneSlotExtraction : LaneSlotExtraction.{u} := by
  intro q _ R E _ _ _ _ k D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t C Ch st hN hb hDM hn hgrid hσ hα hS3 hSd hst
    Ls tr h insts hA
  exact C.extract hN hb hDM hn Ch hgrid hσ hα hS3 hSd hst tr h insts hA

/-- v1's chain of `k` slots on the lane cube, `SlotChain.extract` at `t = 1`. At v1's instance
with any layout and readings' points, as in `V1LaneFoldChain`, with a CCS of `s` matrices for each
slot: for every accepted tree with `Ls i` folds into slot `i` from instances at depths `d i`, with
`d i + Ls i ≤ 64` for every slot, every node with `j` folds into its slot below it has every
collision `0` or a solution of `MSIS` with bound `6T(8192 + 128 j)`, and so with bound
`16777216`; and if every collision is `0`, slot `i`'s extracted witness is in `LaneAccRel` for its
CCS with bound `8192 + (64 − d i) · 128`, with every fresh opening valid. -/
def V1LaneSlotChain : Prop :=
  ∀ (q : ℕ) [Fact q.Prime] (E : Type u) [Field E] [Algebra (ZMod q) E]
    (bE : Module.Basis (Fin 2) (ZMod q) E) (idx : (Fin 6 → Bool) ≃ Fin 64) (k ℓ₁ ℓz ℓ₂ m s κ : ℕ)
    (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (lay : Layout q ℓz m 64)
    (bits : Fin (s + 2) ↪ (Fin ℓ₂ → Bool)) (A : Matrix (Fin κ) (Fin m) (NegaQ q 64))
    (cs : Fin k → FieldCCS (ZMod q) (6 + ℓ₁) ℓz s) (P : Finset (Fin ℓz → Bool)) (S : Finset E)
    (Ch : ChallengeSet (negaNorm q 64)) (grid : Finset (NegaQ q 64))
    (st : List (StackTuple (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂) → StackPick (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂)
    (d Ls : Fin k → ℕ) (tr : SlotTree q (NegaQ q 64) E k κ 6 ℓ₁ ℓz ℓ₂ m (s + 2) 2 1 Ls)
    (h : List (StackTuple (NegaQ q 64) E 6 (6 + ℓ₁) ℓ₂))
    (insts : Fin k → StackAccInst (NegaQ q 64) E κ (6 + ℓ₁) s 64 2 1),
    let C : SlotChain q (NegaQ q 64) E k 64 6 64 2 ℓ₁ ℓz ℓ₂ m s κ :=
      ⟨negaCoeffRep q 64, negaCtTwist E 64, idx, bE, negaRingTwist q 64, pos, lay, bits,
        negaNorm q 64, A, cs, P, 2, S, grid, Params.v1.foldOut⟩
    Ch.T = 128 → grid ⊆ Ch.C → 5 ≤ #S → (∀ j, (cs j).degree + 2 ≤ #S) → C.ValidStrategy st →
    (∀ i, d i + Ls i ≤ Params.v1.L) → C.Accepts insts tr →
    C.CollOK st (fun j => 6 * 128 * (8192 + j * 128)) h insts tr ∧
      C.CollOK st (fun _ => Params.v1.chainMSIS) h insts tr ∧
      (C.AllZero st h insts tr →
        (∀ i, LaneAccRel bE (negaRingTwist q 64) pos lay (negaNorm q 64) A ((cs i).priv P)
            (8192 + (64 - d i) * 128) (insts i) (slotExt C st h insts tr i)) ∧
          C.FreshOK st h insts tr)

theorem v1LaneSlotChain : V1LaneSlotChain.{u} := by
  have hL : Params.v1.L = 64 := by decide
  have h21 : Params.v1.foldOut = 8192 := by decide
  have hcm : Params.v1.chainMSIS = 16777216 := by decide
  intro q _ E _ _ bE idx k ℓ₁ ℓz ℓ₂ m s κ pos lay bits A cs P S Ch grid st d Ls tr h insts C hT
    hgrid hS5 hSd hst hdL hA
  have hdL' : ∀ i, d i + Ls i ≤ 64 := fun i => hL ▸ hdL i
  obtain ⟨-, -, -, -, hc, hc', hne⟩ := hst []
  have hg2 : 2 ≤ #grid := one_lt_card.mpr ⟨_, hc, _, hc', hne⟩
  obtain ⟨hcoll, hvalid⟩ := C.extract negaNorm_norm_le_iff (by norm_num) le_rfl
    (show 2 ≤ 2 ^ 1 by norm_num) Ch hgrid hg2 (show 1 + 1 ≤ #grid by omega)
    (show 3 ≤ #S by omega)
    (fun j => show max (2 * 2) ((cs j).degree + 1) < #S from max_lt (by omega) (by have := hSd j; omega))
    hst tr h insts hA
  refine ⟨SlotChain.CollOK.mono C tr h insts (fun i n hn => ?_) hcoll,
    SlotChain.CollOK.mono C tr h insts (fun i n hn => ?_) hcoll, fun hz => ?_⟩
  · show 6 * Ch.T * (Params.v1.foldOut + n * Ch.T * (2 - 1)) ≤ 6 * 128 * (8192 + n * 128)
    rw [hT, h21]
    omega
  · show 6 * Ch.T * (Params.v1.foldOut + n * Ch.T * (2 - 1)) ≤ Params.v1.chainMSIS
    have := hdL' i
    rw [hT, h21, hcm]
    omega
  · obtain ⟨hrel, hfr⟩ := hvalid hz
    refine ⟨fun i => (hrel i).mono ?_, hfr⟩
    show Params.v1.foldOut + Ls i * Ch.T * (2 - 1) ≤ 8192 + (64 - d i) * 128
    have := hdL' i
    rw [hT, h21]
    omega

/-! ## Axiom audit: the targets and every theorem of `Proofs/Folding/Lane/Slots.lean` -/

#audit_axioms ProtogaLattice.Tests.LaneSlots.laneSlotExtraction
#audit_axioms ProtogaLattice.Tests.LaneSlots.v1LaneSlotChain
#audit_axioms ProtogaLattice.Protocols.SlotChain.lt_update_succ
#audit_axioms ProtogaLattice.Protocols.SlotChain.CollOK.mono
#audit_axioms ProtogaLattice.Protocols.SlotChain.extract

end ProtogaLattice.Tests.LaneSlots
