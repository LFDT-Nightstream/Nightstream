import ProtogaLattice.Proofs.Folding.Lane.Refresh
import ProtogaLattice.Proofs.Folding.Lane.RefreshStep

/-! # The refresh step on the lane cube: counting, completeness and extraction from a tree -/

namespace ProtogaLattice.Claims.TwoAccumulator

open ProtogaLattice.Protocols ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK

open Classical in
/-- DR-020, section 5. On fixed openings, if the fresh opening `wf` and the `K ≥ 1` children `w`
fail `LaneRefreshValid`, every prover of the refresh front end is accepted with claims exact for
them on at most `(laneUnits + K + ℓ₂) · |S|^(2ℓ + ℓ₀ + ℓ₂ + 1)` of the `|S|^(2ℓ + ℓ₀ + ℓ₂ + 2)`
paths, with `ℓ = ℓ₀ + ℓ₁`. The count is over paths for openings fixed beforehand. -/
theorem refresh_count {q : ℕ} {R : Type*} [CommRing R]
    [Algebra (ZMod q) R] {D : ℕ} (cr : CoeffRep q R D) {E : Type*} [Field E]
    [Algebra (ZMod q) E] (ctw : CtTwist E D) {ℓ₀ M : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    {ν : ℕ} (bE : Module.Basis (Fin ν) (ZMod q) E) (rt : RingTwist cr)
    {ℓ₁ ℓz m s κ t ℓ₂ K : ℕ} (pos : (Fin ℓ₁ → Bool) ≃ Fin m) (lay : Layout q ℓz m D)
    (bits : Fin (s + 2) ↪ Fin ℓ₂ → Bool) [Fact (Nat.Prime q)] (d : ℕ) (hK : 0 < K) {b : ℕ}
    (hb : 1 ≤ b) (hDM : D ≤ M) (S : Finset E) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
    (pr : RefreshProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν K) {wf : Fin m → R}
    {w : Fin K → Fin m → R}
    (hv :
      ¬LaneRefreshValid cr idx bE rt pos lay d b cs P x
          (StackAccInst.toLin bE rt inst) wf w) :
    {π ∈ refreshPaths S ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ |
          RefreshProver.LaneAccepts cr ctw idx bE rt bits d b cs P x inst pr π ∧
            RefreshProver.LaneExact cr ctw idx bE rt pos lay bits cs P inst pr wf w
              π}.card ≤
      (laneUnits ℓ₀ ℓ₁ b cs.degree + K + ℓ₂) * S.card ^ (2 * (ℓ₀ + ℓ₁) + ℓ₀ + ℓ₂ + 1) :=
  Protocols.laneRefresh_count cr ctw idx bE rt pos lay bits d hK hb hDM S cs P x inst pr hv

/-- DR-020, sections 3 and 5. For a norm that is the largest centred coefficient, `1 ≤ b`, `D ≤ M`
and at least one child: from children of norm at most `b − 1` whose parent `∑_j d^j w_j` is in
`LaneAccRel`, and a fresh witness in `CCSFreshRelLane` with bound `b − 1`, the honest refresh
prover is accepted at every tuple whose `K + 1` fold challenges are in the challenge set, with
output bound `(K + 1) T (b − 1)`. Its output witness is `∑_i c_i w_i` over the fresh witness and
the children. The output accumulator is in `LaneAccRel` with that bound, every stacked row of it
vanishes and its `e` is `0`. -/
theorem refresh_step_complete {q : ℕ} {R : Type*}
    [CommRing R] [Algebra (ZMod q) R] {D : ℕ} {cr : CoeffRep q R D} {E : Type*}
    [Field E] [Algebra (ZMod q) E] {ctw : CtTwist E D} {ℓ₀ M : ℕ}
    {idx : (Fin ℓ₀ → Bool) ≃ Fin M} {ν : ℕ} {bE : Module.Basis (Fin ν) (ZMod q) E}
    {rt : RingTwist cr} {ℓ₁ ℓz m s κ t ℓ₂ K : ℕ} {pos : (Fin ℓ₁ → Bool) ≃ Fin m}
    {lay : Layout q ℓz m D} {bits : Fin (s + 2) ↪ Fin ℓ₂ → Bool} [Fact (Nat.Prime q)]
    {d : ℕ} {N : NormModel R}
    (hN : ∀ (x : R) (B : ℕ), N.norm x ≤ B ↔ ∀ (t : Fin D), cabs ((cr.rep x).coeff ↑t) ≤ B)
    {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (hK : 0 < K) (Ch : ChallengeSet N)
    (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) {cmf : Fin κ → R} {wf : Fin m → R}
    {ws : Fin K → Fin m → R} {γ : ℕ}
    (hacc : LaneAccRel bE rt pos lay N A (cs.priv P) γ inst (recomb d ws))
    (hws : ∀ (j : Fin K), N.vecNorm (ws j) ≤ b - 1)
    (hfresh : CCSFreshRelLane cr N A lay cs P x (b - 1) cmf wf)
    (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K)
    (hy : ∀ (i : Fin (K + 1)), y.2.2.2 i ∈ Ch.C) :
    LaneRefreshStepAccepts cr ctw idx bE rt pos lay bits d N A b
        ((K + 1) * Ch.T * (b - 1)) cs P x inst cmf
        (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf wf
          ws)
        y ∧
      laneRefreshStepWit
            (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf
              wf ws)
            y =
          ∑ i, y.2.2.2 i • Fin.cons wf ws i ∧
        LaneAccRel bE rt pos lay N A (cs.priv P) ((K + 1) * Ch.T * (b - 1))
            (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
              (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf
                wf ws)
              y)
            (laneRefreshStepWit
              (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst cmf
                wf ws)
              y) ∧
          (∀ (a : Fin ν),
              laneStackRow bE rt pos lay (cs.priv P)
                  (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
                      (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x
                        inst cmf wf ws)
                      y).r
                  (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
                      (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x
                        inst cmf wf ws)
                      y).G
                  a
                  (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
                      (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x
                        inst cmf wf ws)
                      y).u
                  (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
                      (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x
                        inst cmf wf ws)
                      y).Y
                  (laneRefreshStepWit
                    (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x
                      inst cmf wf ws)
                    y) =
                0) ∧
            (laneRefreshStepOut cr ctw idx bE rt bits inst cmf
                  (laneRefreshStepHonest cr ctw idx bE rt pos lay bits d b A cs P x inst
                    cmf wf ws)
                  y).e =
              0 :=
  Protocols.laneRefresh_step_complete hN hb hDM hK Ch A cs P x inst hacc hws hfresh y hy

/-- DR-020, section 5. Special soundness of the refresh step on trees. Take a tree of the front end
with at least `2` children per coordinate of `α`, `β_lo` and `λ⃗`, `K + 1` values of `θ`, `3` of
`γ` and more than `max(2b, deg + 1)` children in every sum-check round. Below each path take one
or more values of `σ`, at least `ν ≤ 2^t` values of `δ` and `t + 1` of `α_f` from the challenge
set, and at each node a star in `C^{K+1}` whose two vectors differ in every coordinate. If the
step accepts at every leaf with output bound `γ`, the break of every input between any node's
openings and the base node's is `0` or a Module-SIS solution at norm `8 T γ`. If every break is
`0`, the base node's openings are valid (`LaneRefreshBindValid`): the fresh opening is in
`CCSFreshRelLane` with bound `b − 1`, and the parent `∑_j d^j o_{j+1}` opens `cm` and is in
`LaneAccRel` with bound `(b − 1) ∑_{j < K} d^j`, whatever `γ` is. -/
theorem refresh_tree_extract {q : ℕ} {R : Type*}
    [CommRing R] [Algebra (ZMod q) R] {D : ℕ} {cr : CoeffRep q R D} {E : Type*}
    [Field E] [Algebra (ZMod q) E] {ctw : CtTwist E D} {ℓ₀ M : ℕ}
    {idx : (Fin ℓ₀ → Bool) ≃ Fin M} {ν : ℕ} {bE : Module.Basis (Fin ν) (ZMod q) E}
    {rt : RingTwist cr} {ℓ₁ ℓz m s κ t ℓ₂ K : ℕ} {pos : (Fin ℓ₁ → Bool) ≃ Fin m}
    {lay : Layout q ℓz m D} {bits : Fin (s + 2) ↪ Fin ℓ₂ → Bool} [Fact (Nat.Prime q)]
    {d : ℕ} {N : NormModel R}
    (hN : ∀ (x : R) (B : ℕ), N.norm x ≤ B ↔ ∀ (t : Fin D), cabs ((cr.rep x).coeff ↑t) ≤ B)
    {b : ℕ} (hb : 1 ≤ b) (hDM : D ≤ M) (hK : 0 < K) (hn : ν ≤ 2 ^ t) (Ch : ChallengeSet N)
    (A : Matrix (Fin κ) (Fin m) R) (cs : FieldCCS (ZMod q) (ℓ₀ + ℓ₁) ℓz s)
    (P : Finset (Fin ℓz → Bool)) (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (cmf : Fin κ → R)
    (pr : LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t κ K) {γ : ℕ}
    {Tα : ChallengeTree E (ℓ₀ + ℓ₁)}
    (hα : ∀ (i : Fin (ℓ₀ + ℓ₁)) (pre : Fin ↑i → E), 1 < (Tα i pre).card)
    {Tβ : (Fin (ℓ₀ + ℓ₁) → E) → ChallengeTree E ℓ₀}
    (hβ : ∀ (α : Fin (ℓ₀ + ℓ₁) → E) (i : Fin ℓ₀) (pre : Fin ↑i → E), 1 < (Tβ α i pre).card)
    {Sθ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → Finset E}
    (hθ : ∀ (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E), K + 1 ≤ (Sθ α βlo).card)
    {Sγ : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → Finset E}
    (hγ : ∀ (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (θ : E), 3 ≤ (Sγ α βlo θ).card)
    {Tr : (Fin (ℓ₀ + ℓ₁) → E) → (Fin ℓ₀ → E) → E → E → ChallengeTree E (ℓ₀ + ℓ₁)}
    (hr :
      ∀ (α : Fin (ℓ₀ + ℓ₁) → E) (βlo : Fin ℓ₀ → E) (θ γ : E) (i : Fin (ℓ₀ + ℓ₁))
        (pre : Fin ↑i → E), laneDeg (ℓ₀ + ℓ₁) b cs.degree i < (Tr α βlo θ γ i pre).card)
    {Tlam : RefreshFrontPath E ℓ₀ (ℓ₀ + ℓ₁) → ChallengeTree E ℓ₂}
    (hlam :
      ∀ (ρ : RefreshFrontPath E ℓ₀ (ℓ₀ + ℓ₁)) (i : Fin ℓ₂) (pre : Fin ↑i → E),
        1 < (Tlam ρ i pre).card)
    {Sσ : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ → Finset R}
    (hSσ : ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam, (Sσ π).Nonempty)
    {Sδ : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → Finset R}
    (hSδ :
      ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam,
        ∀ σ ∈ Sσ π, Sδ (π, σ) ⊆ Ch.C ∧ ν ≤ (Sδ (π, σ)).card)
    {Sα : RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R → R → Finset R}
    (hSα :
      ∀ π ∈ refreshTree Tα Tβ Sθ Sγ Tr Tlam,
        ∀ σ ∈ Sσ π, ∀ δ ∈ Sδ (π, σ), Sα (π, σ) δ ⊆ Ch.C ∧ t + 1 ≤ (Sα (π, σ) δ).card)
    {cb ca : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R → Fin (K + 1) → R}
    (hstar :
      ∀ (z : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R),
        LaneRefreshNode (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα z →
          ∀ (i : Fin (K + 1)), cb z i ∈ Ch.C ∧ ca z i ∈ Ch.C ∧ cb z i ≠ ca z i)
    (hacc :
      ∀ (y : LaneRefreshTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ K),
        LaneRefreshLeaf (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα cb ca y →
          LaneRefreshStepAccepts cr ctw idx bE rt pos lay bits d N A b γ cs P x inst cmf
            pr y)
    {z₀ : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R}
    (h₀ : LaneRefreshNode (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα z₀) :
    (∀ (z : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R),
        LaneRefreshNode (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα z →
          ∀ (i : Fin (K + 1)),
            starCollision pr.fold z₀ (cb z₀) (ca z₀) z (cb z) (ca z) i = 0 ∨
              IsMSISSolution N A (8 * Ch.T * γ)
                (starCollision pr.fold z₀ (cb z₀) (ca z₀) z (cb z) (ca z) i)) ∧
      ((∀ (z : (RefreshPath E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ × R) × R × R),
          LaneRefreshNode (refreshTree Tα Tβ Sθ Sγ Tr Tlam) Sσ Sδ Sα z →
            ∀ (i : Fin (K + 1)),
              starCollision pr.fold z₀ (cb z₀) (ca z₀) z (cb z) (ca z) i = 0) →
        LaneRefreshBindValid cr bE rt pos lay d N A cs P x b inst cmf
          (starExtract pr.fold z₀ (cb z₀) (ca z₀))) :=
  Protocols.laneRefresh_step_tree_extract hN hb hDM hK hn Ch A cs P x inst cmf pr hα hβ hθ hγ hr
    hlam hSσ hSδ hSα hstar hacc h₀

end ProtogaLattice.Claims.TwoAccumulator
