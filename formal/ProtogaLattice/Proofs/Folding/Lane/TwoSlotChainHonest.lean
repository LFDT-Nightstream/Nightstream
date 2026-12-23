import ProtogaLattice.Proofs.Folding.Lane.TwoSlotChain
import ProtogaLattice.Spec.Folding.Lane.Schedule

/-!
# The two-slot run on the lane cube: the honest prover's tree, accepted

Decision records: `paper/decisions/DR-020-refresh.md`, sections 3 and 5, on DR-030's lane cube.
The honest prover of a two-slot run folds fresh inputs `(x, w)`, each with the commitment `A w`,
onto the slot the schedule selects. While that slot's depth is below the cap it folds by the
step's honest prover (`LaneChain.honestProver`), the witness becoming `w_0 + c w` and the depth
growing by `1`. At the cap it splits the slot's witness `w_0` into `K` children at the radix and
folds by the refresh step's honest prover (`laneRefreshStepHonest`), the witness becoming
`∑_i c_i w_i` over the fresh witness and the children and the depth `0`.

* `TwoSlotChain.honestTree`: the honest prover's tree over a list of fresh inputs, in the model of
  `Proofs.Folding.Lane.TwoSlotChain`, for a function `split` that gives the children.
* `TwoSlotChain.honestTree_accepts`: write `limit(d) = (K + 1 + d) T (b − 1)`. A refresh outputs
  at `limit(0)` (`laneRefresh_step_complete`) and a light fold adds `T(b − 1)`
  (`lane_step_complete`), so a slot at depth `d` holds a witness within `limit(d)`. If `split`
  gives children of norm at most `b − 1` for every witness within `(b − 1) ∑_{j < K} radix^j`,
  `limit(cap)` is within that bound, and the final check's bound is at least `limit(d)` up to the
  cap, the verifier accepts the honest tree at every node, from slots within `limit` of their
  depths, for any number of fresh inputs.
* `TwoSlotChain.honestTree_accepts_zero`: the same from the schedule's base with both slots the
  all-zero accumulator.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open TwoSlot (CircuitKind Schedule)
open scoped Matrix

universe u v

variable {q : ℕ} [Fact q.Prime] {R : Type u} {E : Type v} [CommRing R] [Algebra (ZMod q) R]
  [Field E] [Algebra (ZMod q) E] {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t K : ℕ}

namespace TwoSlotChain

variable (C : TwoSlotChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)

/-- The honest refresh step prover on the accumulator `inst`, the children `ws` of its witness and
the fresh input `(x, w_f)`. -/
noncomputable def refreshHonest (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (ws : Fin K → Fin m → R) (wf : Fin m → R) :
    LaneRefreshStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t κ K :=
  laneRefreshStepHonest C.cr C.ctw C.idx C.bE C.rt C.pos C.lay C.bits C.radix C.b C.A C.cs C.P x
    inst (C.A *ᵥ wf) wf ws

/-- The honest prover's tree over the fresh inputs `fr`, each `(x, w)` with the commitment `A w`,
from the schedule state `sch`, the slots `insts` and their witnesses `ws`. Below the cap it folds
the fresh input onto the selected slot by the step's honest prover and continues with the witness
`w_0 + c w`; at the cap it splits `w_0` by `split`, folds the fresh input and the children onto
the zero accumulator and continues with `∑_i c_i w_i`. Its leaf is the two final witnesses. -/
noncomputable def honestTree (split : (Fin m → R) → Fin K → Fin m → R) :
    List (((Fin ℓz → Bool) → ZMod q) × (Fin m → R)) → Schedule →
      (CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) → (CircuitKind → Fin m → R) →
      TwoSlotTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t K
  | [], _, _, ws => .leaf ws
  | f :: fr, sch, insts, ws =>
    if sch.activeDepth < C.cap then
      .light (C.A *ᵥ f.2) f.1
        ((C.toLaneChain.honestProver f.1 (insts sch.previous) (ws sch.previous) f.2).rp 0)
        (fun τ => ((C.toLaneChain.honestProver f.1 (insts sch.previous) (ws sch.previous)
          f.2).fold fun _ => τ).F)
        (fun τ => ((C.toLaneChain.honestProver f.1 (insts sch.previous) (ws sch.previous)
          f.2).fold fun _ => τ).G) fun y =>
          honestTree split fr (sch.advance C.cap)
            (Function.update insts sch.previous
              (laneStepOut C.cr C.ctw C.idx C.bE C.rt C.bits (insts sch.previous) (C.A *ᵥ f.2)
                (C.toLaneChain.honestProver f.1 (insts sch.previous) (ws sch.previous) f.2) y))
            (Function.update ws sch.previous (ws sch.previous + y.2.2.2 • f.2))
    else
      .refresh (C.A *ᵥ f.2) f.1
        (C.refreshHonest f.1 (insts sch.previous) (split (ws sch.previous)) f.2).cms
        (C.refreshHonest f.1 (insts sch.previous) (split (ws sch.previous)) f.2).fe
        (fun τ => ((C.refreshHonest f.1 (insts sch.previous) (split (ws sch.previous))
          f.2).fold τ).F)
        (fun τ => ((C.refreshHonest f.1 (insts sch.previous) (split (ws sch.previous))
          f.2).fold τ).G) fun y =>
          honestTree split fr (sch.advance C.cap)
            (Function.update insts sch.previous
              (laneRefreshStepOut C.cr C.ctw C.idx C.bE C.rt C.bits (insts sch.previous)
                (C.A *ᵥ f.2)
                (C.refreshHonest f.1 (insts sch.previous) (split (ws sch.previous)) f.2) y))
            (Function.update ws sch.previous
              (laneRefreshStepWit
                (C.refreshHonest f.1 (insts sch.previous) (split (ws sch.previous)) f.2) y))

/-- The honest tree is accepted at every node. For a norm that is the largest centred coefficient,
`1 ≤ b`, `D ≤ M`, at least one child and the grid inside `C`, write
`limit(d) = (K + 1 + d) T (b − 1)`. Let `split` give, for every witness of norm at most
`(b − 1) ∑_{j < K} radix^j`, children of norm at most `b − 1` that recombine to it; let
`limit(cap)` be at most that bound; and let the final check's bound be at least `limit(d)` at every
depth `d ≤ cap`. From a schedule state within the cap and slots whose witnesses are in
`LaneAccRel` with bound `limit` of their depths, every list of fresh inputs in `CCSFreshRelLane`
with bound `b − 1` is accepted. -/
theorem honestTree_accepts
    (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) (hb : 1 ≤ C.b)
    (hDM : D ≤ M) (hK : 0 < K) (Ch : ChallengeSet C.N) (hgrid : C.grid ⊆ Ch.C)
    {split : (Fin m → R) → Fin K → Fin m → R}
    (hsplit : ∀ w, C.N.vecNorm w ≤ (C.b - 1) * ∑ j ∈ range K, C.radix ^ j →
      recomb C.radix (split w) = w ∧ ∀ j, C.N.vecNorm (split w j) ≤ C.b - 1)
    (hlim : (K + 1 + C.cap) * Ch.T * (C.b - 1) ≤ (C.b - 1) * ∑ j ∈ range K, C.radix ^ j)
    (hfin : ∀ d ≤ C.cap, (K + 1 + d) * Ch.T * (C.b - 1) ≤ C.γfin d) :
    ∀ (fr : List (((Fin ℓz → Bool) → ZMod q) × (Fin m → R))) (sch : Schedule)
      (insts : CircuitKind → StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t)
      (ws : CircuitKind → Fin m → R), sch.within C.cap →
      (∀ k, LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
        ((K + 1 + sch.depths.get k) * Ch.T * (C.b - 1)) (insts k) (ws k)) →
      (∀ f ∈ fr, CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.1 (C.b - 1) (C.A *ᵥ f.2) f.2) →
      C.Accepts sch insts (C.honestTree split fr sch insts ws) := by
  intro fr
  induction fr with
  | nil =>
    intro sch insts ws hw hacc _
    rw [honestTree]
    simp only [Accepts]
    exact ⟨hw, fun k => (hacc k).mono (hfin _ (hw k))⟩
  | cons f fr ih =>
    intro sch insts ws hw hacc hfr
    have hd : sch.depths.get sch.previous = sch.activeDepth := rfl
    have hother : ∀ k, k ≠ sch.previous →
        LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P)
          ((K + 1 + (sch.advance C.cap).depths.get k) * Ch.T * (C.b - 1)) (insts k) (ws k) :=
      fun k hk => by
        rw [sch.unchanged C.cap k hk]
        exact hacc k
    rw [honestTree]
    split_ifs with hlt
    · have hkind : sch.kind C.cap = .light := (TwoSlot.Schedule.kind_light_iff sch C.cap).mpr hlt
      simp only [Accepts]
      refine ⟨hkind, fun y hy => ?_⟩
      obtain ⟨hst, -, hrel, -, -⟩ := lane_step_complete C.cr C.ctw C.idx C.bE C.rt C.pos C.lay
        C.bits hN hb hDM Ch C.A C.cs C.P f.1 (insts sch.previous) (hfr f List.mem_cons_self)
        (hacc sch.previous) y (hgrid hy.2.2.2.2)
      refine ⟨hst.1, hst.2.1, ih _ _ _ (sch.bounded C.cap hw) (fun k => ?_)
        fun g hg => hfr g (List.mem_cons_of_mem _ hg)⟩
      by_cases hk : k = sch.previous
      · subst hk
        rw [lightSlots, Function.update_self, Function.update_self]
        refine hrel.mono (le_of_eq ?_)
        rw [TwoSlot.Schedule.depth_light sch C.cap hkind, hd]
        ring
      · rw [lightSlots, Function.update_of_ne hk, Function.update_of_ne hk]
        exact hother k hk
    · have hkind : sch.kind C.cap = .refresh := by
        cases hk : sch.kind C.cap with
        | light => exact absurd ((TwoSlot.Schedule.kind_light_iff sch C.cap).mp hk) hlt
        | refresh => rfl
      have hnorm : C.N.vecNorm (ws sch.previous) ≤ (C.b - 1) * ∑ j ∈ range K, C.radix ^ j :=
        (hacc sch.previous).2.1.trans ((Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _
          (Nat.add_le_add_left (hw sch.previous) _))).trans hlim)
      obtain ⟨hrec, hdig⟩ := hsplit _ hnorm
      simp only [Accepts]
      refine ⟨hkind, hw sch.previous, ?_, fun y hy => ?_⟩
      · show recomb C.radix (fun j => C.A *ᵥ split (ws sch.previous) j) = (insts sch.previous).cm
        rw [← mulVec_recomb, hrec, (hacc sch.previous).1]
      · obtain ⟨hst, -, hrel, -, -⟩ := laneRefresh_step_complete (cr := C.cr) (ctw := C.ctw)
          (idx := C.idx) (bE := C.bE) (rt := C.rt) (pos := C.pos) (lay := C.lay) (bits := C.bits)
          (d := C.radix) hN hb hDM hK Ch C.A C.cs C.P f.1 (insts sch.previous)
          (cmf := C.A *ᵥ f.2) (wf := f.2) (ws := split (ws sch.previous))
          (by rw [hrec]; exact hacc sch.previous) hdig (hfr f List.mem_cons_self) y
          fun i => hgrid (hy.2 i)
        refine ⟨hst.2.1, hst.2.2.1, ih _ _ _ (sch.bounded C.cap hw) (fun k => ?_)
          fun g hg => hfr g (List.mem_cons_of_mem _ hg)⟩
        by_cases hk : k = sch.previous
        · subst hk
          rw [refreshSlots, Function.update_self, Function.update_self]
          refine hrel.mono (le_of_eq ?_)
          rw [TwoSlot.Schedule.depth_refresh sch C.cap hkind, add_zero]
        · rw [refreshSlots, Function.update_of_ne hk, Function.update_of_ne hk]
          exact hother k hk

/-- The honest tree from the schedule's base with both slots the all-zero accumulator
`(0, r, G, 0, 0, 0, 0)` and the witness `0`, at any carried points and multipliers, is accepted at
every node under `honestTree_accepts`'s conditions, for any number of fresh inputs. -/
theorem honestTree_accepts_zero
    (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) (hb : 1 ≤ C.b)
    (hDM : D ≤ M) (hK : 0 < K) (Ch : ChallengeSet C.N) (hgrid : C.grid ⊆ Ch.C)
    {split : (Fin m → R) → Fin K → Fin m → R}
    (hsplit : ∀ w, C.N.vecNorm w ≤ (C.b - 1) * ∑ j ∈ range K, C.radix ^ j →
      recomb C.radix (split w) = w ∧ ∀ j, C.N.vecNorm (split w j) ≤ C.b - 1)
    (hlim : (K + 1 + C.cap) * Ch.T * (C.b - 1) ≤ (C.b - 1) * ∑ j ∈ range K, C.radix ^ j)
    (hfin : ∀ d ≤ C.cap, (K + 1 + d) * Ch.T * (C.b - 1) ≤ C.γfin d)
    (r : CircuitKind → Fin (ℓ₀ + ℓ₁) → E) (G : CircuitKind → Fin (s + 1) → Fin D → E)
    (fr : List (((Fin ℓz → Bool) → ZMod q) × (Fin m → R)))
    (hfr : ∀ f ∈ fr,
      CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.1 (C.b - 1) (C.A *ᵥ f.2) f.2) :
    C.Accepts TwoSlot.base
      (fun k => (⟨0, r k, G k, 0, 0, 0, 0⟩ : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t))
      (C.honestTree split fr TwoSlot.base (fun k => ⟨0, r k, G k, 0, 0, 0, 0⟩) fun _ => 0) :=
  C.honestTree_accepts hN hb hDM hK Ch hgrid hsplit hlim hfin fr TwoSlot.base _ _
    (TwoSlot.all_depths_bounded C.cap 0)
    (fun k => laneAccRel_zero C.bE C.rt C.pos C.lay C.N C.A _ _ (r k) (G k)) hfr

end TwoSlotChain

end ProtogaLattice.Protocols
