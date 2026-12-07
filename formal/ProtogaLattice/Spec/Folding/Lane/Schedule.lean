import ProtogaLattice.Proofs.Folding.Lane.Chain
import ProtogaLattice.Spec.Folding.Stack.Schedule

/-!
# DR-030: the run on the lane cube, the honest prover's tree and run, complete

Decision records: `paper/decisions/DR-030-hybrid-encoding.md` and
`paper/decisions/DR-027-stacked-claims.md`, section 8 ("Completeness"). It is DR-027's honest run
(`Spec.Folding.Stack.Schedule`) for the step on the lane cube. The honest prover folds fresh inputs
`(x, w_1)`, each with the commitment `A w_1`, into an accumulator `(inst, w_0)` by
`laneStepHonest`, and each fold adds `T(b − 1)` to the witness's bound (`lane_step_complete`). A
run starts from the all-zero accumulator with the witness `0`, in `LaneAccRel` with bound `0`
(`laneAccRel_zero`).

* `honestTree`: the honest prover's tree over a list of fresh inputs, in the model of
  `Proofs.Folding.Lane.Chain`. `honestTree_accepts`: from an accumulator in `LaneAccRel` with bound `γ`
  and fresh inputs in `CCSFreshRelLane` with bound `b − 1`, under the budget
  `γ + L T (b − 1) ≤ γ_max`, the chain's verifier accepts the tree.
* `honestRun`: the honest prover's states along one sequence of challenges (`List.scanl` of
  `honestStep`). `run_complete`: every state is in `LaneAccRel` with its tracked bound, at most
  `γ_max`; every output has `e* = 0`; and every step is accepted. `run_complete_zero`: the same
  from the all-zero accumulator, under the budget `L T (b − 1) ≤ γ_max`.
-/

namespace ProtogaLattice.Protocols

open MvPolynomial Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.RoK
open scoped Matrix

universe u v

/-- One fresh input of an honest run on the lane cube: the public values `x` on the CCS's
columns, the witness `w_1` of the commitment `A w_1`, and the challenges of its step. -/
structure LaneFresh (q : ℕ) (R E : Type*) (ℓ₀ ℓ₁ ℓz ℓ₂ m : ℕ) where
  x : (Fin ℓz → Bool) → ZMod q
  w : Fin m → R
  y : StackTuple R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂

variable {q : ℕ} [Fact q.Prime] {R : Type u} {E : Type v} [CommRing R] [Algebra (ZMod q) R]
  [Field E] [Algebra (ZMod q) E] {D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ t : ℕ}

namespace LaneChain

variable (C : LaneChain q R E D ℓ₀ M ν ℓ₁ ℓz ℓ₂ m s κ)

/-- The honest step prover on the accumulator `(inst, w_0)` and the fresh input `(x, w_1)`. -/
noncomputable def honestProver (x : (Fin ℓz → Bool) → ZMod q)
    (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (w0 w1 : Fin m → R) :
    StackStepProver R E ℓ₀ (ℓ₀ + ℓ₁) ℓ₂ (s + 2) ν m t :=
  laneStepHonest C.cr C.ctw C.idx C.bE C.rt C.pos C.lay C.bits C.b C.cs C.P x inst (C.A *ᵥ w1)
    w0 w1

/-! ## The honest tree -/

/-- The honest prover's tree over the fresh inputs `fr`, each `(x, w_1)` with the commitment
`A w_1`, from the accumulator `inst` with witness `w_0`. At each tuple `y` it continues from the
output accumulator with the witness `w_0 + c w_1`; its leaf is the final witness. -/
noncomputable def honestTree : (fr : List (((Fin ℓz → Bool) → ZMod q) × (Fin m → R))) →
    StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t → (Fin m → R) →
    LaneTree q R E κ ℓ₀ ℓ₁ ℓz ℓ₂ m (s + 2) ν t fr.length
  | [], _, w0 => .leaf w0
  | f :: fr, inst, w0 =>
    .fold (C.A *ᵥ f.2) f.1 ((C.honestProver f.1 inst w0 f.2).rp 0)
      (fun τ => ((C.honestProver f.1 inst w0 f.2).fold fun _ => τ).F)
      (fun τ => ((C.honestProver f.1 inst w0 f.2).fold fun _ => τ).G) fun y =>
        honestTree fr (laneStepOut C.cr C.ctw C.idx C.bE C.rt C.bits inst (C.A *ᵥ f.2)
          (C.honestProver f.1 inst w0 f.2) y) (w0 + y.2.2.2 • f.2)

/-- The honest tree is accepted. For a norm that is the largest centred coefficient, `1 ≤ b`,
`D ≤ M` and the grid of `σ`, `δ`, `α_f` and `c` inside `C`: from an accumulator witness in
`LaneAccRel` with bound `γ` and fresh inputs in `CCSFreshRelLane` with bound `b − 1`, under the
budget `γ + L T (b − 1) ≤ γ_max` for `L` fresh inputs, the chain's verifier accepts the honest
tree. -/
theorem honestTree_accepts
    (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) (hb : 1 ≤ C.b)
    (hDM : D ≤ M) (Ch : ChallengeSet C.N) (hgrid : C.grid ⊆ Ch.C) :
    ∀ (fr : List (((Fin ℓz → Bool) → ZMod q) × (Fin m → R)))
      (inst : StackAccInst R E κ (ℓ₀ + ℓ₁) s D ν t) (w0 : Fin m → R) (γ : ℕ),
      LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) γ inst w0 →
      γ + fr.length * Ch.T * (C.b - 1) ≤ C.γmax →
      (∀ f ∈ fr, CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.1 (C.b - 1) (C.A *ᵥ f.2) f.2) →
      C.Accepts inst (C.honestTree fr inst w0)
  | [], inst, w0, γ, hacc, hγ, _ => by
    simp only [honestTree, Accepts]
    exact hacc.mono (by simpa using hγ)
  | f :: fr, inst, w0, γ, hacc, hγ, hfr => by
    simp only [honestTree, Accepts]
    intro y hy
    obtain ⟨hst, -, hrel, -, -⟩ := lane_step_complete C.cr C.ctw C.idx C.bE C.rt C.pos C.lay
      C.bits hN hb hDM Ch C.A C.cs C.P f.1 inst (hfr f List.mem_cons_self) hacc y
      (hgrid hy.2.2.2.2)
    have hγ' : γ + Ch.T * (C.b - 1) + fr.length * Ch.T * (C.b - 1) ≤ C.γmax := by
      rw [List.length_cons] at hγ
      linarith
    exact ⟨hst.1, hst.2.1, honestTree_accepts hN hb hDM Ch hgrid fr _ _ _ hrel hγ'
      fun g hg => hfr g (List.mem_cons_of_mem _ hg)⟩

/-! ## The honest run -/

/-- One honest step from the state `a`: the honest prover folds the fresh input `f` at its
challenges, the witness becomes `w_0 + c w_1`, and the bound grows by `T(b − 1)`. -/
noncomputable def honestStep (T : ℕ) (a : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t)
    (f : LaneFresh q R E ℓ₀ ℓ₁ ℓz ℓ₂ m) : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t :=
  ⟨laneStepOut C.cr C.ctw C.idx C.bE C.rt C.bits a.inst (C.A *ᵥ f.w)
      (C.honestProver f.x a.inst a.w f.w) f.y,
    a.w + f.y.2.2.2 • f.w, a.bound + T * (C.b - 1)⟩

/-- The honest run: the states before and after each step. -/
noncomputable def honestRun (T : ℕ) (a₀ : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t)
    (l : List (LaneFresh q R E ℓ₀ ℓ₁ ℓz ℓ₂ m)) : List (StackState R E κ (ℓ₀ + ℓ₁) m s D ν t) :=
  l.scanl (C.honestStep T) a₀

/-- Every step of the honest run is accepted, with the output bound of its state. -/
def HonestRunAccepts (T : ℕ) :
    StackState R E κ (ℓ₀ + ℓ₁) m s D ν t → List (LaneFresh q R E ℓ₀ ℓ₁ ℓz ℓ₂ m) → Prop
  | _, [] => True
  | a, f :: l => LaneStepAccepts C.cr C.ctw C.idx C.bE C.rt C.pos C.lay C.bits C.N C.A C.b
      (a.bound + T * (C.b - 1)) C.cs C.P f.x a.inst (C.A *ᵥ f.w)
      (C.honestProver f.x a.inst a.w f.w) f.y ∧
    HonestRunAccepts T (C.honestStep T a f) l

/-- Completeness of the run. For a norm that is the largest centred coefficient, `1 ≤ b` and
`D ≤ M`: start from a state whose witness is in `LaneAccRel` with its tracked bound, and fold `L`
fresh inputs in `CCSFreshRelLane` with bound `b − 1` at challenges with `c ∈ C`, under the budget
`γ_0 + L T (b − 1) ≤ γ_max`. Then every state of the run is in `LaneAccRel` with its tracked
bound, at most `γ_max`; every output has `e* = 0`; and every step is accepted. -/
theorem run_complete
    (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) (hb : 1 ≤ C.b)
    (hDM : D ≤ M) (Ch : ChallengeSet C.N) :
    ∀ (l : List (LaneFresh q R E ℓ₀ ℓ₁ ℓz ℓ₂ m)) (a₀ : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t),
      LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) a₀.bound a₀.inst a₀.w →
      a₀.bound + l.length * Ch.T * (C.b - 1) ≤ C.γmax →
      (∀ f ∈ l, CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.x (C.b - 1) (C.A *ᵥ f.w) f.w ∧
        f.y.2.2.2 ∈ Ch.C) →
      (∀ a ∈ C.honestRun Ch.T a₀ l, a.bound ≤ C.γmax ∧
          LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) a.bound a.inst a.w) ∧
        (∀ a ∈ (C.honestRun Ch.T a₀ l).tail, a.inst.e = 0) ∧ C.HonestRunAccepts Ch.T a₀ l
  | [], a₀, h0, hb0, _ => by
    simp only [honestRun, List.scanl_nil, List.mem_singleton, List.tail_cons, List.not_mem_nil,
      HonestRunAccepts]
    exact ⟨fun a ha => ha ▸ ⟨by simpa using hb0, h0⟩, fun _ h => h.elim, trivial⟩
  | f :: l, a₀, h0, hb0, hl => by
    obtain ⟨hst, -, hrel, -, he⟩ := lane_step_complete C.cr C.ctw C.idx C.bE C.rt C.pos C.lay
      C.bits hN hb hDM Ch C.A C.cs C.P f.x a₀.inst (hl f List.mem_cons_self).1 h0 f.y
      (hl f List.mem_cons_self).2
    have hb1 : (C.honestStep Ch.T a₀ f).bound + l.length * Ch.T * (C.b - 1) ≤ C.γmax := by
      show a₀.bound + Ch.T * (C.b - 1) + l.length * Ch.T * (C.b - 1) ≤ C.γmax
      rw [List.length_cons] at hb0
      linarith
    obtain ⟨ih1, ih2, ih3⟩ := run_complete hN hb hDM Ch l (C.honestStep Ch.T a₀ f) hrel hb1
      fun g hg => hl g (List.mem_cons_of_mem _ hg)
    have hrun : C.honestRun Ch.T a₀ (f :: l) = a₀ :: C.honestRun Ch.T (C.honestStep Ch.T a₀ f) l :=
      List.scanl_cons
    refine ⟨fun a ha => ?_, fun a ha => ?_, hst, ih3⟩
    · rw [hrun, List.mem_cons] at ha
      rcases ha with rfl | ha
      · exact ⟨le_trans (Nat.le_add_right _ _) hb0, h0⟩
      · exact ih1 a ha
    · rw [hrun, List.tail_cons] at ha
      rw [honestRun, scanl_eq_cons_tail, List.mem_cons] at ha
      rcases ha with rfl | ha
      · exact he
      · exact ih2 a ha

/-- Completeness of the run from the all-zero accumulator `(0, r, G, 0, 0, 0, 0)` with the witness
`0` at bound `0`, any carried point `r` and multipliers `G`: under the budget `L T (b − 1) ≤ γ_max`,
`run_complete`'s conclusions hold. -/
theorem run_complete_zero
    (hN : ∀ x B, C.N.norm x ≤ B ↔ ∀ i : Fin D, cabs ((C.cr.rep x).coeff i) ≤ B) (hb : 1 ≤ C.b)
    (hDM : D ≤ M) (Ch : ChallengeSet C.N) (r : Fin (ℓ₀ + ℓ₁) → E) (G : Fin (s + 1) → Fin D → E)
    (l : List (LaneFresh q R E ℓ₀ ℓ₁ ℓz ℓ₂ m)) (hL : l.length * Ch.T * (C.b - 1) ≤ C.γmax)
    (hl : ∀ f ∈ l, CCSFreshRelLane C.cr C.N C.A C.lay C.cs C.P f.x (C.b - 1) (C.A *ᵥ f.w) f.w ∧
      f.y.2.2.2 ∈ Ch.C) :
    (∀ a ∈ C.honestRun Ch.T
        (⟨⟨0, r, G, 0, 0, 0, 0⟩, 0, 0⟩ : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t) l,
        a.bound ≤ C.γmax ∧
          LaneAccRel C.bE C.rt C.pos C.lay C.N C.A (C.cs.priv C.P) a.bound a.inst a.w) ∧
      (∀ a ∈ (C.honestRun Ch.T
          (⟨⟨0, r, G, 0, 0, 0, 0⟩, 0, 0⟩ : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t) l).tail,
        a.inst.e = 0) ∧
      C.HonestRunAccepts Ch.T
        (⟨⟨0, r, G, 0, 0, 0, 0⟩, 0, 0⟩ : StackState R E κ (ℓ₀ + ℓ₁) m s D ν t) l :=
  C.run_complete hN hb hDM Ch l _ (laneAccRel_zero C.bE C.rt C.pos C.lay C.N C.A _ 0 r G)
    (by simpa using hL) hl

end LaneChain

end ProtogaLattice.Protocols
