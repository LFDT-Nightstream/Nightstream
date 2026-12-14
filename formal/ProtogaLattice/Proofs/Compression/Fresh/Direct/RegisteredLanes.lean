import ProtogaLattice.Proofs.Compression.Fresh.Direct.Composition
import ProtogaLattice.Proofs.Compression.Heterogeneous.Frame

/-!
# Joint direct-assignment extraction for any number of registered lanes

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2. DR-037's
whole-run create has a step run and a close run for each memory run, six lanes in all. The
composition here takes `k` registered lanes, as PR 90 generalized it, and a joint property of
their witnesses (`HeterogeneousFresh.Joined`) in place of one memory outcome per run.

* `RegisteredLanes`, `RegisteredLanes.RowBinding`, `RegisteredLanes.RowBinding.assignment`,
  `RegisteredLanes.evidence_of_cleared`: `k` lanes, the binding of their CCS rows and uncovered
  width-one columns to the batches, and a cleared batch's direct assignment as valid one-step
  evidence on each lane.
* `RegisteredLanes.joined_of_cleared`: with headers at the endpoints, the evidence is joined.
* `RegisteredLanes.openingGame`, `RegisteredLanes.ideal_sound`, `RegisteredLanes.real_sound`,
  `RegisteredLanes.checkpoint_sound`: the opening game and its soundness, ideal, under Akita's
  opening knowledge, and under a checkpoint coupling.
* `RegisteredResult`, `gameFor`, `failureFor`, `registered_ideal_of_checks`: a prover-selected
  register and its opening, and the ideal bound for any register whose game avoids its failure at
  density `32 / |E|`.
* `LaneFrame.toRegistered`: a lane frame's lanes, registered.
-/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open ProtogaLattice.Math ProtogaLattice.Protocols.IVC ProtogaLattice.Compression
  ProtogaLattice.Compression.Lib ProtogaLattice.Compression.Game ProtogaLattice.Exec.IVC.HeterogeneousFresh
  Fin.CommRing ProtogaLattice.Exec.Circuit

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => Params.v1Modulus
local notation "E" => Fq2 Q 2

/-- `k` lane circuits of v1's IVC, each on its own number of column variables. -/
structure RegisteredLanes (k : ℕ) where
  cols : Fin k → ℕ
  lane : ∀ c, LaneIVC Q 2 64 64 17 6 19 (cols c) 4 3 1

namespace RegisteredLanes

variable {k : ℕ} (C : RegisteredLanes k)

/-- How a lane's header binds its endpoints. -/
abbrev HeaderLink :=
  (c : Fin k) → (C.lane c).types.State → (C.lane c).types.State → Fin (C.lane c).dk.cs.w → Fin Q

variable (P : DirectProfile C.lane)

/-- The packed table `W` over the challenge field. -/
def embedTable (W : ℕ → ZMod Q) : ℕ → E := fun x => algebraMap _ _ (W x)

/-- `f` on the first `2^n` entries, `0` past them. -/
def padded {K : Type} [Zero K] (n : ℕ) (f : ℕ → K) (i : ℕ) := if i < 2 ^ n then f i else 0

section Binding

variable {link : C.HeaderLink} (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c) (link c))
  {groups eqs : ℕ} (B : Fin groups → DirectBatch E k eqs) (owner : Fin k → Fin groups)
  (A : Fin k → Fin eqs → ℕ → ℕ → E)

/-- The polynomials on the Boolean cube must agree with the registered CCS rows and the
uncovered width-one columns of the assignment read from the same packed table (DR-034). -/
structure RowBinding : Prop where
  ccs : ∀ W c (i : Fin (2 ^ (6 + 19))),
    ∃ j : Fin (B (owner c)).members, (B (owner c)).run j = c ∧
      algebraMap (ZMod Q) E (toZ ((C.lane c).dk.cs.rowValC (P.directZ W c (hdr c).state) i)) =
        padded (B (owner c)).n ((B (owner c)).residual ((B (owner c)).ccs j)
          ((B (owner c)).columns P.wVars (embedTable W) A)) i.val
  lane : ∀ W c col, col ∉ (C.lane c).dk.cs.pubSet → (C.lane c).lay.span.width col = 1 →
    P.isLane c (binEquiv (C.cols c) col).val = true →
    (binEquiv (C.cols c) col).val < P.directCols c →
    ∃ j : Fin (B (owner c)).members, (B (owner c)).run j = c ∧
      let z := toZ (P.directZ W c (hdr c).state (binEquiv (C.cols c) col))
      algebraMap (ZMod Q) E (z * (z ^ 2 - 1)) =
        padded (B (owner c)).n ((B (owner c)).residual ((B (owner c)).lane j)
          ((B (owner c)).columns P.wVars (embedTable W) A)) (binEquiv (C.cols c) col).val

theorem padded_zero {f : ℕ → E} {n : ℕ} (h : ∀ i < 2 ^ n, f i = 0) (i : ℕ) :
    padded n f i = 0 := by
  unfold padded
  split_ifs with lt
  · exact h i lt
  · rfl

/-- A cleared batch makes every lane's direct assignment satisfy its CCS, and every uncovered
width-one column ternary. -/
theorem RowBinding.assignment (rows : C.RowBinding P hdr B owner A) (W : ℕ → ZMod Q)
    (clear : Cleared B A (embedTable W) P.wVars) (c : Fin k) :
    let state := (hdr c).state
    (C.lane c).dk.cs.satC (P.directZ W c state) = true ∧
    ∀ col : Fin (C.cols c) → Bool, col ∉ (C.lane c).dk.cs.pubSet →
      (C.lane c).lay.span.width col = 1 → P.isLane c (binEquiv (C.cols c) col).val = true →
        let v := toZ (P.directZ W c state (binEquiv (C.cols c) col))
        v * (v ^ 2 - 1) = 0 := by
  intro state
  constructor
  · simp only [FqCCS.satC, List.all_eq_true, List.mem_finRange, true_implies, decide_eq_true_eq]
    intro i
    obtain ⟨j, _, value⟩ := rows.ccs W c i
    rw [padded_zero (clear (owner c) j).2] at value
    apply toZ_injective
    rw [toZ_zero]
    exact (algebraMap (ZMod Q) E).injective (value.trans (map_zero _).symm)
  · intro col priv width used
    by_cases inside : (binEquiv (C.cols c) col).val < P.directCols c
    · obtain ⟨j, _, value⟩ := rows.lane W c col priv width used inside
      rw [padded_zero (clear (owner c) j).1] at value
      exact (algebraMap (ZMod Q) E).injective (value.trans (map_zero _).symm)
    · by_cases zero : col = fun _ => false
      · simp [DirectProfile.directZ, Equiv.symm_apply_apply, zero, toZ]
      · simp [DirectProfile.directZ, Equiv.symm_apply_apply, zero, priv, inside, toZ]

end Binding

variable (read : ∀ c, (C.lane c).Layout)
  (hdr : ∀ c, DirectProfile.DirectHeader (C.lane c)) {groups eqs : ℕ}
  (B : Fin groups → DirectBatch E k eqs) (owner : Fin k → Fin groups)
  (A : Fin k → Fin eqs → ℕ → ℕ → E)

/-- A cleared batch gives valid one-step evidence on every lane between its header's endpoints. -/
theorem evidence_of_cleared (circuits : ∀ c, (C.lane c).FPrimeSound (read c)) (rows : C.RowBinding P hdr B owner A) (W : ℕ → ZMod Q)
    (clear : Cleared B A (embedTable W) P.wVars) (c : Fin k) :
    evidenceValid (C.lane c).scheme (hdr c).z0 (hdr c).zn (P.evidence read hdr W c) :=
  P.clearOne read circuits hdr W c (rows.assignment C P hdr B owner A W clear c).1
    (rows.assignment C P hdr B owner A W clear c).2

variable {start final : (c : Fin k) → (C.lane c).types.State}
  (good : ((c : Fin k) → (C.lane c).types.Witness) → Prop)

/-- With headers at the endpoints, and a joint property that every set of witnesses valid
between them has, a cleared batch's evidence is joined. -/
theorem joined_of_cleared (circuits : ∀ c, (C.lane c).FPrimeSound (read c)) (rows : C.RowBinding P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = start c ∧ (hdr c).zn = final c)
    (pieces : ∀ ws : (c : Fin k) → (C.lane c).types.Witness,
      (∀ c, evidenceValid (C.lane c).scheme (start c) (final c) (.inl (ws c))) → good ws)
    (W : ℕ → ZMod Q) (clear : Cleared B A (embedTable W) P.wVars) :
    Joined (fun c => (C.lane c).scheme) good (P.evidence read hdr W) := by
  refine join _ pieces _ fun c => ?_
  rw [← (aligned c).1, ← (aligned c).2]
  exact C.evidence_of_cleared P read hdr B owner A circuits rows W clear c

/-- The opening game: the prover names `W`, then the batched sum-checks run on it. -/
noncomputable def openingGame : Game (Option (Option (ℕ → ZMod Q))) :=
  .recv (ℕ → ZMod Q) fun W => Game.bind (jointGame B owner A (embedTable W) P.wVars)
    fun ok => .pure (if ok then some (some W) else none)

/-- The opening fails when the batch rejects, or accepts a `W` whose evidence is not joined. -/
def OpeningFailed (r : Option (Option (Option (ℕ → ZMod Q)))) : Prop :=
  r = some (some none) ∨ ∃ W, r = some (some (some W)) ∧
    ¬ Joined (fun c => (C.lane c).scheme) good (P.evidence read hdr W)

variable {B owner A}

theorem opening_avoids (circuits : ∀ c, (C.lane c).FPrimeSound (read c)) (degrees : ∀ g, (B g).Degree) (routing : ∀ g j, owner ((B g).run j) = g)
    (rows : C.RowBinding P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = start c ∧ (hdr c).zn = final c)
    (pieces : ∀ ws : (c : Fin k) → (C.lane c).types.Witness,
      (∀ c, evidenceValid (C.lane c).scheme (start c) (final c) (.inl (ws c))) → good ws) :
    (C.openingGame P B owner A).Avoids (fun r => ¬ C.OpeningFailed P read hdr good (some r)) := by
  intro W
  rw [avoids_bind]
  refine (jointGame_avoids B owner A (embedTable W) degrees routing).mono ?_
  rintro (_ | _) clear
  · simp [Avoids, OpeningFailed]
  · rintro (noWitness | ⟨W', h, bad⟩)
    · simp at noWitness
    cases h
    exact bad (C.joined_of_cleared P read hdr B owner A good circuits rows aligned pieces W (clear rfl))

theorem opening_densityLe {ε : ℝ} (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((k + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) :
    (C.openingGame P B owner A).DensityLe ε := by
  intro W
  exact densityLe_bind (jointGame_densityLe B owner A (embedTable W) degrees positive sizes mainSize)
    (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _) (fun _ _ => trivial)

/-- With ideal openings, a prover with `queries` restorations fails the opening with probability at
most `queries · ε`. -/
theorem ideal_sound (circuits : ∀ c, (C.lane c).FPrimeSound (read c)) (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (routing : ∀ g j, owner ((B g).run j) = g) (rows : C.RowBinding P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = start c ∧ (hdr c).zn = final c)
    (pieces : ∀ ws : (c : Fin k) → (C.lane c).types.Witness,
      (∀ c, evidenceValid (C.lane c).scheme (start c) (final c) (.inl (ws c))) → good ws)
    {ε : ℝ} (nonneg : 0 ≤ ε)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((k + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε)
    (s : Strategy (Option (Option (Option (ℕ → ZMod Q))))) (queries : ℕ) :
    prob s (restore (C.openingGame P B owner A) queries []) (C.OpeningFailed P read hdr good) ≤
      queries * ε := by
  have avoids := C.opening_avoids P read hdr good circuits degrees routing rows aligned pieces
  have density := C.opening_densityLe P (owner := owner) (A := A) degrees positive sizes mainSize
  apply (prob_mono s _ ?_).trans (restore_sound _ s _ ε avoids density nonneg queries)
  rintro _ (rfl | ⟨W, rfl, bad⟩) h
  · exact h _ rfl (Or.inl rfl)
  · exact h _ rfl (Or.inr ⟨W, rfl, bad⟩)

/-- Under Akita's opening knowledge with error `openingError`, the real prover fails with
probability at most `queries · ε + openingError`. -/
theorem real_sound {Real : Type*} (wins : Real → ℝ) (queries : ℕ) (openingError : ℝ)
    (knowledge : OpeningKnowledge (C.openingGame P B owner A) wins (C.OpeningFailed P read hdr good)
      queries openingError) (circuits : ∀ c, (C.lane c).FPrimeSound (read c))
    (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (routing : ∀ g j, owner ((B g).run j) = g) (rows : C.RowBinding P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = start c ∧ (hdr c).zn = final c)
    (pieces : ∀ ws : (c : Fin k) → (C.lane c).types.Witness,
      (∀ c, evidenceValid (C.lane c).scheme (start c) (final c) (.inl (ws c))) → good ws)
    {ε : ℝ} (nonneg : 0 ≤ ε)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((k + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) (real : Real) :
    wins real ≤ queries * ε + openingError :=
  knowledge.transfer (fun s => C.ideal_sound P read hdr good circuits degrees positive routing rows
    aligned pieces nonneg sizes mainSize s queries) real

/-- Under a checkpoint coupling whose misses and collisions have probability at most `miss` and
`collision`, the real prover fails with probability at most `queries · ε + (miss + collision)`. -/
theorem checkpoint_sound {Real Certificate Break : Type} (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening (C.openingGame P B owner A) queries Certificate Break)
    (law : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => C.OpeningFailed P read hdr good ((couple real).actual ω)))
    {miss collision : ℝ}
    (hm : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (hc : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (circuits : ∀ c, (C.lane c).FPrimeSound (read c)) (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (routing : ∀ g j, owner ((B g).run j) = g) (rows : C.RowBinding P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = start c ∧ (hdr c).zn = final c)
    (pieces : ∀ ws : (c : Fin k) → (C.lane c).types.Witness,
      (∀ c, evidenceValid (C.lane c).scheme (start c) (final c) (.inl (ws c))) → good ws)
    {ε : ℝ} (nonneg : 0 ≤ ε)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((k + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) (real : Real) :
    wins real ≤ queries * ε + (miss + collision) :=
  C.real_sound P read hdr good wins queries (miss + collision)
    (OpeningKnowledge.of_checkpoint couple (by simp [OpeningFailed]) law hm hc) circuits
    degrees positive routing rows aligned pieces nonneg sizes mainSize real

end RegisteredLanes

/-- A register the prover selected, and the packed table its opening named. -/
abbrev RegisteredResult (R : Type) := Option (R × Option (ℕ → ZMod Q))

/-- The prover names a register, then plays that register's opening game. -/
noncomputable def gameFor {R : Type} (game : R → Game (Option (Option (ℕ → ZMod Q)))) :
    Game (RegisteredResult R) :=
  .recv (Option R) fun
    | none => .pure none
    | some r => Game.bind (game r) fun o => .pure (o.map (Prod.mk r))

/-- The opening of the register the prover named failed. -/
def failureFor {R : Type} (fails : R → Option (Option (Option (ℕ → ZMod Q))) → Prop) :
    Option (RegisteredResult R) → Prop
  | some (some (r, w)) => fails r (some (some w))
  | _ => False

/-- With ideal openings, a prover that selects its own register fails the opening with probability
at most `queries · 32 / |E|`, whenever every register's game avoids its failure at that density. -/
theorem registered_ideal_of_checks {R : Type} (game : R → Game (Option (Option (ℕ → ZMod Q))))
    (fails : R → Option (Option (Option (ℕ → ZMod Q))) → Prop)
    (hav : ∀ r, (game r).Avoids fun out => ¬ fails r (some out))
    (hden : ∀ r, (game r).DensityLe (32 / (Fintype.card E : ℝ)))
    (s : Strategy (Option (RegisteredResult R))) (queries : ℕ) :
    prob s (restore (gameFor game) queries []) (failureFor fails) ≤
      queries * (32 / (Fintype.card E : ℝ)) := by
  have avoids : (gameFor game).Avoids fun out => ¬ failureFor fails (some out) := by
    rintro (_ | r)
    · exact id
    · rw [avoids_bind]
      exact (hav r).mono fun o ok => by
        cases o with
        | none => exact id
        | some _ => exact ok
  have density : (gameFor game).DensityLe (32 / (Fintype.card E : ℝ)) := by
    rintro (_ | r)
    · trivial
    · exact densityLe_bind (hden r) (Ends.of_forall (P := fun _ => True) (fun _ => trivial) _)
        (fun _ _ => trivial)
  apply (prob_mono s _ ?_).trans (restore_sound _ s _ _ avoids density (by positivity) queries)
  rintro (_ | out) failure good
  · exact failure
  · exact good out rfl failure

end ProtogaLattice.Exec.IVC.DirectFresh

namespace ProtogaLattice.Exec.IVC.HeterogeneousFresh

/-- A lane frame's lanes, registered. -/
def LaneFrame.toRegistered {k : ℕ} (L : LaneFrame k) : DirectFresh.RegisteredLanes k :=
  ⟨L.cols, L.lane⟩

end ProtogaLattice.Exec.IVC.HeterogeneousFresh
