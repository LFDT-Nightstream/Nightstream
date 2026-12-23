import ProtogaLattice.Implementation.FPrime.TwoSlot.Light

/-!
# The two-slot step circuits' CCS reads through its link rows

Decision record: `paper/decisions/DR-020-refresh.md`, section 5. A step circuit of the two-slot IVC
verifies folds of instances of both step circuits' CCSs, so it is built against the link rows
alone, as the one-slot `F'` is (`Implementation.FPrime.CCS`).

* `laneRefreshFsVerify_linkedCCS`: the refresh verifier reads a CCS only through its terms, its
  width and its public columns' cells, as `laneFsVerify_linkedCCS` says of the light verifier.
* `LaneTwoSlotIVC.linkedCircuit`, `LaneTwoSlotIVC.withRows`: a step circuit of link rows and its
  own rows, and the IVC under a seed with such a circuit of each kind.
* `folds_withRows`, `transition_withRows`: the circuits' own rows, their layouts and the seed
  change nothing of the folds or of the augmented transition.
-/

namespace ProtogaLattice.Exec.Circuit

variable {q : ℕ} [NeZero q]

section Verify

variable {r N M κ ℓ₀ ℓ₁ ℓz ℓ₂ t K : ℕ} [Fact q.Prime] [Fact (NonSquare q r)] [NeZero N]

omit [NeZero N] in
theorem laneRefreshFinalVC_linkedCCS (d b w : ℕ) (rows : List (Row q)) :
    laneRefreshFinalVC (r := r) (K := K) d b (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) =
      laneRefreshFinalVC d b (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)) := by
  funext x α θ γ ρ vf vc
  unfold laneRefreshFinalVC
  rw [laneFinalVC_linkedCCS]

theorem laneRefreshHolds_linkedCCS (idx : (Fin ℓ₀ → Bool) ≃ Fin M)
    (bits : Fin (4 + 2) ↪ (Fin ℓ₂ → Bool)) (d b w : ℕ) (rows : List (Row q)) :
    laneRefreshHolds (r := r) (N := N) (κ := κ) (t := t) (K := K) idx bits d b
        (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) =
      laneRefreshHolds idx bits d b (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)) := by
  funext x a α βlo θ γ ρ lam ms vf vc Yf Yc
  unfold laneRefreshHolds
  rw [laneRefreshFinalVC_linkedCCS]

/-- `laneRefreshFsVerify` reads a step circuit's CCS only through its terms, its width and its
public columns' cells, so the link rows alone give the same verifier. -/
theorem laneRefreshFsVerify_linkedCCS (xof : LaneHash q r N κ ℓ₀ ℓ₁ 4 ℓ₂ t) (d b L : ℕ)
    (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (bits : Fin (4 + 2) ↪ (Fin ℓ₂ → Bool)) (w : ℕ)
    (rows : List (Row q)) (st : LaneStatement q r N κ ℓ₀ ℓ₁ 4 ℓ₂ t w) (bs : List UInt8) :
    laneRefreshFsVerify xof (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) d K b L idx bits st bs =
      laneRefreshFsVerify xof (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)) d K b L idx bits
        st bs := by
  have h := laneRefreshHolds_linkedCCS (r := r) (N := N) (κ := κ) (ℓ₁ := ℓ₁) (ℓz := ℓz) (t := t)
    (K := K) idx bits d b w rows
  unfold laneRefreshFsVerify laneRefreshFsCheck
  simp only [degree_linkedCCS]
  generalize hm : laneRefreshHolds (r := r) (N := N) (κ := κ) (t := t) (K := K) idx bits d b
    (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)) = m at *
  subst h
  cases decodeLaneRefreshProof (q := q) (r := r) N κ ℓ₀ ℓ₁
    (mergedKh b (linkedCCS (q := q) (2 ^ (ℓ₀ + ℓ₁)) w [] (2 ^ ℓz)).degree) (4 + 2) t K bs <;> rfl

end Verify

end ProtogaLattice.Exec.Circuit

namespace ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

open ProtogaLattice.Exec.Circuit ProtogaLattice.Protocols.TwoSlot

local notation "Q" => Params.v1Modulus

variable {r N M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ}

/-- A step circuit of the link rows of width `w` and its own rows, with its lane layout and the
layout's words. -/
def linkedCircuit (w : ℕ) (rows : List (Row Q)) (lay : LaneLayoutC ℓz (2 ^ ℓ₁) N)
    (words : List ℕ) : LaneStepCircuit Q N ℓ₀ ℓ₁ ℓz 4 :=
  ⟨(linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)).mats,
    (linkedCCS (2 ^ (ℓ₀ + ℓ₁)) w rows (2 ^ ℓz)).terms, lay, words⟩

/-- `X` under the seed `seed` with a step circuit of link rows and `rows` of each kind. -/
def withRows (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (seed : List UInt8)
    (rows : Slots (List (Row Q))) (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) N))
    (words : Slots (List ℕ)) : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t :=
  { X with
    seed := seed
    circuits := ⟨linkedCircuit X.w rows.light lays.light words.light,
      linkedCircuit X.w rows.refresh lays.refresh words.refresh⟩ }

variable [Fact (NonSquare Q r)] [NeZero N]

/-- The circuits' own rows, their layouts and the seed change nothing of the folds: each reads a
CCS through the verifier alone, which reads the link rows. -/
theorem folds_withRows (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (s₁ s₀ : List UInt8)
    (rows : Slots (List (Row Q))) (lays lays' : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) N))
    (words words' : Slots (List ℕ)) :
    (X.withRows s₁ rows lays words).folds = (X.withRows s₀ ⟨[], []⟩ lays' words').folds := by
  have hl : (X.withRows s₁ rows lays words).folds.light =
      (X.withRows s₀ ⟨[], []⟩ lays' words').folds.light := by
    funext key kind depth acc u π
    cases kind
    · exact congrArg (Option.map Prod.fst)
        (laneFsVerify_linkedCCS _ _ _ _ _ X.w rows.light _ _)
    · exact congrArg (Option.map Prod.fst)
        (laneFsVerify_linkedCCS _ _ _ _ _ X.w rows.refresh _ _)
  have hr : (X.withRows s₁ rows lays words).folds.refresh =
      (X.withRows s₀ ⟨[], []⟩ lays' words').folds.refresh := by
    funext key kind depth acc u π
    cases kind
    · exact congrArg (Option.map Prod.fst)
        (laneRefreshFsVerify_linkedCCS _ _ _ _ _ _ X.w rows.light _ _)
    · exact congrArg (Option.map Prod.fst)
        (laneRefreshFsVerify_linkedCCS _ _ _ _ _ _ X.w rows.refresh _ _)
  have e : ∀ F F' : Folds X.shape, F.light = F'.light → F.refresh = F'.refresh → F = F' := by
    rintro ⟨a, b⟩ ⟨a', b'⟩ rfl rfl
    rfl
  exact e _ _ hl hr

/-- The circuits' own rows, their layouts and the seed change nothing of the augmented
transition: it reads the circuits through the folds alone (`folds_withRows`). -/
theorem transition_withRows (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (s₁ s₀ : List UInt8)
    (rows : Slots (List (Row Q))) (lays lays' : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) N))
    (words words' : Slots (List ℕ))
    (inp : Protocols.IVC.Input (X.withRows s₁ rows lays words).types)
    (out : Protocols.IVC.Output (X.withRows s₁ rows lays words).types) :
    (X.withRows s₁ rows lays words).scheme.Transition inp out ↔
      (X.withRows s₀ ⟨[], []⟩ lays' words').scheme.Transition inp out := by
  unfold Protocols.IVC.Scheme.Transition
  dsimp only [scheme, config, configWithEquality, Config.scheme, Config.default]
  rw [folds_withRows X s₁ s₀ rows lays lays' words words']
  dsimp only [valid, F, stateHash, stateElems, stateTag, digest, xof, laneHash, withRows,
    linkedCircuit, linkedCCS, compile]
  exact Iff.rfl

omit [Fact (NonSquare Q r)] [NeZero N] in
/-- The circuits' own rows, their layouts and the seed change nothing of the state hash. -/
theorem stateHash_withRows (X : LaneTwoSlotIVC Q r N M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (s₁ s₀ : List UInt8)
    (rows rows' : Slots (List (Row Q))) (lays lays' : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) N))
    (words words' : Slots (List ℕ)) (h : Protocols.IVC.HashInput X.types) :
    (X.withRows s₁ rows lays words).stateHash h = (X.withRows s₀ rows' lays' words').stateHash h := by
  dsimp only [withRows, linkedCircuit]
  rfl

end ProtogaLattice.Exec.IVC.LaneTwoSlotIVC
