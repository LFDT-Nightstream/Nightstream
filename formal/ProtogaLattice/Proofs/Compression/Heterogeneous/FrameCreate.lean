import ProtogaLattice.Proofs.Compression.Heterogeneous.Frame
import ProtogaLattice.Proofs.Compression.Game.OpeningKnowledge
import ProtogaLattice.Implementation.Compression.Piecewise.Wire

/-!
# Akita transfer for a create proof on any lane frame

Decision record: `paper/decisions/DR-037-whole-run-memory.md`, plan item 2, unit R2.
A create's opening game and its ideal and real soundness, on a frame of any number of lanes
(`LaneFrame`): the accepted public frame names each lane's statement, and a joint property `good`
of the lanes' one-step witnesses is the create's memory outcome. Valid witnesses at statements that
match the frame have the property, so a failure is a collision on one lane or a failed opening.

* `LaneSpec`, `LaneFrame.ofSpecs`: one lane's columns, block and spans, where it fits, and the frame
  of `k` such lanes on one seed.
* `LaneFrame.publicStatements`: each lane's key, steps and endpoints in a recovered outcome.
* `LaneFrame.OpeningFailed`, `LaneFrame.openingGame`: an accepted frame whose recovered outcome
  does not match its statements or does not give joined evidence, and the game that recovers it.
* `LaneFrame.opening_ideal_sound`, `LaneFrame.opening_real_sound`: the failure's probability is at
  most `queries · ε`, and under Akita's opening knowledge at most `queries · ε + ε_Akita`.
-/

namespace ProtogaLattice.Exec.IVC.HeterogeneousFresh

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
  ProtogaLattice.Exec.Circuit

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => Params.v1Modulus

/-- One v1 lane circuit: its block on `2^cols` columns and its spans, where it fits. -/
structure LaneSpec where
  cols : ℕ
  colFits : 4 + 4 < 2 ^ cols
  block : Block Q 4
  spans : List Span
  laneFits : V1LaneFits colFits block spans

/-- The frame of `k` lane circuits on one seed. -/
def LaneFrame.ofSpecs {k : ℕ} (seed : List UInt8) (specs : Fin k → LaneSpec) : LaneFrame k :=
  ⟨seed, fun c => (specs c).cols, fun c => (specs c).colFits, fun c => (specs c).block,
    fun c => (specs c).spans, fun c => (specs c).laneFits⟩

namespace LaneFrame

variable {k : ℕ} (L : LaneFrame k) (P : Profile (ℓ₀ := 6) L.lane)

/-- Each lane's key, steps and endpoints in a recovered outcome. -/
noncomputable def publicStatements (out : Profile.Outcome (ℓ₀ := 6) L.lane) :
    Fin k → PieceWire.Statement (Fin 4 → Fin Q) Q :=
  fun c => ⟨(L.lane c).scheme.key, (out.1 c).steps, (out.1 c).z0, (out.1 c).zn⟩

variable {Frame : Type} (statements : Frame → Fin k → PieceWire.Statement (Fin 4 → Fin Q) Q)
  (good : Frame → ((c : Fin k) → (L.lane c).types.Witness) → Prop)

/-- An accepted frame whose recovered outcome is missing, or names other statements, or gives
evidence that is not joined for the frame's property. -/
def OpeningFailed (result : Option (Option (Frame × Option (Profile.Outcome (ℓ₀ := 6) L.lane)))) :
    Prop :=
  ∃ frame recovered, result = some (some (frame, recovered)) ∧
    ¬ ∃ out, recovered = some out ∧ L.publicStatements out = statements frame ∧
      Joined (fun c => (L.lane c).scheme) (good frame) (P.evidence L.read out)

/-- The ideal game: the profile's game, then the accepted frame, kept when its statements are the
recovered outcome's. -/
noncomputable def openingGame : Game (Option (Frame × Option (Profile.Outcome (ℓ₀ := 6) L.lane))) := by
  classical
  exact Game.bind P.game fun
    | none => .pure none
    | some out => .recv (Option Frame) fun
      | none => .pure none
      | some frame => .pure (if L.publicStatements out = statements frame
        then some (frame, some out) else none)

variable {L P statements good}

theorem openingGame_avoids {ε : ℝ} (fits : P.Fits ε)
    (pieces : ∀ frame out, L.publicStatements out = statements frame →
      ∀ ws : (c : Fin k) → (L.lane c).types.Witness,
        (∀ c, evidenceValid (L.lane c).scheme (out.1 c).z0 (out.1 c).zn (.inl (ws c))) →
          good frame ws) :
    (L.openingGame P statements).Avoids fun result =>
      ¬ L.OpeningFailed P statements good (some result) := by
  rw [openingGame, avoids_bind]
  refine (P.game_avoids fits L.read L.circuitSound).mono fun result valid => ?_
  rcases result with _ | out
  · change ¬ L.OpeningFailed P statements good (some none)
    simp [OpeningFailed]
  · intro input
    rcases input with _ | frame
    · change ¬ L.OpeningFailed P statements good (some none)
      simp [OpeningFailed]
    · classical
      change ¬ L.OpeningFailed P statements good
        (some (if L.publicStatements out = statements frame then some (frame, some out) else none))
      split_ifs with same
      · rintro ⟨f, r, equal, bad⟩
        cases equal
        exact bad ⟨out, rfl, same, join _ (pieces frame out same) _ (valid out rfl)⟩
      · simp [OpeningFailed]

theorem openingGame_densityLe {ε : ℝ} (fits : P.Fits ε) :
    (L.openingGame P statements).DensityLe ε := by
  unfold openingGame
  refine densityLe_bind (P.game_densityLe fits) (Ends.of_forall (P := fun _ => True)
    (fun _ => trivial) _) (fun result _ => ?_)
  rcases result with _ | out
  · trivial
  · intro input
    cases input <;> trivial

/-- With ideal openings, an accepted frame fails to give joined evidence with probability at most
`queries · ε`, whenever valid witnesses at statements that match the frame have its property. -/
theorem opening_ideal_sound {ε : ℝ} (nonneg : 0 ≤ ε) (fits : P.Fits ε)
    (pieces : ∀ frame out, L.publicStatements out = statements frame →
      ∀ ws : (c : Fin k) → (L.lane c).types.Witness,
        (∀ c, evidenceValid (L.lane c).scheme (out.1 c).z0 (out.1 c).zn (.inl (ws c))) →
          good frame ws)
    (st : Strategy (Option (Option (Frame × Option (Profile.Outcome (ℓ₀ := 6) L.lane)))))
    (queries : ℕ) :
    prob st (restore (L.openingGame P statements) queries []) (L.OpeningFailed P statements good) ≤
      queries * ε := by
  refine (prob_mono st _ ?_).trans
    (restore_sound (L.openingGame P statements) st
      (fun res => ¬ L.OpeningFailed P statements good (some res)) ε
      (openingGame_avoids fits pieces) (openingGame_densityLe fits) nonneg queries)
  rintro r ⟨frame, recovered, rfl, bad⟩ ok
  exact ok _ rfl ⟨frame, recovered, rfl, bad⟩

/-- Under Akita's opening knowledge for the real game, the failure's probability is at most
`queries · ε + ε_Akita`. -/
theorem opening_real_sound {ε εAkita : ℝ} (nonneg : 0 ≤ ε) (fits : P.Fits ε)
    (pieces : ∀ frame out, L.publicStatements out = statements frame →
      ∀ ws : (c : Fin k) → (L.lane c).types.Witness,
        (∀ c, evidenceValid (L.lane c).scheme (out.1 c).z0 (out.1 c).zn (.inl (ws c))) →
          good frame ws)
    (real : Game (Option (Frame × Option (Profile.Outcome (ℓ₀ := 6) L.lane)))) (queries : ℕ)
    (akita : OpeningKnowledge (L.openingGame P statements)
      (fun st : Strategy (Option (Option (Frame × Option (Profile.Outcome (ℓ₀ := 6) L.lane)))) =>
        prob st (restore real queries []) (L.OpeningFailed P statements good))
      (L.OpeningFailed P statements good) queries εAkita)
    (st : Strategy (Option (Option (Frame × Option (Profile.Outcome (ℓ₀ := 6) L.lane))))) :
    prob st (restore real queries []) (L.OpeningFailed P statements good) ≤
      queries * ε + εAkita :=
  OpeningKnowledge.transfer akita
    (fun ideal => opening_ideal_sound nonneg fits pieces ideal queries) st

end LaneFrame

end ProtogaLattice.Exec.IVC.HeterogeneousFresh
