import ProtogaLattice.Proofs.Compression.Heterogeneous.Create
import ProtogaLattice.Proofs.Compression.Game.OpeningKnowledge

/-!
# Akita transfer for the linked create proof

DR-028, section 7 supplies the opening knowledge assumption. Both experiments measure the same
failure event on a checked frame and a recovered opening outcome. The ideal game derives its
joint bound from the heterogeneous lane verifier with the original restoration query budget.
-/

namespace ProtogaLattice.Exec.IVC.HeterogeneousCreate

open ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
  ProtogaLattice.Exec.Memory HeterogeneousFresh

attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => fieldModulus

namespace Create

variable {C : Create} {Meta : Type}

/-- The accepted bytes and their exact checked public frame. -/
structure Frame (C : Create) (codec : PieceWire.Interfaces Meta (PieceWire.InnerProof Q))
    (ctx : PieceWire.Context Meta Digest Q) where
  bytes : PieceWire.Bytes
  verified : PieceWire.VerifiedBytes codec ctx bytes
  registration : C.WireRegistration verified.checked

/-- An accepted frame and the outcome recovered when opening its commitments. -/
abbrev OpeningOutcome (C : Create) (codec : PieceWire.Interfaces Meta (PieceWire.InnerProof Q))
    (ctx : PieceWire.Context Meta Digest Q) :=
  Option (Frame C codec ctx × Option (Profile.Outcome (ℓ₀ := 6) C.lanes))

abbrev OpeningResult (C : Create) (codec : PieceWire.Interfaces Meta (PieceWire.InnerProof Q))
    (ctx : PieceWire.Context Meta Digest Q) :=
  Option (OpeningOutcome C codec ctx)

variable {codec : PieceWire.Interfaces Meta (PieceWire.InnerProof Q)} {ctx : PieceWire.Context Meta Digest Q}
  (C) (P : Profile (ℓ₀ := 6) C.lanes)

def OpeningFailed (result : OpeningResult C codec ctx) : Prop :=
  ∃ frame recovered, result = some (some (frame, recovered)) ∧
    ¬ ∃ out, recovered = some out ∧ C.publicStatements out = frame.verified.checked.statements ∧
      C.Joined (C.checkedOfWire frame.verified.checked frame.registration) (P.evidence C.read out)

noncomputable def openingGame (codec : PieceWire.Interfaces Meta (PieceWire.InnerProof Q))
    (ctx : PieceWire.Context Meta Digest Q) : Game (OpeningOutcome C codec ctx) := by
  classical
  exact Game.bind P.game fun
    | none => .pure none
    | some out => .recv (Option (Frame C codec ctx)) fun
      | none => .pure none
      | some frame => .pure (if C.publicStatements out = frame.verified.checked.statements
        then some (frame, some out) else none)

theorem openingGame_avoids {ε : ℝ} (fits : P.Fits ε) :
    (C.openingGame P codec ctx).Avoids fun result => ¬ C.OpeningFailed P (some result) := by
  rw [openingGame, avoids_bind]
  refine (P.game_avoids fits C.read C.circuitSound).mono fun result valid => ?_
  rcases result with _ | out
  · change ¬ C.OpeningFailed P (some none)
    simp [OpeningFailed]
  · intro input
    rcases input with _ | frame
    · change ¬ C.OpeningFailed P (some none)
      simp [OpeningFailed]
    · classical
      change ¬ C.OpeningFailed P (some (if C.publicStatements out = frame.verified.checked.statements
        then some (frame, some out) else none))
      split_ifs with same
      · rintro ⟨f, r, equal, bad⟩
        cases equal
        exact bad ⟨out, rfl, same, C.join (C.checkedOfWire frame.verified.checked frame.registration)
          (C.wireMatches frame.verified.checked frame.registration same)
          (P.evidence C.read out) (valid out rfl)⟩
      · simp [OpeningFailed]

theorem openingGame_densityLe {ε : ℝ} (fits : P.Fits ε) :
    (C.openingGame P codec ctx).DensityLe ε := by
  unfold openingGame
  refine densityLe_bind (P.game_densityLe fits) (Ends.of_forall (P := fun _ => True)
    (fun _ => trivial) _) (fun result _ => ?_)
  rcases result with _ | out
  · trivial
  · intro input
    cases input <;> trivial

theorem opening_ideal_sound {ε : ℝ} (nonneg : 0 ≤ ε) (fits : P.Fits ε)
    (st : Strategy (OpeningResult C codec ctx)) (queries : ℕ) :
    prob st (restore (C.openingGame P codec ctx) queries []) (C.OpeningFailed P) ≤ queries * ε := by
  refine (prob_mono st _ ?_).trans
    (restore_sound (C.openingGame P codec ctx) st (fun res => ¬ C.OpeningFailed P (some res))
      ε (C.openingGame_avoids P fits) (C.openingGame_densityLe P fits) nonneg queries)
  rintro r ⟨frame, recovered, rfl, bad⟩ good
  exact good _ rfl ⟨frame, recovered, rfl, bad⟩

noncomputable def openingExtractOn (s : Strategy (OpeningResult C codec ctx)) (queries : ℕ)
    (tape : Draws s (restore (C.openingGame P codec ctx) queries [])) :
    Option (Frame C codec ctx × ((c : Fin 5) → OneStepEvidence (C.lanes c).types)) :=
  (play s (restore (C.openingGame P codec ctx) queries []) tape).join.bind fun (frame, recovered) =>
    recovered.map fun out => (frame, P.evidence C.read out)

theorem openingExtractOn_of_accepts (s : Strategy (OpeningResult C codec ctx)) (queries : ℕ)
    (tape : Draws s (restore (C.openingGame P codec ctx) queries []))
    {frame : Frame C codec ctx} {out : Profile.Outcome (ℓ₀ := 6) C.lanes}
    (accepted : play s (restore (C.openingGame P codec ctx) queries []) tape = some (some (frame, some out))) :
    C.openingExtractOn P s queries tape = some (frame, P.evidence C.read out) := by
  simp [openingExtractOn, accepted]

theorem openingExtractOn_joined (s : Strategy (OpeningResult C codec ctx)) (queries : ℕ)
    (tape : Draws s (restore (C.openingGame P codec ctx) queries []))
    {frame : Frame C codec ctx} {recovered : Option (Profile.Outcome (ℓ₀ := 6) C.lanes)}
    (accepted : play s (restore (C.openingGame P codec ctx) queries []) tape = some (some (frame, recovered)))
    (good : ¬ C.OpeningFailed P (play s (restore (C.openingGame P codec ctx) queries []) tape)) :
    ∃ out, recovered = some out ∧ C.publicStatements out = frame.verified.checked.statements ∧
      C.openingExtractOn P s queries tape = some (frame, P.evidence C.read out) ∧
      C.Joined (C.checkedOfWire frame.verified.checked frame.registration) (P.evidence C.read out) := by
  have opened : ∃ out, recovered = some out ∧ C.publicStatements out = frame.verified.checked.statements ∧
      C.Joined (C.checkedOfWire frame.verified.checked frame.registration) (P.evidence C.read out) := by
    by_contra bad
    exact good ⟨frame, recovered, accepted, bad⟩
  obtain ⟨out, rfl, same, joined⟩ := opened
  exact ⟨out, rfl, same, C.openingExtractOn_of_accepts P s queries tape accepted, joined⟩

/-- The real game records the accepted frame and the recovery of its openings. DR-028's event
transfer assumption bounds its joint failure with the same query budget as the ideal game. -/
theorem opening_real_sound {ε εAkita : ℝ} (nonneg : 0 ≤ ε) (fits : P.Fits ε)
    (real : Game (OpeningOutcome C codec ctx)) (queries : ℕ)
    (akita : OpeningKnowledge (C.openingGame P codec ctx)
      (fun st : Strategy (OpeningResult C codec ctx) =>
        prob st (restore real queries []) (C.OpeningFailed P)) (C.OpeningFailed P) queries εAkita)
    (st : Strategy (OpeningResult C codec ctx)) :
    prob st (restore real queries []) (C.OpeningFailed P) ≤ queries * ε + εAkita :=
  OpeningKnowledge.transfer akita (fun ideal => C.opening_ideal_sound P nonneg fits ideal queries) st

end Create

end ProtogaLattice.Exec.IVC.HeterogeneousCreate
