import ProtogaLattice.Proofs.Compression.Fresh.Direct.RegisteredLanes
import ProtogaLattice.Proofs.Compression.Heterogeneous.CreateReal

/-! # Three-run direct assignments for the carry registration -/

namespace ProtogaLattice.Exec.IVC.DirectFresh

open Finset Polynomial ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Protocols
  ProtogaLattice.Protocols.IVC ProtogaLattice.Compression ProtogaLattice.Compression.Lib
  ProtogaLattice.Compression.Game ProtogaLattice.Exec ProtogaLattice.Exec.IVC.HeterogeneousFresh
  ProtogaLattice.Exec.IVC.HeterogeneousCreate ProtogaLattice.Exec.Memory

namespace ThreeRunCreate

open Fin.CommRing

open ProtogaLattice.Exec.IVC.Lane ProtogaLattice.Exec.Circuit ProtogaLattice.Protocols.Memory
attribute [local instance] Circuit.fact_nonSquare_v1

local notation "Q" => fieldModulus
local notation "E" => Fq2 Q 2

structure Frame where
  seed : List UInt8
  cols : Fin 3 → ℕ
  run : ∀ c, Run (cols c)
  checked : ∀ c, (run c).Checked 1

abbrev RowFrameN := RegisteredLanes

abbrev RowFrame := RowFrameN 3

abbrev RowFrame.mk := @RegisteredLanes.mk 3
abbrev RowFrame.cols (C : RowFrame) := RegisteredLanes.cols C
abbrev RowFrame.lane (C : RowFrame) := RegisteredLanes.lane C

instance : Coe Frame RowFrame where
  coe C := ⟨C.cols, fun c => (C.run c).lane C.seed⟩

class HasRows (R : Type) (k : outParam ℕ) where
  rows : R → RowFrameN k

attribute [reducible] HasRows.rows

@[reducible] instance {k : ℕ} : HasRows (RowFrameN k) k := ⟨fun C => C⟩
@[reducible] instance : HasRows Frame 3 := ⟨fun C => C⟩

abbrev lanes {R : Type} {k : ℕ} [HasRows R k] (r : R) := (HasRows.rows r).lane

export RegisteredLanes (HeaderLink RowBinding openingGame padded_zero)

variable (C : Frame)

abbrev read (c : Fin 3) : (lanes C c).Layout :=
  v1LaneLayout (C.run c).colFits C.seed (C.run c).block (C.run c).spans

theorem circuitSound (c : Fin 3) : (lanes C c).FPrimeSound (read C c) :=
  Circuit.laneFprime_v1_sound _ _ _ _ (C.run c).laneFits

def JoinedPieces {T : Fin 3 → Types} (S : (c : Fin 3) → Scheme (T c))
    (piece : (c : Fin 3) → (T c).Witness → Prop) (e : (c : Fin 3) → OneStepEvidence (T c)) : Prop :=
  (∃ ws : (c : Fin 3) → (T c).Witness, ∀ c, e c = .inl (ws c) ∧ piece c (ws c)) ∨
  ∃ c x y, e c = .inr (x,y) ∧ x ≠ y ∧ (S c).hash x = (S c).hash y

theorem joinPieces {T : Fin 3 → Types} (S : (c : Fin 3) → Scheme (T c))
    {z0 zn : (c : Fin 3) → (T c).State} {piece : (c : Fin 3) → (T c).Witness → Prop}
    (onePiece : ∀ c w, evidenceValid (S c) (z0 c) (zn c) (.inl w) → piece c w)
    (e : (c : Fin 3) → OneStepEvidence (T c))
    (valid : ∀ c, evidenceValid (S c) (z0 c) (zn c) (e c)) : JoinedPieces S piece e := by
  rcases HeterogeneousFresh.join S (good := fun ws => ∀ c, piece c (ws c))
      (fun ws ok c => onePiece c (ws c) (ok c)) e valid with ⟨ws, same, good⟩ | collision
  · exact Or.inl ⟨ws, fun c => ⟨same c, good c⟩⟩
  · exact Or.inr collision

def Joined (e : ∀ c, OneStepEvidence (lanes C c).types) : Prop :=
  JoinedPieces (fun c => (lanes C c).scheme)
    (fun c w => PieceMemoryOutcome ((C.run c).memoryData C.seed (C.checked c)) [w]) e

theorem join (e : ∀ c, OneStepEvidence (lanes C c).types)
    (valid : ∀ c, evidenceValid (lanes C c).scheme (C.checked c).start (C.checked c).final (e c)) :
    Joined C e :=
  joinPieces _ (fun c _ => (C.run c).onePiece C.seed (C.checked c)) e valid

variable (P : DirectProfile (lanes C))
  (hdr : ∀ c, DirectProfile.DirectHeader (lanes C c))
  {groups eqs : ℕ} (B : Fin groups → DirectBatch E 3 eqs)
  (owner : Fin 3 → Fin groups) (A : Fin 3 → Fin eqs → ℕ → ℕ → E)

open RegisteredLanes (embedTable)

theorem joined_of_cleared (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    (W : ℕ → ZMod Q) (clear : Cleared B A (embedTable W) P.wVars) :
    Joined C (P.evidence (read C) hdr W) := by
  apply join
  intro c
  rw [← (aligned c).1, ← (aligned c).2]
  have checked := rows.assignment (C : RowFrame) P hdr B owner A W clear c
  exact P.clearOne (read C) (circuitSound C) hdr W c checked.1 checked.2

def OpeningFailed (r : Option (Option (Option (ℕ → ZMod Q)))) : Prop :=
  r = some (some none) ∨ ∃ W, r = some (some (some W)) ∧ ¬ Joined C (P.evidence (read C) hdr W)

theorem opening_avoids (degrees : ∀ g, (B g).Degree)
    (routing : ∀ g j, owner ((B g).run j) = g) (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final) : (openingGame C P B owner A).Avoids (fun r => ¬ OpeningFailed C P hdr (some r)) := by
  intro W
  rw [avoids_bind]
  refine (jointGame_avoids B owner A (embedTable W) degrees routing).mono ?_
  rintro (_ | _) clear
  · simp [Avoids, OpeningFailed]
  · rintro (noWitness | ⟨W', h, bad⟩)
    · simp at noWitness
    cases h
    exact bad (joined_of_cleared C P hdr B owner A rows aligned W (clear rfl))

theorem opening_densityLe (C : RowFrame) (P : DirectProfile (lanes C))
    (B : Fin groups → DirectBatch E 3 eqs) (owner : Fin 3 → Fin groups)
    (A : Fin 3 → Fin eqs → ℕ → ℕ → E) {ε : ℝ} (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((3 + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) : (openingGame C P B owner A).DensityLe ε := by
  exact RegisteredLanes.opening_densityLe C P (owner := owner) (A := A)
    degrees positive sizes mainSize

theorem ideal_sound (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (routing : ∀ g j, owner ((B g).run j) = g)
    (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    {ε : ℝ} (nonneg : 0 ≤ ε)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((3 + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε)
    (s : Strategy (Option (Option (Option (ℕ → ZMod Q))))) (queries : ℕ) :
    prob s (restore (openingGame C P B owner A) queries []) (OpeningFailed C P hdr) ≤ queries * ε := by
  have avoids := opening_avoids C P hdr B owner A degrees routing rows aligned
  have density := opening_densityLe C P B owner A degrees positive sizes mainSize
  apply (prob_mono s _ ?_).trans (restore_sound _ s _ ε avoids density nonneg queries)
  rintro _ (rfl | ⟨W, rfl, bad⟩) h
  · exact h _ rfl (Or.inl rfl)
  · exact h _ rfl (Or.inr ⟨W, rfl, bad⟩)

theorem real_sound {Real : Type*} (wins : Real → ℝ) (queries : ℕ) (openingError : ℝ)
    (knowledge : OpeningKnowledge (openingGame C P B owner A) wins (OpeningFailed C P hdr)
      queries openingError)
    (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (routing : ∀ g j, owner ((B g).run j) = g)
    (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    {ε : ℝ} (nonneg : 0 ≤ ε)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((3 + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) (real : Real) :
    wins real ≤ queries * ε + openingError :=
  knowledge.transfer (fun s => ideal_sound C P hdr B owner A degrees positive routing rows aligned
    nonneg sizes mainSize s queries) real

theorem checkpoint_sound {Real Certificate Break : Type} (wins : Real → ℝ) (queries : ℕ)
    (couple : Real → CheckpointOpening (openingGame C P B owner A) queries Certificate Break)
    (law : ∀ real, wins real = @chance _ (couple real).finite
      (fun ω => OpeningFailed C P hdr ((couple real).actual ω)))
    {miss collision : ℝ}
    (hm : ∀ real, @chance _ (couple real).finite (couple real).Miss ≤ miss)
    (hc : ∀ real, @chance _ (couple real).finite (couple real).Collision ≤ collision)
    (degrees : ∀ g, (B g).Degree) (positive : ∀ g, 1 ≤ (B g).d)
    (routing : ∀ g j, owner ((B g).run j) = g)
    (rows : RowBinding C P hdr B owner A)
    (aligned : ∀ c, (hdr c).z0 = (C.checked c).start ∧ (hdr c).zn = (C.checked c).final)
    {ε : ℝ} (nonneg : 0 ≤ ε)
    (sizes : ∀ g, ((((B g).n + (B g).d + (B g).members : ℕ) : ℝ) / Fintype.card E) ≤ ε)
    (mainSize : ((3 + eqs + 2 : ℕ) : ℝ) / Fintype.card E ≤ ε) (real : Real) :
    wins real ≤ queries * ε + (miss + collision) :=
  real_sound C P hdr B owner A wins queries (miss + collision)
    (OpeningKnowledge.of_checkpoint couple (by simp [OpeningFailed]) law hm hc)
    degrees positive routing rows aligned nonneg sizes mainSize real

end ThreeRunCreate

end ProtogaLattice.Exec.IVC.DirectFresh
