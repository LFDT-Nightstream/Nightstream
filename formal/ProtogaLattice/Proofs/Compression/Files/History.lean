import ProtogaLattice.Implementation.Compression.Files.VerifiedFile
import ProtogaLattice.Proofs.History.Recovery.ReachableTerminal
import ProtogaLattice.Proofs.History.Recovery.Evidence.Tapes
import ProtogaLattice.Proofs.IVC.Scheme.SplitExtractionPath

/-!
# Reverse extraction for a registered compressed v1 run

DR-018 and HyperNova Appendix H.3, Lemma 18. The split decider supplies the final
witness pair. Admitted singleton folds supply the remaining opening alternatives.
-/

namespace ProtogaLattice.Exec.IVC.Lane.CompressedFileHistory

open Circuit Protocols.IVC AdaptiveFoldGame
attribute [local instance] fact_nonSquare_v1

namespace Counters

variable (a : Application) (seed : List UInt8)
local notation "T" => LaneIVC.types (a.lane seed)
local notation "S" => a.scheme seed
local notation "R" => a.relation seed

theorem advance_safe (i : ℕ) (z0 zi : (T).State) (ws : List (T).Witness) (f : FoldClaim T)
    (o : (T).RunningWitness × (T).FreshWitness ⊕ (T).Break) (inside : i < Params.v1Modulus)
    (valid : f.Extracted R o) : counterSafe ((Pending.fold i z0 zi ws f).advance S R o) := by
  cases o with
  | inr _ => trivial
  | inl pair =>
    obtain ⟨w, v⟩ := pair
    have bound := freshCounter a seed valid.2
    simp only [Pending.advance]
    split
    · split
      · trivial
      · change ((a.relation seed).read v).1.iteration < Params.v1Modulus
        omega
    · exact ⟨inside, bound⟩

theorem split_safe {P : Type}
    (ext : ℕ → (T).Running → (T).Fresh → P → (T).RunningWitness × (T).FreshWitness)
    (c : Claim T P) (inside : c.steps < Params.v1Modulus)
    (accepted : (S).AcceptsSplit (fun n U u p =>
      (R).running (n - 1) U (ext n U u p).1 ∧ (R).fresh u (ext n U u p).2) c) :
    counterSafe (Pending.startSplit S R ext c) := by
  rcases c with ⟨n, z0, zn, _ | p⟩
  · trivial
  · exact advance_safe a seed n z0 zn [] _ (.inl (ext n p.running p.fresh p.decider)) inside accepted.2.2

theorem responses_safe (responses : List ((T).RunningWitness × (T).FreshWitness ⊕ (T).Break))
    (p : Pending T) (inside : counterSafe p) (valid : Pending.ValidResponses S R p responses) :
    counterSafe (responses.foldl (Pending.advance S R) p) := by
  induction responses generalizing p with
  | nil => exact inside
  | cons o rest ih =>
    cases p with
    | done _ => exact False.elim valid
    | fold i z0 zi ws f => exact ih _ (advance_safe a seed i z0 zi ws f o inside valid.2.1) valid.2.2

end Counters

/-- The responses replay from the supplied start to a valid history or in-range evidence. -/
structure Certified {T : Types} {P : Type} (S : Scheme T) (R : Relations T) (c : Claim T P) (start : Pending T)
    (responses : List (T.RunningWitness × T.FreshWitness ⊕ T.Break)) (result : Extraction T) : Prop where
  length : responses.length ≤ c.steps - 1
  responsesValid : Pending.ValidResponses S R start responses
  replay : responses.foldl (Pending.advance S R) start = .done result
  terminal : result.Valid S R c
  counters : counterSafe (.done result)

variable {e k : ℕ} (h8 : 4 + 4 < 2^e) (seed : List UInt8) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
  (c : Fin k) (fits : V1LaneFits h8 (B c) (spans c)) (covered : (B c).FitsSpans (spans c))

def registered (_ : (B c).FitsSpans (spans c)) : Application := ⟨e, h8, B c, spans c, fits⟩

local notation "app" => registered h8 B spans c fits covered
local notation "Y" => v1LaneIVC h8 seed (B c) (spans c)
local notation "R" => v1LaneRelations h8 seed (B c) (spans c)

variable (o : Outcome (v1Runs h8 seed B spans))
local notation "cl" => claimOf c (some (some o))
local notation "start" => Pending.startSplit (LaneIVC.scheme Y) R (S.extractOf c) cl

attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey

include fits covered

/-- A1 with subunit loss is used only on singleton claims that fit the supplied machine profile. -/
theorem from_clear (ok : S.Clear o) (wire : StageWire (LaneIVC.types Y)) (foldCost extractCost : MachineProfile)
    {ε : ℝ} (a1 : Assumption1 (LaneIVC.scheme Y) R (foldAdmitted foldCost wire) (extractorEfficient extractCost wire) ε)
    (loss : ε < 1) (space : ∀ f : FoldClaim (LaneIVC.types Y), f.folds < (o.1 c).steps - 1 →
      f.Accepted (LaneIVC.scheme Y) R → (wire.fold.encode (some f)).length + 14 ≤ foldCost.control)
    (time : ∀ n, n + 2 ≤ foldCost.time.eval n) :
    ∃ responses result, Certified (LaneIVC.scheme Y) R cl start responses result := by
  have split := CompressSetup.accepts_extract (S := S) (c := c) (v1LaneLayout h8 seed (B c) (spans c))
    v1LaneGamma (v1LaneGamma_ge h8 seed (B c) (spans c)) 1 Params.v1.chainMSIS le_rfl ok
  have cap : (o.1 c).steps ≤ 64 := (ok c).1.2.1
  have small : (o.1 c).steps < Params.v1Modulus := cap.trans_lt (by decide)
  obtain ⟨responses, result, size, each, done, valid⟩ := Pending.split_path (LaneIVC.scheme Y) R
    (ReachableTerminal.circuit app seed) (S.extractOf c) cl split fun f bound accepted =>
      SingletonFoldExtraction.extracted_within _ _ wire foldCost extractCost a1 loss f accepted (space f bound accepted) time
  have safe := Counters.responses_safe app seed responses start (Counters.split_safe app seed (S.extractOf c) cl small split) each
  change counterSafe (responses.foldl (Pending.advance (LaneIVC.scheme Y) R) start) at safe
  rw [done] at safe
  exact ⟨responses, result, size, each, done, valid, safe⟩

/-- A false history on this path yields a bounded state-hash collision or a Module-SIS solution. -/
theorem Certified.evidence {responses result} (path : Certified (LaneIVC.scheme Y) R cl start responses result)
    (wire : Wire) (falseHistory : ¬ ∃ ws, (Extraction.history ws).Valid (LaneIVC.scheme Y) R cl) :
    collisionWins wire seed (terminalBytes wire seed app result) ∨
      solutionWins wire seed (terminalBytes wire seed app result) := by
  cases result with
  | history ws => exact (falseHistory ⟨ws, path.terminal⟩).elim
  | collision x y => exact Or.inl ⟨app, x, y, ((wire.collision seed).canonical _ _).mpr rfl,
      path.counters.1, path.counters.2, path.terminal⟩
  | broken b => exact Or.inr ⟨app, b, ((wire.solution seed).canonical _ _).mpr rfl, path.terminal⟩

/-- A false one-step history for the split accepted by the decider yields an in-range collision
at the first transition, using only the lane circuit and the two decider openings. -/
theorem one_false_history (ok : S.Clear o) (one : (o.1 c).steps = 1)
    (falseHistory : ¬ ∃ ws, (Extraction.history ws).Valid (LaneIVC.scheme Y) R cl) :
    ∃ x y, start = .done (.collision x y) ∧ x ≠ y ∧
      (LaneIVC.scheme Y).hash x = (LaneIVC.scheme Y).hash y ∧
      x.iteration < Params.v1Modulus ∧ y.iteration < Params.v1Modulus := by
  have split := CompressSetup.accepts_extract (S := S) (c := c) (v1LaneLayout h8 seed (B c) (spans c))
    v1LaneGamma (v1LaneGamma_ge h8 seed (B c) (spans c)) 1 Params.v1.chainMSIS le_rfl ok
  rcases Pending.split_one (LaneIVC.scheme Y) R (ReachableTerminal.circuit app seed) (S.extractOf c) cl split one with
    ⟨w, _, history⟩ | ⟨x, y, hit, distinct, sameHash⟩
  · exact (falseHistory ⟨[w], history⟩).elim
  · have small : (o.1 c).steps < Params.v1Modulus := one.trans_lt (by decide)
    have safe := Counters.split_safe app seed (S.extractOf c) cl small split
    change counterSafe start at safe
    rw [hit] at safe
    exact ⟨x, y, hit, distinct, sameHash, safe⟩

end ProtogaLattice.Exec.IVC.Lane.CompressedFileHistory
