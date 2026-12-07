import tests.Exec.ExecLaneFinal
import ProtogaLattice.Spec.Nebula.Memory.Pieces
import tests.Meta.AxiomAudit

/-!
# Five fresh claims for linked WASM executions
-/


namespace ProtogaLattice.Tests.ExecFiveFresh

open Finset ProtogaLattice.Math ProtogaLattice.Relations ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC ProtogaLattice.Protocols.Memory
  ProtogaLattice.Compression ProtogaLattice.Compression.Game ProtogaLattice.Compression.Verifier
  ProtogaLattice.Compression.Lib ProtogaLattice.Exec.Compress ProtogaLattice.Exec.Compress.Lane
  ProtogaLattice.Tests.ExecLaneFinal

attribute [local instance] Circuit.fact_nonSquare_v1

/-- The existing v1 theorem supplies the shared compression premises for five fitting runs of one
common column shape. The layout hypotheses are unchanged. -/
theorem fiveV1Premises (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B : Fin 5 → Circuit.Block Params.v1Modulus 4) (spans : Fin 5 → List Span)
    (S : Lane.CompressSetup (Lane.v1Runs h8 seed B spans))
    (fits : ∀ c, Circuit.V1LaneFits h8 (B c) (spans c))
    (lookups : S.lookups = 4) (rows : S.rowVars = 5)
    (shape : ∀ steps : Fin 5 → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ 64) →
      WellFormed (S.argParams steps) ∧ (S.vf steps).columnVars = 2 ∧
        (∀ i, ((S.layout steps).witness i).vars ≤ 25) ∧ (S.layout steps).spanVars ≤ 32 ∧
        ∀ i, ((S.layout steps).witness i).vars - 6 ≤ (S.layout steps).keyBlockVars) :
    S.Premises (1 / 2 ^ 120) := by
  exact (v1LaneFinalKnowledge ℓz h8 5 seed B spans S fits (by decide) lookups rows shape).1


/-- The two pieces of each WASM run use identical verifier-owned blocks and spans. -/
def fiveBlockFamily (a b interleaving : Circuit.Block Params.v1Modulus 4) :
    Fin 5 → Circuit.Block Params.v1Modulus 4 := ![a, a, b, b, interleaving]

def fiveSpanFamily (a b interleaving : List Span) : Fin 5 → List Span :=
  ![a, a, b, b, interleaving]

/-- The existing v1 shared-seed premise theorem on the exact paired block ordering. -/
theorem fiveV1SharedPremises (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (a b interleaving : Circuit.Block Params.v1Modulus 4) (sa sb si : List Span)
    (S : Lane.CompressSetup (Lane.v1Runs h8 seed (fiveBlockFamily a b interleaving) (fiveSpanFamily sa sb si)))
    (fa : Circuit.V1LaneFits h8 a sa) (fb : Circuit.V1LaneFits h8 b sb)
    (fi : Circuit.V1LaneFits h8 interleaving si)
    (lookups : S.lookups = 4) (rows : S.rowVars = 5)
    (shape : ∀ steps : Fin 5 → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ 64) →
      WellFormed (S.argParams steps) ∧ (S.vf steps).columnVars = 2 ∧
        (∀ i, ((S.layout steps).witness i).vars ≤ 25) ∧ (S.layout steps).spanVars ≤ 32 ∧
        ∀ i, ((S.layout steps).witness i).vars - 6 ≤ (S.layout steps).keyBlockVars) :
    S.Premises (1 / 2 ^ 120) := by
  apply fiveV1Premises ℓz h8 seed (fiveBlockFamily a b interleaving) (fiveSpanFamily sa sb si) S _ lookups rows shape
  intro c
  fin_cases c
  · simpa [fiveBlockFamily, fiveSpanFamily] using fa
  · simpa [fiveBlockFamily, fiveSpanFamily] using fa
  · simpa [fiveBlockFamily, fiveSpanFamily] using fb
  · simpa [fiveBlockFamily, fiveSpanFamily] using fb
  · simpa [fiveBlockFamily, fiveSpanFamily] using fi

open Classical in
/-- The full existing per-run v1 extraction and real-opening statement, specialized to five runs. -/
theorem fiveV1PerRun (ℓz : ℕ) (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8)
    (B : Fin 5 → Circuit.Block Params.v1Modulus 4) (spans : Fin 5 → List Span)
    (S : Lane.CompressSetup (Lane.v1Runs h8 seed B spans))
    (fits : ∀ c, Circuit.V1LaneFits h8 (B c) (spans c))
    (lookups : S.lookups = 4) (rows : S.rowVars = 5)
    (shape : ∀ steps : Fin 5 → ℕ, (∀ c, 0 < steps c ∧ steps c ≤ 64) →
      WellFormed (S.argParams steps) ∧ (S.vf steps).columnVars = 2 ∧
        (∀ i, ((S.layout steps).witness i).vars ≤ 25) ∧ (S.layout steps).spanVars ≤ 32 ∧
        ∀ i, ((S.layout steps).witness i).vars - 6 ≤ (S.layout steps).keyBlockVars) :
    ∀ (c : Fin 5) (Admitted : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types → Prop)
      (StageAdmitted :
        Stage (v1LaneIVC h8 seed (B c) (spans c)).types (Lane.Result (Lane.v1Runs h8 seed B spans)) → Prop)
      (Efficient : (A : NifsAdversary (v1LaneIVC h8 seed (B c) (spans c)).types) → NifsExtractor A → Prop)
      (ε : ℝ),
      Assumption1 (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c)) Admitted
        Efficient ε →
      Closed (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c)) Admitted
        StageAdmitted Efficient →
      (∀ (st : Strategy (Lane.Result (Lane.v1Runs h8 seed B spans))) (Q : ℕ),
        StageAdmitted ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
          (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) →
        ∃ ch : Chain (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
            ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
              (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) 63,
          ch.Efficient Efficient ∧
            ((ch.last.failuresOf (v1LaneIVC h8 seed (B c) (spans c)).scheme
              (v1LaneRelations h8 seed (B c) (spans c))
              ((v1LaneIVC h8 seed (B c) (spans c)).scheme.AcceptsSplit
                (Lane.accepted (X := Lane.v1Runs h8 seed B spans) c))).card : ℝ) ≤
              (63 * ε + Q * (1 / 2 ^ 120)) * Fintype.card ch.last.Tape) ∧
      ∀ (Real : Type) (winsOf : Real → ℝ) (Q : ℕ) (εAkita : ℝ),
        Lane.AkitaKnowledge winsOf S (Lane.FalseHistory c) Q εAkita →
        ∀ real, ∃ st : Strategy (Lane.Result (Lane.v1Runs h8 seed B spans)),
          winsOf real ≤ prob st (restore S.game Q []) (Lane.FalseHistory c) + εAkita ∧
          (StageAdmitted ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
            (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) →
          ∃ ch : Chain (v1LaneIVC h8 seed (B c) (spans c)).scheme (v1LaneRelations h8 seed (B c) (spans c))
              ((S.adversary st Q c).stageSplit (v1LaneIVC h8 seed (B c) (spans c)).scheme
                (v1LaneRelations h8 seed (B c) (spans c)) (S.extractOf c)) 63,
            ch.Efficient Efficient ∧
              winsOf real ≤ 63 * ε + Q * (1 / 2 ^ 120) + εAkita +
                ((univ.filter fun d : ch.last.Tape =>
                  (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
                    ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
                  Fintype.card ch.last.Tape)
 := by
  exact (v1LaneFinalKnowledge ℓz h8 5 seed B spans S fits (by decide) lookups rows shape).2

/-- On one common finite tape space, five individual cardinal bounds imply the sum bound. This
assumes the bad sets and their per-piece bounds are already coupled on that same space. -/
theorem fiveRealUnion {Ω : Type} [Fintype Ω] [DecidableEq Ω] (bad : Fin 5 → Finset Ω)
    (ε εAkita : ℝ) (Q : ℕ) (collision : Fin 5 → ℝ)
    (h : ∀ i, ((bad i).card : ℝ) ≤
      (63 * ε + Q * (1 / 2 ^ 120) + εAkita + collision i) * Fintype.card Ω) :
    ((Finset.univ.biUnion bad).card : ℝ) ≤
      (5 * (63 * ε + Q * (1 / 2 ^ 120) + εAkita) + ∑ i, collision i) * Fintype.card Ω := by
  calc
    ((Finset.univ.biUnion bad).card : ℝ) ≤ (∑ i, (bad i).card : ℕ) := by
      exact_mod_cast fiveFailureCard bad
    _ = ∑ i, ((bad i).card : ℝ) := by push_cast; rfl
    _ ≤ ∑ i, (63 * ε + Q * (1 / 2 ^ 120) + εAkita + collision i) * Fintype.card Ω :=
      Finset.sum_le_sum fun i _ => h i
    _ = (5 * (63 * ε + Q * (1 / 2 ^ 120) + εAkita) + ∑ i, collision i) * Fintype.card Ω := by
      rw [← Finset.sum_mul, Finset.sum_add_distrib]
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      norm_num

/-- Five extraction failures plus three whole-memory error events, on the same finite tape.
The individual bounds and the coupling to this tape are assumptions. -/
theorem fivePlusMemoryUnion {Ω : Type} [Fintype Ω] [DecidableEq Ω]
    (bad : Fin 5 → Finset Ω) (memoryBad : Fin 3 → Finset Ω)
    (ε εAkita : ℝ) (Q : ℕ) (collision : Fin 5 → ℝ) (memoryError : Fin 3 → ℝ)
    (hb : ∀ i, ((bad i).card : ℝ) ≤
      (63 * ε + Q * (1 / 2 ^ 120) + εAkita + collision i) * Fintype.card Ω)
    (hm : ∀ i, ((memoryBad i).card : ℝ) ≤ memoryError i * Fintype.card Ω) :
    (((Finset.univ.biUnion bad) ∪ (Finset.univ.biUnion memoryBad)).card : ℝ) ≤
      (5 * (63 * ε + Q * (1 / 2 ^ 120) + εAkita) + ∑ i, collision i +
        ∑ i, memoryError i) * Fintype.card Ω := by
  have mb : ((Finset.univ.biUnion memoryBad).card : ℝ) ≤
      (∑ i, memoryError i) * Fintype.card Ω := by
    calc
      ((Finset.univ.biUnion memoryBad).card : ℝ) ≤ (∑ i, (memoryBad i).card : ℕ) := by
        exact_mod_cast (Finset.card_biUnion_le (s := Finset.univ) (t := memoryBad))
      _ = ∑ i, ((memoryBad i).card : ℝ) := by push_cast; rfl
      _ ≤ ∑ i, memoryError i * Fintype.card Ω := Finset.sum_le_sum fun i _ => hm i
      _ = (∑ i, memoryError i) * Fintype.card Ω := by rw [Finset.sum_mul]
  calc
    (((Finset.univ.biUnion bad) ∪ (Finset.univ.biUnion memoryBad)).card : ℝ) ≤
        ((Finset.univ.biUnion bad).card : ℝ) + ((Finset.univ.biUnion memoryBad).card : ℝ) := by
          exact_mod_cast Finset.card_union_le (Finset.univ.biUnion bad) (Finset.univ.biUnion memoryBad)
    _ ≤ (5 * (63 * ε + Q * (1 / 2 ^ 120) + εAkita) + ∑ i, collision i) * Fintype.card Ω +
        (∑ i, memoryError i) * Fintype.card Ω := add_le_add (fiveRealUnion bad ε εAkita Q collision hb) mb
    _ = (5 * (63 * ε + Q * (1 / 2 ^ 120) + εAkita) + ∑ i, collision i +
        ∑ i, memoryError i) * Fintype.card Ω := by ring

#audit_axioms ProtogaLattice.Protocols.Memory.twoPieces_validRun
#audit_axioms ProtogaLattice.Protocols.Memory.twoPieces_attests
#audit_axioms ProtogaLattice.Protocols.Memory.TwoPieceMemory.attests
#audit_axioms ProtogaLattice.Protocols.Memory.OnePieceMemory.attests
#audit_axioms ProtogaLattice.Protocols.Memory.fiveFreshMemory
#audit_axioms ProtogaLattice.Protocols.Memory.fiveFreshJoint
#audit_axioms ProtogaLattice.Protocols.Memory.fiveFreshExtractedAndBound
#audit_axioms ProtogaLattice.Protocols.Memory.fiveFailureCard
#audit_axioms ProtogaLattice.Protocols.Memory.fiveFailureUniform
#audit_axioms ProtogaLattice.Tests.ExecFiveFresh.fiveV1Premises
#audit_axioms ProtogaLattice.Tests.ExecFiveFresh.fiveV1SharedPremises
#audit_axioms ProtogaLattice.Tests.ExecFiveFresh.fiveV1PerRun
#audit_axioms ProtogaLattice.Tests.ExecFiveFresh.fiveRealUnion
#audit_axioms ProtogaLattice.Tests.ExecFiveFresh.fivePlusMemoryUnion

end ProtogaLattice.Tests.ExecFiveFresh
