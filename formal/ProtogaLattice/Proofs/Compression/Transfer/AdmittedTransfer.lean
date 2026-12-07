import ProtogaLattice.Proofs.Compression.Transfer.Support

/-! # Admitted strategies for compressed opening transfer (DR-028 §7) -/

namespace ProtogaLattice.Exec.IVC.Lane.AdmittedTransfer

open Circuit Protocols.IVC AdaptiveFoldGame Compression.Game

attribute [local instance] fact_nonSquare_v1

attribute [local irreducible] v1LaneIVC

variable {e k : ℕ} (h8 : 4 + 4 < 2 ^ e) (B : Fin k → Block Params.v1Modulus 4)
  (spans : Fin k → List Exec.Span)

/-- Initial stage type for the selected run in the compressed opening experiment. -/
abbrev OpeningStage (seed : Fin 32 → UInt8) (c : Fin k) :=
  Stage ((v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).types)
    (Result (v1Runs h8 (List.ofFn seed) B spans))

/-- The selected strategy's actual first extraction stage in `Deployed.compressed_history`. -/
noncomputable abbrev openingStage (seed : Fin 32 → UInt8) (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans)) (c : Fin k)
    (queries : ℕ) (st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans))) :=
  (S.adversary st queries c).stageSplit ((v1Runs h8 (List.ofFn seed) B spans) c).scheme
    (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) (S.extractOf c)

variable (seed : Fin 32 → UInt8) (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans))
  (reference verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans))) (c : Fin k) (budget : MachineProfile) (queries : ℕ) (ε : ℝ)

/-- At the pinned seed the supplied verifier must cover the reference verifier's accepted
statements. For every budgeted attack, the strategy bounding false histories must produce
a stage admitted by the caller's fold-extraction hypothesis. -/
def admitted_compressed_opening_transfer (admitted : OpeningStage h8 B spans seed c → Prop) : Prop :=
  CompressedTransferSupport.CoversStatements h8 seed B spans reference verify c ∧
  ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
    ∃ st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)), admitted (openingStage h8 B spans seed S c queries st) ∧
      chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans verify c
        (A (seedBits (List.ofFn seed)) r)) ≤ prob st (restore S.game queries []) (FalseHistory c) + ε

/-- Coverage transfers the attack's loss to the reference verifier while retaining admission
of the very strategy passed to `Deployed.compressed_history`. -/
theorem admitted_reference_bound {admitted : OpeningStage h8 B spans seed c → Prop}
    (bound : admitted_compressed_opening_transfer h8 B spans seed S reference verify c budget queries ε admitted)
    {bits : ℕ → ℕ} {A : Run bits} (within : budget.Admits bits A) :
    ∃ st : Strategy (Result (v1Runs h8 (List.ofFn seed) B spans)),
      admitted (openingStage h8 B spans seed S c queries st) ∧
      chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans reference c
        (A (seedBits (List.ofFn seed)) r)) ≤ prob st (restore S.game queries []) (FalseHistory c) + ε := by
  obtain ⟨st, stage, loss⟩ := bound.2 bits A within
  exact ⟨st, stage, (CompressedTransferSupport.chance_le_of_coverage h8 seed B spans c reference verify bound.1 _).trans loss⟩

/-- Forgetting stage admission and applying coverage yields the legacy reference-verifier bound. -/
theorem admitted_transfer_implies_legacy {admitted : OpeningStage h8 B spans seed c → Prop}
    (bound : admitted_compressed_opening_transfer h8 B spans seed S reference verify c budget queries ε admitted) :
    CompressedOpeningTransfer h8 seed B spans S reference c budget queries ε := by
  intro bits A h
  obtain ⟨st, _, loss⟩ := admitted_reference_bound h8 B spans seed S reference verify c budget queries ε bound h
  exact ⟨st, loss⟩

variable (setups : (s : Fin 32 → UInt8) → CompressSetup (v1Runs h8 (List.ofFn s) B spans))
  (referenceFamily supplied : (s : Fin 32 → UInt8) → List Bool → Option (Runs (v1Runs h8 (List.ofFn s) B spans)))

/-- Hypothetical uniform-seed target. Each seed has an accepted reference submission of one to 64 steps,
its reference statements are covered, and the strategy selected at that seed supplies
the admitted stage for the same seed's ideal probability. -/
def seeded_admitted_compressed_opening_transfer
    (admitted : (s : Fin 32 → UInt8) → OpeningStage h8 B spans s c → Prop) : Prop :=
  (∀ s, ∃ raw runs, referenceFamily s raw = some runs ∧ 0 < (runs c).steps ∧ (runs c).steps ≤ 64) ∧
  (∀ s, CompressedTransferSupport.CoversStatements h8 s B spans (referenceFamily s) (supplied s) c) ∧
  ∀ (bits : ℕ → ℕ) (A : Run bits), budget.Admits bits A →
    ∃ st : (s : Fin 32 → UInt8) → Strategy (Result (v1Runs h8 (List.ofFn s) B spans)),
      (∀ s, admitted s (openingStage h8 B spans s (setups s) c queries (st s))) ∧
      (∑ s : Fin 32 → UInt8, chance (fun r => verifiedFalseHistory h8 (List.ofFn s) B spans (supplied s) c
        (A (seedBits (List.ofFn s)) r))) / (Fintype.card (Fin 32 → UInt8) : ℝ) ≤
        (∑ s : Fin 32 → UInt8, prob (st s) (restore (setups s).game queries []) (FalseHistory c)) /
          (Fintype.card (Fin 32 → UInt8) : ℝ) + ε

/-- The reference-verifier loss also satisfies the legacy uniform-seed bound. -/
theorem seeded_admitted_transfer_implies_legacy
    {admitted : (s : Fin 32 → UInt8) → OpeningStage h8 B spans s c → Prop}
    (bound : seeded_admitted_compressed_opening_transfer h8 B spans c budget queries ε setups
      referenceFamily supplied admitted) :
    SeededCompressedOpeningTransfer h8 B spans setups referenceFamily c budget queries ε := by
  constructor
  · intro s
    obtain ⟨raw, runs, ok, _⟩ := bound.1 s
    exact ⟨raw, runs, ok⟩
  intro bits A h
  obtain ⟨st, _, loss⟩ := bound.2.2 bits A h
  refine ⟨st, le_trans (div_le_div_of_nonneg_right (Finset.sum_le_sum fun s _ => ?_) (by positivity)) loss⟩
  exact CompressedTransferSupport.chance_le_of_coverage h8 s B spans c (referenceFamily s) (supplied s)
    (bound.2.1 s) _

open Finset Protocols

open Classical AdaptiveFoldGame in
/-- A budgeted submission to the reference verifier inherits the compressed-history bound
when transfer produces a strategy whose split stage satisfies the same closure predicate. -/
theorem compressed_history_of_admitted_transfer (seed : Fin 32 → UInt8) (B : Fin k → Block Params.v1Modulus 4)
    (spans : Fin k → List Exec.Span) (hB : ∀ i, V1LaneFits h8 (B i) (spans i))
    (S : CompressSetup (v1Runs h8 (List.ofFn seed) B spans)) (prem : S.Premises (1 / 2 ^ 120)) (c : Fin k)
    (reference verify : List Bool → Option (Runs (v1Runs h8 (List.ofFn seed) B spans)))
    {Admitted : NifsAdversary (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).types → Prop}
    {StageAdmitted : OpeningStage h8 B spans seed c → Prop}
    {Efficient : (A : NifsAdversary (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).types) → NifsExtractor A → Prop}
    {ε loss : ℝ}
    (hA : Assumption1 (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).scheme
      (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) Admitted Efficient ε)
    (hcl : Closed (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).scheme
      (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) Admitted StageAdmitted Efficient)
    (budget : MachineProfile) (Q : ℕ)
    (transfer : admitted_compressed_opening_transfer h8 B spans seed S reference verify c budget Q loss StageAdmitted)
    {bits : ℕ → ℕ} {A : Run bits} (within : budget.Admits bits A) :
    ∃ st, ∃ ch : Chain (v1LaneIVC h8 (List.ofFn seed) (B c) (spans c)).scheme
        (v1LaneRelations h8 (List.ofFn seed) (B c) (spans c)) (openingStage h8 B spans seed S c Q st) 63,
      ch.Efficient Efficient ∧
        chance (fun r => verifiedFalseHistory h8 (List.ofFn seed) B spans reference c (A (seedBits (List.ofFn seed)) r)) ≤
          63 * ε + Q * (1 / 2 ^ 120) + loss +
            ((univ.filter fun d : ch.last.Tape =>
              (∃ a b, ch.last.pending d = Pending.done (Extraction.collision a b)) ∨
                ∃ b, ch.last.pending d = Pending.done (Extraction.broken b)).card : ℝ) /
              Fintype.card ch.last.Tape := by
  obtain ⟨st, stage, bound⟩ := admitted_reference_bound h8 B spans seed S reference verify c budget Q loss transfer within
  exact ⟨st, v1Lane_knowledgeSound_compressed_real h8 (List.ofFn seed) B spans hB S prem c hA hcl st Q stage _ loss bound⟩

end ProtogaLattice.Exec.IVC.Lane.AdmittedTransfer
