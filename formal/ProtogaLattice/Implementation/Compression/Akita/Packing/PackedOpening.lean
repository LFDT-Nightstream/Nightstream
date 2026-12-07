import ProtogaLattice.Implementation.Compression.Akita.Root.Verifier
import ProtogaLattice.Implementation.Compression.Akita.Packing.PackingShapes

/-!
# From Akita's packed root relation to the three kind-15 table evaluations

The physical partials belong to the relation witness. The 32-word opening payload is
its shared compressed image (`akita-verifier/src/fold/root.rs`, d50f700).
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaPackedOpening

open CompressedArgument CompressedTranscript CompressedVerifiedFile AkitaOpeningStatement
open AkitaRootVerifier AkitaCoefficientPacking Compression.Lib

attribute [local instance] Circuit.fact_nonSquare_v1

abbrev Words := Fin 3 → ℕ → CompressedPrefix.Field

def axes (r : Root) (i : Fin 3) : Axes :=
  ((AkitaPackingShapes.shapes r.profiles.1 r.profiles.2) i).prepare (r.statement.requests i).point

def Partials (r : Root) (words : Words) (table : Fin 3 → ℕ → E) : Prop :=
  ∀ i, (axes r i).Binds (words i) (table i)

def Equation (r : Root) (weights : Fin 3 → E) (words : Words) : Prop :=
  batch weights (fun i => (r.statement.requests i).value) =
    batch weights (fun i => (axes r i).scalar (words i))

def Outside (r : Root) (weights : Fin 3 → E) (table : Fin 3 → ℕ → E) : Prop :=
  let diff := fun i => (r.statement.requests i).value - mle (r.statement.requests i).point (table i)
  ∀ i, diff i ≠ 0 → weights i ≠ cancelling weights diff i

theorem evaluations (remaining : RemainingVerifier) (key : Key) (row : ℕ × ℕ) (session : Bytes)
    (req : Fin 3 → OpeningRequest) (proof : Bytes) (ok : verify remaining key row session req proof = true)
    (table : Fin 3 → ℕ → E) (weights : Root → Fin 3 → E)
    (extract : ∀ r : Root, read row req proof = some r → remaining key row session r = true →
      ∃ words, Partials r words table ∧ Equation r (weights r) words ∧ Outside r (weights r) table) :
    ∀ i, (req i).value = mle (req i).point (table i) := by
  obtain ⟨_,r,profiles,same,encoded,pass⟩ := (verify_iff ..).mp ok
  obtain ⟨words,partials,eq,outside⟩ := extract r ((read_iff ..).mpr ⟨profiles,same,encoded⟩) pass
  rw [same]
  exact openings_of_packing r.statement.requests (AkitaPackingShapes.shapes r.profiles.1 r.profiles.2) table words
    (weights r) (fun i => (AkitaPackingShapes.point_length row _ _ profiles r.statement i).le) partials eq outside

open Circuit Compression.Verifier Compression.Algebra

open CompressedArgument CompressedVerifiedFile CompressedTranscript

variable {e k : ℕ} (st : Fin k → CompressedPrefix.Statement) (h8 : 4+4<2^e) (seed : List UInt8)
  (B : Fin k → Block Params.v1Modulus 4) (spans : Fin k → List Span) (S : CompressSetup (v1Runs h8 seed B spans))
  (four : S.lookups = 4)
  (span : (S.layout (CompressedPrefix.Statement.steps ∘ st)).spanVars = tableSpan (List.ofFn (CompressedPrefix.Statement.steps ∘ st)))
  (two : (S.vf (CompressedPrefix.Statement.steps ∘ st)).columnVars = 2)
  (key : Key)

theorem file_witnesses (remaining : AkitaRootVerifier.RemainingVerifier) (bs : Bytes) (f : File st)
    (ok : CompressedVerifiedFile.checked st h8 seed B spans S four span key (AkitaRootVerifier.verify remaining) bs = some f)
    (wf : WellFormed (S.argParams (CompressedPrefix.Statement.steps ∘ st))) (small : ∀ i, 2 ^ ((S.layout (CompressedPrefix.Statement.steps ∘ st)).witness i).vars < Params.v1Modulus)
    (fits : ∀ i, ((S.layout (CompressedPrefix.Statement.steps ∘ st)).witness i).vars - 6 ≤ (S.layout (CompressedPrefix.Statement.steps ∘ st)).keyBlockVars)
    (W V : Table)
    (weights : AkitaRootVerifier.Root → Fin 3 → E)
    (packed : ∀ r, AkitaRootVerifier.read f.row (f.requests st h8 seed B spans S four span key) f.arg.opening.2.val = some r →
      remaining key f.row f.draws.sessionBytes r = true →
      let table := openingTable (P := S.argParams (CompressedPrefix.Statement.steps ∘ st)) W V
      ∃ words, AkitaPackedOpening.Partials r words table ∧ AkitaPackedOpening.Equation r (weights r) words ∧
        AkitaPackedOpening.Outside r (weights r) table)
    (outside : CompressedArgument.Outside h8 seed B spans S (f.runs st h8 seed B spans) f.arg (f.path st h8 seed B spans S four span) two W V) :
    S.Clear ⟨f.runs st h8 seed B spans,(f.path st h8 seed B spans S four span).freshOutput h8 seed B spans S (f.runs st h8 seed B spans) f.arg,
      (f.path st h8 seed B spans S four span).statement h8 seed B spans S (f.runs st h8 seed B spans) f.arg,W⟩ :=
  CompressedVerifiedFile.witnesses st h8 seed B spans S four span two key (AkitaRootVerifier.verify remaining) bs f
    ok wf small fits W V (fun pass => evaluations remaining key f.row f.draws.sessionBytes _ _ pass _ weights packed) outside

end ProtogaLattice.Exec.IVC.Lane.AkitaPackedOpening
