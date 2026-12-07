import ProtogaLattice.Spec.Security.Oracle.Keys.IdealKeyOracle
import VCVio.OracleComp.QueryTracking.RandomOracle.EagerTable
import VCVio.OracleComp.QueryTracking.RunLog

/-!
# DR-011 key access in VCVio

VCVio's `LatticeCrypto/MLDSA/SecurityExpandARO.lean` uses a shared oracle for public-seed
expansion. Here an entry query uses PGL's DR-011 address and rejection sampler.
-/

namespace ProtogaLattice.Exec.IdealDR011.KeyOracleGame

open scoped ENNReal
open OracleSpec OracleComp

abbrev Entries := Entry →ₒ Coefficients
abbrev Words := OracleInput →ₒ Stream

def expand (seed : SetupSeed) : QueryImpl Entries (OracleComp Words) :=
  ⟨fun e => do
    let stream ← liftM (Words.query (oracleInput seed e))
    pure (readCoefficients stream)⟩

def run {α : Type} (key : KeyCoefficients) (game : OracleComp Entries α) : α :=
  evalWithAnswerFn ⟨key⟩ game

theorem shared {α : Type} (seed : SetupSeed) (table : OracleInput → Stream)
    (game : OracleComp Entries α) :
    evalWithAnswerFn ⟨table⟩ (simulateQ (expand seed) game) =
      run (sample (table ∘ oracleInput seed)) game := by
  rw [evalWithAnswerFn_simulateQ]
  rfl

theorem queries {α : Type} (seed : SetupSeed) (table : OracleInput → Stream)
    (game : OracleComp Entries α) :
    runLog ⟨table⟩ (simulateQ (expand seed) game) =
      (runLog ⟨sample (table ∘ oracleInput seed)⟩ game).map
        (fun q => ⟨oracleInput seed q.1, table (oracleInput seed q.1)⟩) := by
  rw [runLog_simulateQ]
  change (runLog ⟨sample (table ∘ oracleInput seed)⟩ game).flatMap _ = _
  have entry (e : Entry) : runLog ⟨table⟩ (expand seed e) =
      [⟨oracleInput seed e, table (oracleInput seed e)⟩] := by
    change runLog _ (liftM (Words.query _) >>= _) = _
    rw [runLog_query_bind,runLog_pure]
  simp only [entry,List.map_eq_flatMap]

theorem deployed {α : Type} (seed : SetupSeed) (game : OracleComp Entries α) :
    evalWithAnswerFn ⟨shakeWords⟩ (simulateQ (expand seed) game) =
      run (fun e t => (deriveKey Params.v1Modulus 64 17 (2^19) (List.ofFn seed) e.1 e.2).coeff t) game := by
  rw [shared]
  exact congrArg (fun key => run key game) (funext fun e => funext fun t => shake_sample_key seed e t)

noncomputable def probability {A : Type} [Fintype A] [Nonempty A] (event : A → Prop) : ℝ :=
  letI := SampleableType.ofFintype A
  (Pr{let a ← uniformSample A}[event a]).toReal

theorem probability_eq {A : Type} [Fintype A] [Nonempty A] (event : A → Prop) :
    probability event = (eventMass event : ℝ) := by
  classical
  unfold probability
  let _ := SampleableType.ofFintype A
  rw [SampleableType.prEvent_uniformSample, ENNReal.toReal_div]
  simp [eventMass, uniformMass]

attribute [local irreducible] sample oracleInput eventMass probability

@[irreducible] noncomputable def paddingLoss : ℝ := ((1 / (2^1132 : ℚ) : ℚ) : ℝ)

theorem ideal {α : Type} (seed : SetupSeed) (game : OracleComp Entries α) (wins : α → Prop) :
    |probability (fun table : OracleInput → Stream =>
      wins (evalWithAnswerFn ⟨table⟩ (simulateQ (expand seed) game))) -
      probability (fun key : KeyCoefficients => wins (run key game))| < paddingLoss := by
  unfold paddingLoss
  let event := fun key => wins (run key game)
  simp only [shared,probability_eq]
  simpa only [Rat.cast_abs,Rat.cast_sub] using
    (Rat.cast_lt (K := ℝ)).mpr (oracle_sampler_error seed event)

noncomputable def lazyProbability {D R α : Type} [DecidableEq D] [Fintype R] [Nonempty R]
    (game : OracleComp (D →ₒ R) α) (wins : α → Prop) : ℝ :=
  letI := SampleableType.ofFintype R
  (Pr{let out ← (simulateQ randomOracle game).run' ∅}[wins out]).toReal

theorem lazy_probability_eq {D R α : Type} [Fintype D] [DecidableEq D] [Fintype R] [Nonempty R]
    (game : OracleComp (D →ₒ R) α) (wins : α → Prop) :
    lazyProbability game wins =
      probability (fun table : D → R => wins (evalWithAnswerFn ⟨table⟩ game)) := by
  classical
  let _ := SampleableType.ofFintype R
  let _ := SampleableType.ofFintype (D → R)
  let _ : MeasurableSpace α := ⊤
  unfold lazyProbability probability
  rw [prEvent_eq_evalDist_of_discrete,
    evalDist_simulateQ_randomOracle_run'_empty_eq_uniformTable, ← prEvent_eq_evalDist_of_discrete]
  simp only [bind_pure_comp,prEvent_map]
  rfl

theorem lazy_ideal {α : Type} (seed : SetupSeed) (game : OracleComp Entries α) (wins : α → Prop) :
    |lazyProbability (simulateQ (expand seed) game) wins - lazyProbability game wins| <
      paddingLoss := by
  rw [lazy_probability_eq,lazy_probability_eq]
  exact ideal seed game wins

end ProtogaLattice.Exec.IdealDR011.KeyOracleGame
