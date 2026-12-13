import W24CreateLoss
import W24OracleExtension

set_option autoImplicit false
set_option maxRecDepth 8192

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive

open Factored.Small.Ideal (extended)
open Starstream (Program reporter solver solver_cost)
open Starstream.AtSetup (kernelSuccess matrix_eq_kernel)
open W24 (Steps)
attribute [local instance] Exec.Circuit.fact_nonSquare_v1

private theorem reserve_result {X : Type} (f : Unit → Steps X) (fee : ℕ) :
    (Steps.reserve f fee).result = (f ()).result :=
  (Steps.reserve_within fee (f := f) (p := (f ()).cost) ⟨rfl, le_rfl⟩).1

private theorem lookup_prices {K V A X : Type} [DecidableEq K] {n : ℕ}
    (sample : A → Option V) (a b : ℕ) (q : NightstreamFPrime.Spec.RandomOracle.OracleComp K V X)
    (cache : K → Option V) (tape : Fin n → A) :
    (W24.Raw.lookup sample a q cache n tape).result =
      (W24.Raw.lookup sample b q cache n tape).result := by
  induction q generalizing cache n with
  | done => rfl
  | query key next ih =>
    cases n <;> rw [W24.Raw.lookup, W24.Raw.lookup, reserve_result, reserve_result]
    · split
      · exact ih _ _ _
      · rfl
    · split
      · exact ih _ _ _
      · split
        · rfl
        · exact ih _ _ _

section

variable {Id A Seed : Type} [Starstream.SystemRows A]
  (registry : Id → A) (program : Program Id Seed)
  (s : W24.SetupVector) (stream stream' : W24.Lazy.StreamFees)

private theorem observed_prices (q : ℕ) (coins : W24.Raw.Coins Seed) :
    W24.Priced.observed q stream (Starstream.experiment registry) program s coins =
      W24.Priced.observed q stream' (Starstream.experiment registry) program s coins := by
  unfold W24.Priced.observed
  classical
  exact congrArg Option.join (lookup_prices _ stream.request stream'.request _ _ _)

private theorem finder_prices (q : ℕ) :
    W24.Priced.finder q stream (Starstream.experiment registry) program =
      W24.Priced.finder q stream' (Starstream.experiment registry) program := by
  funext t coins
  rw [W24.Priced.finder_eq, W24.Priced.finder_eq, observed_prices registry program t stream stream' q]

theorem reporter_prices [Starstream.Execution A] :
    (fun coins => ((reporter registry program (extended stream) s coins).runFor
        (extended stream).time).join) =
      (fun coins => ((reporter registry program (extended stream') s coins).runFor
        (extended stream').time).join) := by
  funext coins
  have result := fun p => W24.Priced.action_within
    (Output := fun _ => Starstream.Packet registry) (extended p).queries p
    (Starstream.experiment registry) program (fun t _ => Starstream.project registry t)
    s coins
  unfold reporter Starstream.Budget.time
  dsimp only [extended] at result ⊢
  rw [Steps.runFor_eq, Steps.runFor_eq, ite_eq_left (result stream).2,
    ite_eq_left (result stream').2, (result stream).1, (result stream').1,
    observed_prices registry program s stream stream']

variable [Fintype Seed]

theorem kernel_prices (fees fees' : W24.SolverFees) (i : W24.Index) :
    kernelSuccess registry program (extended stream) fees s i =
      kernelSuccess registry program (extended stream') fees' s i := by
  rw [← matrix_eq_kernel, ← matrix_eq_kernel]
  refine Finset.expect_congr rfl fun coins _ => if_congr ?_ rfl rfl
  rw [and_iff_right (solver_cost _ _ _ _ _ _ _), and_iff_right (solver_cost _ _ _ _ _ _ _)]
  unfold solver
  rw [(W24.strictSolver_within _ _ _ _ _ _).1, (W24.strictSolver_within _ _ _ _ _ _).1]
  have h := finder_prices registry program stream stream' (extended stream).queries
  unfold W24.Priced.finder at h
  unfold Starstream.Budget.time
  dsimp only [extended] at h ⊢
  rw [h]

end

variable {l : Ledger} {Seed : Type} (r : Registration l) (program : Program (Entry l) Seed)
  (s : W24.SetupVector) (stream stream' : W24.Lazy.StreamFees)

variable [Fintype Seed]

theorem kernelSuccess_prices (fees fees' : W24.SolverFees) (i : W24.Index) :
    kernelSuccess r.protocol.registry program (extended stream) fees s i =
      kernelSuccess r.protocol.registry program (extended stream') fees' s i :=
  kernel_prices r.protocol.registry program s stream stream' fees fees' i

variable (post post' : Fees)

theorem pairSuccess_prices (measured : r.toPrograms.Measured) :
    pairSuccess r post program (extended stream) s =
      pairSuccess r post' program (extended stream') s := by
  unfold pairSuccess
  rw [stopped_pair _ _ _ _ _ measured, stopped_pair _ _ _ _ _ measured]
  have equal : recover r program (extended stream) s = recover r program (extended stream') s :=
    reporter_prices r.protocol.registry program s stream stream'
  unfold collision
  rw [equal]

theorem segmentSuccess_prices :
    segmentSuccess r post program (extended stream) s =
      segmentSuccess r post' program (extended stream') s := by
  unfold segmentSuccess
  rw [stopped_segments, stopped_segments]
  have equal : recover r program (extended stream) s = recover r program (extended stream') s :=
    reporter_prices r.protocol.registry program s stream stream'
  unfold segments
  rw [equal]

end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.kernelSuccess_prices
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.pairSuccess_prices
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Primitive.segmentSuccess_prices
