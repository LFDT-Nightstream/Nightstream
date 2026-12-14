import K30TerminalGame
import K30TerminalShape

set_option autoImplicit false
set_option maxRecDepth 1024
set_option maxHeartbeats 600000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Public

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.Lane.RecursiveFold
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.Compression.Akita.Extract (Address)
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open Terminal.Shape
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra quadratic rqFinite runningFinite
local notation "E" => Fq2 Memory.fieldModulus 2

noncomputable section

abbrev Body (bytes : ℕ) := Fin bytes → UInt8

structure Format (Claims Headers Data : Type) where
  claims : Claims
  header : Headers
  data : Data

abbrev Proof (d : Deployment) (bytes : ℕ) :=
  Format (Typed.ClaimsOf d) (∀ c, Header ((d.program.lane c).lane 0))
    (∀ c : Fin 3, Fin 2049 → Readers.Message ((d.program.admitted c).row none) E × Body bytes)

variable (d : Deployment) {bytes : ℕ}

def expand (proof : Proof d bytes) : Terminal.Submission d (Body bytes) := fun c k => {
  claims := some proof.claims
  packet := fun i => {
    header := proof.header i
    opening := if c = i then (proof.data i k).1 else Readers.Message.zero _
    body := (proof.data c k).2
  }
}

theorem slot (proof : Proof d bytes) (c i : Fin 3) (k : Fin 2049) :
    let w := expand d proof c k
    w.claims = some proof.claims ∧ (w.packet i).header = proof.header i ∧
    (w.packet i).body = (proof.data c k).2 ∧
    (w.packet i).opening = if c = i then (proof.data i k).1 else Readers.Message.zero _ :=
  ⟨rfl, rfl, rfl, rfl⟩

def read (submission : Terminal.Submission d (Body bytes)) : Option (Proof d bytes) :=
  (submission 0 0).claims.map fun claims => {
    claims
    header := fun c => ((submission c 0).packet c).header
    data := fun c k => (((submission c k).packet c).opening, ((submission c k).packet c).body)
  }

theorem readback (proof : Proof d bytes) : read d (expand d proof) = some proof := by
  simp only [read, expand, ↓reduceIte, Option.map_some]

theorem expand_injective : Function.Injective (expand d (bytes := bytes)) := by
  intro x y h
  exact Option.some.inj ((readback d x).symm.trans ((congrArg (read d) h).trans (readback d y)))

abbrev Layout (width : Fin 3 → ℕ) (bytes : ℕ) :=
  (∀ c, ClaimWords (width c)) × (Fin 3 → HeaderFields) ×
    (Fin 3 → Fin 2049 → Terminal.Shape.Opening × Body bytes)

def packProof (proof : Proof d bytes) : Layout (Terminal.Shape.widths d) bytes :=
  (proof.claims, fun c => fields d c (proof.header c), fun c k =>
    (tag (single := decide (d.prior c = 0)) (by simpa [rowFor] using terminal_row d c)
      (proof.data c k).1, (proof.data c k).2))

theorem packProof_injective : Function.Injective (packProof d (bytes := bytes)) := by
  rintro ⟨a, h, x⟩ ⟨b, g, y⟩ eq
  obtain ⟨rfl, rest⟩ := Prod.mk.inj eq
  obtain ⟨headers, data⟩ := Prod.mk.inj rest
  have same : h = g := funext fun c => fields_injective d c (congrFun headers c)
  have values : x = y := by
    funext c k
    have value := congrFun (congrFun data c) k
    simp only [Prod.mk.injEq, EmbeddingLike.apply_eq_iff_eq] at value
    exact Prod.ext value.1 value.2
  rw [same, values]

theorem layout_finite (width : Fin 3 → ℕ) (bytes : ℕ) : Finite (Layout width bytes) :=
  inferInstance

theorem finite (bytes : ℕ) : Finite (Proof d bytes) :=
  Finite.of_injective (expand d) (expand_injective d)

theorem card_le (bytes : ℕ) :
    Nat.card (Proof d bytes) ≤ Nat.card (Layout (Terminal.Shape.widths d) bytes) :=
  Nat.card_le_card_of_injective (packProof d) (packProof_injective d)

theorem word_count (proof : Proof d bytes) :
    ((List.ofFn fun c => List.ofFn ((packProof d proof).2.2 c)).flatten).length = 3 * 2049 := by
  rw [List.length_flatten, List.map_ofFn]
  simp only [Function.comp_def, List.length_ofFn, List.ofFn_const, List.sum_replicate_nat]

def verify (parse : Terminal.Parsing (Body bytes)) (s : Supply) (proof : Proof d bytes)
    (oracle : Terminal.Oracle d (Body bytes)) : Prop :=
  Terminal.checkSubmission d parse s (expand d proof) oracle

abbrev Key (bytes : ℕ) := Fin 3 × Address (Terminal.Word d (Body bytes)) maxStages
abbrev Answer := Option Coord → Replay.CodeSlot E

abbrev Prover (bytes : ℕ) := OracleComp (Key d bytes) Answer (Proof d bytes)

def compile (p : Prover d bytes) : Terminal.Prover d (Body bytes) :=
  match p with
  | .done proof => .done (Terminal.stream d (expand d proof))
  | .query key next => .query key fun value => compile (next value)

abbrev Family (bytes : ℕ) (Tape : Type) := Supply → Tape → Prover d bytes

def family {Tape : Type} (p : Family d bytes Tape) : Terminal.Family d (Body bytes) Tape :=
  fun s z => compile d (p s z)

variable (parse : Terminal.Parsing (Body bytes)) (s : Supply) (p : Prover d bytes)
  (oracle : Key d bytes → Answer) (t : Terminal.Coins d (Body bytes))

theorem compile_run :
    (compile d p).run oracle = Terminal.stream d (expand d (p.run oracle)) := by
  induction p with
  | done => rfl
  | query key next ih => exact ih (oracle key)

theorem compile_queries : (compile d p).queries oracle = p.queries oracle := by
  induction p with
  | done => rfl
  | query key next ih => exact congrArg (key :: ·) (ih (oracle key))

theorem compile_bound {q : ℕ} (h : p.QueryBound q) : (compile d p).QueryBound q := by
  induction h with
  | done => exact .done _ _
  | query _ _ _ _ ih => exact .query _ _ _ ih

theorem capture_compile :
    Terminal.capture d (Terminal.original d (compile d p) t) = expand d (p.run (Bundle.table t)) := by
  rw [Terminal.original, compile_run, Terminal.roundtrip]

theorem accepted_iff :
    Terminal.Accepted d parse s (compile d p) t ↔
      verify d parse s (p.run (Bundle.table t)) (Terminal.publicOracle d t) := by
  rw [Terminal.accepted_iff, capture_compile]
  rfl

end
end ProtogaLattice.Akita.K30.Public

#audit_axioms ProtogaLattice.Akita.K30.Public.slot
#audit_axioms ProtogaLattice.Akita.K30.Public.readback
#audit_axioms ProtogaLattice.Akita.K30.Public.expand_injective
#audit_axioms ProtogaLattice.Akita.K30.Public.packProof_injective
#audit_axioms ProtogaLattice.Akita.K30.Public.layout_finite
#audit_axioms ProtogaLattice.Akita.K30.Public.finite
#audit_axioms ProtogaLattice.Akita.K30.Public.card_le
#audit_axioms ProtogaLattice.Akita.K30.Public.word_count
#audit_axioms ProtogaLattice.Akita.K30.Public.compile_run
#audit_axioms ProtogaLattice.Akita.K30.Public.compile_queries
#audit_axioms ProtogaLattice.Akita.K30.Public.compile_bound
#audit_axioms ProtogaLattice.Akita.K30.Public.capture_compile
#audit_axioms ProtogaLattice.Akita.K30.Public.accepted_iff
