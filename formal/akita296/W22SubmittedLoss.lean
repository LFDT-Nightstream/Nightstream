import W22EmbeddedLoss
import W22MaskedCompiler

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1400000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic.Authorized.Submitted

open Exec Ledger
open W22
open W22.BodyCodec (reader)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

variable (d : Setup)
local notation "R" => registry d
local notation "bytes" => W22.BodyCodec.width

abbrev Experiments (Tape B A : Type) :=
  ∀ a, Supply → Tape → Short.Experiment ((R).direct a) B A

abbrev Mask (B : Type) := ∀ a, Short.Key ((R).direct a) → Short.TypedReply × B → B

abbrev Output (A : Type) := ∀ a, Supply → A → W22.Public.Proof ((R).direct a) bytes

abbrev Bad (A : Type) := Seed → Supply → A → Prop

abbrev Coins (Tape B : Type) (a : Seed) := Tape × Short.Hash × (Short.Point ((R).direct a) → B)

variable {Tape B A : Type} (p : Experiments d Tape B A) (φ : Mask d B)
  (output : Output d A) (bad : Bad A)

def Bounded : Prop := ∀ a s z, (p a s z).Bound (2 ^ 20 + 507) (2 ^ 20 + 2)

def Fibres : Prop :=
  ∀ a key value, Nat.card {x // φ a key x = value} = Fintype.card Short.TypedReply

def simulated (a : Seed) (s : Supply) (z : Tape) (hash : Short.Hash)
    (table : W22.Public.Oracle ((R).direct a) bytes) (aux : Short.Point ((R).direct a) → B) :=
  NightstreamFPrime.Spec.Compression.Akita.Replay.Simulate.oracle Short.resolve
    (fun x => φ a x.base) table aux hash (p a s z) []

def Hit : Prop :=
  ∀ a s z hash table aux,
    let fs := simulated d p φ a s z hash table aux
    let result := (p a s z).eval fs hash
    Short.Clean (p a s z) fs hash → bad a s result →
      W22.Public.verify ((R).direct a) ((R).shape a) (R).tx reader s (output a s result) table ∧
        ¬∃ w, Realizes R schedule (directOutput R a (output a s result).output) w

def compile : Embedded.Producers d (Coins d Tape B) :=
  fun a s t => Short.compile (φ a) t.2.2 t.2.1 (p a s t.1) (output a s)

def score : Embedded.Score d (Coins d Tape B) :=
  fun a s t table =>
    let fs := simulated d p φ a s t.1 t.2.1 table t.2.2
    Short.Clean (p a s t.1) fs t.2.1 ∧ bad a s ((p a s t.1).eval fs t.2.1)

theorem compiled_hit (hit : Hit d p φ output bad) :
    Embedded.Hit d (compile d p φ output) (score d p φ bad) := by
  intro a s t table h
  unfold compile
  rw [Short.compile_run]
  exact hit a s t.1 t.2.1 table t.2.2 h.1 h.2

theorem compile_bound (bounded : Bounded d p) (a : Seed) (s : Supply) (t : Coins d Tape B a) :
    (compile d p φ output a s t).QueryBound (2 ^ 20 + 507) :=
  Short.compile_bound (φ a) t.2.2 t.2.1 (p a s t.1) (output a s) (bounded a s t.1)

variable [Fintype Tape] [Nonempty Tape] [Fintype B] [Nonempty B]

def mean : ℝ :=
  𝔼 a : Seed, 𝔼 s : Supply, 𝔼 z : Tape, 𝔼 hash : Short.Hash, 𝔼 fs : Short.Point ((R).direct a) → B,
    if bad a s ((p a s z).eval fs hash) then (1 : ℝ) else 0

theorem simulation (bounded : Bounded d p) (fibres : Fibres d φ) :
    mean d p bad ≤ 1 / 2 ^ 200 + Embedded.mean d (score d p φ bad) := by
  unfold mean Embedded.mean
  have inner (a : Seed) (s : Supply) :
      (𝔼 z : Tape, 𝔼 hash : Short.Hash, 𝔼 fs : Short.Point ((R).direct a) → B,
        if bad a s ((p a s z).eval fs hash) then (1 : ℝ) else 0) ≤
      1 / 2 ^ 200 + 𝔼 t : Coins d Tape B a, 𝔼 table,
        if score d p φ bad a s t table then (1 : ℝ) else 0 := by
    refine (Finset.expect_le_expect (s := Finset.univ) fun z _ =>
      Short.simulation_key (φ a) (fibres a) (p a s z) (bounded a s z) (fun _ => bad a s)).trans ?_
    rw [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty]
    refine add_le_add le_rfl ?_
    rw [← Finset.univ_product_univ, Finset.expect_product]
    refine Finset.expect_le_expect fun z _ => ?_
    rw [← Finset.univ_product_univ, Finset.expect_product]
    refine Finset.expect_le_expect fun hash _ => ?_
    rw [Finset.expect_comm]
    refine Finset.expect_le_expect fun aux _ => Finset.expect_le_expect fun table _ => ?_
    exact le_of_eq (ite_congr rfl (fun _ => rfl) (fun _ => rfl))
  refine (Finset.expect_le_expect (s := Finset.univ) fun a _ =>
    Finset.expect_le_expect (s := Finset.univ) fun s _ => inner a s).trans ?_
  simp only [Finset.expect_add_distrib, Finset.expect_const Finset.univ_nonempty, le_refl]

def family : Family R bytes (∀ a, Coins d Tape B a) :=
  Embedded.compile d (compile d p φ output)

theorem loss (bounded : Bounded d p) (fibres : Fibres d φ) (hit : Hit d p φ output bad) :
    mean d p bad ≤ 1 / 2 ^ 200 + chance R (Ledger.forgery R schedule reader (family d p φ output)) :=
  (simulation d p φ bad bounded fibres).trans
    (add_le_add le_rfl (Embedded.loss d _ _ (compiled_hit d p φ output bad hit)))

theorem numerical :
    (1 : ℝ) / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 < 1 / 2 ^ 10 := by
  norm_num

theorem ledger_ten (bounded : Bounded d p) (fibres : Fibres d φ) (hit : Hit d p φ output bad)
    (pad : Padding R bytes)
    (akita : directAdvantage R reader (family d p φ output) pad ≤ 1 / 2 ^ 12)
    (hash : chance R (directCollision R reader (family d p φ output) pad) ≤ 1 / 2 ^ 13) :
    mean d p bad ≤ 1 / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 ∧
    (1 : ℝ) / 2 ^ 200 + 1 / 2 ^ 35 + 1 / 2 ^ 12 + 1 / 2 ^ 13 < 1 / 2 ^ 10 ∧
    Ledger.Work R reader (family d p φ output) pad none := by
  obtain ⟨failure, bound, _, work⟩ := Embedded.ledger_ten d _ _ (compiled_hit d p φ output bad hit)
    pad (compile_bound d p φ output bounded) akita hash
  refine ⟨?_, numerical, work⟩
  rw [add_assoc, add_assoc, ← add_assoc (1 / 2 ^ 35 : ℝ)]
  exact (simulation d p φ bad bounded fibres).trans (add_le_add le_rfl (failure.trans bound))

end
end ProtogaLattice.Akita.Automatic.Authorized.Submitted

#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.compiled_hit
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.compile_bound
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.simulation
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.loss
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.numerical
#audit_axioms ProtogaLattice.Akita.Automatic.Authorized.Submitted.ledger_ten
