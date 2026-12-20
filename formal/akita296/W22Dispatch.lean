import W22EndToEnd
import K30JointEndToEnd
import K30JointSkipped
import K30RunCounts

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.Automatic

open Exec
open K30 (queries retries)
open K30.Joint (Deployment)
open NightstreamFPrime.Spec.Compression.Akita.Extract (Reader Address)
open NightstreamFPrime.Spec.Compression.Akita
open NightstreamFPrime.Spec.RandomOracle (OracleComp)
open scoped BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1 K30.fieldAlgebra K30.quadratic
attribute [local instance low] Classical.propDecidable

noncomputable section

open Exec.IVC.Lane.JointHistory (RunSpec)
open Fresh24.Transaction (Create)

abbrev Seed := K30.Seeded.Seed
abbrev Supply := K30.Supply
abbrev Body := W22.Public.Body

structure Registry where
  tx : Create
  cols : ℕ
  run : Fin 3 → RunSpec cols
  direct : Seed → W22.Early.Registered
  shape : ∀ r, W22.Early.Shape (W22.Early.describe (direct r))
  seed : ∀ r, (direct r).batch.seed = List.ofFn r
  programs : ∀ r c,
    (⟨(direct r).e, W22.Application.run (direct r) (W22.Public.lane (direct r) (shape r) c)⟩ :
      Σ e, RunSpec e) = ⟨cols, run c⟩

variable (R : Registry) (r : Seed)

def deploy (v : Folded) : Deployment where
  seed := List.ofFn r
  tx := R.tx
  cols := R.cols
  run := R.run
  prior c := (v.val c).val
  depth c := (v.val c).isLt

theorem folded (v : Folded) : ∃ c, 0 < (deploy R r v).prior c := v.property

theorem row (v : Folded) : (deploy R r v).row = .v29w28 :=
  (deploy R r v).folded_row (folded R r v)

theorem lengths (v : Folded) : (deploy R r v).steps = steps (some v) := rfl

variable (bytes : ℕ)

structure Domain where
  key : Type
  reply : Type
  proof : Type
  coins : Type
  read : coins → key → reply
  size : Fintype coins
  existsCoin : Nonempty coins

def domain : Tag → Domain
  | none =>
    ⟨Address (W22.Public.Wire (R.direct r) bytes) 507, W22.Public.Response,
     W22.Public.Proof (R.direct r) bytes, W22.Public.Coins (R.direct r) bytes,
     Prod.fst, inferInstance, inferInstance⟩
  | some v =>
    ⟨K30.Joint.Key (deploy R r v) (Body bytes), K30.Packet.Word (Fq2 Memory.fieldModulus 2),
     K30.Joint.Public.Proof (deploy R r v) bytes, K30.Joint.Coins (deploy R r v) (Body bytes),
     Prod.fst, inferInstance, inferInstance⟩

abbrev Key (i : Tag) := (domain R r bytes i).key
abbrev Reply (i : Tag) := (domain R r bytes i).reply
abbrev Proof (i : Tag) := (domain R r bytes i).proof
abbrev Coins (i : Tag) := (domain R r bytes i).coins
abbrev read (i : Tag) : Coins R r bytes i → Key R r bytes i → Reply R r bytes i :=
  (domain R r bytes i).read

instance coinSize (i : Tag) : Fintype (Coins R r bytes i) := (domain R r bytes i).size
instance coinExists (i : Tag) : Nonempty (Coins R r bytes i) := (domain R r bytes i).existsCoin

abbrev Answer := Σ i, Proof R r bytes i
abbrev Bank := Choice.Bank (Coins R r bytes)
abbrev Tables := Choice.Tables (Key R r bytes) (Reply R r bytes)
abbrev Prover := Choice.Producer (Key R r bytes) (Reply R r bytes) (Answer R r bytes)
abbrev Arm (i : Tag) := OracleComp (Key R r bytes i) (Reply R r bytes i) (Proof R r bytes i)

abbrev Family (Tape : Type) := ∀ a, Supply → Tape → Prover R a bytes
abbrev Padding := ∀ a i, Proof R a bytes i
abbrev Event (Tape : Type) := ∀ a, Supply → Tape → Bank R a bytes → Prop

end
end ProtogaLattice.Akita.Automatic

#audit_axioms ProtogaLattice.Akita.Automatic.folded
#audit_axioms ProtogaLattice.Akita.Automatic.row
#audit_axioms ProtogaLattice.Akita.Automatic.lengths
