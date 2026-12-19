import K30RomSealBase
import K30RomAjtaiReader
import K30RomAjtaiAverage
import K30RomFillMean
import K30RomPreserve
import K30RomGuard

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic
open Math

noncomputable section

variable (b : Setup) (a : Seed)

abbrev Headers := ∀ c, Header (b.programs.app c) (List.ofFn a)
abbrev Submission := Serialized.Submission × Headers b a × Ajtai.Certificate
abbrev Oracle := Ajtai.Oracle Ajtai.Body
abbrev Random := Ajtai.Random Ajtai.Body

def matrix := Fresh.key (b.programs.app 0) (List.ofFn a)

theorem same_matrix (c : Fin 4) :
    matrix b a = Fresh.key (b.programs.app c) (List.ofFn a) := by
  unfold matrix Fresh.key LaneIVC.key
  exact congrArg (fun seed => Matrix.map (deriveKey Params.v1Modulus 64 17 (2^19) seed) RqC.toRq)
    (show ((b.programs.app 0).lane (List.ofFn a)).dk.seed =
      ((b.programs.app c).lane (List.ofFn a)).dk.seed by
        change List.ofFn a = List.ofFn a
        rfl)

noncomputable def targets (x : Headers b a) : Ajtai.Targets :=
  fun c => Origin.shift (matrix b a) (image (b.programs.app c) (List.ofFn a) (x c)) (x c).edge

noncomputable def get (o : Submission b a) : Ajtai.Proof Ajtai.Body :=
  Ajtai.present (targets b a o.2.1) o.2.2

variable (strict : Bool) (s : Supply) (h : Oracle)

def accepts (o : Submission b a) (v : Serialized.Parsed) : Prop :=
  Ajtai.checked (Origin.key (matrix b a)) Ajtai.reader s h (get b a o) ∧
    ∀ c, let x := o.2.1 c
         let U := ((Filter.state b a v).names c).running
         let app := b.programs.app c
         negaInfNorm x.edge ≤ 1 ∧ U.r 0 = value app (List.ofFn a) x ∧
           (strict = true → minor app (List.ofFn a) U (image app (List.ofFn a) x))

def submit (o : Submission b a) : Serialized.Submission :=
  Filter.select b (accepts b a strict s h o) o.1

def verifier (o : Submission b a) (test : Serialized.Test) (fs : Serialized.Oracle b a)
    (hash : Compact.Hash) : Prop :=
  Serialized.observed b (fun i u v => test i u v ∧ accepts b a strict s h o v.packet) a s
    ((Compact.verify (Serialized.config b a s) o.1).eval fs hash)

theorem exact_check (o : Submission b a) (test : Serialized.Test) (fs : Serialized.Oracle b a)
    (hash : Compact.Hash) :
    Serialized.observed b test a s
      ((Compact.verify (Serialized.config b a s) (submit b a strict s h o)).eval fs hash) ↔
    verifier b a strict s h o test fs hash :=
  Filter.selected b a s _ _ _ _ _

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Headers
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Submission
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Oracle
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Random
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.matrix
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.same_matrix
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.targets
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.get
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.accepts
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.submit
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.verifier
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.exact_check
