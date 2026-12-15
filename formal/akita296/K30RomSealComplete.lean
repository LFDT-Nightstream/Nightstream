import K30RomSealHonest

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 800000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Exec.IVC.AdaptiveFoldGame Protocols.IVC Math Relations
open scoped Matrix BigOperators
attribute [local instance] Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable
open Live
attribute [local instance] fieldAlgebra K30.quadratic

noncomputable section

theorem field_check (a : Application) (key : List UInt8) (u v : Gate.Advice a key)
    (spans : a.block.FitsSpans a.spans) (valid : (a.lane key).valid 0 u)
    (next : (a.lane key).valid (Start.ps a key u).zi v)
    (U : (a.lane key).types.Running)
    (eq : U = ((a.lane key).fold (Start.second a key u v)).2.acc) :
    let x := header a key u v
    negaInfNorm x.edge ≤ 1 ∧ U.r 0 = value a key x := by
  subst U
  have ok := honest a key u v spans valid next
  exact ⟨ok.2.2.1, ok.2.2.2.1⟩

variable (b : Setup) (i : Seed)
local notation "seed" => List.ofFn i
local notation "app" => b.programs.app

structure Inputs where
  first : ∀ c, Gate.Advice (app c) seed
  second : ∀ c, Gate.Advice (app c) seed
  spans : ∀ c, (app c).block.FitsSpans (app c).spans
  valid : ∀ c, ((app c).lane seed).valid 0 (first c)
  next : ∀ c, ((app c).lane seed).valid (Start.ps (app c) seed (first c)).zi (second c)

variable (w : Inputs b i)

def headers : Headers b i :=
  fun c => header (app c) seed (w.first c) (w.second c)

def vectors : Fin 4 → Unmix.Vector :=
  fun c => secondVector (app c) seed (w.first c) (w.second c)

def matchesRun (v : Serialized.Parsed) : Prop :=
  ∀ c, ((Filter.state b i v).names c).running =
    (((app c).lane seed).fold (Start.second (app c) seed (w.first c) (w.second c))).2.acc

theorem solves_batch (c : Fin 4) :
    Fresh.solves (Origin.key (matrix b i)) (targets b i (headers b i w) c) (vectors b i w c) := by
  unfold targets
  rw [same_matrix b i c]
  exact (honest _ _ _ _ (w.spans c) (w.valid c) (w.next c)).2.1

variable (s : Supply) (h : Oracle) (packet : Serialized.Submission) (cert : Ajtai.Certificate)
local notation "o" => (packet, headers b i w, cert)

attribute [local irreducible] Ajtai.checked Filter.state Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes

theorem fields (v : Serialized.Parsed) (run : matchesRun b i w v) (c : Fin 4) :
    let x := headers b i w c
    let U := ((Filter.state b i v).names c).running
    negaInfNorm x.edge ≤ 1 ∧ U.r 0 = value (app c) seed x := by
  exact field_check (app c) seed (w.first c) (w.second c) (w.spans c) (w.valid c)
    (w.next c) _ (run c)

theorem honest_accepts_iff (v : Serialized.Parsed) (run : matchesRun b i w v) :
    accepts b i false s h o v ↔
      Ajtai.checked (Origin.key (matrix b i)) Ajtai.reader s h (get b i o) := by
  refine ⟨fun ok => ok.1, fun ok => ⟨ok, fun c => ?_⟩⟩
  have hfields := fields b i w v run c
  exact ⟨hfields.1, hfields.2, fun eq => False.elim (Bool.false_ne_true eq)⟩

theorem honest_verifier_iff (test : Serialized.Test) (fs : Serialized.Oracle b i)
    (hash : Compact.Hash) (v : Compact.Reading Serialized.Parsed)
    (read : (Compact.verify (Serialized.config b i s) packet).eval fs hash = some v)
    (run : matchesRun b i w v.packet) :
    verifier b i false s h o test fs hash ↔
      Serialized.observed b test i s (some v) ∧
        Ajtai.checked (Origin.key (matrix b i)) Ajtai.reader s h (get b i o) := by
  unfold verifier
  change Serialized.observed b _ i s
    ((Compact.verify (Serialized.config b i s) packet).eval fs hash) ↔ _
  rw [read]
  simp only [Serialized.observed, honest_accepts_iff b i w s h packet cert _ run, and_assoc]

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.field_check
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.Inputs
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.headers
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.vectors
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.matchesRun
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.solves_batch
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.fields
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.honest_accepts_iff
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.honest_verifier_iff
