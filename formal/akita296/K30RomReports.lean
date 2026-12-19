import K30RomGuard
import K30RomReach
import K30RomSparse

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 425000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup) {Root Proof Link Tape : Type} (reg : Registry b Root Proof Link)
  (p : Producer b Root Proof Link Tape)
local notation "tape" => TapeWith Root Proof Link Tape
local notation "prover" => Serialized.family b (projected b reg p)

abbrev RowEvidence (Root Proof Link : Type) :=
  Fresh.Evidence (Fresh.PCS.Tag Root Link) (Proof × Proof)

noncomputable def rows (c : Fin 4) (a : Seed) (s : Supply) (r : Serialized.Bank b (TapeWith Root Proof Link Tape))
    (t : Coins (b.programs.deploy a) (Serialized.Body b)) : RowEvidence Root Proof Link := by
  let o := seen b reg p a s r t
  let x := o.1.2 c
  exact Tickets.evidence (reg.commitment a c) (a,c) (Fresh.key (b.programs.app c) (List.ofFn a))
    o.2 (Fresh.target (b.programs.app c) (List.ofFn a) x.fresh) x.receipt

def duplicate (c : Fin 4) : Serialized.Trial b tape := fun a s r t =>
  let e := rows b reg p c a s r t
  Fresh.PCS.duplicates (reg.commitment a c) e.1 e.2

def alteration (c : Fin 4) : Serialized.Trial b tape := fun a s r t =>
  let e := rows b reg p c a s r t
  Fresh.PCS.altered (reg.commitment a c) e.1 e.2

def mismatch (c : Fin 4) : Serialized.Trial b tape := fun a s r t =>
  let e := rows b reg p c a s r t
  Fresh.PCS.mismatch (reg.commitment a c) e.1 e.2 (Fresh.key (b.programs.app c) (List.ofFn a))

variable {Coin : Type} (P : Serialized.Pool b (TapeWith Root Proof Link Tape) Coin)
  (plan : Fold.Plan P.typed) (d : Fold.Draw Coin) (c : Fin 4)
local notation "slot" => Fold.request b.programs (Serialized.reader b) (Registration.guard b.registration)
    prover (Serialized.Pool.typed (guarded P)) plan d

def latestConflict : Serialized.Trial b tape := fun a s r t =>
  let x := (seen b reg p a s r t).1.2 c
  Gate.conflict (b.programs.app c) (List.ofFn a) 1
    (Gate.latest (b.programs.app c) (List.ofFn a) (reg.first c) x) (slot a s r t c 1)

def firstConflict : Serialized.Trial b tape := fun a s r t =>
  Gate.conflict (b.programs.app c) (List.ofFn a) 0
    (Gate.Frame.first (b.programs.app c) (List.ofFn a) (reg.first c)) (slot a s r t c 0)

def missingAt (k : Fin 2) : Serialized.Trial b tape := fun a s r t =>
  Gate.missing (b.programs.app c) (List.ofFn a) (reader b reg a c (seen b reg p a s r t))
    (slot a s r t c k)

def missed : Serialized.Trial b tape := fun a s r t =>
  ∃ k, missingAt b reg p P plan d c k a s r t

theorem reduce (a : Seed) (s : Supply) (r : Serialized.Bank b (TapeWith Root Proof Link Tape))
    (t : Coins (b.programs.deploy a) (Serialized.Body b)) (bad : missed b reg p P plan d c a s r t) :
    latestConflict b reg p P plan d c a s r t ∨ firstConflict b reg p P plan d c a s r t ∨
    sparse b reg p c a s r t ∨ duplicate b reg p c a s r t ∨
    alteration b reg p c a s r t ∨ mismatch b reg p c a s r t := by
  obtain ⟨k, miss⟩ := bad
  by_cases ok : Accepted (b.programs.deploy a) (Serialized.reader b) (b.registration.guard a)
      s (prover a s r) t
  · obtain ⟨v, _, eq, pass⟩ := gate_of_accepted b reg p a s r t ok
    specialize pass c
    rw [← eq] at pass
    unfold latestConflict firstConflict
    unfold missingAt at miss
    simp only [Fold.request, ok, ↓reduceIte] at miss ⊢
    let D := b.programs.deploy a
    let parse := Serialized.reader b
    let q := prover a s r
    let o := seen b reg p a s r t
    exact Gate.reduce (b.programs.app c) D.seed (reg.first c) (reg.commitment a c) (a,c)
      (r a).1.2 o.2 (o.1.2 c) ((original D q t).state.names c)
      (W D parse s q t c) (w D parse s q t c) (Fold.solver b.programs prover
        (guarded P).typed plan d a s r t c) k.val rfl
      (solver_guard P prover plan d a s r t c) pass miss
  · obtain ⟨f, hit, _⟩ := miss
    simp only [Fold.request, ok, ↓reduceIte, reduceCtorEq] at hit

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.RowEvidence
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.rows
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.duplicate
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.alteration
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.mismatch
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.latestConflict
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.firstConflict
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.missingAt
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.missed
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.reduce
