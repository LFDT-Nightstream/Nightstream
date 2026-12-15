import K30RomSealLocal
import K30RomSealReplay

set_option autoImplicit false
set_option maxRecDepth 16384
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 2048

namespace ProtogaLattice.Akita.K30.Change.Rom.Seal

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
open scoped BigOperators
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup) (strict : Bool) {Tape : Type} (p : Source b Tape)
local notation "tape" => Sample b Tape
local notation "prover" => Serialized.family b (projected b strict p)

open Exec.IVC.AdaptiveFoldGame.HistoryFoldCollision (asOpening)

abbrev draw : Fold.Draw Unit := fun _ => ()

noncomputable def opening (a : Seed) (s : Supply) (z : Serialized.Randomness b tape a)
    (o : View b a) (c : Fin 4) : Unmix.Vector := by
  exact Origin.restore (o.1.1.2.1 c).edge (vector b p a s z o c)

noncomputable def pool : Serialized.Pool b tape Unit where
  Code _ := Unit
  idle _ := ()
  run c _ a s z log _ f :=
    let app := b.programs.app c
    let seed := List.ofFn a
    let v := opening b p a s z (visible b strict p a s z log) c
    if f.folds = 0 then Raw.solve app seed (fun i => some (answer app seed v i)) f
    else some (asOpening (Unmix.pair app seed f v))

noncomputable def plan : Fold.Plan (pool b strict p).typed := fun _ _ => ()

local notation "P" => pool b strict p
local notation "G" => Serialized.Pool.typed (guarded P)
local notation "codes" => plan b strict p
local notation "slot" => Fold.request b.programs (Serialized.reader b) b.registration.guard prover G codes draw
variable (a : Seed) (s : Supply) (r : Serialized.Bank b (Sample b Tape))
  (t : Coins (b.programs.deploy a) (Serialized.Body b))
variable (c : Fin 4)

theorem produces (g : FoldClaim (Fold.LaneTypes b.programs c a)) (ans)
    (reply : Fold.solver b.programs prover G codes draw a s r t c g = some ans)
    (one : g.folds = 1) :
    ∃ Wr, ans = .inl (Wr, fun j => RqC.ofRq
      (opening b p a s (r a) (seen b strict p a s r t) c j)) := by
  rw [solver_guarded] at reply
  split at reply
  · unfold Fold.solver at reply
    rw [dite_eq_left (show g.folds < 2 by omega)] at reply
    simp only [Fold.call, Serialized.Pool.typed, pool, one, Nat.one_ne_zero, ↓reduceIte,
      Option.some.injEq] at reply
    rw [← reply]
    exact ⟨_, rfl⟩
  · contradiction

def gap (j : Fin 4) : Serialized.Trial b tape := fun i u z y =>
  ∃ k, missed (b.programs.app j) (List.ofFn i)
    (opening b p i u (z i) (seen b strict p i u z y) j) (slot i u z y j k)

def clash (j : Fin 4) : Serialized.Trial b tape := fun i u z y =>
  collision (b.programs.app j) (List.ofFn i) ((seen b strict p i u z y).1.1.2.1 j) (slot i u z y j 1)

def target (j : Fin 4) : Serialized.Trial b tape := fun i u z y =>
  strict = false ∧ zero (b.programs.app j) (List.ofFn i) (slot i u z y j 0)

theorem split_gap (miss : gap b strict p c a s r t) :
    failure b strict p a s r t ∨ clash b strict p c a s r t ∨ target b strict p c a s r t := by
  obtain ⟨k, bad⟩ := miss
  by_cases clean : failure b strict p a s r t
  · exact .inl clean
  right
  by_cases ok : Accepted (b.programs.deploy a) (Serialized.reader b) (b.registration.guard a)
      s (prover a s r) t
  · obtain ⟨v, _, eq, _, pass⟩ := gate_of_accepted b strict p a s r t ok
    specialize pass c
    dsimp only at pass
    rw [← eq] at pass
    unfold clash target
    simp only [Fold.request, ok, ↓reduceIte] at bad ⊢
    let D := b.programs.deploy a
    let q := prover a s r
    let o := seen b strict p a s r t
    have good := solved b strict p a s r t ok clean c
    dsimp only [targets] at good
    rw [same_matrix b a c] at good
    rcases reduce (b.programs.app c) D.seed (o.1.1.2.1 c) (vector b p a s (r a) o c)
      ((original D q t).state.names c) (W D (Serialized.reader b) s q t c)
      (w D (Serialized.reader b) s q t c) (Fold.solver b.programs prover G codes draw a s r t c)
      k.val rfl (solver_guard P prover codes draw a s r t c)
      (produces b strict p a s r t c) pass.1 pass.2.1 good bad with hit | ⟨no, z⟩
    · exact .inl hit
    · exact .inr ⟨Bool.eq_false_iff.mpr (fun h => no (pass.2.2 h)), z⟩
  · obtain ⟨f, hit, _⟩ := bad
    simp only [Fold.request, ok, ↓reduceIte, reduceCtorEq] at hit

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.draw
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.opening
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.pool
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.plan
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.produces
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.gap
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.clash
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.target
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.split_gap
