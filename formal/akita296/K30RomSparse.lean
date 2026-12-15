import K30RomTrial

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 1200000
set_option synthInstance.maxSize 512

namespace ProtogaLattice.Akita.K30.Change.Rom

open Exec Exec.IVC Exec.IVC.Lane Protocols.IVC Live
open NightstreamFPrime.Spec.Compression.Akita
attribute [local instance low] Classical.propDecidable
attribute [local irreducible] Duplex.hash LaneIVC.pp deriveKey CompressedTranscript.key30Bytes
attribute [local instance] Circuit.fact_nonSquare_v1 fieldAlgebra K30.quadratic

noncomputable section

variable (b : Setup) {Root Proof Link Tape : Type} (reg : Registry b Root Proof Link)
  (p : Producer b Root Proof Link Tape) (c : Fin 4)

attribute [local instance] Fresh.pointSpace

private def score (a : Seed) (h : Gate.Table Root Proof Link) (o : Seen b Root Proof Link a) : Prop :=
  let x := o.1.2 c
  Tickets.sparse (reg.commitment a c) (a,c) (Fresh.key (b.programs.app c) (List.ofFn a)) h o.2
    (Fresh.target (b.programs.app c) (List.ofFn a) x.fresh) x.receipt

def sparse : Serialized.Trial b (TapeWith Root Proof Link Tape) :=
  fun a s r t => score b reg c a (r a).1.2 (seen b reg p a s r t)

@[instance_reducible] def tableSpace (Root Proof Link : Type)
    [Finite Root] [Finite Proof] [Finite Link] : Fintype (Gate.Table Root Proof Link) :=
  @Pi.instFintype (Gate.Ticket Root Proof Link) (fun _ => Fin (2^20))
    (Classical.typeDecidableEq _) (Fresh.pointSpace _ _) (fun _ => inferInstance)

attribute [local instance] tableSpace

private theorem ticket_mean {R S : Type} [Finite R] [Finite S]
    (i : Fintype (Fresh.Oracle R S)) (event : Fresh.Oracle R S → Prop) :
    (@Finset.univ _ i).expect (fun h => if event h then (1 : ℝ) else 0) = Fresh.chance event := by
  unfold Fresh.chance
  exact congrArg (fun j => (@Finset.univ _ j).expect (fun h => if event h then (1 : ℝ) else 0))
    (Subsingleton.elim i _)

variable [Finite Root] [Finite Proof] [Finite Link] [Fintype Tape] [Nonempty Tape]

theorem sparse_le {q : ℕ} (lim : Budget b p q) :
    mean b.programs (sparse b reg p c) ≤ 1 / 2 ^ 26 := by
  unfold sparse
  simp only [seen_eq, projected]
  refine (prefix_mean b p (submit b reg) (score b reg c)).le.trans ?_
  refine Finset.expect_le Finset.univ_nonempty fun a _ =>
    Finset.expect_le Finset.univ_nonempty fun s _ =>
    Finset.expect_le Finset.univ_nonempty fun z _ =>
    Finset.expect_le Finset.univ_nonempty fun hash _ =>
    Finset.expect_le Finset.univ_nonempty fun fs _ => ?_
  refine le_of_eq_of_le (ticket_mean (R := Fresh.PCS.Tag Root Link) (S := Proof × Proof) _ _) ?_
  exact Tickets.sparse_le (reg.commitment a c) (a,c) (Fresh.key (b.programs.app c) (List.ofFn a))
    ((p a s z).externalRun fs hash)
    (fun o => (Fresh.target (b.programs.app c) (List.ofFn a) (o.2 c).fresh, (o.2 c).receipt))
    ((lim.2 a s z).externalRun fs hash) ((Nat.add_le_add_left (by decide : 16 ≤ 4 * 16) q).trans lim.1)

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.tableSpace
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.sparse
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.sparse_le
