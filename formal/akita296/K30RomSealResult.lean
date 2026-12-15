import K30RomSealDelivery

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

noncomputable section

variable (b : Setup) (strict : Bool) {Tape : Type} (p : Source b Tape)
local notation "tape" => Sample b Tape
local notation "prover" => Serialized.family b (projected b strict p)
variable (test : Serialized.Test)
local notation "P" => pool b strict p
local notation "G" => Serialized.Pool.typed (guarded P)
local notation "codes" => plan b strict p
local notation "slot" => Fold.request b.programs (Serialized.reader b) b.registration.guard prover G codes draw
variable (a : Seed) (s : Supply) (r : Serialized.Bank b (Sample b Tape))
  (t : Coins (b.programs.deploy a) (Serialized.Body b))

theorem supplied (ok : delivered b strict p test a s r t) :
    let o := (seen b strict p a s r t).1
    let h := (r a).1.1.2.1
    let out := original (b.programs.deploy a) (prover a s r) t
    ∃ v : Compact.Reading Serialized.Parsed, v.packet.original = o.1.1 ∧
      Serialized.Verifies b a s v ∧ accepts b a strict s h o.1 v.packet ∧
      test a s v ∧ out = v.packet.submission b a s v.answers ∧
      o.1.1.proof.data.toList = v.packet.x.bytes ∧ o.1.1.evidence.Checked b v.packet.last := by
  obtain ⟨v, parsed, _, accepted, filtered, eq⟩ :=
    Serialized.verified b (projected b strict p) test a s ok.1
  let z := r a
  let fs := Serialized.simulate b a s (projected b strict p a s z.1) z.2.1 t.1 z.2.2
  have out : (projected b strict p a s z.1).eval fs z.2.1 =
      project b strict a s z.1.1 (seen b strict p a s r t) := by
    rw [seen_eq]
    exact Digest.Run.eval_map _ _ _ _
  rw [out] at parsed
  unfold project submit at parsed
  obtain ⟨orig, pass⟩ := (Filter.parse_select b _ _ _).mp parsed
  have spec := Serialized.parsed orig
  exact ⟨v, Serialized.original_eq orig, accepted, pass, filtered, eq, spec.2.1, spec.1⟩

theorem opens (ok : delivered b strict p test a s r t) (c : Fin 4) (k : Fin 2)
    (f : FoldClaim (Fold.LaneTypes b.programs c a))
    (reached : slot a s r t c k = some f)
    (valid : f.Accepted ((b.programs.app c).scheme (List.ofFn a))
      ((b.programs.app c).relation (List.ofFn a))) :
    let app := b.programs.app c
    let seed := List.ofFn a
    let u := opening b p a s (r a) (seen b strict p a s r t) c
    let i := Raw.input app seed f
    Raw.Good app seed i.pre (answer app seed u i) := by
  dsimp only
  by_contra miss
  exact ok.2 (.inr ⟨c, k, f, reached, valid, miss⟩)

theorem original_opening (ok : delivered b strict p test a s r t) (c : Fin 4) :
    let o := seen b strict p a s r t
    let app := b.programs.app c
    let seed := List.ofFn a
    let u := opening b p a s (r a) o c
    Fresh.solves (Fresh.key app seed) (image app seed (o.1.1.2.1 c)) u ∧
      ((app.relation seed).read (fun j => RqC.ofRq (u j))).1.running.cm = 0 := by
  obtain ⟨_, _, _, pass, _⟩ := supplied b strict p test a s r t ok
  let z := r a
  let o := seen b strict p a s r t
  let q := replay b p a s z o
  have eq : q.run z.1.1.2.1 = o.1.1 :=
    (congrArg Prod.fst (preserved b strict p a s r t)).symm
  have check := pass.1
  rw [← eq] at check
  have result := (Ajtai.recover (get b a) q (Origin.key (matrix b a))
    Ajtai.reader s z.1.1.2.1 z.1.1.2.2 check (fun miss => ok.2 (.inl miss))).1 c
  rw [eq] at result
  have h : Fresh.solves (Origin.key (matrix b a)) (targets b a o.1.1.2.1 c)
      (vector b p a s z o c) := result
  unfold targets at h
  rw [same_matrix b a c] at h
  exact ⟨Origin.recovers _ _ _ _ (pass.2 c).1 h, Origin.decode _ _ _ (Origin.empty _ _)⟩

end
end ProtogaLattice.Akita.K30.Change.Rom.Seal

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.supplied
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.opens
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.Seal.original_opening
