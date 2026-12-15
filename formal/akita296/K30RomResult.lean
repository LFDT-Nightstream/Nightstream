import K30RomDelivery

set_option autoImplicit false
set_option maxRecDepth 8192
set_option maxHeartbeats 550000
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

variable {Coin : Type} (P : Serialized.Pool b (TapeWith Root Proof Link Tape) Coin)
  (plan : Fold.Plan P.typed) (test : Serialized.Test) (d : Fold.Draw Coin)
local notation "slot" => Fold.request b.programs (Serialized.reader b) (Registration.guard b.registration)
    prover (Serialized.Pool.typed (guarded P)) plan d
variable (a : Seed) (s : Supply) (r : Serialized.Bank b (TapeWith Root Proof Link Tape))
  (t : Coins (b.programs.deploy a) (Serialized.Body b))

theorem observed_packet :
    let z := r a
    let fs := Serialized.simulate b a s (projected b reg p a s z.1) z.2.1 t.1 z.2.2
    let asks := (p a s z.1.1).externalRun fs z.2.1
    seen b reg p a s r t = (asks.run z.1.2, asks.queries z.1.2) := by
  rw [seen_eq]
  exact Script.eval_freeze ..

theorem supplied (ok : delivered b reg p P plan test d a s r t) :
    let o := seen b reg p a s r t
    let h := (r a).1.2
    let out := original (b.programs.deploy a) (prover a s r) t
    ∃ v : Compact.Reading Serialized.Parsed, v.packet.original = o.1.1 ∧
      Serialized.Verifies b a s v ∧ accepts b reg a h o.1.2 v.packet ∧
      test a s v ∧ out = v.packet.submission b a s v.answers ∧
      o.1.1.proof.data.toList = v.packet.x.bytes ∧ o.1.1.evidence.Checked b v.packet.last := by
  obtain ⟨v, parsed, _, accepted, filtered, eq⟩ :=
    Serialized.verified b (projected b reg p) test a s ok.1
  let z := r a
  let fs := Serialized.simulate b a s (projected b reg p a s z.1) z.2.1 t.1 z.2.2
  have out : (projected b reg p a s z.1).eval fs z.2.1 =
      submit b reg a z.1.2 (seen b reg p a s r t) := by
    rw [seen_eq]
    exact Digest.Run.eval_map _ _ _ _
  rw [out] at parsed
  obtain ⟨orig, pass⟩ := (Filter.parse_select b _ _ _).mp parsed
  have spec := Serialized.parsed orig
  exact ⟨v, Serialized.original_eq orig, accepted, pass, filtered, eq, spec.2.1, spec.1⟩

theorem opens (ok : delivered b reg p P plan test d a s r t) (c : Fin 4) (k : Fin 2)
    (f : FoldClaim (Fold.LaneTypes b.programs c a))
    (reached : slot a s r t c k = some f)
    (valid : f.Accepted ((b.programs.app c).scheme (List.ofFn a))
      ((b.programs.app c).relation (List.ofFn a))) :
    let A := b.programs.app c
    let seed := List.ofFn a
    let v := reader b reg a c (seen b reg p a s r t) f
    let i := Raw.input A seed f
    Raw.ShortFresh A seed i.pre v ∧ Raw.Good A seed i.pre (Raw.fromFresh A seed i v) := by
  have short : Raw.ShortFresh (b.programs.app c) (List.ofFn a)
      (Raw.input (b.programs.app c) (List.ofFn a) f).pre
      (reader b reg a c (seen b reg p a s r t) f) :=
    Classical.byContradiction fun miss => ok.2 ⟨c,k,f,reached,valid,miss⟩
  exact ⟨short, Raw.good_fromFresh _ _ _ _ (Raw.ready_of_accepted _ _ f valid) short⟩

end
end ProtogaLattice.Akita.K30.Change.Rom

#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.observed_packet
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.supplied
#audit_axioms ProtogaLattice.Akita.K30.Change.Rom.opens
