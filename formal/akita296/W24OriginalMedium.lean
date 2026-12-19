import W24MediumExperiment
import W24CreateRecovery
import W24OpeningPacket

set_option autoImplicit false
set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 180000

namespace ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original

open Factored.Small.Ideal
open Starstream.Work.Bytes (compile play rawHash)
open Short (encoding)
open scoped BigOperators
attribute [local instance] Exec.Circuit.fact_nonSquare_v1
attribute [local instance low] Classical.propDecidable

noncomputable section

variable {l : Ledger} {Seed : Type} [Fintype Seed]
  (r : Registration l) (a : Producer l Seed) (s : W24.SetupVector)

abbrev Sample := Pieces.V2.Linked.Verifier.Sample (Entry l) (Starstream.Work.Bytes.Coins encoding (adapt r a))

noncomputable def challenges (x : Sample r a) : Pieces.V2.Linked.Verifier.Oracle (Entry l) :=
  Pieces.V2.Linked.Verifier.channel r.protocol (compile encoding (adapt r a)) s x.1.1 (Paired.feed x.1.2 x.2.1)

noncomputable def digest (x : Sample r a) : ByteArray → Short.DigestValue :=
  rawHash encoding (adapt r a) x.1.1.1 x.1.1.2.1

noncomputable def submission (x : Sample r a) : ByteArray :=
  (a.run s x.1.1.1.1).eval (challenges r a s x) (digest r a x)

noncomputable def result (x : Sample r a) : Option (Pieces.V2.Linked.Verifier.Result r.protocol) :=
  (play encoding a (verify r) s x.1.1.1.1).eval (challenges r a s x) (digest r a x)

theorem result_eq (x : Sample r a) :
    result r a s x =
      Pieces.V2.Linked.Verifier.trial r.protocol (compile encoding (adapt r a)) s x.1.1 (Paired.feed x.1.2 x.2.1) := by
  unfold result
  rw [← play_eq]
  exact (Starstream.Work.Bytes.original encoding (adapt r a) (Pieces.V2.Linked.Verifier.verify r.protocol)
    s x.1.1.1 x.1.1.2.1 (challenges r a s x)).2.2.1.symm

theorem result_law (event : Option (Pieces.V2.Linked.Verifier.Result r.protocol) → Prop) :
    Starstream.Work.Bytes.probability encoding a (verify r) event s =
      𝔼 x : Sample r a, if event (result r a s x) then (1 : ℝ) else 0 := by
  have viaPacket :
      Starstream.Work.Bytes.probability encoding a (verify r) event s =
      Starstream.Work.Bytes.probability encoding (adapt r a) (Pieces.V2.Linked.Verifier.verify r.protocol) event s := by
    unfold Starstream.Work.Bytes.probability
    simp only [play_eq]
  rw [viaPacket, Starstream.Work.Bytes.probability_eq]
  simp_rw [result_eq]
  let b := compile encoding (adapt r a)
  refine Eq.trans ?_ (Pieces.V2.Linked.Verifier.lift (fun c fs =>
    if event (Pieces.V2.Linked.Verifier.trial r.protocol b s c fs) then 1 else 0))
  refine Pieces.V2.Linked.Verifier.recorded_law (Pieces.V2.Linked.Verifier.run r.protocol b s) (fun seed hash fs =>
    if event ((Pieces.V2.Linked.Verifier.run r.protocol b s seed).eval fs hash) then 1 else 0) ?_
  intro seed hash fs other same
  rw [NightstreamFPrime.Spec.Compression.Akita.Digest.Run.eval_congr same]

theorem selected (x : Sample r a) (v : Pieces.V2.Linked.Verifier.Result r.protocol)
    (found : result r a s x = some v) :
    checked l (submission r a s x) = some ⟨v.reading.packet.entry, v.reading.packet.raw⟩ := by
  unfold result at found
  rw [Starstream.Work.Bytes.returned] at found
  change (verify r (submission r a s x)).eval _ _ = some v at found
  unfold verify at found
  cases hx : checked l (submission r a s x) with
  | none =>
    rw [hx] at found
    cases found
  | some p =>
    rw [hx] at found
    have h := Pieces.V2.Linked.Verifier.original_packet r.protocol (.done p) (challenges r a s x)
      (digest r a x ∘ encoding.pack) found
    rw [h.1, h.2.1]
    rfl

def Knowledge (x : Sample r a) (v : Pieces.V2.Linked.Verifier.Result r.protocol) : Prop :=
  letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  let b := compile encoding (adapt r a)
  let c := r.protocol.registry v.reading.packet.entry
  ExecutesCreate l.tx (linkedEndpoints c) fun e =>
    ∃ ω, Starstream.recover r.protocol.registry s
        (Pieces.V2.Linked.Verifier.reduction r.protocol b s x.1) x.2 = some ω ∧
      v.reading.job.Opens s ω ∧ Pieces.V2.Linked.Verifier.Opened r.protocol s v ω ∧
      ∃ w : Pieces.Witnesses c.C,
        (∀ i, c.evidence (Starstream.source ω) i = .inl (w i)) ∧ Pieces.Runs c.C c.m w ∧
        RunEndpoints (Pieces.coord c.C c.m) [w 0, w 1] e 0 ∧
        RunEndpoints (Pieces.utxo c.C c.m) [w 2, w 3] e 1 ∧
        RunEndpoints (Pieces.interleaving c.C c.m) [w 4] e 2

theorem knowledge_iff (x : Sample r a) (v : Pieces.V2.Linked.Verifier.Result r.protocol)
    (found : result r a s x = some v) :
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    Knowledge r a s x v ↔
      Transaction.Linked.OpenedCreate (fun _ => l.tx) r.protocol (compile encoding (adapt r a)) s x v := by
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  constructor
  · rintro ⟨⟨ω, got, _, opened, runs⟩, boundary⟩
    exact ⟨⟨ω, got, opened, runs⟩, boundary⟩
  · rintro ⟨⟨ω, got, opened, runs⟩, boundary⟩
    refine ⟨⟨ω, got, ?_, opened, runs⟩, boundary⟩
    exact Pieces.V2.Linked.Verifier.recovered_opening s ω r.protocol (compile encoding (adapt r a)) x
      ((result_eq r a s x).symm.trans found) got

def Miss (x : Sample r a) : Prop :=
  letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  ∃ v, result r a s x = some v ∧ v.Accepted ∧
    ¬ (checked l (submission r a s x) = some ⟨v.reading.packet.entry, v.reading.packet.raw⟩ ∧
      Knowledge r a s x v)

theorem miss_iff (x : Sample r a) :
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    Miss r a s x ↔ Transaction.Linked.MissCreate (fun _ => l.tx) r.protocol
      (compile encoding (adapt r a)) s x := by
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  unfold Miss Transaction.Linked.MissCreate
  rw [← result_eq]
  refine exists_congr fun v => and_congr_right fun found => and_congr_right fun _ => ?_
  have sel := selected r a s x v found
  have pass := ((checked_iff l _ _).mp sel).2.2
  rw [r.endpoints_eq] at pass
  simp only [sel, pass, knowledge_iff r a s x v found, true_and]

def missedOpening : ℝ :=
  𝔼 x : Sample r a, if Miss r a s x then (1 : ℝ) else 0

theorem missedOpening_eq :
    letI : Nonempty (Entry l) := ⟨r.ready.fallback⟩
    missedOpening r a s = Transaction.Linked.missedOpening (fun _ => l.tx) r.protocol
      (compile encoding (adapt r a)) s := by
  let : Nonempty (Entry l) := ⟨r.ready.fallback⟩
  refine Finset.expect_congr rfl fun x _ => ?_
  exact if_congr (miss_iff r a s x) rfl rfl

end
end ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original

#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.result_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.selected
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.knowledge_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.miss_iff
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.missedOpening_eq
#audit_axioms ProtogaLattice.Akita.Fresh24.Transaction.Wire.Medium.Original.result_law
