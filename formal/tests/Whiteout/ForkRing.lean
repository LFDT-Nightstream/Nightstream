import tests.Whiteout.ForkTranscript

/-! # Invertible challenge differences and extraction in the v1 ring -/

namespace Whiteout.FiatShamir

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game OracleLabel
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

theorem no_global_scalar_injection (f : Label → E) : ¬Function.Injective f := by
  intro inj
  have h := Fintype.card_le_of_injective f inj
  rw [label_card,Fq2.card] at h
  norm_num [ProtogaLattice.Params.v1Modulus] at h

open ProtogaLattice.Math ProtogaLattice.Params

abbrev ChallengeRing := NegaQ Q 64

def embed (v : Fin 64 → ZMod Q) : ChallengeRing := (Nega.cf (ZMod Q) 64).symm v

theorem embed_lifted (l : Label) (bytes : Opening.Octets 32) :
    embed (embedded l bytes) = negaOfIntCoeffs (lifted l bytes) :=
  (negaOfIntCoeffs_eq_cf_symm ..).symm

theorem unit_difference {a b : Label} (h : a ≠ b) (s t : Opening.Octets 32) :
    IsUnit (embed (embedded a s) - embed (embedded b t)) := by
  apply v1Nega_isUnit_of_infNorm_le (e := 5) (B := 63) (by decide) (by decide)
  · apply sub_ne_zero.mpr
    exact (Nega.cf (ZMod Q) 64).symm.injective.ne (embedded_ne h s t)
  · rw [embed_lifted,embed_lifted,negaOfIntCoeffs_sub]
    apply negaInfNorm_ofIntCoeffs_le
    intro j
    have left := lifted_range a s j
    have right := lifted_range b t j
    rw [Pi.sub_apply]
    omega

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {native : Oracle → Execution.Native} {t : Prover}
  {V T : Type} [AddCommGroup V] [Module ChallengeRing V] [AddCommGroup T] [Module ChallengeRing T]

structure RingResponse {ω : Oracle} {k : Key} (a : Checked r shape native t ω k)
    (relation : Sigma.Relation ChallengeRing V T) (bounds : Sigma.Bounds ChallengeRing V)
    (first : Sigma.First ChallengeRing T) where
  z : V
  columns : Completion.Columns
  projection : Completion.Projection
  opened : Completion.Opened a.claim.body.payload (Completion.capture a.record) columns
  outside : Completion.Good a.claim.body.payload (Completion.capture a.record)
    (columns.tables (Completion.capture a.record))
  transpose : Completion.Transpose columns projection (Completion.capture a.record)
  batch : Completion.OutsideBatch a.claim.body.payload columns projection (Completion.capture a.record)
  admissible : bounds.admissible (embed a.vector)
  equations : Completion.Separate a.claim.body.payload columns projection (Completion.capture a.record) →
    Sigma.Equations relation first (embed a.vector) z
  digits : ℕ → ℤ
  integral : Completion.Integral columns digits
  size : bounds.size z ≤ Real.sqrt (Completion.squaredLength digits : ℝ)
  radius : Real.sqrt 913991147879040 ≤ bounds.H

theorem RingResponse.accepted {ω : Oracle} {k : Key} {a : Checked r shape native t ω k}
    {relation : Sigma.Relation ChallengeRing V T} {bounds : Sigma.Bounds ChallengeRing V}
    {first : Sigma.First ChallengeRing T} (b : RingResponse a relation bounds first) :
    Sigma.Accepted relation bounds first (embed a.vector) b.z := by
  have separate := Completion.transfer_separate a.verified.terminal b.opened b.outside b.transpose b.batch
  have valid := (Packet.pinned ((Packet.prepare_iff ..).mp a.verified.prepared).1).2.2.2.1
  have length := (Completion.exact_norm valid b.integral separate.norm).2
  refine ⟨b.equations separate,b.admissible,b.size.trans ((Real.sqrt_le_sqrt ?_).trans b.radius)⟩
  exact_mod_cast length

structure RingModel (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Oracle → Execution.Native) (t : Prover)
    (V T : Type) [AddCommGroup V] [Module ChallengeRing V] [AddCommGroup T] [Module ChallengeRing T] where
  relation : Key → Sigma.Relation ChallengeRing V T
  bounds : Key → Sigma.Bounds ChallengeRing V
  first : Key → Sigma.First ChallengeRing T
  read : ∀ {ω k} (a : Checked r shape native t ω k),
    RingResponse a (relation k) (bounds k) (first k)
  binding : ∀ k, Sigma.Binding (relation k) (bounds k)

variable {n : ℕ} {p : Coins n} {k : Key} {i j : Fin n}

theorem Three.ring_extract (f : Three r shape native t p k i j)
    (m : RingModel r shape native t V T) :
    ∃ s, Sigma.Valid (m.relation k) s ∧ (m.relation k).form (1,s) (1,s) = (m.first k).e2 ∧
      (embed f.first.vector - embed f.second.vector) • s = (m.read f.first).z - (m.read f.second).z ∧
      (m.bounds k).size ((embed f.first.vector - embed f.second.vector) • s) ≤
        2 * (m.bounds k).H :=
  Sigma.extract _ _ (m.read f.first).accepted (m.read f.second).accepted (m.read f.third).accepted
    (unit_difference f.ab _ _) (unit_difference f.ac _ _) (unit_difference f.bc _ _)
    (m.binding k)

def RingModel.Recovered (m : RingModel r shape native t V T) (p : Coins n) :=
  let k := selected r shape t p.1
  ∃ i j, replays r shape native t p.1 p.2 = some (i,j) ∧
    ∃ f : Three r shape native t p k i j, ∃ s,
      Sigma.Valid (m.relation k) s ∧ (m.relation k).form (1,s) (1,s) = (m.first k).e2 ∧
      (embed f.first.vector - embed f.second.vector) • s = (m.read f.first).z - (m.read f.second).z ∧
      (m.bounds k).size ((embed f.first.vector - embed f.second.vector) • s) ≤ 2 * (m.bounds k).H

theorem RingModel.recover (m : RingModel r shape native t V T) {p : Coins n}
    (found : Found r shape native t p) : m.Recovered p := by
  obtain ⟨i,j,indices,⟨f⟩⟩ := found
  exact ⟨i,j,indices,f,f.ring_extract m⟩

theorem RingModel.bound (m : RingModel r shape native t V T) {q : ℕ} (n : ℕ)
    (limit : t.QueryBound q) :
    chance (fun p : Coins n =>
      Execution.verify r shape (native p.1) (t.run p.1) = true ∧ ¬m.Recovered p) ≤
      chance (BadGate r shape native t) + budget (q+1) n := by
  apply le_trans _ (packet_three r shape native t n limit)
  apply chance_mono
  exact fun p h => ⟨h.1,fun found => h.2 (m.recover found)⟩

end
end Whiteout.FiatShamir
