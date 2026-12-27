import tests.Whiteout.ForkTranscript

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

abbrev Coefficients := Fin 64 → ZMod Q

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {native : Oracle → Execution.Native} {t : Prover}
  {R V T : Type} [CommRing R] [AddCommGroup V] [Module R V] [AddCommGroup T] [Module R T]

structure RingModel (r : Joint.Registered d) (shape : CreateProfile r.batches r.profile.wVars)
    (native : Oracle → Execution.Native) (t : Prover)
    (R V T : Type) [CommRing R] [AddCommGroup V] [Module R V] [AddCommGroup T] [Module R T] where
  relation : Key → Sigma.Relation R V T
  bounds : Key → Sigma.Bounds R V
  first : Key → Sigma.First R T
  embed : Coefficients → R
  response : ∀ {ω k}, Checked r shape native t ω k → V
  localCheck : ∀ {ω k} (a : Checked r shape native t ω k),
    Sigma.Accepted (relation k) (bounds k) (first k) (embed a.vector) (response a)
  units : ∀ {ω ν k} (a : Checked r shape native t ω k) (b : Checked r shape native t ν k),
    a.vector ≠ b.vector → IsUnit (embed a.vector - embed b.vector)
  binding : ∀ k, Sigma.Binding (relation k) (bounds k)

variable {n : ℕ} {p : Coins n} {k : Key} {i j : Fin n}

theorem Three.ring_extract (f : Three r shape native t p k i j)
    (m : RingModel r shape native t R V T) :
    ∃ s, Sigma.Valid (m.relation k) s ∧ (m.relation k).form (1,s) (1,s) = (m.first k).e2 ∧
      (m.embed f.first.vector - m.embed f.second.vector) • s = m.response f.first - m.response f.second ∧
      (m.bounds k).size ((m.embed f.first.vector - m.embed f.second.vector) • s) ≤
        2 * (m.bounds k).H :=
  Sigma.extract _ _ (m.localCheck f.first) (m.localCheck f.second) (m.localCheck f.third)
    (m.units _ _ f.distinct.1) (m.units _ _ f.distinct.2.1) (m.units _ _ f.distinct.2.2)
    (m.binding k)

def RingModel.Recovered (m : RingModel r shape native t R V T) (p : Coins n) :=
  let k := selected r shape t p.1
  ∃ i j, replays r shape native t p.1 p.2 = some (i,j) ∧
    ∃ f : Three r shape native t p k i j, ∃ s,
      Sigma.Valid (m.relation k) s ∧ (m.relation k).form (1,s) (1,s) = (m.first k).e2 ∧
      (m.embed f.first.vector - m.embed f.second.vector) • s = m.response f.first - m.response f.second ∧
      (m.bounds k).size ((m.embed f.first.vector - m.embed f.second.vector) • s) ≤ 2 * (m.bounds k).H

theorem RingModel.bound (m : RingModel r shape native t R V T) {q : ℕ} (n : ℕ)
    (limit : t.QueryBound q) :
    chance (fun p : Coins n =>
      Execution.verify r shape (native p.1) (t.run p.1) = true ∧ ¬m.Recovered p) ≤
      chance (BadGate r shape native t) + budget (q+1) n := by
  apply le_trans _ (packet_three r shape native t n limit)
  apply chance_mono
  rintro p ⟨ok,h⟩
  refine ⟨ok,?_⟩
  rintro ⟨i,j,indices,⟨f⟩⟩
  exact h ⟨i,j,indices,f,f.ring_extract m⟩

end
end Whiteout.FiatShamir
