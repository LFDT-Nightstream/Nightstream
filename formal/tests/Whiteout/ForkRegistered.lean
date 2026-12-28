import tests.Whiteout.ForkSuccess
import tests.Whiteout.Checkpoint

/-! # From randomized replay to a registered execution certificate -/

namespace Whiteout.FiatShamir.ScalarModel

open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Exec.IVC.DirectFresh ProtogaLattice.RoK
open ProtogaLattice.Compression.Game ProtogaLattice.Protocols.IVC
open Whiteout.Adapter Whiteout.Forking
open scoped Classical
attribute [local instance] Circuit.fact_nonSquare_v1
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

variable {d : ℕ} {r : Joint.Registered d} {shape : CreateProfile r.batches r.profile.wVars}
  {native : Oracle → Execution.Native} {t : Prover}
  {V T : Type} [AddCommGroup V] [Module E V] [AddCommGroup T] [Module E T]
  (m : ScalarModel r shape native t V T)

def eligible (ω : Oracle) := m.value ω (selected r shape t ω) ≠ none

theorem unique (ω k) (ok : m.value ω k ≠ none) : k = selected r shape t ω := by
  obtain ⟨a,_,_⟩ := m.read_value ok
  rw [selected,key,a.packet.verified.prepared,Option.map_some,a.packet.site]

theorem pair_produced (p : Two) (ok : pairSuccess m.value (selected r shape t) p) :
    m.Produced (two p) :=
  ⟨0,1,select ok.1 (pair_scan ok)⟩

theorem scaled {q w : ℕ} (limit : t.QueryBound q) (width : m.Width w) (τ : ℝ) (ht : 0 ≤ τ) :
    3 * τ^2 * chance m.eligible ≤ chance (fun p : Two => m.Produced (two p)) +
      (q+1 : ℕ) * penalty (w * (1/2^129)) τ := by
  have cost := two_draws m.value (finish t (key r shape)) (selected r shape t)
    m.unique (by positivity : (0:ℝ) ≤ w * (1/2^129)) ht (fun ω => visited_le _ ω
      (bounded_finish t (key r shape) limit)) m.visited_key (m.mass width)
  exact cost.trans (add_le_add (chance_mono m.pair_produced) le_rfl)

variable {S : Type} [Fintype S] [Nonempty S]

theorem evidence_cubic (prover : S → Prover)
    (models : ∀ s, ScalarModel r shape native (prover s) V T)
    {q w : ℕ} (limit : ∀ s, (prover s).QueryBound q) (width : ∀ s, (models s).Width w)
    {e : ℝ} (he : 0 ≤ e)
    (win : e + (q+1 : ℕ) * ((w : ℝ) / 2^128) +
      chance (fun p : S × Oracle => (models p.1).LocalMiss p.2) ≤
      chance (fun p : S × Oracle => Execution.verify r shape (native p.2)
        ((prover p.1).run p.2) = true)) :
    e^3 / ((q+1 : ℕ) : ℝ)^2 ≤
      chance (fun p : S × Two => (models p.1).Produced (two p.2)) := by
  have bound := win.trans (Chain.chance_union _
    (fun p => (models p.1).eligible p.2) (fun p => (models p.1).LocalMiss p.2)
    (by
      intro p ok
      by_cases h : (models p.1).value p.2 (selected r shape (prover p.1) p.2) = none
      · exact Or.inr ⟨ok,h⟩
      · exact Or.inl h))
  refine average_cubic (fun s => (models s).eligible)
    (fun s p => (models s).Produced (two p)) (by positivity)
    (fun s => (models s).scaled (limit s) (width s)) he ?_
  convert le_of_add_le_add_right bound using 2
  ring

variable {m} {n : ℕ} {p : Coins n} {k : Key} {i j : Fin n}

def Selected.recovered (s : m.Selected p k i j) :=
  Execution.recover s.a.packet.verified s.evidence

structure Selected.Restored (s : m.Selected p k i j) (W : ℕ → ZMod Q) : Prop where
  noCancel : ¬Residual.cancelled s.a.packet.claim.rows
    ((m.context k).view.pads s.recovered) (m.context k).weights
  base : (m.context k).view.table s.recovered = RegisteredLanes.embedTable W

def Selected.certificate (s : m.Selected p k i j) {W : ℕ → ZMod Q} (h : s.Restored W) :
    Execution.Certificate r shape (native p.1) V T :=
  ⟨t.run p.1,s.a.packet.claim,s.a.packet.record,(m.context k).view,(m.context k).weights,
    (m.context k).bounds,W,s.a.packet.verified,s.evidence,h.noCancel,h.base⟩

theorem Selected.valid (s : m.Selected p k i j) {W : ℕ → ZMod Q} (h : s.Restored W) :
    (s.certificate h).raw = t.run p.1 ∧ Interactive.accepts r shape (s.certificate h).attempt :=
  ⟨rfl,(s.certificate h).valid⟩

def Selected.Good (s : m.Selected p k i j) (W : ℕ → ZMod Q) :=
  RegisteredGood r shape (Execution.draws s.a.packet.claim.trace) (RegisteredLanes.embedTable W)
    (decode (s.a.packet.claim.body.wire - (m.context k).view.pads s.recovered))

theorem Selected.sound (s : m.Selected p k i j) (lanes : PrivateLanes r)
    {W : ℕ → ZMod Q} (h : s.Restored W) (good : s.Good W) :
    r.Extracted W ∧ (r.FalseClaim → r.Collision W) :=
  Execution.sound s.a.packet.verified lanes s.evidence h.noCancel W h.base good

variable (m)

def LateFailure (p : Coins n) :=
  ∃ i j, ∃ s : m.Selected p (selected r shape t p.1) i j,
    ¬∃ W, s.Restored W ∧ s.Good W

def Certified (p : Coins n) :=
  ∃ i j, ∃ s : m.Selected p (selected r shape t p.1) i j, ∃ W, ∃ h : s.Restored W,
    (s.certificate h).raw = t.run p.1 ∧ Interactive.accepts r shape (s.certificate h).attempt ∧
      r.Extracted W ∧ (r.FalseClaim → r.Collision W)

theorem discharge (lanes : PrivateLanes r) (p : Coins n) (ok : m.Produced p) :
    m.Certified p ∨ m.LateFailure p := by
  obtain ⟨i,j,⟨s⟩⟩ := ok
  by_cases h : ∃ W, s.Restored W ∧ s.Good W
  · obtain ⟨W,restored,good⟩ := h
    exact Or.inl ⟨i,j,s,W,restored,(s.valid restored).1,(s.valid restored).2,
      s.sound lanes restored good⟩
  · exact Or.inr ⟨i,j,s,h⟩

theorem execution_bound (lanes : PrivateLanes r) {q w : ℕ} (n : ℕ)
    (limit : t.QueryBound q) (width : m.Width w) :
    chance (fun p : Coins n => Execution.verify r shape (native p.1) (t.run p.1) = true ∧
      ¬m.Certified p) ≤ chance m.LocalMiss + error q n w + chance (m.LateFailure (n := n)) := by
  apply le_trans _ (add_le_add (m.evidence_bound n limit width) le_rfl)
  apply Chain.chance_union
  rintro p ⟨ok,miss⟩
  by_cases hit : m.Produced p
  · exact Or.inr ((m.discharge lanes p hit).resolve_left miss)
  · exact Or.inl ⟨ok,hit⟩

theorem execution_cubic (lanes : PrivateLanes r) (prover : S → Prover)
    (models : ∀ s, ScalarModel r shape native (prover s) V T)
    {q w : ℕ} (limit : ∀ s, (prover s).QueryBound q) (width : ∀ s, (models s).Width w)
    {e : ℝ} (he : 0 ≤ e)
    (win : e + (q+1 : ℕ) * ((w : ℝ) / 2^128) +
      chance (fun p : S × Oracle => (models p.1).LocalMiss p.2) ≤
      chance (fun p : S × Oracle => Execution.verify r shape (native p.2)
        ((prover p.1).run p.2) = true)) :
    e^3 / ((q+1 : ℕ) : ℝ)^2 ≤
      chance (fun p : S × Two => (models p.1).Certified (two p.2)) +
      chance (fun p : S × Two => (models p.1).LateFailure (two p.2)) :=
  (evidence_cubic prover models limit width he win).trans
    (Chain.chance_union _ _ _ (fun p => (models p.1).discharge lanes (two p.2)))

end
end Whiteout.FiatShamir.ScalarModel
