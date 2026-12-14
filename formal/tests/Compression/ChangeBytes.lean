import ProtogaLattice.Claims.Compression.Nightstream.JointChange
import tests.Meta.AxiomAudit

/-! # DR-039. Serialized change, explicit security budgets and original proof bytes -/

namespace ProtogaLattice.Tests.ChangeBytes

open Akita.K30.Change Akita.K30.Change.Live.Serialized
open Akita.K30 (Supply)
open Exec
open scoped BigOperators

set_option maxRecDepth 16384
set_option synthInstance.maxSize 512
set_option maxHeartbeats 1600000
attribute [local instance] Circuit.fact_nonSquare_v1 Akita.K30.fieldAlgebra Akita.K30.quadratic
attribute [local instance low] Classical.propDecidable

def V1ChangeBytesTen : Prop :=
  ∀ {Tape Coin : Type} [Fintype Tape] [Nonempty Tape] [Fintype Coin] [Nonempty Coin]
    (b : Live.Setup) (p : ∀ a, Supply → Tape → Compact.Experiment
      (b.programs.deploy a) (Body b) Compact.TypedReply Live.Serialized.Submission)
    (P : Pool b Tape Coin),
    (∀ a s z, (p a s z).Bound 1048576 1048576) →
    (𝔼 a, ∑ i, advantage (b.programs.deploy a) (reader b) (family b p a) i) ≤ 1 / 4096 →
    (∀ y : Fold.Plan P.typed, ∀ c k, ∃ code,
      (𝔼 a, Fold.fraction b.programs c a (reader b) b.registration.guard
        (family b p) P.typed y k code) ≤ 1 / 524288) →
    (∀ y : Fold.Plan P.typed, (𝔼 d, mean b.programs
      (Fold.binding b.programs (reader b) (family b p) P.typed y d)) ≤ 1 / 8192) →
    (∀ y : Fold.Plan P.typed, (𝔼 d, mean b.programs
      (Fold.collision b.programs (reader b) (family b p) P.typed y d)) ≤ 1 / 8192) →
    (∀ y : Fold.Plan P.typed, (𝔼 d, mean b.programs
      (Fold.endpoint b.programs b.registration (reader b) (family b p) P.typed y d)) ≤ 1 / 8192) →
    ∃ y : Fold.Plan P.typed,
      probability b p (fun a _ v => ¬ ∃ ws, b.registration.Receipt a v.packet.last ws) ≤
        jointFailure b p P y all ∧
      jointFailure b p P y all ≤ 1 / 2^200 + 657 / 1048576 ∧
      (1 : ℝ) / 2^200 + 657 / 1048576 < 1 / 1024 ∧
      (∀ f : Seed → Supply → Compact.Reading Parsed → Prop,
        probability b p f = recoveredMass b p P y f + jointFailure b p P y f ∧
        0 ≤ jointFailure b p P y f ∧ jointFailure b p P y f ≤ jointFailure b p P y all) ∧
      Recovers b p P y ∧
      (∀ a s z, Resources (b.programs.deploy a) (reader b) s (family b p a s z)) ∧
      ∀ d a s r t, Fold.calls b.programs (reader b) (family b p) P.typed y d a s r t ≤ 8

theorem v1ChangeBytesTen : V1ChangeBytesTen := by
  intro Tape Coin _ _ _ _ b p P budget akita step msis hash roots
  have h := Claims.Nightstream.change_bytes_ten b p P budget
    (by rw [Fold.matrixRisk]; norm_num; exact akita)
    ((Fold.knowledge_iff ..).mpr (by norm_num at step ⊢; exact step))
    (by norm_num; exact msis) (by norm_num; exact hash) (by norm_num; exact roots)
  obtain ⟨y, bad, loss, _, split, receipt, work, calls⟩ := h
  exact ⟨y, bad, by norm_num at loss ⊢; exact loss, by norm_num,
    split, receipt, work, calls⟩

variable (b : Live.Setup) (a : Seed) (s : Supply)

example : Compact.Causal (config b a s) := causal b a s

example (v : Live.Serialized.Submission) (p : Parsed)
    (ok : parse b v = some p) : p.original = v ∧ v.proof.data.toList = p.x.bytes :=
  ⟨original_eq ok, (parsed ok).2.1⟩

example {Tape Coin : Type} (p : Adversary b Tape) (P : Pool b Tape Coin)
    (y : Fold.Plan P.typed) (result : Recovers b p P y) (d : Fold.Draw Coin) (r : Bank b Tape)
    (t : Coins (b.programs.deploy a) (Body b))
    (ok : Live.Serialized.recovered b p P y all d a s r t) :
    let ws := histories b p P y d a s r t
    (∀ c, (ws c).length = 3) ∧
    (∀ j, let calls := fun i => b.registration.read ws i j
      ∃ widths : Register.Widths calls,
        Register.Matches (![Register.a, Register.b, Register.c] j) calls widths) := by
  obtain ⟨_, _, _, _, _, _, _, _, _, lengths, spends⟩ :=
    result all d a s r t ok
  exact ⟨lengths, spends⟩

open Akita.K30 (maxStages)
open Akita.Fresh24.Factored.Small.Ideal Wire
open NightstreamFPrime.Spec.Compression.Akita

variable (p : Parsed) (u : Compact.Answers)
local notation "cfg" => (config b a s)
theorem retains_nonces (k : Compact.Index) (j : ℕ) (hj : j ≤ k.val) :
    let page := Compact.page (Compact.address cfg p k u).base j
    page.body.2 = (p.opening.atStage j).work ∧
      (reader b).nonce page.body = (p.opening.atStage j).response.val := by
  have le : k.val ≤ maxStages := by unfold maxStages; omega
  have h : j ≤ (Pages.request maxStages (p.page b a s u) k.val).rest.length := by
    rw [Pages.rank _ le]; exact hj
  dsimp only [Compact.address, Compact.masked, config]
  rw [Compact.page_mapKey _ _ h, Compact.page_request _ le hj, Parsed.page_eq _ _ _ _ _ j (by omega)]
  exact ⟨rfl, Opening.pages_nonce ..⟩

theorem digest_visibility (k : Compact.Index) :
    let addr := Compact.address cfg p k u
    addr.tagT = (if 641 ≤ k.val then some p.tagT else none) ∧
    addr.tagE = (if 734 ≤ k.val then some p.tagE else none) := by
  have le : k.val ≤ maxStages := by unfold maxStages; omega
  simp only [Compact.address, Compact.masked, Pages.rank _ le, config, and_self]

theorem terminal_preimages (q : Script b a) (fs : Oracle b a) (hash : Compact.Hash) (v : Compact.Reading Parsed)
    (found : (run b a s q).eval fs hash = some v) (ok : Verifies b a s v) :
    v.packet.original = q.eval fs hash ∧
    v.packet.tagE = hash (.inl (v.packet.lastE v.answers)) ∧
    v.packet.tagT = hash (.inr (v.packet.lastT s v.answers)) ∧
    ∀ k, v.answers k = fs (Compact.address cfg v.packet k v.answers) := by
  obtain ⟨hp, _, he, ht⟩ := Compact.original_read cfg q fs hash found
  obtain ⟨_, _, _, e, t, _⟩ := ok
  refine ⟨original_eq hp, e.symm.trans (he.trans ?_), t.symm.trans (ht.trans ?_),
    fun k => (Compact.asked cfg q fs hash (causal b a s) found k).1⟩
  · dsimp only [Compact.blocks,config]
    rw [Parsed.page_eq _ _ _ _ _ 735 le_rfl, Parsed.eOf _ _ _ _ _ _ _ _ _ (by decide)]
  · dsimp only [Compact.blocks,config]
    rw [Parsed.page_eq _ _ _ _ _ 735 le_rfl, Parsed.tOf _ _ _ _ _ _ _ _ _ (by decide)]

end ProtogaLattice.Tests.ChangeBytes

#audit_axioms ProtogaLattice.Tests.ChangeBytes.v1ChangeBytesTen
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.accepted
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.causal
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.clean_split
#audit_axioms ProtogaLattice.Akita.K30.Change.Live.Serialized.receipt
#audit_axioms ProtogaLattice.Tests.ChangeBytes.retains_nonces
#audit_axioms ProtogaLattice.Tests.ChangeBytes.digest_visibility
#audit_axioms ProtogaLattice.Tests.ChangeBytes.terminal_preimages
