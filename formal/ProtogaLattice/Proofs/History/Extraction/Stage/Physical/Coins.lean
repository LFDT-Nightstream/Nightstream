import ProtogaLattice.Proofs.History.Extraction.Stage.Coins.Normalization
import ProtogaLattice.Proofs.History.Extraction.Stage.Tape.Extent

/-! # Using the extractor machine's private bits in HyperNova Lemma 18

The next stage receives the physical bits supplied to the machine on its parent's
actual tape encoding. An equivalence to a different extractor's typed coins is used
only to transfer uniform probabilities in Definition 7.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StagePhysicalCoins

open Protocols.IVC StageCoinNormalization

variable {T : Types}

abbrev Answer (T : Types) := T.RunningWitness × T.FreshWitness ⊕ T.Break

structure Machine (p : MachineProfile) (wire : StageWire T) (A : NifsAdversary T) (k : ℕ) where
  run : Run (fun _ => k)
  admitted : p.Admits (fun _ => k) run
  answer : A.Tape → Bits k → Answer T
  computes : ∀ t r, run ((wire.tape A.Tape).encode t) r = wire.opening.encode (answer t r)

variable {p : MachineProfile} {wire : StageWire T} {A : NifsAdversary T} {k : ℕ}

def Machine.extractor (M : Machine p wire A k) : NifsExtractor A where
  Coins := Bits k
  run := M.answer

def Efficient (p : MachineProfile) (wire : StageWire T) (A : NifsAdversary T) (E : NifsExtractor A) : Prop :=
  ∃ (k : ℕ) (M : Machine p wire A k), E = M.extractor

theorem ordinary {E : NifsExtractor A} (h : Efficient p wire A E) : extractorEfficient p wire A E := by
  obtain ⟨k,M,rfl⟩ := h
  exact ⟨k,Equiv.refl _,M.run,M.admitted,M.computes⟩

theorem from_ordinary {E : NifsExtractor A} (h : extractorEfficient p wire A E) :
    ∃ (k : ℕ) (M : Machine p wire A k) (coins : Bits k ≃ E.Coins),
      ∀ t r, M.answer t r = E.run t (coins r) := by
  obtain ⟨k,coins,run,adm,correct⟩ := h
  exact ⟨k,⟨run,adm,fun t r => E.run t (coins r),correct⟩,coins,fun _ _ => rfl⟩

theorem answer_eq (M N : Machine p wire A k)
    (same : ∀ t r, M.run ((wire.tape A.Tape).encode t) r = N.run ((wire.tape A.Tape).encode t) r)
    (t : A.Tape) (r : Bits k) : M.answer t r = N.answer t r :=
  StageTapeExtent.encode_injective wire.opening ((M.computes t r).symm.trans ((same t r).trans (N.computes t r)))

/-- Machines agreeing on each supplied parent tape and private bit string give the
same encoded stage record on each child tape, including the same malicious report. -/
theorem child_record (S : Scheme T) (R : Relations T) (st : Stage T T.RunningWitness)
    (M N : Machine p wire st.nifs k)
    (same : ∀ t r, M.run ((wire.tape st.Tape).encode t) r = N.run ((wire.tape st.Tape).encode t) r)
    (u : st.Tape × Bits k) :
    let left := st.next S R M.extractor
    let right := st.next S R N.extractor
    wire.stage.encode (left.claim u,left.pending u) = wire.stage.encode (right.claim u,right.pending u) := by
  change wire.stage.encode (_, (st.pending u.1).advance S R (M.answer u.1 u.2)) =
    wire.stage.encode (_, (st.pending u.1).advance S R (N.answer u.1 u.2))
  rw [answer_eq M N same u.1 u.2]
  rfl

open Classical in
theorem event_count (M : Machine p wire A k) (E : NifsExtractor A) (coins : Bits k ≃ E.Coins)
    (same : ∀ t r, M.answer t r = E.run t (coins r)) (event : A.Tape → Answer T → Prop) :
    (Finset.univ.filter fun u : A.Tape × Bits k => event u.1 (M.answer u.1 u.2)).card =
      (Finset.univ.filter fun u : A.Tape × E.Coins => event u.1 (E.run u.1 u.2)).card := by
  let e := Equiv.prodCongr (Equiv.refl A.Tape) coins
  rw [← Finset.card_map e.toEmbedding,Finset.map_filter,Finset.map_univ_equiv]
  congr 1
  ext u
  simp [e,same]

open Classical in
theorem event_rate (M : Machine p wire A k) (E : NifsExtractor A) (coins : Bits k ≃ E.Coins)
    (same : ∀ t r, M.answer t r = E.run t (coins r)) (event : A.Tape → Answer T → Prop) :
    ((Finset.univ.filter fun u : A.Tape × Bits k => event u.1 (M.answer u.1 u.2)).card : ℝ) /
      Fintype.card (A.Tape × Bits k) =
      ((Finset.univ.filter fun u : A.Tape × E.Coins => event u.1 (E.run u.1 u.2)).card : ℝ) /
        Fintype.card (A.Tape × E.Coins) := by
  rw [event_count M E coins same event,Fintype.card_congr (Equiv.prodCongr (Equiv.refl A.Tape) coins)]

/-- For the same admitted fold adversaries and error, ordinary Assumption 1 is equivalent
to Assumption 1 with the implementing machine's literal private bit string. -/
theorem assumption_iff (S : Scheme T) (R : Relations T) (adm : NifsAdversary T → Prop) (ε : ℝ) :
    Assumption1 S R adm (extractorEfficient p wire) ε ↔ Assumption1 S R adm (Efficient p wire) ε := by
  classical
  constructor
  · intro h A ok
    obtain ⟨E,eff,error⟩ := h A ok
    obtain ⟨k,M,coins,same⟩ := from_ordinary eff
    refine ⟨M.extractor,⟨k,M,rfl⟩,?_⟩
    have count := event_count M E coins same (fun t o => ∃ c, A.claim t = some c ∧ c.Accepted S R ∧ ¬ c.Extracted R o)
    change ((M.extractor.failures S R).card : ℝ) ≤ ε * Fintype.card (A.Tape × Bits k)
    have counts : (M.extractor.failures S R).card = (E.failures S R).card := by
      convert count using 1 <;> congr 1 <;> unfold NifsExtractor.failures
      all_goals congr 2
    rw [counts,
      Fintype.card_congr (Equiv.prodCongr (Equiv.refl A.Tape) coins)]
    exact error
  · intro h A ok
    obtain ⟨E,eff,error⟩ := h A ok
    exact ⟨E,ordinary eff,error⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.StagePhysicalCoins
