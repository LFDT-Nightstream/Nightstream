import ProtogaLattice.Proofs.History.Extraction.Stage.Physical.Fiber

/-!
# Missing histories averaged over the decoded applications

HyperNova Lemma 18 and `Chain.card_claim`. The terminal comparison for each accepted
application uses the original attack tapes as its root. Each seed and each original
tape keeps its probability in the adaptive machine experiment.
-/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.DecodedHistoryLoss

open Protocols.IVC OutputSupport DecodedStageClosure Finset
open AdaptiveScopedClosure (ClaimAt Wires)

variable (wire : Wire) (d : ℕ) {bits : ℕ → ℕ} (A : Run bits) (z : Seed) (a : Application)

def bad (r : Tape bits z) := HistorySelection.unattainable d wire (List.ofFn z) (A (seedBits (List.ofFn z)) r)

def impossible (c : ClaimAt z a) := clearAccepts a (List.ofFn z) c ∧
  ¬ ∃ ws, (Extraction.history ws).Valid (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) c

abbrev FiberChain (h : (tapes wire d A z a).Nonempty) :=
  Chain (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))
    ((adversary wire d A z a h).stage (a.scheme (List.ofFn z)) fun _ _ w => w) (min d 64)

noncomputable def breakRate {h : (tapes wire d A z a).Nonempty} (ch : FiberChain wire d A z a h) : ℚ :=
  ((ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))).card : ℚ) / Fintype.card ch.last.Tape

theorem root_iff (h : (tapes wire d A z a).Nonempty) (r : (adversary wire d A z a h).Tape) :
    bad wire d A z r.val ↔ impossible z a ((adversary wire d A z a h).claim r) := by
  have ok := claim_ok wire d A z a h r
  constructor
  · rintro ⟨a',c',read,_,_,absent⟩
    cases Option.some.inj (read.symm.trans ok.1)
    exact ⟨ok.2.2,absent⟩
  · intro hc
    exact ⟨a,_,ok.1,ok.2.1,hc.1,hc.2⟩

open Classical in
theorem fiber {h : (tapes wire d A z a).Nonempty} (ch : FiberChain wire d A z a h) (ε : ℚ)
    (loss : ((ch.last.missingWitness (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) (clearAccepts a (List.ofFn z))).card : ℝ) ≤
      (min d 64) * (ε : ℝ) * Fintype.card ch.last.Tape + (ch.last.validBreaks (a.scheme (List.ofFn z)) (a.relation (List.ofFn z))).card) :
    (((tapes wire d A z a).filter (bad wire d A z)).card : ℚ) ≤
      (tapes wire d A z a).card * ((min d 64) * ε + breakRate wire d A z a ch) := by
  let root := (adversary wire d A z a h).stage (a.scheme (List.ofFn z)) fun _ _ w => w
  have count : (univ.filter fun r : root.Tape => impossible z a (root.claim r)).card =
      ((tapes wire d A z a).filter (bad wire d A z)).card := by
    change (univ.filter fun r : ↥(tapes wire d A z a) => impossible z a ((adversary wire d A z a h).claim r)).card = _
    have eq := Finset.filter_congr (s := (univ : Finset ↥(tapes wire d A z a)))
      (fun r _ => (root_iff wire d A z a h r).symm)
    rw [eq]
    rw [univ_eq_attach,filter_attach (bad wire d A z) (tapes wire d A z a),card_map,card_attach]
  have marginal := ch.card_claim (impossible z a)
  change ((univ.filter fun r => impossible z a (ch.last.claim r)).card : ℝ) * Fintype.card root.Tape =
    ((univ.filter fun r => impossible z a (root.claim r)).card : ℝ) * Fintype.card ch.last.Tape at marginal
  rw [count] at marginal
  have rootSize : Fintype.card root.Tape = (tapes wire d A z a).card := Fintype.card_coe _
  rw [rootSize] at marginal
  have subset : univ.filter (fun r => impossible z a (ch.last.claim r)) ⊆
      ch.last.missingWitness (a.scheme (List.ofFn z)) (a.relation (List.ofFn z)) (clearAccepts a (List.ofFn z)) := by
    intro r hr
    obtain ⟨ok,absent⟩ := (mem_filter.mp hr).2
    exact mem_filter.mpr ⟨mem_univ _,ok,fun ⟨ws,_,valid⟩ => absent ⟨ws,valid⟩⟩
  have bound := (Nat.cast_le (α := ℝ).mpr (card_le_card subset)).trans loss
  have positive : (0 : ℝ) < Fintype.card ch.last.Tape := by exact_mod_cast Fintype.card_pos
  unfold breakRate
  apply Rat.cast_le (K := ℝ) |>.mp
  push_cast
  field_simp [positive.ne']
  push_cast at bound
  nlinarith [mul_le_mul_of_nonneg_right bound (Nat.cast_nonneg (α := ℝ) (tapes wire d A z a).card)]

open Classical in
noncomputable def apps : Finset Application :=
  univ.biUnion fun r : Tape bits z =>
    (((wire.statement (List.ofFn z)).decode (A (seedBits (List.ofFn z)) r)).map Sigma.fst).toFinset

theorem mem_apps {r : Tape bits z} (h : r ∈ tapes wire d A z a) : a ∈ apps wire A z := by
  classical
  obtain ⟨c,read,_,_⟩ := (mem_tapes wire d A z a r).mp h
  unfold reads at read
  simp only [apps,mem_biUnion,mem_univ,true_and,Option.mem_toFinset,Option.mem_def]
  exact ⟨r,by rw [read]; rfl⟩

theorem weight_le :
    ∑ a ∈ apps wire A z, (tapes wire d A z a).card ≤ Fintype.card (Tape bits z) := by
  classical
  rw [← card_biUnion]
  · exact card_le_univ _
  · intro a _ b _ ne
    exact disjoint_left.mpr fun _ ha hb => ne (same_application wire d A z ha hb)

open Classical in
theorem bad_le_sum : (univ.filter (bad wire d A z)).card ≤
    ∑ a ∈ apps wire A z, ((tapes wire d A z a).filter (bad wire d A z)).card := by
  apply (card_le_card _).trans card_biUnion_le
  intro r hr
  obtain ⟨a,c,read,within,ok,_⟩ := (mem_filter.mp hr).2
  have member := (mem_tapes wire d A z a r).mpr ⟨c,read,within,ok⟩
  exact mem_biUnion.mpr ⟨a,mem_apps wire d A z a member,mem_filter.mpr ⟨member,(mem_filter.mp hr).2⟩⟩

variable (attack ext : MachineProfile) (sw : Wires) (ε : ℚ)
    (fold : AdaptiveScopedClosure.Knowledge wire attack (min d 64) sw ext (ε : ℝ)) (adm : attack.Admits bits A)

noncomputable def selected (h : (tapes wire d A z a).Nonempty) : FiberChain wire d A z a h :=
  (StagePhysicalCoins.fiber wire d A z a attack ext sw (ε : ℝ) fold adm h).choose

theorem selected_physical (h : (tapes wire d A z a).Nonempty) :
    (selected wire d A z a attack ext sw ε fold adm h).Efficient (StagePhysicalCoins.Efficient ext (AdaptiveScopedClosure.Indexed sw z a)) :=
  (StagePhysicalCoins.fiber wire d A z a attack ext sw (ε : ℝ) fold adm h).choose_spec.1

open Classical in
noncomputable def rate : ℚ :=
  if h : (tapes wire d A z a).Nonempty then
    breakRate wire d A z a (selected wire d A z a attack ext sw ε fold adm h)
  else 0

open Classical in
theorem weighted_fiber :
    (((tapes wire d A z a).filter (bad wire d A z)).card : ℚ) ≤ (tapes wire d A z a).card *
      ((min d 64)*ε + rate wire d A z a attack ext sw ε fold adm) := by
  by_cases h : (tapes wire d A z a).Nonempty
  · rw [rate,dite_eq_left h]
    exact fiber wire d A z a _ ε (StagePhysicalCoins.fiber wire d A z a attack ext sw (ε : ℝ) fold adm h).choose_spec.2
  · simp [Finset.not_nonempty_iff_eq_empty.mp h]

noncomputable def seedCharge : ℚ :=
  (∑ a ∈ apps wire A z, (tapes wire d A z a).card * rate wire d A z a attack ext sw ε fold adm) /
    Fintype.card (Tape bits z)

open Classical in
theorem seed_loss (nonneg : 0 ≤ ε) :
    ((univ.filter (bad wire d A z)).card : ℚ) / Fintype.card (Tape bits z) ≤
      (min d 64)*ε + seedCharge wire d A z attack ext sw ε fold adm := by
  let n := Fintype.card (Tape bits z)
  let err : ℚ := (min d 64)*ε
  have positive : 0 < (n : ℚ) := by exact_mod_cast Fintype.card_pos
  have cost : 0 ≤ err := mul_nonneg (Nat.cast_nonneg _) nonneg
  have cover : ((univ.filter (bad wire d A z)).card : ℚ) ≤
      ∑ a ∈ apps wire A z, (((tapes wire d A z a).filter (bad wire d A z)).card : ℚ) := by
    exact_mod_cast bad_le_sum wire d A z
  have weight : (∑ a ∈ apps wire A z, ((tapes wire d A z a).card : ℚ)) ≤ n := by
    exact_mod_cast weight_le wire d A z
  have bounds := cover.trans (sum_le_sum fun a _ => weighted_fiber wire d A z a attack ext sw ε fold adm)
  simp only [mul_add,sum_add_distrib,← sum_mul] at bounds
  unfold seedCharge
  change _ / (n : ℚ) ≤ err + _ / n
  apply (div_le_iff₀ positive).mpr
  rw [add_mul,div_mul_cancel₀ _ positive.ne',mul_comm err]
  exact bounds.trans (add_le_add_left (mul_le_mul_of_nonneg_right weight cost) _)

noncomputable def charge : ℚ :=
  (∑ z : Seed, seedCharge wire d A z attack ext sw ε fold adm) / Fintype.card Seed

open Classical in
theorem unattainable_le (nonneg : 0 ≤ ε) :
    evidenceChance 32 A (HistorySelection.unattainable d wire) ≤
      (min d 64)*ε + charge wire d A attack ext sw ε fold adm := by
  have row (z : Seed) := seed_loss wire d A z attack ext sw ε fold adm nonneg
  simp only [Fintype.card_fun,Fintype.card_bool,Fintype.card_fin,Nat.cast_pow,Nat.cast_ofNat] at row
  unfold evidenceChance charge
  apply (div_le_div_of_nonneg_right (sum_le_sum fun z _ => row z) (Nat.cast_nonneg _)).trans_eq
  rw [sum_add_distrib,Finset.sum_const,nsmul_eq_mul,card_univ,add_div]
  have pos : (Fintype.card Seed : ℚ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  rw [mul_div_cancel_left₀ _ pos]

/-- The charged pre-setup table reports a history on the original attack tapes. Its
failure probability includes the weighted valid evidence of the selected chains. -/
theorem machine (nonneg : 0 ≤ ε) : ∃ E : Run (fun _ => 0),
    (HistorySelection.profile (min d 64) wire attack).Admits (fun _ => 0) E ∧
    advantage 32 (missingHistory wire d) A E ≤ (min d 64)*ε + charge wire d A attack ext sw ε fold adm := by
  obtain ⟨E,cost,eq⟩ := HistorySelection.machine (min d 64) wire attack A adm
  have same : HistorySelection.unattainable d wire = HistorySelection.unattainable (min d 64) wire :=
    funext fun seed => funext fun raw => propext (ClearVerifierDepth.unattainable_iff wire d seed raw)
  rw [ClearVerifierDepth.missing_eq wire d]
  rw [← same] at eq
  exact ⟨E,cost,eq.le.trans (unattainable_le wire d A attack ext sw ε fold adm nonneg)⟩

theorem adaptive (nonneg : 0 ≤ ε) (δ : ℚ)
    (breaks : ∀ (b : ℕ → ℕ) (prover : Run b) (ok : attack.Admits b prover),
      charge wire d prover attack ext sw ε fold ok ≤ δ) :
    ∀ (b : ℕ → ℕ) (prover : Run b), attack.Admits b prover →
      ∃ (e : ℕ → ℕ) (E : Run e), (HistorySelection.profile (min d 64) wire attack).Admits e E ∧
        advantage 32 (missingHistory wire d) prover E ≤ (min d 64)*ε + δ := by
  intro b prover ok
  obtain ⟨E,cost,loss⟩ := machine wire d prover attack ext sw ε fold ok nonneg
  exact ⟨_,E,cost,loss.trans (add_le_add_right (breaks b prover ok) _)⟩

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.DecodedHistoryLoss
