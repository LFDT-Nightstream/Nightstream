import ProtogaLattice.Spec.IVC.Scheme.Construction2
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# DR-018's Lemma 17: the reverse extraction fails on at most an `n ε + δ` share

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, items 3 and 5, and
`paper/decisions/DR-028-akita-compression.md`, unit C4. HyperNova (Kothapalli and Setty), Appendix
H.3, Lemma 18, supplies the reverse extraction argument. This version uses Construction 2 over
one function (`Construction2.lean`) with a decider whose extractor gives `U_{n+1}`'s witness, as DR-021 generalized it on branch `claude/compression-fuzz`
(`1e99e6b`). SuperNeo's `Export/Stage1/HyperNovaVisitedSecurity.lean` proves it over probability
distributions with a hash collision as an event; here the tapes are uniform over finite types and
a collision is an output, so the proof is a count.

* `Pending.Good k c p`: the invariant of the extraction with `k` stages left. A finished extraction
  is valid for the claim. A pending fold of `u_i` into `U_i` has `1 ≤ i ≤ k`, starts from the claim's
  `z_0`, has taken `i − 1` folds and is accepted, `u_i` carries `hash(vk, i, z_0, z_i, U_i)`, and its
  witnesses `ω_i, …, ω_{n−1}` are valid along the run from `z_i` and take it to `z_n`.
* `good_start`: a claim of at most `k` steps accepted with the extractor's witness of `U_{n+1}` in
  the running relation starts good with `k` stages left. `start_fold`: an accepted claim of at
  least one step starts at the fold of `u_n` into `U_n`.
* `good_advance`: under `CircuitSound`, a good fold stays good with one stage fewer whenever the
  extractor's output is the witnesses of both instances or a break. The fresh witness reads as `F'`
  at the step before; its output preimage is the pending one, which extends the history by a
  witness valid at the step's state or ends it at the base case, or another one with the same hash,
  which ends it with a collision. `advance_good` is its core, which does not read the fold's
  acceptance, and `good_startSplit` the start of a final proof decided before its last fold: a
  claim of at most `k + 1` steps accepted with the extractor's witnesses of `U_n` and `u_n` starts
  good with `k` stages left.
* `Stage.bad acc k`: the tapes whose claim meets the acceptance `acc` and whose extraction is not
  good. A stage's bad
  tapes lie among the bad tapes before it, on every coin, and its extractor's failures
  (`card_bad_next`), so each stage adds at most `ε` to their share.
* `Scheme.knowledgeSound`: Lemma 17's statement (`Scheme.KnowledgeSound`). The first stage's bad
  tapes are among those where the decider accepts and the extractor's witness fails, at most a `δ`
  share (`DeciderSound`), `n` stages add at most `n ε`, and with no stage left a good extraction is
  finished and valid. `Scheme.knowledgeSoundSplit` is the same for `AcceptsSplit`
  (`Scheme.KnowledgeSoundSplit`), with `n` stages for claims of at most `n + 1` steps.
* `Scheme.accepts_mono`, `deciderSound_clear`: a final check on a witness in the clear that
  implies the running relation is sound with `δ = 0` for every adversary, so DR-018's Lemma 17 is
  the instance `δ = 0`.
* `DeciderSound.mono`, `DeciderSoundSplit.mono`, `Chain.card_claim`: a decider's error only grows,
  and a chain's last stage holds each claim of its first on the same share of its tapes.
* `card_unreached_le`: on any stage, the accepted claims of runs that no witnesses reach are among
  its failures and the tapes whose extraction ended in a collision or a break.
-/

namespace ProtogaLattice.Protocols.IVC

open Finset

variable {T : Types} (S : Scheme T) (R : Relations T) {P : Type}

namespace Pending

/-- The extraction's invariant with `k` stages left, for the claim `c`. A finished extraction is
valid. A pending fold `fold i z0 zi ws f` has `1 ≤ i ≤ k`, `z_0` the claim's, `i − 1` folds taken by
`U_i` and an accepted fold, `u_i` carrying `hash(vk, i, z_0, z_i, U_i)`, and `ω_i, …, ω_{n−1}` valid
along the run from `z_i` and taking it to `z_n` in `n − i` steps. -/
def Good (k : ℕ) (c : Claim T P) : Pending T → Prop
  | .done e => e.Valid S R c
  | .fold i z0 zi ws f => 1 ≤ i ∧ i ≤ k ∧ z0 = c.z0 ∧ f.folds + 1 = i ∧ f.Accepted S R ∧
      S.out f.fresh = S.hash ⟨S.key, i, z0, zi, f.running⟩ ∧ ws.length + i = c.steps ∧
      S.ValidRun zi ws ∧ ws.foldl S.step zi = c.zn

variable {S R}

/-- With no stage left, a good extraction is finished and valid. -/
theorem Good.valid {c : Claim T P} {p : Pending T} (h : p.Good S R 0 c) : p.Valid S R c := by
  cases p with
  | done e => exact h
  | fold i _ _ _ _ => exact absurd (h.1.trans h.2.1) (by omega)

/-- A claim of at most `k` steps that is accepted with the decider's extractor's witness of
`U_{n+1}` in the running relation starts good with `k` stages left. -/
theorem good_start {ext : ℕ → T.Running → P → T.RunningWitness} {c : Claim T P} {k : ℕ}
    (hc : S.Accepts (fun n U p => R.running n U (ext n U p)) c) (hk : c.steps ≤ k) :
    (start S ext c).Good S R k c := by
  obtain ⟨n, z0, zn, proof⟩ := c
  cases proof with
  | none =>
    obtain ⟨hn, hz⟩ := hc
    exact ⟨hn.symm, trivial, hz.symm⟩
  | some p =>
    obtain ⟨hn, hout, U, hv, hd⟩ := hc
    simp only [start, hv]
    refine ⟨hn, hk, rfl, Nat.sub_add_cancel hn, ⟨hv, ?_⟩, hout, by simp, trivial, rfl⟩
    rw [Nat.sub_add_cancel hn]
    exact hd

/-- An accepted claim of at least one step starts the reverse extraction at the fold of `u_n` into
`U_n`. -/
theorem _root_.ProtogaLattice.Protocols.IVC.Pending.start_fold {T : Types} {S : Scheme T}
    {P : Type} {decide : ℕ → T.Running → P → Prop} {c : Claim T P} (hc : S.Accepts decide c)
    (ext : ℕ → T.Running → P → T.RunningWitness) (hn : 0 < c.steps) :
    ∃ f, Pending.start S ext c = .fold c.steps c.z0 c.zn [] f := by
  obtain ⟨n, z0, zn, proof⟩ := c
  cases proof with
  | none => exact absurd hc.1 (by simp only at hn ⊢; omega)
  | some p =>
    obtain ⟨-, -, U, hv, -⟩ := hc
    exact ⟨_, by simp only [Pending.start, hv]; rfl⟩

/-- The core of `good_advance`: a pending fold of `u_i` into `U_i` with `i ≤ k + 1`, the claim's
`z_0`, `i − 1` folds, `u_i` carrying `hash(vk, i, z_0, z_i, U_i)` and witnesses `ω_i, …, ω_{n−1}`
valid along the run from `z_i` to `z_n`, advanced on an output of the extractor that is the
witnesses of both instances or a break, is good with `k` stages left. The fold's acceptance is not
read. -/
theorem advance_good (hC : S.CircuitSound R) {k : ℕ} {c : Claim T P} {i : ℕ} {z0 zi : T.State}
    {ws : List T.Witness} {f : FoldClaim T} {o : T.RunningWitness × T.FreshWitness ⊕ T.Break}
    (hik : i ≤ k + 1) (hz0 : z0 = c.z0) (hfi : f.folds + 1 = i)
    (hhash : S.out f.fresh = S.hash ⟨S.key, i, z0, zi, f.running⟩)
    (hlen : ws.length + i = c.steps) (hvalid : S.ValidRun zi ws) (hfold : ws.foldl S.step zi = c.zn)
    (hext : f.Extracted R o) :
    ((Pending.fold i z0 zi ws f).advance S R o).Good S R k c := by
  cases o with
  | inr b => exact hext
  | inl Ww =>
    obtain ⟨W, w⟩ := Ww
    obtain ⟨hW, hw⟩ := hext
    obtain ⟨⟨hω, hz, hx, hcase⟩, hu⟩ := hC _ _ hw
    simp only [advance]
    split_ifs with heq h0
    · simp only [Input.next, HashInput.mk.injEq] at heq
      obtain ⟨-, hit, hiz, hzN, -⟩ := heq
      rcases hcase with ⟨-, hzi, -⟩ | ⟨hpos, -⟩
      · refine ⟨by simp; omega, ⟨?_, ?_⟩, ?_⟩
        · rw [← hz0, ← hiz, ← hzi]
          exact hω
        · rw [← hz0, ← hiz, ← hzi, ← hz, hzN]
          exact hvalid
        · rw [List.foldl_cons, ← hz0, ← hiz, ← hzi, ← hz, hzN, hfold]
      · omega
    · simp only [Input.next, HashInput.mk.injEq] at heq
      obtain ⟨hkey, hit, hiz, hzN, hU⟩ := heq
      rcases hcase with ⟨h0', -⟩ | ⟨hpos, hprior, hfv⟩
      · exact absurd h0' h0
      refine ⟨hpos, by omega, hz0, by dsimp only; omega, ⟨?_, ?_⟩, ?_, ?_, ⟨hω, ?_⟩, ?_⟩
      · rw [← hkey, hfv, hU]
      · have hf : f.folds = (R.read w).1.iteration := by omega
        show R.running ((R.read w).1.iteration - 1 + 1) f.running W
        rw [Nat.sub_add_cancel hpos, ← hf]
        exact hW
      · rw [hprior]
        simp only [Input.prior, hkey, hiz]
      · simp only [List.length_cons]
        omega
      · rw [← hz, hzN]
        exact hvalid
      · rw [List.foldl_cons, ← hz, hzN, hfold]
    · refine ⟨Ne.symm heq, ?_⟩
      rw [← hhash, hu, hx]

/-- Under `CircuitSound`, a good extraction with `k + 1` stages left stays good with `k` after the
next stage, when the extractor's output for its pending fold is the witnesses of both instances or
a break. -/
theorem good_advance (hC : S.CircuitSound R) {k : ℕ} {c : Claim T P} {p : Pending T}
    {o : T.RunningWitness × T.FreshWitness ⊕ T.Break} (hp : p.Good S R (k + 1) c)
    (ho : ∀ i z0 zi ws f, p = .fold i z0 zi ws f → f.Extracted R o) :
    (p.advance S R o).Good S R k c := by
  cases p with
  | done e => exact hp
  | fold i z0 zi ws f =>
    obtain ⟨-, hik, hz0, hfi, -, hhash, hlen, hvalid, hfold⟩ := hp
    exact advance_good hC hik hz0 hfi hhash hlen hvalid hfold (ho _ _ _ _ _ rfl)

/-- A claim of at most `k + 1` steps that `AcceptsSplit` accepts with the extractor's witnesses of
`U_n` and `u_n` in their relations starts good with `k` stages left. -/
theorem good_startSplit (hC : S.CircuitSound R)
    {ext : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness} {c : Claim T P}
    {k : ℕ}
    (hc : S.AcceptsSplit (fun n U u p => R.running (n - 1) U (ext n U u p).1 ∧
      R.fresh u (ext n U u p).2) c) (hk : c.steps ≤ k + 1) :
    (startSplit S R ext c).Good S R k c := by
  obtain ⟨n, z0, zn, proof⟩ := c
  cases proof with
  | none =>
    obtain ⟨hn, hz⟩ := hc
    exact ⟨hn.symm, trivial, hz.symm⟩
  | some p =>
    obtain ⟨hn, hout, hW, hw⟩ := hc
    exact advance_good (c := ⟨n, z0, zn, some p⟩) (ws := [])
      (f := ⟨n - 1, p.running, p.fresh, p.proof, p.running, (ext n p.running p.fresh p.decider).1⟩)
      (o := .inl ((ext n p.running p.fresh p.decider).1, (ext n p.running p.fresh p.decider).2))
      hC hk rfl (Nat.sub_add_cancel hn) hout (by simp) trivial rfl ⟨hW, hw⟩

end Pending

namespace Stage

variable (acc : Claim T P → Prop)

open Classical in
/-- The tapes whose claim meets the acceptance `acc` and whose extraction is not good with `k`
stages left. -/
noncomputable def bad (k : ℕ) (st : Stage T P) : Finset st.Tape :=
  univ.filter fun t => acc (st.claim t) ∧ ¬ (st.pending t).Good S R k (st.claim t)

/-- With no stage left, the failures are bad tapes. -/
theorem failures_subset_bad (st : Stage T P) : st.failuresOf S R acc ⊆ st.bad S R acc 0 := by
  intro t ht
  simp only [failuresOf, bad, mem_filter, mem_univ, true_and] at ht ⊢
  exact ⟨ht.1, fun hg => ht.2 hg.valid⟩

variable {S R}

/-- A tape of the next stage is bad only if its tape before was bad or the extractor failed on its
tape and coins, so the next stage has at most `|bad| · |coins| + |failures|` bad tapes. -/
theorem card_bad_next (hC : S.CircuitSound R) (st : Stage T P) (E : NifsExtractor st.nifs)
    (k : ℕ) :
    ((st.next S R E).bad S R acc k).card ≤
      (st.bad S R acc (k + 1)).card * Fintype.card E.Coins + (E.failures S R).card := by
  classical
  have hsub : ∀ d : st.Tape × E.Coins, d ∈ (st.next S R E).bad S R acc k →
      d ∈ (st.bad S R acc (k + 1)) ×ˢ (univ : Finset E.Coins) ∪ E.failures S R := by
    intro d hd
    obtain ⟨-, hacc, hng⟩ := mem_filter.mp hd
    change acc (st.claim d.1) at hacc
    change ¬ ((st.pending d.1).advance S R (E.run d.1 d.2)).Good S R k (st.claim d.1) at hng
    by_cases hb : d.1 ∈ st.bad S R acc (k + 1)
    · exact mem_union_left _ (mem_product.mpr ⟨hb, mem_univ _⟩)
    refine mem_union_right _ (mem_filter.mpr ⟨mem_univ _, ?_⟩)
    have hgood : (st.pending d.1).Good S R (k + 1) (st.claim d.1) := by
      by_contra hg
      exact hb (mem_filter.mpr ⟨mem_univ _, hacc, hg⟩)
    by_contra hno
    refine hng (Pending.good_advance hC hgood fun i z0 zi ws f hf => ?_)
    have hcl : st.nifs.claim d.1 = some f := by simp only [nifs, hf]
    have hfa : f.Accepted S R := by
      have := hgood
      rw [hf] at this
      exact this.2.2.2.2.1
    by_contra hx
    exact hno ⟨f, hcl, hfa, hx⟩
  calc ((st.next S R E).bad S R acc k).card
      ≤ ((st.bad S R acc (k + 1)) ×ˢ (univ : Finset E.Coins) ∪ E.failures S R).card :=
        card_le_card fun d hd => hsub d hd
    _ ≤ _ := (card_union_le _ _).trans_eq (by rw [card_product, card_univ]; rfl)

end Stage

variable {S R} {acc : Claim T P → Prop} {decide : ℕ → T.Running → P → Prop}
  {Admitted : NifsAdversary T → Prop} {StageAdmitted : Stage T P → Prop}
  {Efficient : (A : NifsAdversary T) → NifsExtractor A → Prop} {ε : ℝ}

/-- An indexed admission family pays for one fold per positive remaining depth. -/
theorem chain_exists_at {StageAdmittedAt : ℕ → Stage T P → Prop}
    (hA : Assumption1 S R Admitted Efficient ε) (hC : S.CircuitSound R)
    (nifs : ∀ k st, StageAdmittedAt (k + 1) st → Admitted st.nifs)
    (next : ∀ k st (E : NifsExtractor st.nifs), StageAdmittedAt (k + 1) st →
      Efficient st.nifs E → StageAdmittedAt k (st.next S R E)) :
    ∀ (k : ℕ) (st : Stage T P) (x : ℝ), StageAdmittedAt k st →
      ((st.bad S R acc k).card : ℝ) ≤ x * Fintype.card st.Tape →
      ∃ ch : Chain S R st k, ch.Efficient Efficient ∧
        ((ch.last.failuresOf S R acc).card : ℝ) ≤ (x + k * ε) * Fintype.card ch.last.Tape
  | 0, st, x, _, h => by
    refine ⟨.nil st, trivial, ?_⟩
    simp only [Chain.last, Nat.cast_zero, zero_mul, add_zero]
    exact (Nat.cast_le.mpr (card_le_card (Stage.failures_subset_bad S R acc st))).trans h
  | k + 1, st, x, hs, h => by
    obtain ⟨E, hE, hf⟩ := hA _ (nifs k st hs)
    have hb : (((st.next S R E).bad S R acc k).card : ℝ) ≤
        (x + ε) * Fintype.card (st.next S R E).Tape := by
      have hcard : Fintype.card (st.next S R E).Tape = Fintype.card st.Tape * Fintype.card E.Coins :=
        Fintype.card_prod _ _
      have hcard' : Fintype.card (st.nifs.Tape × E.Coins) =
          Fintype.card st.Tape * Fintype.card E.Coins := Fintype.card_prod _ _
      rw [hcard] at ⊢
      rw [hcard'] at hf
      have hle : (((st.next S R E).bad S R acc k).card : ℝ) ≤
          ((st.bad S R acc (k + 1)).card : ℝ) * Fintype.card E.Coins +
            ((E.failures S R).card : ℝ) := by
        exact_mod_cast Stage.card_bad_next acc hC st E k
      have hmul := mul_le_mul_of_nonneg_right h (Nat.cast_nonneg (Fintype.card E.Coins))
      push_cast at hf ⊢
      linarith
    obtain ⟨ch, hch, hfin⟩ := chain_exists_at hA hC nifs next k (st.next S R E) (x + ε)
      (next k st E hs hE) hb
    refine ⟨.cons st E ch, ⟨hE, hch⟩, ?_⟩
    have he : x + ε + k * ε = x + ((k + 1 : ℕ) : ℝ) * ε := by push_cast; ring
    rw [he] at hfin
    exact hfin

/-- From an admitted stage whose bad tapes with `k` stages left are at most an `x` share, `k`
stages of efficient extractors leave at most an `x + k ε` share of failures, for any acceptance
`acc`. -/
theorem chain_exists (hA : Assumption1 S R Admitted Efficient ε) (hC : S.CircuitSound R)
    (hcl : Closed S R Admitted StageAdmitted Efficient) :
    ∀ (k : ℕ) (st : Stage T P) (x : ℝ), StageAdmitted st →
      ((st.bad S R acc k).card : ℝ) ≤ x * Fintype.card st.Tape →
      ∃ ch : Chain S R st k, ch.Efficient Efficient ∧
        ((ch.last.failuresOf S R acc).card : ℝ) ≤ (x + k * ε) * Fintype.card ch.last.Tape :=
  chain_exists_at (StageAdmittedAt := fun _ => StageAdmitted) hA hC
    (fun _ => hcl.nifs) (fun _ => hcl.next)

variable {ext : ℕ → T.Running → P → T.RunningWitness} {δ : ℝ}

variable (S R) in
/-- Lemma 17 for Construction 2 over one function: `Scheme.KnowledgeSound` holds for every scheme,
relations, decider part, decider and extractor, admission and efficiency predicates and errors. -/
theorem Scheme.knowledgeSound :
    S.KnowledgeSound R decide ext Admitted StageAdmitted Efficient ε δ := by
  classical
  intro hA hC hcl A n hD hs hn
  have h0 : (((A.stage S ext).bad S R (S.Accepts decide) n).card : ℝ) ≤
      δ * Fintype.card (A.stage S ext).Tape := by
    refine le_trans (Nat.cast_le.mpr (card_le_card fun t ht => ?_)) hD
    obtain ⟨-, hacc, hng⟩ := mem_filter.mp ht
    exact mem_filter.mpr ⟨mem_univ _, hacc, fun hW => hng (Pending.good_start hW (hn t))⟩
  obtain ⟨ch, hch, hfin⟩ := chain_exists hA hC hcl n (A.stage S ext) δ hs h0
  exact ⟨ch, hch, by rw [add_comm]; exact hfin⟩

variable {decideS : ℕ → T.Running → T.Fresh → P → Prop}
  {extS : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness}

variable (S R) in
/-- Lemma 17 for Construction 2's own verifier: `Scheme.KnowledgeSoundSplit` holds for every
scheme, relations, decider part, split decider and extractor, admission and efficiency predicates
and errors. The first stage's bad tapes are among those where the split decider accepts and the
extractor's witnesses fail, at most a `δ` share (`DeciderSoundSplit`). -/
theorem Scheme.knowledgeSoundSplit :
    S.KnowledgeSoundSplit R decideS extS Admitted StageAdmitted Efficient ε δ := by
  classical
  intro hA hC hcl A n hD hs hn
  have h0 : (((A.stageSplit S R extS).bad S R (S.AcceptsSplit decideS) n).card : ℝ) ≤
      δ * Fintype.card (A.stageSplit S R extS).Tape := by
    refine le_trans (Nat.cast_le.mpr (card_le_card fun t ht => ?_)) hD
    obtain ⟨-, hacc, hng⟩ := mem_filter.mp ht
    exact mem_filter.mpr ⟨mem_univ _, hacc, fun hW => hng (Pending.good_startSplit hC hW (hn t))⟩
  obtain ⟨ch, hch, hfin⟩ := chain_exists hA hC hcl n (A.stageSplit S R extS) δ hs h0
  exact ⟨ch, hch, by rw [add_comm]; exact hfin⟩

/-- `Accepts` only weakens as the decider does. -/
theorem Scheme.accepts_mono {d d' : ℕ → T.Running → P → Prop} (h : ∀ n U p, d n U p → d' n U p)
    {c : Claim T P} (hc : S.Accepts d c) : S.Accepts d' c := by
  obtain ⟨n, z0, zn, proof⟩ := c
  cases proof with
  | none => exact hc
  | some p =>
    obtain ⟨hn, hout, U, hv, hd⟩ := hc
    exact ⟨hn, hout, U, hv, h _ _ _ hd⟩

variable (S R) in
/-- A final check on a witness in the clear that implies the running relation is sound with
`δ = 0` for every adversary, its extractor the witness itself. -/
theorem deciderSound_clear {decide : ℕ → T.Running → T.RunningWitness → Prop}
    (hdec : ∀ k U W, decide k U W → R.running k U W) (A : Adversary T T.RunningWitness) :
    DeciderSound S R decide (fun _ _ W => W) A 0 := by
  classical
  have : (univ.filter fun t => S.Accepts decide (A.claim t) ∧
      ¬ S.Accepts (fun n U p => R.running n U p) (A.claim t)) = ∅ :=
    filter_false_of_mem fun t _ h => h.2 (S.accepts_mono hdec h.1)
  unfold DeciderSound
  rw [this]
  simp

/-- A decider sound with error `δ` is sound with every larger error. -/
theorem DeciderSound.mono {A : Adversary T P} {δ' : ℝ} (h : DeciderSound S R decide ext A δ)
    (le : δ ≤ δ') : DeciderSound S R decide ext A δ' :=
  h.trans (mul_le_mul_of_nonneg_right le (Nat.cast_nonneg _))

/-- A split decider's error only grows. -/
theorem DeciderSoundSplit.mono {decideS : ℕ → T.Running → T.Fresh → P → Prop}
    {extS : ℕ → T.Running → T.Fresh → P → T.RunningWitness × T.FreshWitness} {A : Adversary T P}
    {δ δ' : ℝ} (h : DeciderSoundSplit S R decideS extS A δ) (le : δ ≤ δ') :
    DeciderSoundSplit S R decideS extS A δ' :=
  h.trans (mul_le_mul_of_nonneg_right le (Nat.cast_nonneg _))

open Classical in
/-- A chain's last stage holds each claim of its first stage on the same share of its tapes: each
stage pairs every tape with every coin of its extractor and keeps the claim. -/
theorem Chain.card_claim {st : Stage T P} {k : ℕ} (ch : Chain S R st k) (p : Claim T P → Prop) :
    ((univ.filter fun d => p (ch.last.claim d)).card : ℝ) * Fintype.card st.Tape =
      ((univ.filter fun t => p (st.claim t)).card : ℝ) * Fintype.card ch.last.Tape := by
  induction ch with
  | nil st => rfl
  | cons st E rest ih =>
    have pos : (0 : ℝ) < Fintype.card E.Coins := by exact_mod_cast Fintype.card_pos
    have prod : (univ.filter fun d : (st.next S R E).Tape => p ((st.next S R E).claim d)).card =
        (univ.filter fun t => p (st.claim t)).card * Fintype.card E.Coins := by
      change (univ.filter fun d : st.Tape × E.Coins => p (st.claim d.1)).card = _
      rw [← univ_product_univ, filter_product_left (fun t => p (st.claim t)), card_product,
        card_univ]
    have card : Fintype.card (st.next S R E).Tape = Fintype.card st.Tape * Fintype.card E.Coins :=
      Fintype.card_prod _ _
    rw [prod, card] at ih
    push_cast at ih
    refine mul_right_cancel₀ pos.ne' ?_
    calc ((univ.filter fun d => p ((Chain.cons st E rest).last.claim d)).card : ℝ) *
          Fintype.card st.Tape * Fintype.card E.Coins
        = ((univ.filter fun d => p (rest.last.claim d)).card : ℝ) *
            (Fintype.card st.Tape * Fintype.card E.Coins) := by
          rw [mul_assoc]
          rfl
      _ = _ := by rw [ih, mul_right_comm]; rfl

open Classical in
/-- On any stage, the tapes whose claim meets `p`, a claim that the acceptance `acc` accepts of a
run that no witnesses reach with the claim's length from its `z_0` to its `z_n`, are among the
failures and the tapes whose extraction ended in a collision or a break. -/
theorem card_unreached_le (st : Stage T P) (p : Claim T P → Prop)
    (hp : ∀ c, p c → acc c ∧ ¬ ∃ ws, (Extraction.history ws).Valid S R c) :
    (univ.filter fun t => p (st.claim t)).card ≤
      (st.failuresOf S R acc).card + (univ.filter fun t =>
        (∃ a b, st.pending t = .done (.collision a b)) ∨
          ∃ b, st.pending t = .done (.broken b)).card := by
  refine (card_le_card fun t ht => ?_).trans (card_union_le _ _)
  obtain ⟨hacc, hno⟩ := hp _ (mem_filter.mp ht).2
  by_cases hv : (st.pending t).Valid S R (st.claim t)
  · refine mem_union_right _ (mem_filter.mpr ⟨mem_univ _, ?_⟩)
    generalize st.pending t = p at hv ⊢
    cases p with
    | fold _ _ _ _ _ => exact False.elim hv
    | done e =>
      cases e with
      | history ws => exact absurd ⟨ws, hv⟩ hno
      | collision a b => exact Or.inl ⟨a, b, rfl⟩
      | broken b => exact Or.inr ⟨b, rfl⟩
  · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _, hacc, hv⟩)

end ProtogaLattice.Protocols.IVC
