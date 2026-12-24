import ProtogaLattice.Proofs.IVC.Scheme.Key28Scheme
import ProtogaLattice.Implementation.Compression.Game.CheckpointOpening
import ProtogaLattice.Proofs.Transcript.BoundedNonce

/-!
# Deterministic bounded-nonce search, causal prefix, and conditional completeness accounting

Characterizes finite bounded-nonce search success, causal transcript prefix dependence, frame advice validity, and union-bound completeness accounting while preserving concrete Poseidon2 assumptions explicitly.
-/

namespace ProtogaLattice.Exec.IVC.Key28

open Circuit Circuit.Key28 Compression.Game
attribute [local instance high] neZero_64
attribute [local instance] fact_nonSquare_v1
local notation "Q" => Params.v1Modulus

def SearchSuccess (bs : List UInt8) : Prop :=
  ∃ k : Fin 256, pass bs (Fin.ofNat Q k.val) = true

private theorem no_candidate_iff (bs : List UInt8) :
    ((List.range 256).map (Fin.ofNat Q)).find? (pass bs) = none ↔ ¬ SearchSuccess bs := by
  rw [List.find?_eq_none]
  constructor
  · rintro h ⟨k, hk⟩
    exact h _ (List.mem_map.mpr ⟨k.val, List.mem_range.mpr k.isLt, rfl⟩) hk
  · intro h x hx hp
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hx
    exact h ⟨⟨k, List.mem_range.mp hk⟩, hp⟩

theorem nonce_eq_zero_of_not_found (bs : List UInt8) (h : ¬ SearchSuccess bs) :
    nonce bs = 0 := by
  rw [nonce, (no_candidate_iff bs).mpr h]
  rfl

theorem nonce_found_iff (bs : List UInt8) : pass bs (nonce bs) = true ↔ SearchSuccess bs := by
  constructor
  · intro h
    have hp := h
    simp only [pass, Bool.and_eq_true, decide_eq_true_eq] at hp
    exact ⟨⟨(nonce bs).val, hp.1⟩, by rw [Fin.ofNat_val_eq_self]; exact h⟩
  · intro h
    obtain ⟨n, hn⟩ := Option.ne_none_iff_exists'.mp (mt (no_candidate_iff bs).mp (not_not.mpr h))
    rw [nonce, hn]
    exact List.find?_some hn

theorem nonce_minimal (bs : List UInt8) (k : ℕ) (hk : k < (nonce bs).val) :
    pass bs (Fin.ofNat Q k) = false := by
  unfold nonce at hk
  cases h : ((List.range 256).map (Fin.ofNat Q)).find? (pass bs) with
  | none => simp [h] at hk
  | some n =>
    rw [h, Option.getD_some] at hk
    obtain ⟨_, i, hi, rfl, earlier⟩ := List.find?_eq_some_iff_getElem.mp h
    rw [List.getElem_map, List.getElem_range] at hk
    simpa using earlier k (hk.trans_le (Nat.mod_le i Q))

private theorem boundedStackOps_prefix (st : Duplex.State Q) (stmt msgs : List (List (Fin Q)))
    (values claims F : List (Fin Q)) (ℓ : ℕ) (hlen : msgs.length = ℓ)
    (a b : Advice) (i : Fin 4) (same : ∀ j < i, a j = b j) :
    (opsV st (boundedStackOps a stmt msgs values claims F 6 ℓ 3)).1.getD (4 + ℓ + i.val) [] =
    (opsV st (boundedStackOps b stmt msgs values claims F 6 ℓ 3)).1.getD (4 + ℓ + i.val) [] := by
  simp only [boundedStackOps, one_ne_zero, ↓reduceIte, opsV_append, opsV_absorbs, List.nil_append,
    opsV, show 4 + ℓ + i.val = (i.val + 1) + 3 + ℓ by omega,
    getD_outs_tail _ _ _ _ _ _ ((length_opsV_rounds _ msgs).trans hlen)]
  fin_cases i <;> simp only [List.getD_eq_getElem?_getD, List.getElem?_cons_succ,
    List.getElem?_cons_zero, Option.getD_some]
  · rw [same 0 (by decide)]
  · rw [same 0 (by decide), same 1 (by decide)]
  · rw [same 0 (by decide), same 1 (by decide), same 2 (by decide)]

private theorem selection_prefix (offset : ℕ) (requests : Advice → List (List (Fin Q)))
    (select : Fin 4 → List UInt8 → Fin Q) (i : Fin 4) :
    let a := adviceOf (chooseNoncesWith offset requests select)
    ∃ b : Advice, (∀ j < i, b j = a j) ∧
      a i 0 = select i (drawBytes ((requests b).getD (offset + i.val) [])) := by
  let step (ns : Vector (Fin Q) 4) (j : Fin 4) :=
    ns.set j.val (select j (drawBytes ((requests (adviceOf ns)).getD (offset + j.val) [])))
  let v₀ := Vector.replicate 4 (0 : Fin Q)
  let v₁ := step v₀ 0
  let v₂ := step v₁ 1
  let v₃ := step v₂ 2
  fin_cases i
  · exact ⟨adviceOf v₀, fun j hj => (Nat.not_lt_zero j.val hj).elim, rfl⟩
  · refine ⟨adviceOf v₁, ?_, rfl⟩
    intro j hj
    fin_cases j <;> first | rfl | exact absurd hj (by decide)
  · refine ⟨adviceOf v₂, ?_, rfl⟩
    intro j hj
    fin_cases j <;> first | rfl | exact absurd hj (by decide)
  · refine ⟨adviceOf v₃, ?_, rfl⟩
    intro j hj
    fin_cases j <;> first | rfl | exact absurd hj (by decide)

variable {m n : ℕ} (X : Shape 16 m n)

theorem chooseNoncesWith_prefix (x : Statement X) (π : X.types.Proof)
    (select : Fin 4 → List UInt8 → Fin Q) (i : Fin 4) (a : Advice) :
    let requests := fun b : Advice => SamplerContract.requestsWith X b x π
    let chosen := adviceOf (chooseNoncesWith (4 + (6 + m)) requests select)
    (∀ j < i, a j = chosen j) →
      chosen i 0 = select i (drawBytes ((requests a).getD (4 + (6 + m) + i.val) [])) := by
  intro requests chosen same
  obtain ⟨b, hb, he⟩ := selection_prefix (4 + (6 + m)) requests select i
  refine he.trans ?_
  apply congrArg (select i)
  apply congrArg drawBytes
  unfold requests SamplerContract.requestsWith
  apply boundedStackOps_prefix
  · rw [List.length_map, StackProof.roundBytes, List.length_append, List.length_ofFn, List.length_ofFn]
  · exact fun j hj => (hb j hj).trans (same j hj).symm

def frameSeed (index : ℕ) (f : Frame X) (i : Fin 4) : List UInt8 :=
  let outs := SamplerContract.requestsWith X f.a (statement X index f.prior f.u) f.π
  drawBytes (outs.getD (4 + (6 + m) + i.val) [])

set_option maxRecDepth 20000 in
theorem framePasses_of_search_success (index : ℕ) (f : Frame X)
    (chosen : f.a = adviceOf (chooseNonces X (statement X index f.prior f.u) f.π))
    (success : ∀ i, SearchSuccess (frameSeed X index f i)) :
    framePasses X index f = true := by
  simp only [framePasses, passes, List.all_eq_true, List.mem_finRange, true_implies]
  intro i
  have eq : f.a i 0 = nonce (frameSeed X index f i) :=
    (congrFun (congrFun chosen i) 0).trans
      (chooseNoncesWith_prefix X _ _ (fun _ => nonce) i f.a (fun j _ => congrFun chosen j))
  rw [eq]
  exact (nonce_found_iff _).mpr (success i)

variable (z₀ : X.types.State) (write : Writer X)

def seedFrom : List X.types.Witness → ℕ → ℕ → X.types.State → Frame X →
    ℕ → Fin 4 → Option (List UInt8)
  | _, index, _, _, f, 0, i => some (frameSeed X index f i)
  | [], _, _, _, _, _ + 1, _ => none
  | w :: ws, _, step, z, f, k + 1, i =>
    seedFrom ws step (step + 1) (X.F z w) (advance X z₀ write step z f w) k i

/-- Frame zero is the base. Indices beyond the last advance have no search. -/
def runSeed (ws : List X.types.Witness) (k : ℕ) (i : Fin 4) : Option (List UInt8) :=
  seedFrom X z₀ write ws (Q - 1) 0 z₀ (start X) k i

def SearchMiss (seed : Option (List UInt8)) : Prop :=
  ∃ bs, seed = some bs ∧ ¬ SearchSuccess bs

private theorem found_from (ws : List X.types.Witness) (index step : ℕ) (z : X.types.State)
    (f : Frame X) (chosen : f.a = adviceOf (chooseNonces X (statement X index f.prior f.u) f.π))
    (success : ∀ k ≤ ws.length, ∀ i, ¬ SearchMiss (seedFrom X z₀ write ws index step z f k i)) :
    framePasses X index f = true ∧ foldsFound X z₀ write ws step z f = true := by
  induction ws generalizing index step z f <;>
    refine ⟨framePasses_of_search_success X index f chosen
      (fun i => by_contra fun h => success 0 (Nat.zero_le _) i ⟨_, rfl, h⟩), ?_⟩
  case nil => rfl
  case cons w ws ih =>
    rw [foldsFound, Bool.and_eq_true]
    exact ih step (step + 1) (X.F z w) (advance X z₀ write step z f w) rfl
      (fun k hk i => success (k + 1) (Nat.succ_le_succ hk) i)

theorem noncesFound_of_frame_success (ws : List X.types.Witness)
    (success : ∀ k ≤ ws.length, ∀ i, ¬ SearchMiss (runSeed X z₀ write ws k i)) :
    NoncesFound X z₀ write ws = true := by
  rw [NoncesFound, Bool.and_eq_true]
  exact found_from X z₀ write ws (Q - 1) 0 z₀ (start X) rfl success

variable {Ω : Type} [Fintype Ω]

private theorem chance_cover {ι : Type} [Fintype ι] (event : Ω → Prop) (miss : ι → Ω → Prop)
    (cover : ∀ ω, event ω → ∃ s, miss s ω) :
    chance event ≤ ∑ s, chance (miss s) := by
  classical
  unfold chance
  rw [← Finset.expect_sum_comm]
  apply Finset.expect_le_expect
  intro ω _
  split
  · rename_i h
    obtain ⟨s, hs⟩ := cover ω h
    have at_s := Finset.single_le_sum (f := fun j => if miss j ω then (1 : ℝ) else 0)
      (fun _ _ => by split <;> norm_num) (Finset.mem_univ s)
    simpa only [ite_eq_left hs] using at_s
  · exact Finset.sum_nonneg fun _ _ => by split <;> norm_num

abbrev SearchSite (d : ℕ) := Fin (d + 1) × Fin 4

section Lane

variable (Y : Key28Shape n) (writer : Writer Y)
    (initial : Ω → Y.types.State) (history : Ω → List Y.types.Witness) (d : ℕ)

def siteSeed (s : SearchSite d) (ω : Ω) : Option (List UInt8) :=
  runSeed Y (initial ω) writer (history ω) s.1.val s.2

def FailureBound (bound : ℝ) : Prop :=
  let failed := chance (fun ω => NoncesFound Y (initial ω) writer (history ω) = false)
  chance (fun ω => ¬ (scheme Y).Accepts (finalCheck Y)
    ⟨(history ω).length, initial ω, (history ω).foldl Y.F (initial ω),
      prove Y writer (initial ω) (history ω)⟩) ≤ failed ∧ failed ≤ bound

def ValidHistory : Prop :=
  ∀ ω, (scheme Y).ValidRun (initial ω) (history ω) ∧ (history ω).length ≤ d

private theorem accounting
    (complete : ∀ z ws, (scheme Y).ValidRun z ws → ws.length ≤ 64 →
      NoncesFound Y z writer ws = true → (scheme Y).Accepts (finalCheck Y)
        ⟨ws.length, z, ws.foldl Y.F z, prove Y writer z ws⟩)
    (hd : d ≤ 64) (valid : ValidHistory Y initial history d)
    (budget : SearchSite d → ℝ)
    (perSearch : ∀ s, chance (fun ω => SearchMiss (siteSeed Y writer initial history d s ω)) ≤ budget s)
    (bound : ℝ) (total : ∑ s, budget s ≤ bound) :
    FailureBound Y writer initial history bound := by
  classical
  constructor
  · unfold chance
    apply Finset.expect_le_expect
    intro ω _
    split
    · rename_i rejected
      have h : NoncesFound Y (initial ω) writer (history ω) = false := by
        apply Bool.eq_false_iff.mpr
        intro found
        exact rejected (complete _ _ (valid ω).1 ((valid ω).2.trans hd) found)
      rw [ite_eq_left h]
    · split <;> norm_num
  · refine (chance_cover _ (fun s ω => SearchMiss (siteSeed Y writer initial history d s ω)) ?_).trans
      ((Finset.sum_le_sum (fun s _ => perSearch s)).trans total)
    intro ω failed
    by_contra absent
    have found := noncesFound_of_frame_success Y (initial ω) writer (history ω)
      (fun k hk i miss => absent ⟨(⟨k, Nat.lt_succ_of_le (hk.trans (valid ω).2)⟩, i), miss⟩)
    exact Bool.eq_false_iff.mp failed found

end Lane

noncomputable def uniformMiss : ℝ :=
  (nonceMissCount (boxQ15ChallengeSet 27 (by decide)).C (2 ^ 8) : ℝ) /
    (Nat.card (Fin (2 ^ 8) → Fin 5 → Fin Q) : ℝ)

def DrawMiss (seed : Option (List UInt8)) : Prop :=
  ∃ bs, seed = some bs ∧ ∀ k : Fin 256,
    RqC.toRq (challengeOfDraw (boundedNonceDraw bs (Fin.ofNat Q k.val))) ∉
      (boxQ15ChallengeSet 27 (by decide)).C

private theorem searchMiss_iff_drawMiss (seed : Option (List UInt8)) :
    SearchMiss seed ↔ DrawMiss seed := by
  have small (k : Fin 256) : (Fin.ofNat Q k.val).val < 256 := by
    rw [Fin.ofNat, Fin.val_mk, Nat.mod_eq_of_lt (k.isLt.trans (by decide : 256 < Q))]
    exact k.isLt
  simp only [SearchMiss, SearchSuccess, DrawMiss, pass, Bool.and_eq_true, decide_eq_true_eq,
    small, true_and, q15Passes_iff, challengeOfDraw_mem_boxQ15ChallengeSet_iff, not_exists]

variable {ℓz : ℕ} (h8 : 4 + 4 < 2 ^ ℓz) (seed : List UInt8) (B : Block Q 4) (spans : List Span)
    (fits : V2Key28LaneFits h8 B spans) (hs : B.FitsSpans spans)
include fits hs

theorem conditional_completeness_of_uniform_loss (d : ℕ) (hd : d ≤ 64)
    (loss : SearchSite d → ℝ) (δ : ℝ) (total : ∑ s, loss s ≤ δ) :
    let Y := v2Key28LaneIVC h8 seed B spans
    let writer : Writer Y := Circuit.Key28.write (v2Key28LaneBase h8 seed B spans)
    ∀ (initial : Ω → Y.types.State) (history : Ω → List Y.types.Witness),
    ValidHistory Y initial history d →
    (∀ s, chance (fun ω => DrawMiss (siteSeed Y writer initial history d s ω)) ≤
      uniformMiss + loss s) →
    FailureBound Y writer initial history (((4 * (d + 1) : ℕ) : ℝ) / ((2 ^ 128 : ℕ) : ℝ) + δ) := by
  intro Y writer initial history valid gap
  refine accounting Y writer initial history d
    (Exec.IVC.v2Key28Lane_run h8 seed B spans fits hs) hd valid
    (fun s => 1 / ((2 ^ 128 : ℕ) : ℝ) + loss s) ?_ _ ?_
  · intro s
    simp only [searchMiss_iff_drawMiss]
    exact (gap s).trans (add_le_add_left uniform_t27_nonce8_honest_failure_lt.le _)
  · rw [Finset.sum_add_distrib]
    refine add_le_add ?_ total
    simp [SearchSite, mul_comm, div_eq_mul_inv]

end ProtogaLattice.Exec.IVC.Key28
