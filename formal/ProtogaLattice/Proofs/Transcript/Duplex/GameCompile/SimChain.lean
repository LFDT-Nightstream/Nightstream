import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimDraw

/-!
# The simulator's chain of draws gives the rate that `chain` reads

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

After a draw ends inside an answer's rate, the simulator restores at the draws that follow with
no message between and gives their elements as the rest of the rate (`genChain`; Chiesa and
Orrù, ePrint 2025/536, Section 5.4, D2SAlgo item 3(e)). The public state reads the same draws
from the answer (`chain`, `Proofs.Transcript.Duplex.GameCompile.Split`). Here the two agree.

* `chainHid g' cod' v L J`: the mean of `J`, over the elements not yet read of the draw that
  the elements `v` hold in part, of the log `L` with the draws that `v` holds and the pair held
  back for that draw.
* `coinScore_genChain`: **the score of `genChain` is the mean of `chainHid` over a uniform
  rate**, for a node within a run of at most `D` draws and a budget of restorations that covers
  the rest of the run.
* `hidMean_chain`: the mean over the elements held back after `chain` is the mean before of
  `chainHid`.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α F : Type}

section Hid

variable [Zero F] [Fintype F] {r c : ℕ}

/-- The mean of `J` over the elements not yet read of the draw that `v` holds in part: `J` takes
the log with the draws that `v` holds, the last of them completed by those elements, and the pair
held back for it at the answer. The cases follow `chain`. -/
noncomputable def chainHid : (g' : Game α) → Codec F g' → List F → Log α →
    (Log α → (Block F r c → List (PendingDraw α F r c × List F)) → ℝ) → ℝ
  | draw C bad next, ⟨len, dec, cods⟩, v, L, J =>
    if len ≤ v.length then
      chainHid (next (dec.1 (vecOf len (v.take len)))) (cods (dec.1 (vecOf len (v.take len))))
        (v.drop len) ((draw C bad next, next (dec.1 (vecOf len (v.take len)))) :: L) J
    else if v.length = 0 then J L fun _ => []
    else 𝔼 w : Fin (len - v.length) → F,
      J ((draw C bad next, next (dec.1 (vecOf len (v ++ List.ofFn w)))) :: L) fun key =>
        [(⟨⟨draw C bad next, ⟨len, dec, cods⟩⟩, v, len - v.length, key⟩, List.ofFn w)]
  | pure _, _, _, L, J => J L fun _ => []
  | recv _ _, _, _, L, J => J L fun _ => []

theorem chainHid_congr :
    ∀ (g' : Game α) (cod' : Codec F g') (v : List F) {L L' : Log α}
      {J J' : Log α → (Block F r c → List (PendingDraw α F r c × List F)) → ℝ},
      (∀ e, e ∈ L ↔ e ∈ L') →
      (∀ M M' held, (∀ e, e ∈ M ↔ e ∈ M') → J M held = J' M' held) →
      chainHid g' cod' v L J = chainHid g' cod' v L' J'
  | draw C bad next, ⟨len, dec, cods⟩, v, L, L', J, J', same, reads => by
    simp only [chainHid]
    split
    · exact chainHid_congr _ _ _ (fun e => by simp only [List.mem_cons, same e]) reads
    · split
      · exact reads _ _ _ same
      · exact expect_congr rfl fun w _ =>
          reads _ _ _ fun e => by simp only [List.mem_cons, same e]
  | pure _, _, _, _, _, _, _, same, reads => reads _ _ _ same
  | recv _ _, _, _, _, _, _, _, same, reads => reads _ _ _ same

theorem chainHid_expect {ι : Type} [Fintype ι] :
    ∀ (g' : Game α) (cod' : Codec F g') (v : List F) (L : Log α)
      (J : ι → Log α → (Block F r c → List (PendingDraw α F r c × List F)) → ℝ),
      chainHid g' cod' v L (fun M held => 𝔼 i, J i M held) = 𝔼 i, chainHid g' cod' v L (J i)
  | draw C bad next, ⟨len, dec, cods⟩, v, L, J => by
    simp only [chainHid]
    split
    · exact chainHid_expect _ _ _ _ J
    · split
      · rfl
      · exact expect_comm _ _ _
  | pure _, _, _, _, _ => rfl
  | recv _ _, _, _, _, _ => rfl

theorem chainHid_draw_whole {C : Type} [Fintype C] [Nonempty C] {bad : Finset C}
    {next : C → Game α} {len : ℕ} {dec : {dec : (Fin len → F) → C // Regular dec}}
    {cods : ∀ c, Codec F (next c)} (w : Fin len → F) (v : List F) (L : Log α)
    (J : Log α → (Block F r c → List (PendingDraw α F r c × List F)) → ℝ) :
    chainHid (draw C bad next) ⟨len, dec, cods⟩ (List.ofFn w ++ v) L J =
      chainHid (next (dec.1 w)) (cods (dec.1 w)) v ((draw C bad next, next (dec.1 w)) :: L) J := by
  have whole : len ≤ (List.ofFn w ++ v).length := by simp
  simp only [chainHid, whole, ↓reduceIte]
  rw [List.take_left' (List.length_ofFn (f := w)), List.drop_left' (List.length_ofFn (f := w)),
    vecOf_ofFn]

theorem chainHid_draw_part {C : Type} [Fintype C] [Nonempty C] {bad : Finset C}
    {next : C → Game α} {len m : ℕ} {dec : {dec : (Fin len → F) → C // Regular dec}}
    {cods : ∀ c, Codec F (next c)} (lt : m < len) (some : m ≠ 0) (v : Fin m → F) (L : Log α)
    (J : Log α → (Block F r c → List (PendingDraw α F r c × List F)) → ℝ) :
    chainHid (draw C bad next) ⟨len, dec, cods⟩ (List.ofFn v) L J =
      𝔼 w : Fin (len - m) → F,
        J ((draw C bad next, next (dec.1 (vecOf len (List.ofFn v ++ List.ofFn w)))) :: L)
          fun key => [(⟨⟨draw C bad next, ⟨len, dec, cods⟩⟩, List.ofFn v, len - m, key⟩,
            List.ofFn w)] := by
  have size : (List.ofFn v).length = m := List.length_ofFn
  simp only [chainHid]
  rw [size, ite_eq_right (Nat.not_le.mpr lt), ite_eq_right some]

end Hid

section Score

variable [Zero F] [Fintype F] {r c : ℕ} {S Out : Type} [Fintype S] [DecidableEq S] {g : Game α}
  (E : List (S × S) → Out → Option α → Prop)

/-- **The score of `genChain` is the mean of `chainHid` over a uniform rate.** -/
theorem coinScore_genChain {D : ℕ} (hr : List (S × S)) :
    ∀ (g' : Game α) (cod' : Codec F g') (j d m : ℕ), RunsLe D g' j → D ≤ d + j →
      Codec.Positive g' cod' → (∃ p : Pos g, Pos.node g p = g') → ∀ (L : Log α)
      (k : List F → (Block F r c → List (PendingDraw α F r c × List F)) →
        CoinRestorer (PermQuery S) S g Out),
      coinScore E hr L (genChain g' cod' d m k) =
        𝔼 es : Fin m → F, chainHid g' cod' (List.ofFn es) L fun M held =>
          coinScore E hr M (k (List.ofFn es) held)
  | pure _, _, _, _, m, _, _, _, _, L, k => by
    simp only [genChain, chainHid]
    exact coinScore_flip E hr L _ _
  | recv _ _, _, _, _, m, _, _, _, _, L, k => by
    simp only [genChain, chainHid]
    exact coinScore_flip E hr L _ _
  | draw C bad next, ⟨len, dec, cods⟩, j, 0, m, runs, budget, _, _, L, k => by
    have := runs.1
    omega
  | draw C bad next, ⟨len, dec, cods⟩, j, d + 1, m, runs, budget, positive, here, L, k => by
    have : Nonempty F := ⟨0⟩
    simp only [genChain]
    split
    next whole =>
      rw [coinScore_fiberDraw E hr L dec.2 here]
      have after : ∀ v : Fin len → F,
          coinScore E hr ((draw C bad next, next (dec.1 v)) :: L)
              (genChain (next (dec.1 v)) (cods (dec.1 v)) d (m - len) fun es held =>
                k (List.ofFn v ++ es) held) =
            𝔼 es : Fin (m - len) → F, chainHid (draw C bad next) ⟨len, dec, cods⟩
              (List.ofFn v ++ List.ofFn es) L fun M held =>
                coinScore E hr M (k (List.ofFn v ++ List.ofFn es) held) := by
        intro v
        obtain ⟨p, node⟩ := here
        obtain ⟨q, child⟩ := exists_pos_node_self (next (dec.1 v))
        obtain ⟨p', node'⟩ := exists_pos_node_of_eq node
          (some ⟨dec.1 v, q⟩ : Option (Σ c : C, Pos (next c)))
        rw [coinScore_genChain hr (next (dec.1 v)) (cods (dec.1 v)) (j + 1) d (m - len)
          (runs.2 _) (by omega) (positive.2 _) ⟨p', node'.trans child⟩]
        exact expect_congr rfl fun es _ => (chainHid_draw_whole v _ L _).symm
      rw [expect_congr rfl fun v _ => after v]
      exact ((expect_ofFn_cast (show m = len + (m - len) by omega) fun l =>
        chainHid (draw C bad next) ⟨len, dec, cods⟩ l L fun M held =>
          coinScore E hr M (k l held)).trans
        (expect_ofFn_append len (m - len) fun l =>
          chainHid (draw C bad next) ⟨len, dec, cods⟩ l L fun M held =>
            coinScore E hr M (k l held))).symm
    next short =>
      split
      next none =>
        subst none
        have empty : ∀ es : Fin 0 → F, List.ofFn es = [] := fun _ => List.ofFn_zero
        simp only [empty, chainHid, List.length_nil, Nat.not_le.mpr positive.1, ↓reduceIte]
        exact (Fintype.expect_const _).symm
      next some =>
        have lt : m < len := Nat.lt_of_not_le short
        rw [coinScore_fiberDraw E hr L dec.2 here,
          expect_congr rfl fun es _ => chainHid_draw_part lt some es L _]
        let G : List F → ℝ := fun l =>
          coinScore E hr ((draw C bad next, next (dec.1 (vecOf len l))) :: L)
            (k (l.take m) fun key =>
              [(⟨⟨draw C bad next, ⟨len, dec, cods⟩⟩, l.take m, len - m, key⟩, l.drop m)])
        have left : ∀ v : Fin len → F,
            coinScore E hr ((draw C bad next, next (dec.1 v)) :: L)
              (k ((List.ofFn v).take m) fun key =>
                [(⟨⟨draw C bad next, ⟨len, dec, cods⟩⟩, (List.ofFn v).take m, len - m, key⟩,
                  (List.ofFn v).drop m)]) = G (List.ofFn v) := fun v => by
          simp only [G, vecOf_ofFn]
        rw [expect_congr rfl fun v _ => left v,
          expect_ofFn_cast (show len = m + (len - m) by omega) G, expect_ofFn_append]
        refine expect_congr rfl fun es _ => expect_congr rfl fun w _ => ?_
        simp only [G, List.take_left' (List.length_ofFn (f := es)),
          List.drop_left' (List.length_ofFn (f := es))]

end Score

section Chain

variable [Zero F] [Fintype F] {r c : ℕ}

/-- **The mean over the elements held back after `chain` is the mean before of `chainHid`.** -/
theorem hidMean_chain (J : Log α → List (PendingDraw α F r c × List F) → ℝ)
    (reads : ∀ M M' pw, (∀ e, e ∈ M ↔ e ∈ M') → J M pw = J M' pw) :
    ∀ (g' : Game α) (cod' : Codec F g') (v : List F) (key : Block F r c) (log : Log α)
      (ps : List (PendingDraw α F r c)),
      hidMean (chain g' cod' v key (log, ps)).2
          (fun pw => J (elogOf (chain g' cod' v key (log, ps)).1 pw) pw) =
        hidMean ps fun pw =>
          chainHid g' cod' v (elogOf log pw) fun M held => J M (held key ++ pw)
  | pure _, _, _, _, _, _ => rfl
  | recv _ _, _, _, _, _, _ => rfl
  | draw C bad next, ⟨len, dec, cods⟩, v, key, log, ps => by
    simp only [chain, chainHid]
    split
    · rw [hidMean_chain J reads]
      refine hidMean_congr ps fun pw => chainHid_congr _ _ _ (fun e => ?_)
        fun M M' held same => reads _ _ _ same
      simp only [elogOf, List.mem_append, List.mem_cons]
      tauto
    · split
      · rfl
      · simp only [hidMean]
        rw [hidMean_expect]
        rfl

end Chain

end ProtogaLattice.Compression.Game
