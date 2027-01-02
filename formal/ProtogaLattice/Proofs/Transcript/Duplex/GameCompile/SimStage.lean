import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.SimChain

/-!
# One answer of the simulator at the block of a site

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

The simulator's answer at the block of a site (`siteGen`; Chiesa and Orrù, ePrint 2025/536,
Section 5.4, D2SQuery item 4(e)) is compared here with the public step `siteStep`
(`Proofs.Transcript.Duplex.GameCompile.Simulate`). The quantity is the score of the prover that
follows, averaged over uniform elements for what each pending draw holds back (`hidMean`).

* `coinScore_drawAt`: the first answer of a draw restores at its node and gives a uniform
  vector of its elements, with the draw logged.
* `expect_hidMean_stage`: for a pending draw whose rest is uniform, the mean after `stage` is
  the mean, over a uniform answer, after `advance`.
* `expect_hidMean_siteGen`: **the mean after the simulator's answer is the mean, over a uniform
  answer, after the public step**, at the first answer of a draw and at a later one.
-/

namespace ProtogaLattice.Compression.Game

open Finset Equiv
open scoped BigOperators
open ProtogaLattice.RoK PermQuery

variable {α F : Type} [Zero F] [Fintype F] {r c : ℕ} {S Out : Type} [Fintype S] [DecidableEq S]
  {g : Game α} (E : List (S × S) → Out → Option α → Prop)

/-- **The first answer of a draw** restores at its node and gives a uniform vector. -/
theorem coinScore_drawAt (hr : List (S × S)) (L : Log α) :
    ∀ (g' : Game α) (cod' : Codec F g') {len : ℕ}, drawLen g' cod' = some len →
      (∃ p : Pos g, Pos.node g p = g') →
      ∀ (k : List F → CoinRestorer (PermQuery S) S g Out)
        (other : CoinRestorer (PermQuery S) S g Out),
        coinScore E hr L (drawAt g' cod' k other) =
          𝔼 v : Fin len → F,
            coinScore E hr ((g', childOf g' cod' (List.ofFn v)) :: L) (k (List.ofFn v))
  | draw C bad next, ⟨len', dec, cods⟩, len, isDraw, here, k, other => by
    have : Nonempty F := ⟨0⟩
    obtain rfl : len' = len := Option.some.inj isDraw
    simp only [drawAt, childOf, vecOf_ofFn]
    exact coinScore_fiberDraw E hr L dec.2 here _ other
  | pure _, _, _, isDraw, _, _, _ => by cases isDraw
  | recv _ _, _, _, isDraw, _, _, _ => by cases isDraw

omit [Fintype F] in
/-- The node after a draw at a node of the game is a node of the game. -/
theorem exists_pos_childNode :
    ∀ (g' : Game α) (cod' : Codec F g') {len : ℕ}, drawLen g' cod' = some len →
      (∃ q : Pos g, Pos.node g q = g') → ∀ es : List F,
      ∃ q : Pos g, Pos.node g q = (childNode g' cod' es).1
  | draw C bad next, ⟨len', dec, cods⟩, _, _, ⟨q, at'⟩, es => by
    obtain ⟨q', child⟩ := exists_pos_node_self (next (dec.1 (vecOf len' es)))
    obtain ⟨q'', node⟩ := exists_pos_node_of_eq at'
      (some ⟨dec.1 (vecOf len' es), q'⟩ : Option (Σ c : C, Pos (next c)))
    exact ⟨q'', node.trans child⟩
  | pure _, _, _, isDraw, _, _ => by cases isDraw
  | recv _ _, _, _, isDraw, _, _ => by cases isDraw

omit [Zero F] in
theorem expect_block_pair [Nonempty F] (f : (Fin r → F) → (Fin c → F) → ℝ) :
    𝔼 u : Block F r c, f u.1 u.2 = 𝔼 v : Fin r → F, 𝔼 cap : Fin c → F, f v cap := by
  rw [← univ_product_univ, Finset.expect_product' univ univ f]

/-- **One answer for a pending draw.** For a pending draw at a node of the game, in a game with
runs of at most `D` draws and with a budget that covers the rest of the run, the mean over
uniform elements for the rest of the draw of the score after `stage` is the mean over a uniform
answer of the score after `advance`. -/
theorem expect_hidMean_stage {D d : ℕ} (hr : List (S × S)) (p : PendingDraw α F r c) {len : ℕ}
    (isDraw : drawLen p.node.1 p.node.2 = some len) (runs : RunsLe D p.node.1 0)
    (budget : D ≤ d + 1) (positive : Codec.Positive p.node.1 p.node.2)
    (here : ∃ q : Pos g, Pos.node g q = p.node.1) (ps : List (PendingDraw α F r c))
    (log : Log α)
    (k : Block F r c → List (PendingDraw α F r c × List F) →
      CoinRestorer (PermQuery S) S g Out) :
    𝔼 w : Fin p.rem → F, hidMean ps (fun pw =>
        coinScore E hr (p.edge (List.ofFn w) :: elogOf log pw) (stage d p (List.ofFn w) pw k)) =
      𝔼 u : Block F r c, hidMean (advance p u ps log).2 fun pw =>
        coinScore E hr (elogOf (advance p u ps log).1 pw) (k u pw) := by
  have : Nonempty F := ⟨0⟩
  by_cases le : p.rem ≤ r
  · let H : (Fin c → F) → List F → ℝ := fun cap l =>
      hidMean (chain (childNode p.node.1 p.node.2 (p.got ++ l.take p.rem)).1
          (childNode p.node.1 p.node.2 (p.got ++ l.take p.rem)).2 (l.drop p.rem)
          (vecOf r l, cap) (p.edge (l.take p.rem) :: log, ps)).2 fun pw =>
        coinScore E hr (elogOf (chain (childNode p.node.1 p.node.2 (p.got ++ l.take p.rem)).1
          (childNode p.node.1 p.node.2 (p.got ++ l.take p.rem)).2 (l.drop p.rem)
          (vecOf r l, cap) (p.edge (l.take p.rem) :: log, ps)).1 pw) (k (vecOf r l, cap) pw)
    have right : ∀ u : Block F r c,
        hidMean (advance p u ps log).2 (fun pw =>
          coinScore E hr (elogOf (advance p u ps log).1 pw) (k u pw)) =
          H u.2 (List.ofFn u.1) := by
      intro u
      simp only [advance, le, ↓reduceIte, H, vecOf_ofFn]
    have split : 𝔼 v : Fin r → F, 𝔼 cap, H cap (List.ofFn v) =
        𝔼 w : Fin p.rem → F, 𝔼 es : Fin (r - p.rem) → F, 𝔼 cap,
          H cap (List.ofFn w ++ List.ofFn es) :=
      (expect_ofFn_cast (show r = p.rem + (r - p.rem) by omega) fun l => 𝔼 cap, H cap l).trans
        (expect_ofFn_append p.rem (r - p.rem) fun l => 𝔼 cap, H cap l)
    rw [expect_congr rfl fun u _ => right u,
      expect_block_pair fun v cap => H cap (List.ofFn v), split]
    refine expect_congr rfl fun w _ => ?_
    have child := runs.child isDraw (p.got ++ List.ofFn w)
    have hereChild := exists_pos_childNode p.node.1 p.node.2 isDraw here (p.got ++ List.ofFn w)
    have left : ∀ pw : List (PendingDraw α F r c × List F),
        coinScore E hr (p.edge (List.ofFn w) :: elogOf log pw) (stage d p (List.ofFn w) pw k) =
          𝔼 es : Fin (r - p.rem) → F, 𝔼 cap : Fin c → F,
            chainHid (childNode p.node.1 p.node.2 (p.got ++ List.ofFn w)).1
              (childNode p.node.1 p.node.2 (p.got ++ List.ofFn w)).2 (List.ofFn es)
              (elogOf (p.edge (List.ofFn w) :: log) pw) fun M held =>
                coinScore E hr M (k (vecOf r (List.ofFn w ++ List.ofFn es), cap)
                  (held (vecOf r (List.ofFn w ++ List.ofFn es), cap) ++ pw)) := by
      intro pw
      simp only [stage, le, ↓reduceIte]
      rw [coinScore_genChain E hr _ _ 1 d (r - p.rem) child.2 budget (positive.child _)
        hereChild]
      refine expect_congr rfl fun es _ => ?_
      simp only [coinScore_flip]
      rw [chainHid_expect]
      refine expect_congr rfl fun cap _ => chainHid_congr _ _ _ (fun e => ?_)
        fun M M' held same => coinScore_congr E hr same _
      simp only [elogOf, List.mem_append, List.mem_cons]
      tauto
    rw [hidMean_congr ps left, hidMean_expect]
    refine expect_congr rfl fun es _ => ?_
    rw [hidMean_expect]
    refine expect_congr rfl fun cap _ => ?_
    simp only [H]
    rw [List.take_left' (List.length_ofFn (f := w)), List.drop_left' (List.length_ofFn (f := w))]
    exact (hidMean_chain
      (fun M pw => coinScore E hr M (k (vecOf r (List.ofFn w ++ List.ofFn es), cap) pw))
      (fun M M' pw same => coinScore_congr E hr same _) _ _ _ _ _ _).symm
  · let G : List F → (Fin c → F) → ℝ := fun l cap =>
      hidMean ps fun pw => coinScore E hr (p.edge l :: elogOf log pw)
        (k (vecOf r (l.take r), cap)
          ((⟨p.node, p.got ++ List.ofFn (vecOf r (l.take r)), p.rem - r,
            (vecOf r (l.take r), cap)⟩, l.drop r) :: pw))
    have left : ∀ w : Fin p.rem → F,
        hidMean ps (fun pw => coinScore E hr (p.edge (List.ofFn w) :: elogOf log pw)
          (stage d p (List.ofFn w) pw k)) = 𝔼 cap, G (List.ofFn w) cap := by
      intro w
      simp only [stage, le, ↓reduceIte, coinScore_flip, G]
      exact hidMean_expect ps _
    have right : ∀ u : Block F r c,
        hidMean (advance p u ps log).2 (fun pw =>
          coinScore E hr (elogOf (advance p u ps log).1 pw) (k u pw)) =
          𝔼 w : Fin (p.rem - r) → F, G (List.ofFn u.1 ++ List.ofFn w) u.2 := by
      intro u
      simp only [advance, le, ↓reduceIte, hidMean, G,
        List.take_left' (List.length_ofFn (f := u.1)),
        List.drop_left' (List.length_ofFn (f := u.1)), vecOf_ofFn]
      refine expect_congr rfl fun w _ => hidMean_congr ps fun pw => ?_
      simp only [elogOf, PendingDraw.edge, List.map_cons, List.cons_append, List.append_assoc]
    have split : 𝔼 w : Fin p.rem → F, 𝔼 cap, G (List.ofFn w) cap =
        𝔼 v : Fin r → F, 𝔼 w : Fin (p.rem - r) → F, 𝔼 cap,
          G (List.ofFn v ++ List.ofFn w) cap :=
      (expect_ofFn_cast (show p.rem = r + (p.rem - r) by omega) fun l => 𝔼 cap, G l cap).trans
        (expect_ofFn_append r (p.rem - r) fun l => 𝔼 cap, G l cap)
    rw [expect_congr rfl fun w _ => left w, expect_congr rfl fun u _ => right u,
      expect_block_pair fun v cap => 𝔼 w : Fin (p.rem - r) → F,
        G (List.ofFn v ++ List.ofFn w) cap, split]
    exact expect_congr rfl fun v _ => expect_comm _ _ _

open Classical in
/-- **The mean after the simulator's answer at the block of a site is the mean, over a uniform
answer, after the public step.** The `first` answer of a draw has read nothing; a later one is
for a draw among the pending ones. -/
theorem expect_hidMean_siteGen {D : ℕ} (hr : List (S × S)) (p : PendingDraw α F r c)
    {len : ℕ} (isDraw : drawLen p.node.1 p.node.2 = some len) (runs : RunsLe D p.node.1 0)
    (positive : Codec.Positive p.node.1 p.node.2)
    (here : ∃ q : Pos g, Pos.node g q = p.node.1) (first : Prop)
    (fresh : first → p.got = [] ∧ p.rem = len) (x : Log α × List (PendingDraw α F r c))
    (later : ¬ first → p ∈ x.2)
    (k : Block F r c → List (PendingDraw α F r c × List F) →
      CoinRestorer (PermQuery S) S g Out)
    (other : List (PendingDraw α F r c × List F) → CoinRestorer (PermQuery S) S g Out) :
    𝔼 u : Block F r c, hidMean (siteStep p first u x).2 (fun pw =>
        coinScore E hr (elogOf (siteStep p first u x).1 pw) (k u pw)) =
      hidMean x.2 fun pw =>
        coinScore E hr (elogOf x.1 pw) (siteGen D p first pw k (other pw)) := by
  have some : 0 < D := (runs.child isDraw []).1
  by_cases isFirst : first
  · obtain ⟨D, rfl⟩ : ∃ D', D = D' + 1 := ⟨D - 1, by omega⟩
    obtain ⟨got, rem⟩ := fresh isFirst
    simp only [siteStep, siteGen, isFirst, ↓reduceIte]
    rw [← expect_hidMean_stage E hr p isDraw runs le_rfl positive here x.2 x.1 k,
      expect_ofFn_cast rem fun l => hidMean x.2 fun pw =>
        coinScore E hr (p.edge l :: elogOf x.1 pw) (stage D p l pw k),
      ← hidMean_expect]
    refine hidMean_congr x.2 fun pw => ?_
    rw [coinScore_drawAt E hr _ _ _ isDraw here]
    simp only [PendingDraw.edge, got, List.nil_append]
  · have mem := later isFirst
    simp only [siteStep, isFirst, ↓reduceIte]
    rw [← expect_hidMean_stage E hr p isDraw runs (Nat.le_succ D) positive here (x.2.erase p)
      x.1 k]
    refine (hidMean_take p x.2 mem
      (fun w pw => coinScore E hr (p.edge w :: elogOf x.1 pw) (stage D p w pw k)) _ ?_).symm
    intro pw w pw' taken
    simp only [siteGen, ↓reduceIte, taken]
    exact coinScore_congr E hr (mem_elogOf_of_take x.1 taken) _

end ProtogaLattice.Compression.Game
