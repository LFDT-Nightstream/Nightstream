import ProtogaLattice.Proofs.Transcript.Duplex.GameCompile.Split
import ProtogaLattice.Proofs.Transcript.Duplex.Capacity

/-!
# The simulator of the compiled game

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1.

Chiesa and Orrù's reduction (ePrint 2025/536, Section 5.5, the D2SAlgo-to-SR prover) answers the
permutation queries of an adversary with uniform states and plays the state-restoration game
with what the queries name. This module is that simulator for a `Compression.Game` compiled as in
`Spec.Transcript.Duplex.GameCompile`, with the invariant that makes it sound.

* `simulate h x t u`: the state after the fresh query `t` is answered `u`. A backward query
  changes nothing. A forward query at a state that is the block of a site (`Site`) reads the next
  rate of that site's draw from `u`: the draw stays pending with one more rate if the rate does
  not complete it; otherwise it is logged, and the draws that follow it with no message between
  are read from what the rate has left (`chain`).
* `along_of_play`: a play whose last call is the fresh pair, and whose state holds unread
  elements, completed the draw of the site at the fresh query and then read whole draws from the
  answer's rate.
* `Inv h x`: chains are unique among the pairs `h`; every transcript that plays with calls among
  `h` reaches a node that the log reaches (`Arrives`); and every site that has read an element,
  at a block that `h` does not answer, has its draw pending.
* `Inv.nil`, `Inv.again`, `Inv.backward`, `Inv.forward`: the invariant holds at the start, and is
  kept by a pair known already and by a fresh answer whose capacity is not known.
* `expect_simulate_le`: the value after a forward query, averaged over a uniform answer, is at
  most the value with `D` more queries of the experiment, for runs of at most `D` draws.
* `one_le_of_play`: where a transcript plays to a result in `E` with calls among `h`, the value
  is one.
-/

namespace ProtogaLattice.Compression.Game

open Finset
open scoped BigOperators
open ProtogaLattice.RoK

variable {α : Type} {F : Type}

section Sites

variable [Add F] [Zero F] {r c : ℕ} {g : Game α} {cod : Codec F g} {tag : Fin c → F}
  {h : List (Block F r c × Block F r c)} {O : Block F r c → Block F r c}

theorem play_squeeze_calls {tr : List (Item F)} {K : Node α F} {st : DState F r c}
    {T : List (Block F r c × Block F r c)} (hplay : play g cod tag O tr = some (K, st, T))
    (n : ℕ) :
    T ++ (Duplex.squeeze st n).trace O =
      Duplex.callsOf tag O (tr.map Item.op ++ [.squeeze n]) := by
  obtain ⟨rfl, rfl⟩ := play_run hplay
  exact (Duplex.callsOf_concat_squeeze tag O _ n).symm

theorem Site.mono {h' : List (Block F r c × Block F r c)} {tr : List (Item F)} {K : Node α F}
    {st : DState F r c} {j : ℕ} {y : Block F r c} (site : Site g cod tag h O tr K st j y)
    (sub : ∀ e ∈ h, e ∈ h') : Site g cod tag h' O tr K st j y := by
  obtain ⟨T, len, hplay, hlen, lt, calls, blk⟩ := site
  exact ⟨T, len, hplay, hlen, lt, fun e he => sub e (calls e he), blk⟩

/-- A site on `O` is a site on every table that answers the pairs as they say, with the same
elements squeezed. -/
theorem Site.transfer {O' : Block F r c → Block F r c} {tr : List (Item F)} {K : Node α F}
    {st : DState F r c} {j : ℕ} {y : Block F r c} (site : Site g cod tag h O tr K st j y)
    (same : ∀ e ∈ h, O' e.1 = e.2) :
    Site g cod tag h O' tr K st j y ∧
      ((Duplex.squeeze st ((Duplex.rest st).length + j * r)).run O').1 =
        ((Duplex.squeeze st ((Duplex.rest st).length + j * r)).run O).1 := by
  obtain ⟨T, len, hplay, hlen, lt, sub, blk⟩ := site
  have calls : ∀ e ∈ (Duplex.squeeze st ((Duplex.rest st).length + j * r)).trace O,
      O' e.1 = e.2 := fun e he => same e (sub e (List.mem_append_right _ he))
  have run := OracleComp.run_eq_of_trace calls
  refine ⟨⟨T, len, play_transfer hplay fun e he => same e (sub e (List.mem_append_left _ he)),
    hlen, lt, ?_, ?_⟩, by rw [run]⟩
  · rw [OracleComp.trace_eq_of_trace calls]
    exact sub
  · rw [run]
    exact blk

/-- **The last call of a draw's squeeze is at a site.** If the calls of a play to a draw, of the
elements that the rate holds, of `j` rates and of `m` more elements of it, with `0 < m ≤ r`, end
with the pair `(y, u)` after pairs of `h`, then the play is a site at `y` after `j` rates, the
squeeze reads the first `m` elements of `u`'s rate last, and it leaves `u` with the others. -/
theorem site_of_last (hr : 0 < r) {tr : List (Item F)}
    {K : Node α F} {st : DState F r c} {T : List (Block F r c × Block F r c)} {len : ℕ}
    (hplay : play g cod tag O tr = some (K, st, T)) (hlen : drawLen K.1 K.2 = some len)
    {j m : ℕ} (hm : 0 < m) (hmr : m ≤ r) (le : (Duplex.rest st).length + j * r + m ≤ len)
    {before : List (Block F r c × Block F r c)} {y u : Block F r c}
    (last : T ++ (Duplex.squeeze st ((Duplex.rest st).length + j * r + m)).trace O =
      before ++ [(y, u)])
    (sub : ∀ e ∈ before, e ∈ h) :
    Site g cod tag h O tr K st j y ∧
      ((Duplex.squeeze st ((Duplex.rest st).length + j * r + m)).run O).1 =
        ((Duplex.squeeze st ((Duplex.rest st).length + j * r)).run O).1 ++
          (List.ofFn u.1).take m ∧
      ((Duplex.squeeze st ((Duplex.rest st).length + j * r + m)).run O).2.block = u ∧
      Duplex.rest ((Duplex.squeeze st ((Duplex.rest st).length + j * r + m)).run O).2 =
        (List.ofFn u.1).drop m := by
  obtain ⟨tr₁, run₁, blk₁, rest₁⟩ := Duplex.squeeze_last_call O hr st j hm hmr
  rw [tr₁, ← List.append_assoc] at last
  obtain ⟨pre, one⟩ := List.append_inj' last rfl
  obtain ⟨rfl, rfl⟩ :
      ((Duplex.squeeze st ((Duplex.rest st).length + j * r)).run O).2.block = y ∧
        O ((Duplex.squeeze st ((Duplex.rest st).length + j * r)).run O).2.block = u := by
    simpa using one
  exact ⟨⟨T, len, hplay, hlen, by omega, by rw [pre]; exact sub, rfl⟩, run₁, blk₁, rest₁⟩

/-- A play reaches a node that the log reaches, when each of its draws does. -/
theorem arrives_of_step {log : Log α}
    (step : ∀ (tr₀ : List (Item F)) (K₀ : Node α F) (st₀ : DState F r c)
      (T₀ : List (Block F r c × Block F r c)) (v : List F) (K : Node α F),
      play g cod tag O tr₀ = some (K₀, st₀, T₀) → stepAt K₀.1 K₀.2 (.inr v) = some K →
      ((Duplex.squeeze st₀ v.length).run O).1 = v →
      (∀ e ∈ T₀ ++ (Duplex.squeeze st₀ v.length).trace O, e ∈ h) →
      Arrives log g K₀.1 → Arrives log g K.1) :
    ∀ (tr : List (Item F)) (K : Node α F) (st : DState F r c)
      (T : List (Block F r c × Block F r c)),
      play g cod tag O tr = some (K, st, T) → (∀ e ∈ T, e ∈ h) → Arrives log g K.1 := by
  intro tr
  induction tr using List.reverseRecOn with
  | nil =>
    intro K st T hp _
    obtain ⟨rfl, -, -⟩ : (⟨g, cod⟩ : Node α F) = K ∧ Duplex.init tag = st ∧ [] = T := by
      simpa [play] using hp
    exact .root
  | append_singleton tr it ih =>
    intro K st T hp sub
    rw [play_concat, Option.bind_eq_some_iff] at hp
    obtain ⟨⟨K₀, st₀, T₀⟩, h₀, hstep⟩ := hp
    have pre := playStep_calls hstep
    have before := ih K₀ st₀ T₀ h₀ fun e he => sub e (pre.subset he)
    cases it with
    | inl v =>
      simp only [playStep, Option.map_eq_some_iff, Prod.mk.injEq] at hstep
      obtain ⟨K', hK, rfl, -, -⟩ := hstep
      exact stepAt_inl_arrives hK before
    | inr v =>
      simp only [playStep] at hstep
      split at hstep
      next check =>
        simp only [Option.map_eq_some_iff, Prod.mk.injEq] at hstep
        obtain ⟨K', hK, rfl, -, rfl⟩ := hstep
        exact step tr K₀ st₀ T₀ v K' h₀ hK check sub before
      next => cases hstep

/-- The pending draw of a site: the elements squeezed, the number left, and the site's block. -/
noncomputable def sitePending (O : Block F r c → Block F r c) (K : Node α F) (st : DState F r c)
    (j : ℕ) (y : Block F r c) : PendingDraw α F r c :=
  ⟨K, ((Duplex.squeeze st ((Duplex.rest st).length + j * r)).run O).1,
    (drawLen K.1 K.2).getD 0 - ((Duplex.rest st).length + j * r), y⟩

open Classical in
/-- One answer for the pending draw `p`, which is not yet among the pending draws when it is the
`first` answer of its draw. -/
noncomputable def siteStep (p : PendingDraw α F r c) (first : Prop) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) : Log α × List (PendingDraw α F r c) :=
  advance p u (if first then x.2 else x.2.erase p) x.1

omit [Add F] in
theorem subset_siteStep_log (p : PendingDraw α F r c) (first : Prop) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) : ∀ e ∈ x.1, e ∈ (siteStep p first u x).1 := by
  intro e he
  simp only [siteStep, advance]
  split
  · exact (subset_chain _ _ _ _ _).1 e (List.mem_cons_of_mem _ he)
  · exact he

omit [Add F] in
open Classical in
theorem mem_siteStep_of_ne {p q : PendingDraw α F r c} (first : Prop) (u : Block F r c)
    {x : Log α × List (PendingDraw α F r c)} (mem : q ∈ x.2) (ne : q ≠ p) :
    q ∈ (siteStep p first u x).2 := by
  have kept : q ∈ if first then x.2 else x.2.erase p := by
    split
    · exact mem
    · exact (List.mem_erase_of_ne ne).mpr mem
  simp only [siteStep, advance]
  split
  · exact (subset_chain _ _ _ _ _).2 q kept
  · exact List.mem_cons_of_mem _ kept

omit [Add F] in
theorem edge_mem_siteStep {p : PendingDraw α F r c} (first : Prop) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) (le : p.rem ≤ r) :
    p.edge ((List.ofFn u.1).take p.rem) ∈ (siteStep p first u x).1 := by
  simp only [siteStep, advance, le, ↓reduceIte]
  exact (subset_chain _ _ _ _ _).1 _ (List.mem_cons_self ..)

omit [Add F] in
theorem mem_siteStep_of_gt {p : PendingDraw α F r c} (first : Prop) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) (gt : r < p.rem) :
    (⟨p.node, p.got ++ List.ofFn u.1, p.rem - r, u⟩ : PendingDraw α F r c) ∈
      (siteStep p first u x).2 := by
  simp only [siteStep, advance, Nat.not_le.mpr gt, ↓reduceIte]
  exact List.mem_cons_self ..

omit [Add F] in
/-- A draw that the rest of the answer's rate holds whole, after whole draws, is logged. -/
theorem along_edge_mem_siteStep {p : PendingDraw α F r c} (first : Prop) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) (le : p.rem ≤ r) {K' : Node α F} {v' : List F}
    (along : Along (childNode p.node.1 p.node.2 (p.got ++ (List.ofFn u.1).take p.rem))
      ((List.ofFn u.1).drop p.rem) K' v') {len : ℕ} (isDraw : drawLen K'.1 K'.2 = some len)
    (whole : len ≤ v'.length) :
    (K'.1, childOf K'.1 K'.2 (v'.take len)) ∈ (siteStep p first u x).1 := by
  simp only [siteStep, advance, le, ↓reduceIte]
  exact edge_mem_chain along isDraw whole u _

omit [Add F] in
/-- A draw that the rest of the answer's rate holds in part, after whole draws, is pending at the
answer. -/
theorem along_pending_mem_siteStep {p : PendingDraw α F r c} (first : Prop) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) (le : p.rem ≤ r) {K' : Node α F} {v' : List F}
    (along : Along (childNode p.node.1 p.node.2 (p.got ++ (List.ofFn u.1).take p.rem))
      ((List.ofFn u.1).drop p.rem) K' v') {len : ℕ} (isDraw : drawLen K'.1 K'.2 = some len)
    (part : v'.length < len) (some : v' ≠ []) :
    (⟨K', v', len - v'.length, u⟩ : PendingDraw α F r c) ∈ (siteStep p first u x).2 := by
  simp only [siteStep, advance, le, ↓reduceIte]
  exact pending_mem_chain along isDraw part some u _

/-- The state `y` is the block of the site `w` among the pairs `h`, on a permutation that agrees
with them. -/
def SiteAt (g : Game α) (cod : Codec F g) (tag : Fin c → F)
    (h : List (Block F r c × Block F r c)) (y : Block F r c)
    (w : Equiv.Perm (Block F r c) × List (Item F) × Node α F × DState F r c × ℕ) : Prop :=
  Agrees w.1 h ∧ Site g cod tag h w.1 w.2.1 w.2.2.1 w.2.2.2.1 w.2.2.2.2 y

open Classical in
/-- **The simulator.** The state after the fresh query `t` is answered `u`: a forward query at the
block of a site reads the next rate of the site's draw from `u`, and then the draws that follow
with no message between. -/
noncomputable def simulate (g : Game α) (cod : Codec F g) (tag : Fin c → F)
    (h : List (Block F r c × Block F r c)) (x : Log α × List (PendingDraw α F r c)) :
    PermQuery (Block F r c) → Block F r c → Log α × List (PendingDraw α F r c)
  | .inr _, _ => x
  | .inl y, u =>
    if found : ∃ w, SiteAt g cod tag h y w then
      siteStep (sitePending found.choose.1 found.choose.2.2.1 found.choose.2.2.2.1
        found.choose.2.2.2.2 y)
        ((Duplex.rest found.choose.2.2.2.1).length + found.choose.2.2.2.2 * r = 0) u x
    else x

theorem subset_simulate_log (h : List (Block F r c × Block F r c))
    (x : Log α × List (PendingDraw α F r c)) (t : PermQuery (Block F r c)) (u : Block F r c) :
    ∀ e ∈ x.1, e ∈ (simulate g cod tag h x t u).1 := by
  intro e he
  cases t with
  | inr y => exact he
  | inl y =>
    simp only [simulate]
    split
    · exact subset_siteStep_log _ _ _ _ e he
    · exact he

theorem mem_simulate_of_key_ne (h : List (Block F r c × Block F r c))
    {x : Log α × List (PendingDraw α F r c)} {y : Block F r c} (u : Block F r c)
    {q : PendingDraw α F r c} (mem : q ∈ x.2) (ne : q.key ≠ y) :
    q ∈ (simulate g cod tag h x (.inl y) u).2 := by
  simp only [simulate]
  split
  · exact mem_siteStep_of_ne _ _ mem fun same => ne (by rw [same]; rfl)
  · exact mem

end Sites

section Invariant

variable [AddCommGroup F] [DecidableEq F] {r c : ℕ}

/-- **The simulator names the site.** Where chains are unique, the simulator's step at a state
that is the block of a site is the step of that site. -/
theorem simulate_eq {g : Game α} {cod : Codec F g} {tag : Fin c → F}
    {roots : Finset (Fin c → F)} (htag : tag ∈ roots) {h : List (Block F r c × Block F r c)}
    (unique : ChainsUnique roots h) (hr : 0 < r)
    {y : Block F r c} (fresh : y ∉ h.map Prod.fst) {σ : Equiv.Perm (Block F r c)}
    (hσ : Agrees σ h) {tr : List (Item F)} {K : Node α F} {st : DState F r c} {j : ℕ}
    (site : Site g cod tag h σ tr K st j y) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) :
    simulate g cod tag h x (.inl y) u =
      siteStep (sitePending σ K st j y) ((Duplex.rest st).length + j * r = 0) u x := by
  have found : ∃ w, SiteAt g cod tag h y w := ⟨(σ, tr, K, st, j), hσ, site⟩
  simp only [simulate, found, ↓reduceDIte]
  obtain ⟨hw, sw⟩ := found.choose_spec
  generalize found.choose = w at hw sw ⊢
  obtain ⟨σ', tr', K', st', j'⟩ := w
  obtain ⟨moved, got⟩ := site.transfer (O' := σ') fun e he => hw e he
  obtain ⟨rfl, rfl⟩ := Site.unique htag unique hr fresh sw moved
  obtain ⟨T₁, len₁, p₁, -⟩ := id sw
  obtain ⟨T₂, len₂, p₂, -⟩ := id moved
  obtain ⟨rfl, rfl, -⟩ : K' = K ∧ st' = st ∧ T₁ = T₂ := by
    simpa using Option.some.inj (p₁.symm.trans p₂)
  simp only [sitePending]
  rw [got]

omit [DecidableEq F] in
/-- **A play that ends with the fresh pair.** Among the pairs `h` and a fresh pair `(y, u)`, a
play whose calls end with the fresh pair and whose state holds unread elements of the rate went
through the site at `y`: the answer completed that site's draw, and whole draws lead from the
node after it, on the rest of the answer's rate, to the play's node and unread elements. -/
theorem along_of_play {g : Game α} {cod : Codec F g} {tag : Fin c → F}
    {h : List (Block F r c × Block F r c)} (hr : 0 < r) (positive : Codec.Positive g cod)
    {y u : Block F r c} {σ : Equiv.Perm (Block F r c)} :
    ∀ (tr : List (Item F)) (K : Node α F) (st : DState F r c)
      (pre : List (Block F r c × Block F r c)),
      play g cod tag σ tr = some (K, st, pre ++ [(y, u)]) → (∀ e ∈ pre, e ∈ h) →
      Duplex.rest st ≠ [] →
      ∃ (tr₀ : List (Item F)) (K₀ : Node α F) (st₀ : DState F r c) (j₀ : ℕ),
        Site g cod tag h σ tr₀ K₀ st₀ j₀ y ∧ (sitePending σ K₀ st₀ j₀ y).rem ≤ r ∧
        st.block = u ∧
        Along (childNode K₀.1 K₀.2 ((sitePending σ K₀ st₀ j₀ y).got ++
            (List.ofFn u.1).take (sitePending σ K₀ st₀ j₀ y).rem))
          ((List.ofFn u.1).drop (sitePending σ K₀ st₀ j₀ y).rem) K (Duplex.rest st) := by
  intro tr
  induction tr using List.reverseRecOn with
  | nil =>
    intro K st pre hplay _ _
    have : ([] : List (Block F r c × Block F r c)) = pre ++ [(y, u)] := by
      simpa [play] using (congrArg (Option.map fun s => s.2.2) hplay)
    simp at this
  | append_singleton tr it ih =>
    intro K st pre hplay sub unread
    obtain ⟨trP, v, KP, stP, TP, same, hP, hlenP, rfl, check, rfl, calls⟩ :=
      play_last_squeeze hplay unread
    obtain ⟨rfl, -⟩ := List.append_inj' same rfl
    have vpos : 0 < v.length := drawLen_pos (play_positive positive hP) hlenP
    rcases Duplex.squeeze_count_cases hr stP v.length with within | ⟨j, m, hjm, hm, hmr⟩
    · obtain ⟨nocall, got, rest', blk⟩ := Duplex.squeeze_within (σ : Block F r c → Block F r c)
        stP within
      rw [nocall, List.append_nil] at calls
      subst calls
      have unreadP : Duplex.rest stP ≠ [] := fun empty => by
        rw [empty, List.length_nil] at within
        omega
      obtain ⟨tr₀, K₀, st₀, j₀, site, le, blkP, along⟩ := ih KP stP pre hP sub unreadP
      refine ⟨tr₀, K₀, st₀, j₀, site, le, blk.trans blkP, ?_⟩
      have next := along.snoc hlenP within
      rw [← got, check, ← rest'] at next
      exact next
    · have calls' : TP ++ (Duplex.squeeze stP ((Duplex.rest stP).length + j * r + m)).trace σ =
          pre ++ [(y, u)] := by
        rw [← hjm]
        exact calls.symm
      obtain ⟨site, got, blk, rest'⟩ := site_of_last hr hP hlenP hm hmr (by omega) calls' sub
      have rem : (sitePending (σ : Block F r c → Block F r c) KP stP j y).rem = m := by
        simp only [sitePending, hlenP, Option.getD_some]
        omega
      refine ⟨tr, KP, stP, j, site, rem.trans_le hmr, by rw [hjm]; exact blk, ?_⟩
      have veq : v = (sitePending (σ : Block F r c → Block F r c) KP stP j y).got ++
          (List.ofFn u.1).take m := by
        rw [← check, hjm, got]
        rfl
      rw [rem, hjm, rest', ← veq]
      exact .here _ _

variable (g : Game α) (cod : Codec F g) (tag : Fin c → F) (roots : Finset (Fin c → F))

/-- **The simulator's invariant.** Chains are unique among the pairs `h`; a transcript that plays
with calls among `h` reaches a node that the log reaches; and a site that has read an element of
its draw, at a block that `h` does not answer, has its draw pending. -/
structure Inv (h : List (Block F r c × Block F r c)) (x : Log α × List (PendingDraw α F r c)) :
    Prop where
  /-- Every state has at most one backtracking chain. -/
  unique : ChainsUnique roots h
  /-- A play among the pairs reaches a node that the log reaches. -/
  arrives : ∀ σ : Equiv.Perm (Block F r c), Agrees σ h →
    ∀ (tr : List (Item F)) (K : Node α F) (st : DState F r c)
      (T : List (Block F r c × Block F r c)),
      play g cod tag σ tr = some (K, st, T) → (∀ e ∈ T, e ∈ h) → Arrives x.1 g K.1
  /-- A site that has read an element has its draw pending. -/
  pending : ∀ σ : Equiv.Perm (Block F r c), Agrees σ h →
    ∀ (tr : List (Item F)) (K : Node α F) (st : DState F r c) (j : ℕ) (y : Block F r c),
      Site g cod tag h σ tr K st j y → 0 < (Duplex.rest st).length + j * r →
        y ∉ h.map Prod.fst → sitePending σ K st j y ∈ x.2

variable {g cod tag roots}

omit [DecidableEq F] in
/-- The invariant at the start: no pairs, an empty log, and no pending draw. -/
theorem Inv.nil (positive : Codec.Positive g cod) (hr : 0 < r) :
    Inv (r := r) g cod tag roots [] ([], []) := by
  refine ⟨chainsUnique_nil, fun σ _ => arrives_of_step ?_, ?_⟩
  · intro tr₀ K₀ st₀ T₀ v K h₀ hK _ sub _
    have hlen := (stepAt_inr hK).1
    obtain rfl : T₀ = [] := List.eq_nil_iff_forall_not_mem.mpr fun e he =>
      List.not_mem_nil (sub e (List.mem_append_left _ he))
    have full := play_full_of_no_call positive hr h₀
    have called := Duplex.mem_squeeze_trace_of_rest_lt (σ : Block F r c → Block F r c) hr st₀
      (j := 0) (n := v.length)
      (by rw [Duplex.rest_of_full full]; simpa using drawLen_pos (play_positive positive h₀) hlen)
    exact absurd (sub _ (List.mem_append_right _ called)) List.not_mem_nil
  · intro σ _ tr K st j y site hj _
    obtain ⟨T, len, hplay, hlen, -, sub, -⟩ := site
    obtain rfl : T = [] := List.eq_nil_iff_forall_not_mem.mpr fun e he =>
      List.not_mem_nil (sub e (List.mem_append_left _ he))
    have full := play_full_of_no_call positive hr hplay
    have called := Duplex.mem_squeeze_trace_of_rest_lt (σ : Block F r c → Block F r c) hr st
      (j := 0) (n := (Duplex.rest st).length + j * r)
      (by rw [Duplex.rest_of_full full] at hj ⊢; simpa using hj)
    have empty : Duplex.rest st = [] := Duplex.rest_of_full full
    rw [empty] at called sub
    simp only [List.length_nil, Nat.zero_add, Nat.zero_mul] at called sub
    exact absurd (sub _ (List.mem_append_right _ called)) List.not_mem_nil

omit [DecidableEq F] in
/-- A pair known already keeps the invariant. -/
theorem Inv.again {h : List (Block F r c × Block F r c)} {x : Log α × List (PendingDraw α F r c)}
    (inv : Inv g cod tag roots h x) {p : Block F r c × Block F r c} (known : p ∈ h) :
    Inv g cod tag roots (p :: h) x := by
  have back : ∀ e ∈ p :: h, e ∈ h := fun e he => by
    rcases List.mem_cons.mp he with rfl | he
    · exact known
    · exact he
  refine ⟨chainsUnique_cons_of_mem known inv.unique, ?_, ?_⟩
  · intro σ hσ tr K st T hplay sub
    exact inv.arrives σ (agrees_cons.mp hσ).2 tr K st T hplay fun e he => back e (sub e he)
  · intro σ hσ tr K st j y site hj hy
    exact inv.pending σ (agrees_cons.mp hσ).2 tr K st j y (site.mono back) hj fun mem =>
      hy (by rw [List.map_cons]; exact List.mem_cons_of_mem _ mem)

/-- A fresh backward answer whose capacity is not known keeps the invariant: its pair is no call
of a sponge. -/
theorem Inv.backward (htag : tag ∈ roots) {h : List (Block F r c × Block F r c)}
    {x : Log α × List (PendingDraw α F r c)} (inv : Inv g cod tag roots h x) {y u : Block F r c}
    (hc : u.2 ∉ knownCaps roots h (.inr y))
    (consistent : ∃ σ : Equiv.Perm (Block F r c), Agrees σ ((u, y) :: h)) :
    Inv g cod tag roots ((u, y) :: h) x := by
  obtain ⟨σ₀, hσ₀⟩ := consistent
  obtain ⟨hroot, hcap, hP⟩ := not_mem_knownCaps (agrees_cons.mp hσ₀).2 hc
  have hself : y.2 ≠ u.2 := Ne.symm hcap
  have htagne : tag ≠ u.2 := fun same => hroot (same ▸ htag)
  have hout : ∀ q ∈ h, q.2.2 ≠ u.2 := fun q hq => (hP q hq).2
  refine ⟨chainsUnique_cons_newIn hroot hcap hP inv.unique, ?_, ?_⟩
  · intro σ hσ tr K st T hplay sub
    refine inv.arrives σ (agrees_cons.mp hσ).2 tr K st T hplay ?_
    obtain ⟨-, rfl⟩ := play_run hplay
    exact Duplex.calls_subset_of_new_input tag _ htagne hself hout sub
  · intro σ hσ tr K st j y' site hj hy'
    obtain ⟨T, len, hplay, hlen, lt, sub, blk⟩ := site
    refine inv.pending σ (agrees_cons.mp hσ).2 tr K st j y' ⟨T, len, hplay, hlen, lt, ?_, blk⟩ hj
      fun mem => hy' (by rw [List.map_cons]; exact List.mem_cons_of_mem _ mem)
    rw [play_squeeze_calls hplay] at sub ⊢
    exact Duplex.calls_subset_of_new_input tag _ htagne hself hout sub

/-- **A fresh forward answer.** An answer whose capacity is not known keeps the invariant with the
simulator's step: a play that the new pair extends ends with it or reads on in its rate, from the
site the simulator read. -/
theorem Inv.forward (htag : tag ∈ roots) (positive : Codec.Positive g cod) (hr : 0 < r)
    {h : List (Block F r c × Block F r c)} {x : Log α × List (PendingDraw α F r c)}
    (inv : Inv g cod tag roots h x) {y u : Block F r c} (fresh : y ∉ h.map Prod.fst)
    (hc : u.2 ∉ knownCaps roots h (.inl y))
    (consistent : ∃ σ : Equiv.Perm (Block F r c), Agrees σ ((y, u) :: h)) :
    Inv g cod tag roots ((y, u) :: h) (simulate g cod tag h x (.inl y) u) := by
  obtain ⟨σ₀, hσ₀⟩ := consistent
  obtain ⟨hroot, hcap, hP⟩ := not_mem_knownCaps (agrees_cons.mp hσ₀).2 hc
  have hself : y.2 ≠ u.2 := Ne.symm hcap
  have hin : ∀ q ∈ h, q.1.2 ≠ u.2 := fun q hq => (hP q hq).1
  refine ⟨chainsUnique_cons_newOut hroot hself hP inv.unique, ?_, ?_⟩
  · intro σ hσ
    have hσh := (agrees_cons.mp hσ).2
    refine arrives_of_step ?_
    intro tr₀ K₀ st₀ T₀ v K h₀ hK check sub before
    obtain ⟨hlen, rfl⟩ := stepAt_inr hK
    rw [play_squeeze_calls h₀] at sub
    rcases Duplex.calls_subset_or_last tag _ hself hin sub with all | ⟨pre, last, subpre⟩
    · rw [← play_squeeze_calls h₀] at all
      have hplay : play g cod tag σ (tr₀ ++ [.inr v]) =
          some (childNode K₀.1 K₀.2 v, ((Duplex.squeeze st₀ v.length).run σ).2,
            T₀ ++ (Duplex.squeeze st₀ v.length).trace σ) := by
        rw [play_concat, h₀]
        simp only [Option.bind_some, playStep, check, ↓reduceIte, hK, Option.map_some]
      exact (inv.arrives σ hσh _ _ _ _ hplay all).mono (subset_simulate_log h x _ u)
    · rw [← play_squeeze_calls h₀] at last
      rw [childNode_fst]
      refine arrives_childOf hlen before ?_
      rcases Duplex.squeeze_count_cases hr st₀ v.length with within | ⟨j, m, hjm, hm, hmr⟩
      · obtain ⟨nocall, got, -, -⟩ := Duplex.squeeze_within (σ : Block F r c → Block F r c)
          st₀ within
        rw [nocall, List.append_nil] at last
        subst last
        have vpos : 0 < v.length := drawLen_pos (play_positive positive h₀) hlen
        have unread : Duplex.rest st₀ ≠ [] := fun empty => by
          rw [empty, List.length_nil] at within
          omega
        obtain ⟨trs, Ks, sts, js, site, le, -, along⟩ :=
          along_of_play hr positive _ _ _ _ h₀ subpre unread
        rw [simulate_eq htag inv.unique hr fresh hσh site]
        have logged := along_edge_mem_siteStep ((Duplex.rest sts).length + js * r = 0) u x le
          along hlen within
        rw [← got, check] at logged
        exact logged
      · rw [hjm] at last
        obtain ⟨site, got, -, -⟩ := site_of_last hr h₀ hlen hm hmr (by omega) last subpre
        rw [simulate_eq htag inv.unique hr fresh hσh site]
        have rem : (sitePending (σ : Block F r c → Block F r c) K₀ st₀ j y).rem = m := by
          simp only [sitePending, hlen, Option.getD_some]
          omega
        have logged := edge_mem_siteStep ((Duplex.rest st₀).length + j * r = 0) u x
          (rem.trans_le hmr)
        rw [rem] at logged
        have veq : v = (sitePending (σ : Block F r c → Block F r c) K₀ st₀ j y).got ++
            (List.ofFn u.1).take m := by
          rw [← check, hjm, got]
          rfl
        rw [veq]
        exact logged
  · intro σ hσ tr K st j y' site hj hy'
    have hσh := (agrees_cons.mp hσ).2
    obtain ⟨T, len, hplay, hlen, lt, sub, blk⟩ := id site
    have hy'h : y' ∉ h.map Prod.fst := fun mem =>
      hy' (by rw [List.map_cons]; exact List.mem_cons_of_mem _ mem)
    have hne : y' ≠ y := fun same => hy' (by rw [List.map_cons, same]; exact List.mem_cons_self ..)
    rw [play_squeeze_calls hplay] at sub
    rcases Duplex.calls_subset_or_last tag _ hself hin sub with all | ⟨pre, last, subpre⟩
    · rw [← play_squeeze_calls hplay] at all
      exact mem_simulate_of_key_ne h u
        (inv.pending σ hσh tr K st j y' ⟨T, len, hplay, hlen, lt, all, blk⟩ hj hy'h) hne
    · rw [← play_squeeze_calls hplay] at last
      rcases Nat.eq_zero_or_pos j with rfl | jpos
      · rw [Nat.zero_mul, Nat.add_zero] at last lt blk hj
        obtain ⟨nocall, got, -, same⟩ := Duplex.squeeze_within (σ : Block F r c → Block F r c)
          st (le_refl (Duplex.rest st).length)
        rw [nocall, List.append_nil] at last
        subst last
        have unread : Duplex.rest st ≠ [] := fun empty => by
          rw [empty, List.length_nil] at hj
          omega
        obtain ⟨trs, Ks, sts, js, site₀, le, blk', along⟩ :=
          along_of_play hr positive _ _ _ _ hplay subpre unread
        rw [simulate_eq htag inv.unique hr fresh hσh site₀]
        have added := along_pending_mem_siteStep ((Duplex.rest sts).length + js * r = 0) u x le
          along hlen lt unread
        have this : sitePending (σ : Block F r c → Block F r c) K st 0 y' =
            ⟨K, Duplex.rest st, len - (Duplex.rest st).length, u⟩ := by
          simp only [sitePending, Nat.zero_mul, Nat.add_zero, hlen, Option.getD_some, got,
            List.take_length, ← blk, same, blk']
        rw [this]
        exact added
      · obtain ⟨j, rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
        rw [Nat.succ_mul, ← Nat.add_assoc] at last lt blk
        obtain ⟨site₀, got, blk', -⟩ := site_of_last hr hplay hlen hr le_rfl lt.le last subpre
        rw [simulate_eq htag inv.unique hr fresh hσh site₀]
        have gt : r < (sitePending (σ : Block F r c → Block F r c) K st j y).rem := by
          simp only [sitePending, hlen, Option.getD_some]
          omega
        have added := mem_siteStep_of_gt ((Duplex.rest st).length + j * r = 0) u x gt
        have same : sitePending (σ : Block F r c → Block F r c) K st (j + 1) y' =
            ⟨(sitePending (σ : Block F r c → Block F r c) K st j y).node,
              (sitePending (σ : Block F r c → Block F r c) K st j y).got ++ List.ofFn u.1,
              (sitePending (σ : Block F r c → Block F r c) K st j y).rem - r, u⟩ := by
          simp only [sitePending, Nat.succ_mul, ← Nat.add_assoc, got, ← blk, blk', Nat.sub_sub,
            List.take_of_length_le (List.length_ofFn (f := u.1)).le]
        rw [same]
        exact added

section Value

variable [Fintype F]

omit [DecidableEq F] in
/-- The whole of a draw that the log reaches costs one query. -/
theorem expect_first_le (V : Value g) (n : ℕ) {p : PendingDraw α F r c} {len : ℕ}
    (isDraw : drawLen p.node.1 p.node.2 = some len) (got : p.got = []) (rem : p.rem = len)
    {log : Log α} (arrives : Arrives log g p.node.1) (ps : List (PendingDraw α F r c)) :
    𝔼 w : Fin p.rem → F, pendValue V n ps (p.edge (List.ofFn w) :: log) ≤
      pendValue V (n + 1) ps log := by
  obtain ⟨node, got', rem', key⟩ := p
  simp only at isDraw got rem arrives
  subst got rem
  simpa [PendingDraw.edge] using expect_edge_le V n isDraw arrives ps

/-- **A forward query costs a run of draws.** For a game with runs of at most `D` draws, the value
after the simulator's step, averaged over a uniform answer, is at most the value with `D` more
queries. -/
theorem expect_simulate_le {D : ℕ} (htag : tag ∈ roots) (positive : Codec.Positive g cod)
    (runs : RunsLe D g 0) (hr : 0 < r) (V : Value g) (n : ℕ)
    {h : List (Block F r c × Block F r c)}
    {x : Log α × List (PendingDraw α F r c)} (inv : Inv g cod tag roots h x) {y : Block F r c}
    (fresh : y ∉ h.map Prod.fst) :
    𝔼 u : Block F r c, pendValue V n (simulate g cod tag h x (.inl y) u).2
        (simulate g cod tag h x (.inl y) u).1 ≤
      pendValue V (n + D) x.2 x.1 := by
  by_cases found : ∃ w, SiteAt g cod tag h y w
  · obtain ⟨⟨σ, tr, K, st, j⟩, hσ, site⟩ := found
    simp only [simulate_eq htag inv.unique hr fresh hσ site, siteStep]
    obtain ⟨T, len, hplay, hlen, lt, sub, blk⟩ := id site
    have arrives := inv.arrives σ hσ tr K st T hplay fun e he =>
      sub e (List.mem_append_left _ he)
    have runs' := play_runs runs hplay
    have some : 0 < D := (runs'.child hlen []).1
    have step := fun ps => expect_pendValue_advance_le V n
      (sitePending (σ : Block F r c → Block F r c) K st j y) hlen runs'
      (play_positive positive hplay) ps x.1 arrives
    by_cases first : (Duplex.rest st).length + j * r = 0
    · simp only [first, ↓reduceIte]
      refine (step x.2).trans ?_
      rw [show n + D = n + (D - 1) + 1 by omega]
      refine expect_first_le V (n + (D - 1)) (len := len) hlen ?_ ?_ arrives x.2
      · simp only [sitePending, first]
        rfl
      · simp only [sitePending, hlen, Option.getD_some, first, Nat.sub_zero]
    · simp only [first, ↓reduceIte]
      refine (step _).trans ?_
      rw [← pendValue_erase V (n + (D - 1)) _ x.2 x.1
        (inv.pending σ hσ tr K st j y site (Nat.pos_of_ne_zero first) fresh)]
      exact pendValue_mono V (n + (D - 1)) (by omega) x.2 x.1
  · simp only [simulate, found, ↓reduceDIte]
    rw [Fintype.expect_const]
    exact pendValue_le_add V n D x.2 x.1

omit [DecidableEq F] in
/-- Where a transcript plays to a result with calls among the pairs, and the value is one at every
log that counts a path to that result, the value with the pending draws is one. -/
theorem one_le_of_play (V : Value g) (n : ℕ) {h : List (Block F r c × Block F r c)}
    {x : Log α × List (PendingDraw α F r c)} (inv : Inv g cod tag roots h x)
    {σ : Equiv.Perm (Block F r c)} (hσ : Agrees σ h) {tr : List (Item F)} {st : DState F r c}
    {T : List (Block F r c × Block F r c)} {a : α}
    (hplay : play g cod tag σ tr = some (⟨Game.pure a, ()⟩, st, T)) (sub : ∀ e ∈ T, e ∈ h)
    (won : ∀ (log : Log α) (p : Pos g), walk log g p = some a → 1 ≤ V.val n log) :
    1 ≤ pendValue V n x.2 x.1 := by
  obtain ⟨p, walked⟩ := (inv.arrives σ hσ _ _ _ _ hplay sub).exists_walk () a rfl
  exact one_le_pendValue V n x.2 fun log sub' => won log p (walk_mono sub' g p a walked)

end Value

end Invariant

end ProtogaLattice.Compression.Game
