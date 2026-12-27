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
  rate of that site's draw from `u`: the draw is logged if the rate completes it, and pending
  with one more rate otherwise.
* `Inv h x`: chains are unique among the pairs `h`; every transcript that plays with calls among
  `h` reaches a node that the log reaches (`Arrives`); and every site past its first rate, at a
  block that `h` does not answer, has its draw pending.
* `Inv.nil`, `Inv.again`, `Inv.backward`, `Inv.forward`: the invariant holds at the start, and is
  kept by a pair known already and by a fresh answer whose capacity is not known.
* `expect_simulate_le`: the value after a forward query, averaged over a uniform answer, is at
  most the value with one more query of the experiment.
* `one_le_of_play`: where a transcript plays to a result in `E` with calls among `h`, the value
  is one.
-/

namespace ProtogaLattice.Compression.Game

open Finset
open scoped BigOperators
open ProtogaLattice.RoK

variable {α : Type} {F : Type}

theorem exists_rates {r n : ℕ} (hr : 0 < r) (hn : 0 < n) :
    ∃ j m, n = j * r + m ∧ 0 < m ∧ m ≤ r := by
  refine ⟨(n - 1) / r, (n - 1) % r + 1, ?_, Nat.succ_pos _, Nat.mod_lt _ hr⟩
  have := Nat.div_add_mod (n - 1) r
  rw [Nat.mul_comm] at this
  omega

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
      ((Duplex.squeeze st (j * r)).run O').1 = ((Duplex.squeeze st (j * r)).run O).1 := by
  obtain ⟨T, len, hplay, hlen, lt, sub, blk⟩ := site
  have calls : ∀ e ∈ (Duplex.squeeze st (j * r)).trace O, O' e.1 = e.2 := fun e he =>
    same e (sub e (List.mem_append_right _ he))
  have run := OracleComp.run_eq_of_trace calls
  refine ⟨⟨T, len, play_transfer hplay fun e he => same e (sub e (List.mem_append_left _ he)),
    hlen, lt, ?_, ?_⟩, by rw [run]⟩
  · rw [OracleComp.trace_eq_of_trace calls]
    exact sub
  · rw [run]
    exact blk

/-- **The last call of a draw's squeeze is at a site.** If the calls of a play to a draw and of
`j` rates and `m` more elements of it, with `0 < m ≤ r`, end with the pair `(y, u)` after pairs
of `h`, then the play is a site at `y` after `j` rates, and the squeeze reads `u`'s rate last. -/
theorem site_of_last (spaced : Codec.Spaced g cod) (hr : 0 < r) {tr : List (Item F)}
    {K : Node α F} {st : DState F r c} {T : List (Block F r c × Block F r c)} {len : ℕ}
    (hplay : play g cod tag O tr = some (K, st, T)) (hlen : drawLen K.1 K.2 = some len)
    {j m : ℕ} (hm : 0 < m) (hmr : m ≤ r) (le : j * r + m ≤ len)
    {before : List (Block F r c × Block F r c)} {y u : Block F r c}
    (last : T ++ (Duplex.squeeze st (j * r + m)).trace O = before ++ [(y, u)])
    (sub : ∀ e ∈ before, e ∈ h) :
    Site g cod tag h O tr K st j y ∧
      ((Duplex.squeeze st (j * r + m)).run O).1 =
        ((Duplex.squeeze st (j * r)).run O).1 ++ (List.ofFn u.1).take m ∧
      ((Duplex.squeeze st (j * r + m)).run O).2.block = u := by
  have full := (play_spaced spaced hplay).2 (isDraw_of_drawLen hlen)
  have full₁ := Duplex.squeezePos_squeeze_blocks O hr j st full
  obtain ⟨tr₁, run₁, blk₁⟩ := Duplex.squeeze_last_block O _ full₁ hm hmr
  rw [Duplex.squeeze_trace_add, tr₁, ← List.append_assoc] at last
  obtain ⟨pre, one⟩ := List.append_inj' last rfl
  obtain ⟨rfl, rfl⟩ : ((Duplex.squeeze st (j * r)).run O).2.block = y ∧
      O ((Duplex.squeeze st (j * r)).run O).2.block = u := by simpa using one
  refine ⟨⟨T, len, hplay, hlen, by omega, by rw [pre]; exact sub, rfl⟩, ?_, ?_⟩
  · rw [Duplex.squeeze_run_add, run₁]
  · rw [Duplex.squeeze_run_add]
    exact blk₁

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

/-- The pending draw of a site: the elements of the rates squeezed, the number left, and the
site's block. -/
noncomputable def sitePending (O : Block F r c → Block F r c) (K : Node α F) (st : DState F r c)
    (j : ℕ) (y : Block F r c) : PendingDraw α F r c :=
  ⟨K, ((Duplex.squeeze st (j * r)).run O).1, (drawLen K.1 K.2).getD 0 - j * r, y⟩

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
  · exact List.mem_cons_of_mem _ he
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
  · exact kept
  · exact List.mem_cons_of_mem _ kept

omit [Add F] in
theorem edge_mem_siteStep {p : PendingDraw α F r c} (first : Prop) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) (le : p.rem ≤ r) :
    p.edge ((List.ofFn u.1).take p.rem) ∈ (siteStep p first u x).1 := by
  simp only [siteStep, advance, le, ↓reduceIte]
  exact List.mem_cons_self ..

omit [Add F] in
theorem mem_siteStep_of_gt {p : PendingDraw α F r c} (first : Prop) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) (gt : r < p.rem) :
    (⟨p.node, p.got ++ List.ofFn u.1, p.rem - r, u⟩ : PendingDraw α F r c) ∈
      (siteStep p first u x).2 := by
  simp only [siteStep, advance, Nat.not_le.mpr gt, ↓reduceIte]
  exact List.mem_cons_self ..

/-- The state `y` is the block of the site `w` among the pairs `h`, on a permutation that agrees
with them. -/
def SiteAt (g : Game α) (cod : Codec F g) (tag : Fin c → F)
    (h : List (Block F r c × Block F r c)) (y : Block F r c)
    (w : Equiv.Perm (Block F r c) × List (Item F) × Node α F × DState F r c × ℕ) : Prop :=
  Agrees w.1 h ∧ Site g cod tag h w.1 w.2.1 w.2.2.1 w.2.2.2.1 w.2.2.2.2 y

open Classical in
/-- **The simulator.** The state after the fresh query `t` is answered `u`: a forward query at the
block of a site reads the next rate of the site's draw from `u`. -/
noncomputable def simulate (g : Game α) (cod : Codec F g) (tag : Fin c → F)
    (h : List (Block F r c × Block F r c)) (x : Log α × List (PendingDraw α F r c)) :
    PermQuery (Block F r c) → Block F r c → Log α × List (PendingDraw α F r c)
  | .inr _, _ => x
  | .inl y, u =>
    if found : ∃ w, SiteAt g cod tag h y w then
      siteStep (sitePending found.choose.1 found.choose.2.2.1 found.choose.2.2.2.1
        found.choose.2.2.2.2 y) (found.choose.2.2.2.2 = 0) u x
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
    (unique : ChainsUnique roots h) (spaced : Codec.Spaced g cod) (hr : 0 < r)
    {y : Block F r c} (fresh : y ∉ h.map Prod.fst) {σ : Equiv.Perm (Block F r c)}
    (hσ : Agrees σ h) {tr : List (Item F)} {K : Node α F} {st : DState F r c} {j : ℕ}
    (site : Site g cod tag h σ tr K st j y) (u : Block F r c)
    (x : Log α × List (PendingDraw α F r c)) :
    simulate g cod tag h x (.inl y) u = siteStep (sitePending σ K st j y) (j = 0) u x := by
  have found : ∃ w, SiteAt g cod tag h y w := ⟨(σ, tr, K, st, j), hσ, site⟩
  simp only [simulate, found, ↓reduceDIte]
  obtain ⟨hw, sw⟩ := found.choose_spec
  generalize found.choose = w at hw sw ⊢
  obtain ⟨σ', tr', K', st', j'⟩ := w
  obtain ⟨moved, got⟩ := site.transfer (O' := σ') fun e he => hw e he
  obtain ⟨rfl, rfl⟩ := Site.unique htag unique spaced hr fresh sw moved
  obtain ⟨T₁, len₁, p₁, -⟩ := id sw
  obtain ⟨T₂, len₂, p₂, -⟩ := id moved
  obtain ⟨rfl, rfl, -⟩ : K' = K ∧ st' = st ∧ T₁ = T₂ := by
    simpa using Option.some.inj (p₁.symm.trans p₂)
  simp only [sitePending]
  rw [got]

variable (g : Game α) (cod : Codec F g) (tag : Fin c → F) (roots : Finset (Fin c → F))

/-- **The simulator's invariant.** Chains are unique among the pairs `h`; a transcript that plays
with calls among `h` reaches a node that the log reaches; and a site past its first rate, at a
block that `h` does not answer, has its draw pending. -/
structure Inv (h : List (Block F r c × Block F r c)) (x : Log α × List (PendingDraw α F r c)) :
    Prop where
  /-- Every state has at most one backtracking chain. -/
  unique : ChainsUnique roots h
  /-- A play among the pairs reaches a node that the log reaches. -/
  arrives : ∀ σ : Equiv.Perm (Block F r c), Agrees σ h →
    ∀ (tr : List (Item F)) (K : Node α F) (st : DState F r c)
      (T : List (Block F r c × Block F r c)),
      play g cod tag σ tr = some (K, st, T) → (∀ e ∈ T, e ∈ h) → Arrives x.1 g K.1
  /-- A site past its first rate has its draw pending. -/
  pending : ∀ σ : Equiv.Perm (Block F r c), Agrees σ h →
    ∀ (tr : List (Item F)) (K : Node α F) (st : DState F r c) (j : ℕ) (y : Block F r c),
      Site g cod tag h σ tr K st j y → 0 < j → y ∉ h.map Prod.fst →
        sitePending σ K st j y ∈ x.2

variable {g cod tag roots}

omit [DecidableEq F] in
/-- The invariant at the start: no pairs, an empty log, and no pending draw. -/
theorem Inv.nil (spaced : Codec.Spaced g cod) (hr : 0 < r) :
    Inv (r := r) g cod tag roots [] ([], []) := by
  refine ⟨chainsUnique_nil, fun σ _ => arrives_of_step ?_, ?_⟩
  · intro tr₀ K₀ st₀ T₀ v K h₀ hK _ sub _
    have hlen := (stepAt_inr hK).1
    have full := (play_spaced spaced h₀).2 (isDraw_of_drawLen hlen)
    have positive : 0 * r < v.length := by
      rw [Nat.zero_mul]
      exact drawLen_pos (play_spaced spaced h₀).1 hlen
    exact absurd (sub _ (List.mem_append_right _
      (Duplex.mem_squeeze_trace_of_lt σ hr st₀ full positive))) List.not_mem_nil
  · intro σ _ tr K st j y site hj _
    obtain ⟨T, len, hplay, hlen, -, sub, -⟩ := site
    have full := (play_spaced spaced hplay).2 (isDraw_of_drawLen hlen)
    have positive : 0 * r < j * r := by
      rw [Nat.zero_mul]
      exact Nat.mul_pos hj hr
    exact absurd (sub _ (List.mem_append_right _
      (Duplex.mem_squeeze_trace_of_lt σ hr st full positive))) List.not_mem_nil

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
simulator's step: a play that the new pair extends ends with it, at the site the simulator
read. -/
theorem Inv.forward (htag : tag ∈ roots) (spaced : Codec.Spaced g cod) (hr : 0 < r)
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
    obtain ⟨hlen, hchild⟩ := stepAt_inr hK
    rw [play_squeeze_calls h₀] at sub
    rcases Duplex.calls_subset_or_last tag _ hself hin sub with all | ⟨pre, last, subpre⟩
    · rw [← play_squeeze_calls h₀] at all
      have hplay : play g cod tag σ (tr₀ ++ [.inr v]) =
          some (K, ((Duplex.squeeze st₀ v.length).run σ).2,
            T₀ ++ (Duplex.squeeze st₀ v.length).trace σ) := by
        rw [play_concat, h₀]
        simp only [Option.bind_some, playStep, check, ↓reduceIte, hK, Option.map_some]
      exact (inv.arrives σ hσh _ _ _ _ hplay all).mono (subset_simulate_log h x _ u)
    · rw [← play_squeeze_calls h₀] at last
      obtain ⟨j, m, hjm, hm, hmr⟩ := exists_rates hr (drawLen_pos (play_spaced spaced h₀).1 hlen)
      have split := check.symm
      rw [hjm] at last split
      obtain ⟨site, got, -⟩ := site_of_last spaced hr h₀ hlen hm hmr (by omega) last subpre
      rw [hchild]
      refine arrives_childOf hlen before ?_
      rw [simulate_eq htag inv.unique spaced hr fresh hσh site]
      have rem : (sitePending σ K₀ st₀ j y).rem = m := by
        simp only [sitePending, hlen, Option.getD_some]
        omega
      have logged := edge_mem_siteStep (j = 0) u x (rem.trans_le hmr)
      rw [rem] at logged
      rw [split, got]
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
      obtain ⟨j, rfl⟩ : ∃ j', j = j' + 1 := ⟨j - 1, by omega⟩
      rw [Nat.succ_mul] at last lt blk
      obtain ⟨site₀, got, blk'⟩ := site_of_last spaced hr hplay hlen hr le_rfl lt.le last subpre
      rw [simulate_eq htag inv.unique spaced hr fresh hσh site₀]
      have gt : r < (sitePending σ K st j y).rem := by
        simp only [sitePending, hlen, Option.getD_some]
        omega
      have added := mem_siteStep_of_gt (j = 0) u x gt
      have same : sitePending σ K st (j + 1) y' =
          ⟨(sitePending σ K st j y).node, (sitePending σ K st j y).got ++ List.ofFn u.1,
            (sitePending σ K st j y).rem - r, u⟩ := by
        simp only [sitePending, Nat.succ_mul, got, ← blk, blk', Nat.sub_sub,
          List.take_of_length_le (List.length_ofFn (f := u.1)).le]
      rw [same]
      exact added

section Value

variable [Fintype F]

omit [DecidableEq F] in
/-- The whole of a draw that the log reaches costs one query. -/
theorem expect_first_le (E : α → Prop) (n : ℕ) {p : PendingDraw α F r c} {len : ℕ}
    (isDraw : drawLen p.node.1 p.node.2 = some len) (got : p.got = []) (rem : p.rem = len)
    {log : Log α} (arrives : Arrives log g p.node.1) (ps : List (PendingDraw α F r c)) :
    𝔼 w : Fin p.rem → F, pendValue g E n ps (p.edge (List.ofFn w) :: log) ≤
      pendValue g E (n + 1) ps log := by
  obtain ⟨node, got', rem', key⟩ := p
  simp only at isDraw got rem arrives
  subst got rem
  simpa [PendingDraw.edge] using expect_edge_le g E n isDraw arrives ps

/-- **A forward query costs one query of the experiment.** The value after the simulator's step,
averaged over a uniform answer, is at most the value with one more query. -/
theorem expect_simulate_le (htag : tag ∈ roots) (spaced : Codec.Spaced g cod) (hr : 0 < r)
    (E : α → Prop) (n : ℕ) {h : List (Block F r c × Block F r c)}
    {x : Log α × List (PendingDraw α F r c)} (inv : Inv g cod tag roots h x) {y : Block F r c}
    (fresh : y ∉ h.map Prod.fst) :
    𝔼 u : Block F r c, pendValue g E n (simulate g cod tag h x (.inl y) u).2
        (simulate g cod tag h x (.inl y) u).1 ≤
      pendValue g E (n + 1) x.2 x.1 := by
  by_cases found : ∃ w, SiteAt g cod tag h y w
  · obtain ⟨⟨σ, tr, K, st, j⟩, hσ, site⟩ := found
    simp only [simulate_eq htag inv.unique spaced hr fresh hσ site, siteStep]
    rw [expect_pendValue_advance]
    obtain ⟨T, len, hplay, hlen, lt, sub, blk⟩ := id site
    by_cases first : j = 0
    · subst first
      simp only [↓reduceIte]
      refine expect_first_le E n (len := len) hlen ?_ ?_
        (inv.arrives σ hσ tr K st T hplay fun e he => sub e (List.mem_append_left _ he)) x.2
      · simp only [sitePending, Nat.zero_mul]
        rfl
      · simp only [sitePending, hlen, Option.getD_some, Nat.zero_mul, Nat.sub_zero]
    · simp only [first, ↓reduceIte]
      rw [← pendValue_erase g E n _ x.2 x.1
        (inv.pending σ hσ tr K st j y site (Nat.pos_of_ne_zero first) fresh)]
      exact pendValue_le_succ g E n x.2 x.1
  · simp only [simulate, found, ↓reduceDIte]
    rw [Fintype.expect_const]
    exact pendValue_le_succ g E n x.2 x.1

omit [DecidableEq F] in
/-- Where a transcript plays to a result in `E` with calls among the pairs, the value is one. -/
theorem one_le_of_play (E : α → Prop) (n : ℕ) {h : List (Block F r c × Block F r c)}
    {x : Log α × List (PendingDraw α F r c)} (inv : Inv g cod tag roots h x)
    {σ : Equiv.Perm (Block F r c)} (hσ : Agrees σ h) {tr : List (Item F)} {st : DState F r c}
    {T : List (Block F r c × Block F r c)} {a : α}
    (hplay : play g cod tag σ tr = some (⟨Game.pure a, ()⟩, st, T)) (sub : ∀ e ∈ T, e ∈ h)
    (inE : E a) : 1 ≤ pendValue g E n x.2 x.1 := by
  obtain ⟨p, walked⟩ := (inv.arrives σ hσ _ _ _ _ hplay sub).exists_walk () a rfl
  exact one_le_pendValue g E n inE x.2 walked

end Value

end Invariant

end ProtogaLattice.Compression.Game
