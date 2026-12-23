import ProtogaLattice.Proofs.Transcript.Duplex.Trace
import ProtogaLattice.Proofs.Transcript.Duplex.FreshForward
import ProtogaLattice.Proofs.Transcript.HashTree.Extract

/-!
# One permutation for the transcript and the tree: challenges and domain separation

Decision record: `paper/decisions/DR-013-fiat-shamir-assumption.md`, Next item 1, the permutation
step. WARP (ePrint 2025/753, footnote 11) asks that domain separation keep its Merkle oracle and
its Fiat-Shamir oracle apart and states nothing further. Here both are DR-008's sponge on one
permutation, from different capacities: the transcript's tag and the tree's leaf and node tags
(`Spec.Transcript.HashTree.Tree`). With all of them among the roots of `capEsc`
(`Proofs.Transcript.Duplex.Capacity`), a trace with no capacity collision gives every state at
most one backtracking chain (`chainsUnique_known`), hence one tag and one list of absorbed
blocks.

* `nodeEsc roots bad`: at a forward query whose state BackTrack names, by a root and blocks, the
  states whose rate is in that name's bad set. `spongeEsc`: its union with `capEsc`.
* `rate_not_mem_bad_of_btChain`: on a trace with no escape of `spongeEsc`, every known pair whose
  input has a chain to a root has its answer's rate outside the bad set of that root and those
  blocks. `follows_rate_not_mem_bad`, `run_rate_not_mem_bad`: so for the calls of a sponge's run.
* `follows_root_unique`, `follows_root_unique_of_not_traceEscapes`: a state that calls from two
  roots reach has one root and one list of blocks. `hashVec_call_ne_of_root_ne`: so no call of a
  hash from one tag is at a state a sponge from another tag reaches.
* `card_spongeEsc_le`, `card_spongeEscapes_le`, `spongeEscapes_le`: over a uniform permutation, a
  computation of at most `Q` queries escapes on at most a
  `(Q² + #roots · Q)/(|C| − 1) + Q β |C| / (|R| (|C| − 1))` share of the permutations, where
  every bad set has at most `β` of the `|R|` rates.
-/

namespace ProtogaLattice.RoK

open Finset Equiv PermQuery

section Node

variable {R C : Type*} [Fintype R] [Fintype C] [DecidableEq R] [DecidableEq C] [Sub R]

/-- The escape sets of a challenge in its bad set: at a forward query whose state BackTrack
names by a root and its absorbed blocks, the states whose rate is in that name's bad set. -/
noncomputable def nodeEsc (roots : Finset C) (bad : C × List R → Finset R)
    (h : List ((R × C) × (R × C))) : PermQuery (R × C) → Finset (R × C)
  | .inl x =>
    match backTrack roots h x with
    | .found nd => univ.filter fun s => s.1 ∈ bad nd
    | _ => ∅
  | .inr _ => ∅

/-- The escape sets of a sponge's two events: a known capacity, or a challenge in the bad set
of its state's name. -/
noncomputable def spongeEsc (roots : Finset C) (bad : C × List R → Finset R)
    (h : List ((R × C) × (R × C))) (t : PermQuery (R × C)) : Finset (R × C) :=
  capEsc roots h t ∪ nodeEsc roots bad h t

omit [DecidableEq C] [Sub R] in
/-- The states whose rate lies in `K`: `#K · |C|` of them. -/
theorem card_filter_fst_mem (K : Finset R) :
    #{s : R × C | s.1 ∈ K} = #K * Fintype.card C := by
  rw [show (univ.filter fun s : R × C => s.1 ∈ K) = K ×ˢ univ by ext s; simp, card_product,
    card_univ]

omit [DecidableEq C] in
theorem card_nodeEsc_le (roots : Finset C) {bad : C × List R → Finset R} {β : ℕ}
    (hβ : ∀ nd, #(bad nd) ≤ β) (h : List ((R × C) × (R × C))) (t : PermQuery (R × C)) :
    #(nodeEsc roots bad h t) ≤ β * Fintype.card C := by
  cases t with
  | inl x =>
    simp only [nodeEsc]
    cases backTrack roots h x with
    | found nd => rw [card_filter_fst_mem]; exact Nat.mul_le_mul_right _ (hβ nd)
    | none => simp
    | err => simp
  | inr y => simp [nodeEsc]

theorem card_spongeEsc_le (roots : Finset C) {bad : C × List R → Finset R} {β : ℕ}
    (hβ : ∀ nd, #(bad nd) ≤ β) (h : List ((R × C) × (R × C))) (t : PermQuery (R × C)) :
    #(spongeEsc roots bad h t) ≤
      (2 * #(dom h) + 1 + #roots) * Fintype.card R + β * Fintype.card C :=
  (card_union_le _ _).trans
    (Nat.add_le_add (card_capEsc_le roots h t) (card_nodeEsc_le roots hβ h t))

/-- **A challenge avoids its bad set.** Let `tr` be a trace of forward and backward queries to
`σ` with no escape of `spongeEsc`. Every known pair whose input has a backtracking chain to a
root has its answer's rate outside the bad set named by the chain's root and blocks. -/
theorem rate_not_mem_bad_of_btChain {roots : Finset C} {bad : C × List R → Finset R}
    {σ : Perm (R × C)} {tr : List (PermQuery (R × C) × (R × C))}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (hE : ¬ TraceEscapes (spongeEsc roots bad) [] tr)
    {p : (R × C) × (R × C)} (hp : p ∈ known [] tr) {ch : List ((R × C) × (R × C))}
    (hch : BTChain roots (known [] tr) p.1 ch) :
    p.2.1 ∉ bad (chainRoot p.1 ch, chainBlocks p.1 ch) := by
  obtain ⟨tr₀, tr₁, rfl, -, hout, hch₀⟩ :=
    forward_fresh_of_btChain (fun _ _ => subset_union_left) tr htr hE p hp ch hch
  have hu₀ : ChainsUnique roots (known [] tr₀) :=
    chainsUnique_known (σ := σ) (fun e he => htr e (List.mem_append_left _ he))
      (by simp [Agrees]) chainsUnique_nil fun hesc => hE (by
        rw [traceEscapes_append]
        exact Or.inl (traceEscapes_mono (fun _ _ => subset_union_left) hesc))
  have hbt := backTrack_eq_found hu₀ hch₀
  intro hmem
  refine hout (mem_union_right _ ?_)
  simp only [nodeEsc, hbt]
  simpa using hmem

/-- **Capacity collisions and bad challenges.** Over a uniform permutation of `R × C`, a
computation of at most `Q` queries draws a fresh answer of a known capacity, or one whose rate is
in the bad set of the queried state's name, on at most a
`∑_{k<Q} ((2k + 1 + #roots) |R| + β |C|) / (|R||C| − k)` share of the permutations, where every
bad set has at most `β` rates. -/
theorem card_spongeEscapes_le (roots : Finset C) {bad : C × List R → Finset R} {β : ℕ}
    (hβ : ∀ nd, #(bad nd) ≤ β) {α : Type*} {A : OracleComp (PermQuery (R × C)) (R × C) α}
    {Q : ℕ} (hA : A.QueryBound Q) :
    (#{σ : Perm (R × C) | PermEscapes (spongeEsc roots bad) A [] σ} : ℚ) ≤
      permEscapeSum (fun k => (2 * k + 1 + #roots) * Fintype.card R + β * Fintype.card C)
        (Fintype.card (R × C)) 0 Q * (Fintype.card (R × C)).factorial := by
  classical
  exact card_permEscapes_le _ _ (fun h t _ => card_spongeEsc_le roots hβ h t) hA

/-- **Capacity collisions and bad challenges, closed form.** With `Q ≤ |R|` and `2 ≤ |C|`, that
share is at most `(Q² + #roots · Q)/(|C| − 1) + Q β |C| / (|R| (|C| − 1))`: the capacity
collisions, and `Q` times the density `β/|R|` of a bad set times `|C|/(|C| − 1)`. -/
theorem spongeEscapes_le (roots : Finset C) {bad : C × List R → Finset R} {β : ℕ}
    (hβ : ∀ nd, #(bad nd) ≤ β) {α : Type*} {A : OracleComp (PermQuery (R × C)) (R × C) α}
    {Q : ℕ} (hA : A.QueryBound Q) (hQ : Q ≤ Fintype.card R) (hC : 2 ≤ Fintype.card C) :
    (#{σ : Perm (R × C) | PermEscapes (spongeEsc roots bad) A [] σ} : ℚ) /
        (Fintype.card (R × C)).factorial ≤
      ((Q ^ 2 + #roots * Q : ℕ) : ℚ) / (Fintype.card C - 1 : ℕ) +
        ((Q * (β * Fintype.card C) : ℕ) : ℚ) /
          (Fintype.card R * (Fintype.card C - 1) : ℕ) := by
  have hfact : (0 : ℚ) < (Fintype.card (R × C)).factorial := by exact_mod_cast Nat.factorial_pos _
  rw [div_le_iff₀ hfact]
  refine (card_spongeEscapes_le roots hβ hA).trans (mul_le_mul_of_nonneg_right ?_ hfact.le)
  set r := Fintype.card R
  set c := Fintype.card C
  have hM : Fintype.card (R × C) = r * c := Fintype.card_prod R C
  have hterm : ∀ k ∈ range Q,
      (((2 * k + 1 + #roots) * r + β * c : ℕ) : ℚ) / (Fintype.card (R × C) - 0 - k : ℕ) ≤
        ((2 * k + 1 + #roots : ℕ) : ℚ) / (c - 1 : ℕ) + ((β * c : ℕ) : ℚ) / (r * (c - 1) : ℕ) := by
    intro k hk
    have hk : k < Q := mem_range.mp hk
    have hr : 0 < r := by omega
    have hlow : r * (c - 1) ≤ Fintype.card (R × C) - 0 - k := by
      rw [hM, Nat.sub_zero, Nat.mul_sub_one]; omega
    have hpos : (0 : ℚ) < (r * (c - 1) : ℕ) := by
      exact_mod_cast Nat.mul_pos hr (by omega)
    have hr' : (r : ℚ) ≠ 0 := by exact_mod_cast hr.ne'
    calc (((2 * k + 1 + #roots) * r + β * c : ℕ) : ℚ) / (Fintype.card (R × C) - 0 - k : ℕ)
        ≤ (((2 * k + 1 + #roots) * r + β * c : ℕ) : ℚ) / (r * (c - 1) : ℕ) :=
          div_le_div_of_nonneg_left (Nat.cast_nonneg _) hpos (by exact_mod_cast hlow)
      _ = _ := by
          rw [Nat.cast_add, add_div]
          congr 1
          push_cast
          rw [mul_comm (r : ℚ), mul_div_mul_right _ _ hr']
  calc permEscapeSum (fun k => (2 * k + 1 + #roots) * r + β * c) (Fintype.card (R × C)) 0 Q
      = ∑ k ∈ range Q,
          (((2 * k + 1 + #roots) * r + β * c : ℕ) : ℚ) / (Fintype.card (R × C) - 0 - k : ℕ) := by
        simp only [permEscapeSum, zero_add]
    _ ≤ ∑ k ∈ range Q, (((2 * k + 1 + #roots : ℕ) : ℚ) / (c - 1 : ℕ) +
          ((β * c : ℕ) : ℚ) / (r * (c - 1) : ℕ)) := sum_le_sum hterm
    _ = _ := by
        rw [sum_add_distrib, ← Finset.sum_div, ← Nat.cast_sum, sum_range_two_mul_add_one_add,
          sum_const, card_range, nsmul_eq_mul]
        push_cast
        ring

end Node

namespace Duplex

variable {F : Type*} [AddCommGroup F] {r c : ℕ}

/-- **A state has one root and one list of blocks.** Where chains are unique among pairs that
hold two traces that follow blocks from two roots to one state, the roots are equal and so are
the blocks. -/
theorem follows_root_unique {O : Block F r c → Block F r c} {roots : Finset (Fin c → F)}
    {P : List (Block F r c × Block F r c)} (hu : ChainsUnique roots P) {ρ₁ ρ₂ : Fin c → F}
    (h₁ : ρ₁ ∈ roots) (h₂ : ρ₂ ∈ roots) {s : Block F r c} {ds₁ ds₂ : List (Fin r → F)}
    {tr₁ tr₂ : List (Block F r c × Block F r c)} (hf₁ : Follows O (0, ρ₁) ds₁ tr₁ s)
    (hP₁ : ∀ p ∈ tr₁, p ∈ P) (hf₂ : Follows O (0, ρ₂) ds₂ tr₂ s) (hP₂ : ∀ p ∈ tr₂, p ∈ P) :
    ρ₁ = ρ₂ ∧ ds₁ = ds₂ := by
  have e₁ := backTrack_follows h₁ hu hf₁ hP₁
  have e₂ := backTrack_follows h₂ hu hf₂ hP₂
  rw [e₁] at e₂
  have h := Search.found.inj e₂
  exact ⟨(Prod.ext_iff.mp h).1, List.reverse_injective (Prod.ext_iff.mp h).2⟩

/-- Each call of a trace that follows blocks from a root is at a state that a trace following
blocks from that root reaches, a prefix of it. -/
theorem follows_of_mem {O : Block F r c → Block F r c} {base s : Block F r c}
    {ds : List (Fin r → F)} {tr : List (Block F r c × Block F r c)} (hf : Follows O base ds tr s)
    {e : Block F r c × Block F r c} (he : e ∈ tr) :
    ∃ ds' tr', Follows O base ds' tr' e.1 ∧ ∀ p ∈ tr', p ∈ tr := by
  obtain ⟨a, b, rfl⟩ := List.append_of_mem he
  exact ⟨_, a, follows_prefix hf, fun p hp => List.mem_append_left _ hp⟩

variable [Fintype F] [DecidableEq F]

/-- **A state has one root, on a trace.** On a trace of a permutation with no capacity collision
for roots that hold `ρ₁` and `ρ₂`, two traces among its known pairs that follow blocks from
`(0, ρ₁)` and from `(0, ρ₂)` to one state have one root and the same blocks. -/
theorem follows_root_unique_of_not_traceEscapes {σ : Perm (Block F r c)}
    {roots : Finset (Fin c → F)} {tr : List (PermQuery (Block F r c) × Block F r c)}
    (htr : ∀ e ∈ tr, e.2 = answer σ e.1) (hE : ¬ TraceEscapes (capEsc roots) [] tr)
    {ρ₁ ρ₂ : Fin c → F} (h₁ : ρ₁ ∈ roots) (h₂ : ρ₂ ∈ roots) {s : Block F r c}
    {ds₁ ds₂ : List (Fin r → F)} {tr₁ tr₂ : List (Block F r c × Block F r c)}
    (hf₁ : Follows σ (0, ρ₁) ds₁ tr₁ s) (hP₁ : ∀ p ∈ tr₁, p ∈ known [] tr)
    (hf₂ : Follows σ (0, ρ₂) ds₂ tr₂ s) (hP₂ : ∀ p ∈ tr₂, p ∈ known [] tr) :
    ρ₁ = ρ₂ ∧ ds₁ = ds₂ :=
  follows_root_unique (chainsUnique_known htr (by simp [Agrees]) chainsUnique_nil hE) h₁ h₂
    hf₁ hP₁ hf₂ hP₂

/-- **A sponge's challenge avoids its bad set.** On a trace of `σ` with no escape of
`spongeEsc`, let calls among the known pairs follow the blocks `ds` from `(0, root)` to the state
`q`, with the call at `q` known too. The answer's rate at `q` is outside the bad set named by
`root` and `ds`, newest first. -/
theorem follows_rate_not_mem_bad {σ : Perm (Block F r c)} {roots : Finset (Fin c → F)}
    {bad : (Fin c → F) × List (Fin r → F) → Finset (Fin r → F)}
    {tr : List (PermQuery (Block F r c) × Block F r c)} (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (spongeEsc roots bad) [] tr) {root : Fin c → F} (hroot : root ∈ roots)
    {q : Block F r c} {ds : List (Fin r → F)} {trS : List (Block F r c × Block F r c)}
    (hf : Follows σ (0, root) ds trS q) (hP : ∀ p ∈ trS, p ∈ known [] tr)
    (hq : (q, σ q) ∈ known [] tr) : (σ q).1 ∉ bad (root, ds.reverse) := by
  have hch : BTChain roots (known [] tr) q (trS.reverse ++ []) := btChain_follows hf hP hroot
  have hr : chainRoot q (trS.reverse ++ []) = root :=
    chainRoot_follows (ch₀ := []) hf fun _ hx => hx
  have hb : chainBlocks q (trS.reverse ++ []) = ds.reverse ++ [] :=
    chainBlocks_follows (ch₀ := []) (T := []) hf fun x => by simp [chainBlocks]
  have := rate_not_mem_bad_of_btChain htr hE hq hch
  rwa [hr, hb, List.append_nil] at this

/-- **The transcript's challenges avoid their bad sets.** On a trace of `σ` with no escape of
`spongeEsc`, for a root among its roots, each call of the sponge's run from that root that is
known, with the calls before it, has its answer's rate outside the bad set named by the root and
the blocks the sponge added up to that call, newest first. -/
theorem run_rate_not_mem_bad {σ : Perm (Block F r c)} {roots : Finset (Fin c → F)}
    {bad : (Fin c → F) × List (Fin r → F) → Finset (Fin r → F)}
    {tr : List (PermQuery (Block F r c) × Block F r c)} (htr : ∀ e ∈ tr, e.2 = answer σ e.1)
    (hE : ¬ TraceEscapes (spongeEsc roots bad) [] tr) {root : Fin c → F} (hroot : root ∈ roots)
    (ops : List (SpongeOp F)) {tr₁ tr₂ : List (Block F r c × Block F r c)} {q o : Block F r c}
    (hrun : (run root ops).trace σ = tr₁ ++ (q, o) :: tr₂)
    (hP : ∀ p ∈ tr₁ ++ [(q, o)], p ∈ known [] tr) :
    o.1 ∉ bad (root, ((blocks root ops).take (tr₁.length + 1)).reverse) := by
  have hf := follows_run σ root ops
  rw [hrun] at hf
  have ho : o = σ q :=
    OracleComp.eq_of_mem_trace (A := run root ops) (O := σ) (e := (q, o)) (by rw [hrun]; simp)
  subst ho
  exact follows_rate_not_mem_bad htr hE hroot (follows_prefix hf)
    (fun p hp => hP p (List.mem_append_left _ hp)) (hP _ (by simp))

omit [Fintype F] [DecidableEq F] in
/-- **Domain separation.** Where chains are unique among pairs `P` for roots that hold two
different capacities `τ` and `ρ`, no call of a hash from `ρ` whose calls `P` holds is at a state
that calls of `P` following blocks from `(0, τ)` reach. A query made for a tree node is not a
transcript state. -/
theorem hashVec_call_ne_of_root_ne {O : Block F r c → Block F r c}
    {roots : Finset (Fin c → F)} {P : List (Block F r c × Block F r c)}
    (hu : ChainsUnique roots P) {τ ρ : Fin c → F} (hτ : τ ∈ roots) (hρ : ρ ∈ roots)
    (hne : τ ≠ ρ) {n d : ℕ} (v : Fin n → F) (hd : 0 < d) (hdr : d ≤ r)
    (hP : ∀ p ∈ (hashVec d ρ v).trace O, p ∈ P) {s : Block F r c} {ds : List (Fin r → F)}
    {trS : List (Block F r c × Block F r c)} (hf : Follows O (0, τ) ds trS s)
    (hS : ∀ p ∈ trS, p ∈ P) : ∀ e ∈ (hashVec d ρ v).trace O, e.1 ≠ s := by
  obtain ⟨tr₁, q, B, htrace, -, hfh, -, -⟩ := HashTree.hashVec_anatomy O ρ v hd hdr
  rw [htrace] at hP ⊢
  intro e he hes
  rcases List.mem_append.mp he with he | he
  · obtain ⟨ds', tr', hf', hsub⟩ := follows_of_mem hfh he
    rw [hes] at hf'
    exact hne (follows_root_unique hu hτ hρ hf hS hf'
      fun p hp => hP p (List.mem_append_left _ (hsub p hp))).1
  · obtain rfl : q = s := by rw [List.mem_singleton.mp he] at hes; exact hes
    exact hne (follows_root_unique hu hτ hρ hf hS hfh
      fun p hp => hP p (List.mem_append_left _ hp)).1

end Duplex

end ProtogaLattice.RoK
