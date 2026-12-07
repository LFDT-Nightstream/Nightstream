
import ProtogaLattice.Implementation.Circuits.Gadgets.Gadgets
import ProtogaLattice.Implementation.Circuits.Gadgets.Range
import ProtogaLattice.Implementation.Circuits.Gadgets.CompactSampler

/-!
# The gadgets' sizes

Decision records: `paper/decisions/DR-018-recursive-verifier.md`, Phase 4d, and
`paper/decisions/DR-027-stacked-claims.md`, unit B1, which moved them here from `Circuit.Size` so
that a step circuit's size builds on them without the two slots. A circuit's columns and rows,
gadget by gadget. No gadget's size depends on the values of its input forms, only on dimensions,
the sponge's positions and the lengths of earlier outputs.

* `FormalCircuit.Sized c w k`: `c` takes `w` columns and `k` rows from any start; `Sized.andThen`
  adds the sizes of two circuits in sequence.
* `permBlockFC_sized`: one call of DR-008's Poseidon2, `150` columns and rows.
* `absorbFC_sized`, `squeezeFC_sized`: `150` per permutation call, as `RoK.Duplex.absorbCalls` and
  `squeezeCalls` count them, with the positions after each.
* `drawFC_sized`: a challenge of `C`, 838 columns and 850 rows.
* The products in `E` and `R_q`, the `eq` tables, the round chain, DR-001's fold (`foldFC_sized`),
  the public values and `K̃` (`kTildeFC_sized`), each from its dimensions.
* `pubCells_linkedCCS`: the link rows' public cells, one per row on matrix `0`.
-/

namespace ProtogaLattice.Exec.Circuit

local notation "Q" => Params.v1Modulus

open RoK.Duplex (absorbCalls squeezeCalls succPos callsFrom stepCalls)

/-! ## Sizes of circuits in sequence -/

section Sized

variable {q : ℕ} [NeZero q] {α β : Type}

/-- `c` takes `w` columns and `k` rows, from any start. -/
def FormalCircuit.Sized (c : FormalCircuit q α) (w k : ℕ) : Prop :=
  ∀ n, width (c.main.ops n) = w ∧ (rows (c.main.ops n)).length = k

namespace FormalCircuit

theorem Sized.next {c : FormalCircuit q α} {w k : ℕ} (h : c.Sized w k) (n : ℕ) :
    c.main.next n = n + w := by
  rw [c.next_eq, (h n).1]

theorem Sized.andThen {c₁ : FormalCircuit q α} {c₂ : α → FormalCircuit q β} {w₁ k₁ w₂ k₂ : ℕ}
    (h₁ : c₁.Sized w₁ k₁) (h₂ : ∀ n, (c₂ (c₁.main.output n)).Sized w₂ k₂) :
    (c₁.andThen c₂).Sized (w₁ + w₂) (k₁ + k₂) := fun n =>
  ⟨by rw [show (c₁.andThen c₂).main = andThenMain c₁ c₂ from rfl, width_andThenMain, (h₁ n).1,
      (h₂ n _).1],
    by rw [rows_andThen, List.length_append, (h₁ n).2, (h₂ n _).2]⟩

theorem Sized.mapOut {c : FormalCircuit q α} {w k : ℕ} (h : c.Sized w k) (f : α → β) :
    (c.mapOut f).Sized w k := fun n => by
  rw [mapOut_ops]
  exact h n

theorem Sized.congr {c : FormalCircuit q α} {w k w' k' : ℕ} (h : c.Sized w k) (hw : w = w')
    (hk : k = k') : c.Sized w' k' := hw ▸ hk ▸ h

theorem pureFC_sized (a : α) : (pureFC a : FormalCircuit q α).Sized 0 0 := fun _ => ⟨rfl, rfl⟩

theorem listFC_sized {w k : ℕ} : ∀ (cs : List (FormalCircuit q α)), (∀ c ∈ cs, c.Sized w k) →
    (listFC cs).Sized (cs.length * w) (cs.length * k)
  | [], _ => (pureFC_sized _).congr (by simp) (by simp)
  | c :: cs, h => by
    refine ((h c (List.mem_cons_self ..)).andThen (w₂ := cs.length * w) (k₂ := cs.length * k)
      fun n => (listFC_sized cs fun c' hc' => h c' (List.mem_cons_of_mem _ hc')).mapOut _).congr
      ?_ ?_ <;> rw [List.length_cons] <;> ring

theorem listFC_ofFn_sized : ∀ {k : ℕ} (f : Fin k → FormalCircuit q α) (W K : Fin k → ℕ),
    (∀ i, (f i).Sized (W i) (K i)) → (listFC (List.ofFn f)).Sized (∑ i, W i) (∑ i, K i)
  | 0, _, _, _, _ => (pureFC_sized _).congr (by simp) (by simp)
  | k + 1, f, W, K, h => by
    rw [List.ofFn_succ, listFC]
    refine ((h 0).andThen (w₂ := ∑ i : Fin k, W i.succ) (k₂ := ∑ i : Fin k, K i.succ)
      fun _ => ?_).congr (Fin.sum_univ_succ W).symm (Fin.sum_univ_succ K).symm
    exact (listFC_ofFn_sized (fun i => f i.succ) _ _ fun i => h i.succ).mapOut _

theorem Sized.width {c : FormalCircuit q α} {w k : ℕ} (h : c.Sized w k) (n : ℕ) :
    width (c.main.ops n) = w := (h n).1

theorem Sized.rows {c : FormalCircuit q α} {w k : ℕ} (h : c.Sized w k) (n : ℕ) :
    (rows (c.main.ops n)).length = k := (h n).2

theorem width_andThen (c₁ : FormalCircuit q α) (c₂ : α → FormalCircuit q β) (n : ℕ) :
    width ((c₁.andThen c₂).main.ops n) =
      width (c₁.main.ops n) + width ((c₂ (c₁.main.output n)).main.ops (c₁.main.next n)) :=
  width_andThenMain c₁ c₂ n

theorem rows_length_andThen (c₁ : FormalCircuit q α) (c₂ : α → FormalCircuit q β) (n : ℕ) :
    (rows ((c₁.andThen c₂).main.ops n)).length = (rows (c₁.main.ops n)).length +
      (rows ((c₂ (c₁.main.output n)).main.ops (c₁.main.next n))).length := by
  rw [rows_andThen, List.length_append]

end FormalCircuit

end Sized

/-! ## The sponge -/

section Sponge

variable {q : ℕ} [NeZero q]

open FormalCircuit

/-- One call of DR-008's Poseidon2: `150` columns and rows. -/
theorem permBlockFC_sized (b : LBlock q) : (permBlockFC b).Sized 150 150 := fun n => by
  have h4 : 4 ∣ (blockList b).length := by rw [length_blockList]; norm_num
  have hin : (permRun Poseidon2.v1 (blockList b) n).inputs.length = 150 := by
    rw [permRun, (length_permAt Poseidon2.v1 n h4 _).2.1, length_blockList]
    exact Poseidon2.sboxCount_v1
  unfold permBlockFC
  rw [mapOut_ops]
  show width ((perm Poseidon2.v1 (blockList b)).ops n) = 150 ∧
    (rows ((perm Poseidon2.v1 (blockList b)).ops n)).length = 150
  refine ⟨by rw [width_perm, hin], ?_⟩
  rw [rows_perm]
  rw [permRows, List.length_map, List.length_range, hin]

/-- Absorbing `xs` takes `150` columns and rows per permutation call. -/
theorem absorbFC_sized : ∀ (xs : List (Lin q)) (st : LState q),
    (absorbFC st xs).Sized (150 * (absorbCalls st.absorbPos xs.length).2)
      (150 * (absorbCalls st.absorbPos xs.length).2)
  | [], st => (pureFC_sized _).congr rfl rfl
  | x :: xs, st => by
    by_cases ha : st.absorbPos = Fin.last 12
    · have hc : (absorbCalls st.absorbPos (xs.length + 1)).2 =
          (absorbCalls (succPos (0 : Fin 13)) xs.length).2 + 1 := by
        rw [absorbCalls, ite_eq_left ha]
        rfl
      rw [show absorbFC st (x :: xs) = (permBlockFC st.block).andThen fun b =>
          absorbFC (RoK.Duplex.addAt ⟨b, 0, st.squeezePos⟩ x) xs by rw [absorbFC, ite_eq_left ha]]
      refine ((permBlockFC_sized st.block).andThen
        (w₂ := 150 * (absorbCalls (succPos (0 : Fin 13)) xs.length).2)
        (k₂ := 150 * (absorbCalls (succPos (0 : Fin 13)) xs.length).2) fun n => ?_).congr ?_ ?_
      · have hp : (RoK.Duplex.addAt (⟨(permBlockFC st.block).main.output n, 0, st.squeezePos⟩ :
            LState q) x).absorbPos = succPos (0 : Fin 13) :=
          congrArg Prod.fst (RoK.Duplex.pos_addAt (⟨_, 0, st.squeezePos⟩ : LState q) x)
        have := absorbFC_sized xs
          (RoK.Duplex.addAt ⟨(permBlockFC st.block).main.output n, 0, st.squeezePos⟩ x)
        rw [hp] at this
        exact this
      · rw [List.length_cons, hc]
        ring
      · rw [List.length_cons, hc]
        ring
    · have hc : (absorbCalls st.absorbPos (xs.length + 1)).2 =
          (absorbCalls (succPos st.absorbPos) xs.length).2 := by
        rw [absorbCalls, ite_eq_right ha]
      rw [show absorbFC st (x :: xs) = absorbFC (RoK.Duplex.addAt st x) xs by
        rw [absorbFC, ite_eq_right ha]]
      have hp : (RoK.Duplex.addAt st x).absorbPos = succPos st.absorbPos :=
        congrArg Prod.fst (RoK.Duplex.pos_addAt st x)
      have := absorbFC_sized xs (RoK.Duplex.addAt st x)
      rw [hp] at this
      rw [List.length_cons, hc]
      exact this

/-- After absorbing `xs`, the absorb position is `absorbCalls`'s, and the squeeze position full. -/
theorem absorbFC_pos : ∀ (xs : List (Lin q)) (st : LState q) (n : ℕ),
    ((absorbFC st xs).main.output n).pos = ((absorbCalls st.absorbPos xs.length).1, Fin.last 12)
  | [], st, _ => rfl
  | x :: xs, st, n => by
    by_cases ha : st.absorbPos = Fin.last 12
    · rw [show absorbFC st (x :: xs) = (permBlockFC st.block).andThen fun b =>
          absorbFC (RoK.Duplex.addAt ⟨b, 0, st.squeezePos⟩ x) xs by rw [absorbFC, ite_eq_left ha],
        andThen_output, absorbFC_pos xs, List.length_cons, absorbCalls, ite_eq_left ha]
      have hp : (RoK.Duplex.addAt (⟨(permBlockFC st.block).main.output n, 0, st.squeezePos⟩ :
          LState q) x).absorbPos = succPos (0 : Fin 13) :=
        congrArg Prod.fst (RoK.Duplex.pos_addAt (⟨_, 0, st.squeezePos⟩ : LState q) x)
      rw [hp]
      rfl
    · rw [show absorbFC st (x :: xs) = absorbFC (RoK.Duplex.addAt st x) xs by
          rw [absorbFC, ite_eq_right ha],
        absorbFC_pos xs, List.length_cons, absorbCalls, ite_eq_right ha]
      have hp : (RoK.Duplex.addAt st x).absorbPos = succPos st.absorbPos :=
        congrArg Prod.fst (RoK.Duplex.pos_addAt st x)
      rw [hp]

/-- Squeezing `k` forms takes `150` columns and rows per permutation call. -/
theorem squeezeFC_sized : ∀ (k : ℕ) (st : LState q),
    (squeezeFC st k).Sized (150 * (squeezeCalls st.pos k).2) (150 * (squeezeCalls st.pos k).2)
  | 0, st => (pureFC_sized _).congr rfl rfl
  | k + 1, st => by
    by_cases hs : st.squeezePos = Fin.last 12
    · have hc : (squeezeCalls st.pos (k + 1)).2 =
          (squeezeCalls ((0 : Fin 13), succPos (0 : Fin 13)) k).2 + 1 := by
        rw [squeezeCalls, ite_eq_left (show st.pos.2 = Fin.last 12 from hs)]
        rfl
      rw [show squeezeFC st (k + 1) = (permBlockFC st.block).andThen fun b =>
          (squeezeFC (RoK.Duplex.readAt (⟨b, 0, 0⟩ : LState q)).2 k).mapOut fun p =>
            ((RoK.Duplex.readAt (⟨b, 0, 0⟩ : LState q)).1 :: p.1, p.2) by
        rw [squeezeFC, ite_eq_left hs]]
      refine ((permBlockFC_sized st.block).andThen
        (w₂ := 150 * (squeezeCalls ((0 : Fin 13), succPos (0 : Fin 13)) k).2)
        (k₂ := 150 * (squeezeCalls ((0 : Fin 13), succPos (0 : Fin 13)) k).2) fun n => ?_).congr ?_ ?_
      · have hp := RoK.Duplex.pos_readAt (⟨(permBlockFC st.block).main.output n, 0, 0⟩ : LState q)
        have := squeezeFC_sized k (RoK.Duplex.readAt
          (⟨(permBlockFC st.block).main.output n, 0, 0⟩ : LState q)).2
        rw [hp] at this
        exact this.mapOut _
      · rw [hc]
        ring
      · rw [hc]
        ring
    · have hc : (squeezeCalls st.pos (k + 1)).2 =
          (squeezeCalls (st.absorbPos, succPos st.squeezePos) k).2 := by
        rw [squeezeCalls, ite_eq_right (show ¬st.pos.2 = Fin.last 12 from hs)]
        rfl
      rw [show squeezeFC st (k + 1) = (squeezeFC (RoK.Duplex.readAt st).2 k).mapOut fun p =>
          ((RoK.Duplex.readAt st).1 :: p.1, p.2) by rw [squeezeFC, ite_eq_right hs], hc]
      have := squeezeFC_sized k (RoK.Duplex.readAt st).2
      rw [RoK.Duplex.pos_readAt] at this
      exact this.mapOut _

/-- Squeezing `k` forms gives `k` forms and the positions `squeezeCalls` ends at. -/
theorem squeezeFC_out : ∀ (k : ℕ) (st : LState q) (n : ℕ),
    ((squeezeFC st k).main.output n).1.length = k ∧
      ((squeezeFC st k).main.output n).2.pos = (squeezeCalls st.pos k).1
  | 0, st, _ => ⟨rfl, rfl⟩
  | k + 1, st, n => by
    by_cases hs : st.squeezePos = Fin.last 12
    · rw [show squeezeFC st (k + 1) = (permBlockFC st.block).andThen fun b =>
          (squeezeFC (RoK.Duplex.readAt (⟨b, 0, 0⟩ : LState q)).2 k).mapOut fun p =>
            ((RoK.Duplex.readAt (⟨b, 0, 0⟩ : LState q)).1 :: p.1, p.2) by
        rw [squeezeFC, ite_eq_left hs], andThen_output, mapOut_output]
      have hp := RoK.Duplex.pos_readAt (⟨(permBlockFC st.block).main.output n, 0, 0⟩ : LState q)
      obtain ⟨h1, h2⟩ := squeezeFC_out k (RoK.Duplex.readAt
        (⟨(permBlockFC st.block).main.output n, 0, 0⟩ : LState q)).2
        ((permBlockFC st.block).main.next n)
      rw [hp] at h2
      refine ⟨by rw [List.length_cons, h1], ?_⟩
      rw [squeezeCalls, ite_eq_left (show st.pos.2 = Fin.last 12 from hs)]
      exact h2
    · rw [show squeezeFC st (k + 1) = (squeezeFC (RoK.Duplex.readAt st).2 k).mapOut fun p =>
          ((RoK.Duplex.readAt st).1 :: p.1, p.2) by rw [squeezeFC, ite_eq_right hs], mapOut_output]
      obtain ⟨h1, h2⟩ := squeezeFC_out k (RoK.Duplex.readAt st).2 n
      rw [RoK.Duplex.pos_readAt] at h2
      refine ⟨by rw [List.length_cons, h1], ?_⟩
      rw [squeezeCalls, ite_eq_right (show ¬st.pos.2 = Fin.last 12 from hs)]
      exact h2

/-- DR-008's hash of `xs`, squeezing `k`: `150` columns and rows per call, and `k` forms. -/
theorem hashFC_sized (root : Fin 4 → Lin q) (xs : List (Lin q)) (k : ℕ) :
    (hashFC root xs k).Sized (150 * RoK.Duplex.hashCalls 12 xs.length k)
      (150 * RoK.Duplex.hashCalls 12 xs.length k) := by
  have h0 : (RoK.Duplex.init root : LState q).absorbPos = 0 := rfl
  unfold hashFC
  refine ((absorbFC_sized xs _).andThen
    (w₂ := 150 * (squeezeCalls ((absorbCalls (0 : Fin 13) xs.length).1, Fin.last 12) k).2)
    (k₂ := 150 * (squeezeCalls ((absorbCalls (0 : Fin 13) xs.length).1, Fin.last 12) k).2)
    fun n => ?_).congr ?_ ?_
  · have := squeezeFC_sized k ((absorbFC (RoK.Duplex.init root) xs).main.output n)
    rw [absorbFC_pos] at this
    exact this.mapOut _
  · rw [RoK.Duplex.hashCalls, h0]
    ring
  · rw [RoK.Duplex.hashCalls, h0]
    ring

theorem hashFC_length (root : Fin 4 → Lin q) (xs : List (Lin q)) (k n : ℕ) :
    ((hashFC root xs k).main.output n).length = k := by
  unfold hashFC
  rw [andThen_output, mapOut_output]
  exact (squeezeFC_out k _ _).1

/-- The operations take `150` columns and rows per permutation call, as `callsFrom` counts them. -/
theorem opsFC_sized : ∀ (ops : List (RoK.SpongeOp (Lin q))) (st : LState q),
    (opsFC st ops).Sized (150 * callsFrom st.pos ops) (150 * callsFrom st.pos ops)
  | [], st => (pureFC_sized _).congr rfl rfl
  | .absorb xs :: os, st => by
    refine ((absorbFC_sized xs st).andThen
      (w₂ := 150 * callsFrom ((absorbCalls st.absorbPos xs.length).1, Fin.last 12) os)
      (k₂ := 150 * callsFrom ((absorbCalls st.absorbPos xs.length).1, Fin.last 12) os)
      fun n => ?_).congr ?_ ?_
    · have := opsFC_sized os ((absorbFC st xs).main.output n)
      rw [absorbFC_pos] at this
      exact this
    · rw [callsFrom, stepCalls, RoK.DState.pos_fst]
      ring
    · rw [callsFrom, stepCalls, RoK.DState.pos_fst]
      ring
  | .squeeze k :: os, st => by
    refine ((squeezeFC_sized k st).andThen (w₂ := 150 * callsFrom (squeezeCalls st.pos k).1 os)
      (k₂ := 150 * callsFrom (squeezeCalls st.pos k).1 os) fun n => ?_).congr ?_ ?_
    · have := opsFC_sized os ((squeezeFC st k).main.output n).2
      rw [(squeezeFC_out k st n).2] at this
      exact this.mapOut _
    · rw [callsFrom, stepCalls]
      ring
    · rw [callsFrom, stepCalls]
      ring

end Sponge

/-! ## The sampler and the payloads -/

section Transcript

open FormalCircuit

theorem canonicalCircuit_sized (x : Lin Q) : (canonicalCircuit x).Sized 66 67 := fun n => by
  show width ((canonical x).ops n) = 66 ∧ (rows ((canonical x).ops n)).length = 67
  rw [width_canonical, rows_canonical, canonRows]
  simp

theorem wideFC_sized (xs : Fin 5 → Lin Q) (s : ℕ) : (wideFC xs s).Sized 508 515 := fun m => by
  show width ((wide xs s).ops m) = 508 ∧ (rows ((wide xs s).ops m)).length = 515
  rw [width_wide, rows_wide, wideRows]
  simp [quinaryRows, ternaryRows, List.length_flatMap]

/-- A challenge of `C`: five decompositions of 66 columns and 67 rows, then the wide reduction's
508 columns and 515 rows. -/
theorem drawFC_sized (xs : Fin 5 → Lin Q) : (drawFC xs).Sized 838 850 := by
  have h : (drawChain xs).Sized (66 + (66 + (66 + (66 + (66 + 508)))))
      (67 + (67 + (67 + (67 + (67 + 515))))) := by
    unfold drawChain
    exact (canonicalCircuit_sized _).andThen fun _ => (canonicalCircuit_sized _).andThen fun _ =>
      (canonicalCircuit_sized _).andThen fun _ => (canonicalCircuit_sized _).andThen fun _ =>
      (canonicalCircuit_sized _).andThen fun _ => wideFC_sized _ _
  intro n
  rw [drawFC_main]
  exact h n

theorem CompactSampler.wideFC_sized (xs : Fin 5 → Lin Q) (s : ℕ) :
    (CompactSampler.wideFC xs s).Sized 286 293 := fun m => by
  show width ((CompactSampler.wide xs s).ops m) = 286 ∧
    (rows ((CompactSampler.wide xs s).ops m)).length = 293
  rw [CompactSampler.width_wide, CompactSampler.rows_wide, CompactSampler.wideRows]
  simp [CompactSampler.quinaryRows, List.length_flatMap]

theorem CompactSampler.drawFC_sized (xs : Fin 5 → Lin Q) : (CompactSampler.drawFC xs).Sized 616 628 := by
  have hc : (CompactSampler.drawChain xs).Sized (66 + (66 + (66 + (66 + (66 + 286)))))
      (67 + (67 + (67 + (67 + (67 + 293))))) := by
    unfold CompactSampler.drawChain
    exact (canonicalCircuit_sized _).andThen fun _ => (canonicalCircuit_sized _).andThen fun _ =>
      (canonicalCircuit_sized _).andThen fun _ => (canonicalCircuit_sized _).andThen fun _ =>
      (canonicalCircuit_sized _).andThen fun _ => CompactSampler.wideFC_sized _ _
  exact fun n => hc n

theorem vecForms_length {k m : ℕ} (v : Fin k → RLin Q m) : (vecForms v).length = k * m := by
  simp [vecForms, rForms, List.length_flatMap, Function.comp_def]

/-- The rounds' messages, erased to their lengths. -/
def msgsShape (ℓ₀ ℓ₁ kl kh : ℕ) : List (List Unit) :=
  List.ofFn (fun _ : Fin ℓ₀ => List.replicate (kl * 2) ()) ++
    List.ofFn fun _ : Fin ℓ₁ => List.replicate (kh * 2) ()

end Transcript

/-! ## Arithmetic in `E` -/

section Ext

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ)

open FormalCircuit

omit [Fact (Odd q)] in
theorem rowCircuit_sized (row : Row q) (spec pre : Env q → Prop) (hs : ∀ env, row.Holds env → spec env)
    (hp : ∀ env, pre env → row.Holds env) : (rowCircuit row spec pre hs hp).Sized 0 1 :=
  fun _ => ⟨rfl, rfl⟩

omit [Fact (Odd q)] in
theorem eqCircuit_sized (x y : Lin q) : (eqCircuit x y).Sized 0 1 := rowCircuit_sized _ _ _ _ _

omit [Fact (Odd q)] in
theorem condEqCircuit_sized [Fact q.Prime] (b x y : Lin q) : (condEqCircuit b x y).Sized 0 1 :=
  rowCircuit_sized _ _ _ _ _

omit [Fact (Odd q)] in
theorem condEqECircuit_sized [Fact q.Prime] (e : Lin q) (x y : ELin q) :
    (condEqECircuit e x y).Sized 0 2 := by
  unfold condEqECircuit
  refine (condEqCircuit_sized _ _ _).andThen (w₂ := 0) (k₂ := 1) fun _ => ?_
  exact condEqCircuit_sized _ _ _

theorem eMulCircuit_sized (x y : ELin q) : (eMulCircuit r x y).Sized 3 3 := fun n =>
  ⟨by have h := (eMulCircuit r x y).next_eq n; rw [eMulCircuit_next] at h; omega,
    eMulCircuit_rows_length r x y n⟩

theorem mulEachFC_sized (a : ELin q) : ∀ vs : List (ELin q),
    (mulEachFC r a vs).Sized (3 * vs.length) (3 * vs.length)
  | [] => (pureFC_sized _).congr rfl rfl
  | v :: vs => by
    rw [mulEachFC]
    exact ((eMulCircuit_sized r a v).andThen fun _ => (mulEachFC_sized a vs).mapOut _).congr
      (by rw [List.length_cons]; ring) (by rw [List.length_cons]; ring)

theorem eqVecFC_sized : ∀ (n : ℕ) (α : Fin n → ELin q),
    (eqVecFC r n α).Sized (3 * (2 ^ n - 1)) (3 * (2 ^ n - 1))
  | 0, _ => (pureFC_sized _).congr rfl rfl
  | n + 1, α => by
    rw [eqVecFC]
    have h1 : 1 ≤ 2 ^ n := Nat.one_le_two_pow
    refine ((eqVecFC_sized n _).andThen (w₂ := 3 * 2 ^ n) (k₂ := 3 * 2 ^ n) fun n₀ => ?_).congr
      (by rw [pow_succ]; omega) (by rw [pow_succ]; omega)
    have := mulEachFC_sized r (α 0) ((eqVecFC r n (Fin.tail α)).main.output n₀)
    rw [eqVecFC_length] at this
    exact this.mapOut _

theorem dotFC_sized : ∀ ps : List (ELin q × ELin q), (dotFC r ps).Sized (3 * ps.length) (3 * ps.length)
  | [] => (pureFC_sized _).congr rfl rfl
  | (a, b) :: ps => by
    rw [dotFC]
    exact ((eMulCircuit_sized r a b).andThen fun _ => (dotFC_sized ps).mapOut _).congr
      (by rw [List.length_cons]; ring) (by rw [List.length_cons]; ring)

theorem ctFC_sized {ℓ₀ M μ : ℕ} (idx : (Fin ℓ₀ → Bool) ≃ Fin M) (T : List (ELin q))
    (y : Fin 2 → RLin q μ) : (ctFC r idx T y).Sized (3 * μ) (3 * μ) := by
  rw [ctFC]
  exact (dotFC_sized r _).congr (by rw [ctPairs, List.length_ofFn]) (by rw [ctPairs, List.length_ofFn])

theorem prodFC_sized : ∀ as : List (ELin q),
    (prodFC r as).Sized (3 * (as.length - 1)) (3 * (as.length - 1))
  | [] => (pureFC_sized _).congr rfl rfl
  | [_] => (pureFC_sized _).congr rfl rfl
  | a :: b :: as => by
    rw [prodFC]
    exact ((prodFC_sized (b :: as)).andThen fun _ => eMulCircuit_sized r _ _).congr
      (by simp only [List.length_cons]; omega) (by simp only [List.length_cons]; omega)

theorem ncFC_sized (b : ℕ) (y : ELin q) : (ncFC r b y).Sized (3 * (2 * b - 2)) (3 * (2 * b - 2)) := by
  rw [ncFC]
  exact (prodFC_sized r _).congr
    (by rw [List.length_map, rangeList, List.length_map, List.length_range]; omega)
    (by rw [List.length_map, rangeList, List.length_map, List.length_range]; omega)

theorem termsFC_sized {s : ℕ} (y : Fin s → ELin q) : ∀ ts : List (Fin q × List (Fin s)),
    (termsFC r y ts).Sized (3 * (ts.map fun T => T.2.length - 1).sum)
      (3 * (ts.map fun T => T.2.length - 1).sum)
  | [] => (pureFC_sized _).congr rfl rfl
  | (c, ls) :: ts => by
    rw [termsFC]
    refine ((prodFC_sized r (ls.map y)).andThen fun _ => (termsFC_sized y ts).mapOut _).congr ?_ ?_ <;>
      simp only [List.map_cons, List.sum_cons, List.length_map] <;> ring

theorem eqFC_sized : ∀ ps : List (ELin q × ELin q),
    (eqFC r ps).Sized (3 * (2 * ps.length - 1)) (3 * (2 * ps.length - 1))
  | [] => (pureFC_sized _).congr rfl rfl
  | [(a, b)] => by
    rw [eqFC]
    exact ((eMulCircuit_sized r a b).mapOut _).congr rfl rfl
  | (a, b) :: p :: ps => by
    rw [eqFC]
    refine ((eqFC_sized (p :: ps)).andThen (w₂ := 3 + 3) (k₂ := 3 + 3) fun n₀ => ?_).congr
      (by simp only [List.length_cons]; omega) (by simp only [List.length_cons]; omega)
    exact (eMulCircuit_sized r a b).andThen fun _ => eMulCircuit_sized r _ _

theorem hornerFC_sized (x : ELin q) : ∀ as : List (ELin q),
    (hornerFC r x as).Sized (3 * (as.length - 1)) (3 * (as.length - 1))
  | [] => (pureFC_sized _).congr rfl rfl
  | [_] => (pureFC_sized _).congr rfl rfl
  | a :: b :: as => by
    rw [hornerFC]
    refine ((hornerFC_sized x (b :: as)).andThen (w₂ := 3) (k₂ := 3) fun n₀ => ?_).congr
      (by simp only [List.length_cons]; omega) (by simp only [List.length_cons]; omega)
    exact (eMulCircuit_sized r x _).mapOut _

theorem chainFC_sized : ∀ (rounds : List (List (ELin q) × ELin q)) (c : ELin q),
    (chainFC r c rounds).Sized (3 * (rounds.map (·.1.length)).sum)
      (3 * (rounds.map (·.1.length)).sum)
  | [], c => (pureFC_sized _).congr rfl rfl
  | (ms, ρ) :: rounds, c => by
    rw [chainFC]
    refine ((hornerFC_sized r ρ (roundForms ms c)).andThen fun _ => chainFC_sized rounds _).congr
      ?_ ?_ <;> rw [length_roundForms, List.map_cons, List.sum_cons] <;> ring

theorem dot3FC_sized : ∀ ts : List (ELin q × ELin q × ELin q),
    (dot3FC r ts).Sized (6 * ts.length) (6 * ts.length)
  | [] => (pureFC_sized _).congr rfl rfl
  | (a, b, c) :: ts => by
    rw [dot3FC]
    refine ((eMulCircuit_sized r a b).andThen (w₂ := 3 + 6 * ts.length) (k₂ := 3 + 6 * ts.length)
      fun n₀ => ?_).congr (by rw [List.length_cons]; ring) (by rw [List.length_cons]; ring)
    exact (eMulCircuit_sized r _ c).andThen fun _ => (dot3FC_sized ts).mapOut _

theorem eTildeFC_sized {ℓ : ℕ} (rc x : Fin ℓ → ELin q) :
    (eTildeFC r rc x).Sized (2 * (3 * (2 * ℓ - 1))) (2 * (3 * (2 * ℓ - 1))) := by
  rw [eTildeFC]
  refine ((eqFC_sized r _).andThen fun _ => (eqFC_sized r _).mapOut _).congr ?_ ?_ <;>
    rw [List.length_ofFn, List.length_ofFn] <;> ring

end Ext

/-! ## Products in `R_q` -/

section Ring

variable {q : ℕ} [NeZero q] {μ : ℕ} [Fact q.Prime] [NeZero μ] (hq : 2 * μ < q)

open FormalCircuit

theorem ringMulCircuit_sized (x y : RLin q μ) :
    (ringMulCircuit hq x y).Sized (2 * μ - 1) (2 * μ - 1) := fun n =>
  ⟨by have h := (ringMulCircuit hq x y).next_eq n; rw [ringMulCircuit_next] at h; omega,
    by rw [show (ringMulCircuit hq x y).main = ringMul x y from rfl, rows_ringMul,
      length_ringMulRows]⟩

theorem ringMulEach_sized (a : RLin q μ) : ∀ vs : List (RLin q μ),
    (ringMulEach hq a vs).Sized ((2 * μ - 1) * vs.length) ((2 * μ - 1) * vs.length)
  | [] => (pureFC_sized _).congr (by simp) (by simp)
  | v :: vs => by
    rw [ringMulEach]
    exact ((ringMulCircuit_sized hq a v).andThen fun _ => (ringMulEach_sized a vs).mapOut _).congr
      (by rw [List.length_cons]; ring) (by rw [List.length_cons]; ring)

theorem powTabFC_sized : ∀ (t : ℕ) (β : Fin t → RLin q μ),
    (powTabFC hq t β).Sized ((2 * μ - 1) * (2 ^ t - t - 1)) ((2 * μ - 1) * (2 ^ t - t - 1))
  | 0, _ => (pureFC_sized _).congr (by simp) (by simp)
  | t + 1, β => by
    rw [powTabFC]
    have ht : t < 2 ^ t := Nat.lt_two_pow_self
    have he : 2 ^ (t + 1) - (t + 1) - 1 = (2 ^ t - t - 1) + (2 ^ t - 1) := by
      rw [pow_succ]; omega
    refine ((powTabFC_sized t _).andThen (w₂ := (2 * μ - 1) * (2 ^ t - 1))
      (k₂ := (2 * μ - 1) * (2 ^ t - 1)) fun n₀ => ?_).congr (by rw [he, Nat.mul_add])
      (by rw [he, Nat.mul_add])
    have := ringMulEach_sized hq (β (Fin.last t)) ((powTabFC hq t fun l => β l.castSucc).main.output n₀).tail
    rw [List.length_tail, powTabFC_length] at this
    exact this.mapOut _

theorem sqChainFC_sized : ∀ (t : ℕ) (x : RLin q μ),
    (sqChainFC hq t x).Sized ((2 * μ - 1) * (t - 1)) ((2 * μ - 1) * (t - 1))
  | 0, _ => (pureFC_sized _).congr (by simp) (by simp)
  | 1, _ => (pureFC_sized _).congr (by simp) (by simp)
  | t + 2, x => by
    rw [sqChainFC]
    refine ((ringMulCircuit_sized hq x x).andThen (w₂ := (2 * μ - 1) * (t + 1 - 1))
      (k₂ := (2 * μ - 1) * (t + 1 - 1)) fun _ => ?_).congr
      (by rw [show t + 2 - 1 = (t + 1 - 1) + 1 by omega]; ring)
      (by rw [show t + 2 - 1 = (t + 1 - 1) + 1 by omega]; ring)
    exact (sqChainFC_sized (t + 1) _).mapOut _

theorem powChainFC_sized (a : RLin q μ) : ∀ (t : ℕ) (cur : RLin q μ),
    (powChainFC hq a t cur).Sized ((2 * μ - 1) * (t - 1)) ((2 * μ - 1) * (t - 1))
  | 0, _ => (pureFC_sized _).congr (by simp) (by simp)
  | 1, _ => (pureFC_sized _).congr (by simp) (by simp)
  | t + 2, cur => by
    rw [powChainFC]
    refine ((ringMulCircuit_sized hq cur a).andThen (w₂ := (2 * μ - 1) * (t + 1 - 1))
      (k₂ := (2 * μ - 1) * (t + 1 - 1)) fun _ => ?_).congr
      (by rw [show t + 2 - 1 = (t + 1 - 1) + 1 by omega]; ring)
      (by rw [show t + 2 - 1 = (t + 1 - 1) + 1 by omega]; ring)
    exact (powChainFC_sized a (t + 1) _).mapOut _

theorem listFC_ringMul_sized {k : ℕ} (a b : Fin k → RLin q μ) :
    (listFC (List.ofFn fun i => ringMulCircuit hq (a i) (b i))).Sized ((2 * μ - 1) * k)
      ((2 * μ - 1) * k) :=
  (listFC_sized _ fun c hc => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact ringMulCircuit_sized hq _ _).congr (by rw [List.length_ofFn]; ring)
    (by rw [List.length_ofFn]; ring)

/-- DR-001's fold at `d = 1`: `κ + n + 5t − 3` products in `R_q`. -/
theorem foldFC_sized {κ n t ℓ₁ : ℕ} (ht : 1 ≤ t) (cm₀ cm₁ : Fin κ → RLin q μ) (u₀ : RLin q μ)
    (Y₀ Y₁ : Fin n → RLin q μ) (σ δ α c : RLin q μ) (F : Fin t → RLin q μ) (rh : Fin ℓ₁ → ELin q) :
    (foldFC hq cm₀ cm₁ u₀ Y₀ Y₁ σ δ α c F rh).Sized ((2 * μ - 1) * (κ + n + 5 * t - 3))
      ((2 * μ - 1) * (κ + n + 5 * t - 3)) := by
  unfold foldFC
  have key : ∀ m : ℕ, m * κ + (m * n + (m * (t - 1) + (m * (t - 1) + (m * t + (m * (t - 1) +
      m * t))))) = m * (κ + n + 5 * t - 3) := fun m => by
    rw [show κ + n + 5 * t - 3 = κ + (n + ((t - 1) + ((t - 1) + (t + ((t - 1) + t))))) by omega]
    ring
  refine ((listFC_ringMul_sized hq (fun _ => c) cm₁).andThen
    (w₂ := (2 * μ - 1) * n + ((2 * μ - 1) * (t - 1) + ((2 * μ - 1) * (t - 1) + ((2 * μ - 1) * t +
      ((2 * μ - 1) * (t - 1) + (2 * μ - 1) * t)))))
    (k₂ := (2 * μ - 1) * n + ((2 * μ - 1) * (t - 1) + ((2 * μ - 1) * (t - 1) + ((2 * μ - 1) * t +
      ((2 * μ - 1) * (t - 1) + (2 * μ - 1) * t))))) fun n₁ => ?_).congr (key _) (key _)
  refine (listFC_ringMul_sized hq (fun _ => c) Y₁).andThen
    (w₂ := (2 * μ - 1) * (t - 1) + ((2 * μ - 1) * (t - 1) + ((2 * μ - 1) * t +
      ((2 * μ - 1) * (t - 1) + (2 * μ - 1) * t))))
    (k₂ := (2 * μ - 1) * (t - 1) + ((2 * μ - 1) * (t - 1) + ((2 * μ - 1) * t +
      ((2 * μ - 1) * (t - 1) + (2 * μ - 1) * t)))) fun n₂ => ?_
  refine (sqChainFC_sized hq t σ).andThen
    (w₂ := (2 * μ - 1) * (t - 1) + ((2 * μ - 1) * t + ((2 * μ - 1) * (t - 1) + (2 * μ - 1) * t)))
    (k₂ := (2 * μ - 1) * (t - 1) + ((2 * μ - 1) * t + ((2 * μ - 1) * (t - 1) + (2 * μ - 1) * t)))
    fun n₃ => ?_
  refine (sqChainFC_sized hq t δ).andThen
    (w₂ := (2 * μ - 1) * t + ((2 * μ - 1) * (t - 1) + (2 * μ - 1) * t))
    (k₂ := (2 * μ - 1) * t + ((2 * μ - 1) * (t - 1) + (2 * μ - 1) * t)) fun n₄ => ?_
  refine (listFC_ringMul_sized hq _ _).andThen
    (w₂ := (2 * μ - 1) * (t - 1) + (2 * μ - 1) * t)
    (k₂ := (2 * μ - 1) * (t - 1) + (2 * μ - 1) * t) fun n₅ => ?_
  refine (powChainFC_sized hq α t α).andThen (w₂ := (2 * μ - 1) * t) (k₂ := (2 * μ - 1) * t)
    fun n₆ => ?_
  exact (listFC_ringMul_sized hq _ _).mapOut _

end Ring

/-! ## The public values and `K̃` -/

section Merged

variable {q : ℕ} [NeZero q] [Fact (Odd q)] (r : ℕ) {ℓ₀ ℓ₁ M μ s t : ℕ}
  (idx : (Fin ℓ₀ → Bool) ≃ Fin M)

open FormalCircuit

/-- The public values over the cells `cells`: `3ℓ` rows per cell, `ℓ − 1` products for its `eq`
factor and one for the value. -/
theorem pubCellsFC_sized {ℓn w : ℕ} (hℓ : 1 ≤ ℓn) (u : Fin ℓn → ELin q) (x : Fin (w + w) → Lin q) :
    ∀ cells : List (FqCell q (2 ^ ℓn) M),
      (pubCellsFC r u x cells).Sized (3 * ℓn * cells.length) (3 * ℓn * cells.length)
  | [] => (pureFC_sized _).congr (by simp) (by simp)
  | c :: cs => by
    rw [pubCellsFC]
    have h3 : 3 * (ℓn - 1) + 3 = 3 * ℓn := by omega
    refine ((prodFC_sized r _).andThen (w₂ := 3 + 3 * ℓn * cs.length)
      (k₂ := 3 + 3 * ℓn * cs.length) fun _ => ?_).congr ?_ ?_
    · refine (eMulCircuit_sized r _ _).andThen (w₂ := 3 * ℓn * cs.length)
        (k₂ := 3 * ℓn * cs.length) fun _ => ?_
      exact (pubCellsFC_sized hℓ u x cs).mapOut _
    · rw [List.length_ofFn, List.length_cons, ← add_assoc, h3]; ring
    · rw [List.length_ofFn, List.length_cons, ← add_assoc, h3]; ring

theorem pubValFC_sized {ℓn ℓz : ℕ} (hℓ : 1 ≤ ℓn) (C : FqCCS q (2 ^ ℓn) (2 ^ ℓz) s)
    (x : Fin (C.w + C.w) → Lin q) (u : Fin ℓn → ELin q) (l : Fin s) :
    (pubValFC r C x u l).Sized (3 * ℓn * ((C.mats l).filter fun c => C.isPub c.col).length)
      (3 * ℓn * ((C.mats l).filter fun c => C.isPub c.col).length) :=
  pubCellsFC_sized r hℓ u x _

variable [Fact q.Prime] [NeZero μ] (hq : 2 * μ < q)

theorem kTildeFC_sized (Tx Tβ : List (ELin q)) (p : RLin q μ) :
    (kTildeFC r hq idx Tx Tβ p).Sized ((2 * μ - 1) + ((2 * μ - 1) + 3 * μ))
      ((2 * μ - 1) + ((2 * μ - 1) + 3 * μ)) := by
  unfold kTildeFC
  refine (ringMulCircuit_sized hq _ _).andThen fun _ => ?_
  refine (ringMulCircuit_sized hq _ _).andThen fun _ => ?_
  exact ctFC_sized r idx Tβ _

end Merged

/-! ## The field gadgets -/

section Stages

open FormalCircuit

theorem isZeroCircuit_sized {q : ℕ} [NeZero q] [Fact q.Prime] (x : Lin q) :
    (isZeroCircuit x).Sized 2 2 := fun n => by
  show width ((isZero x).ops n) = 2 ∧ (rows ((isZero x).ops n)).length = 2
  rw [width_isZero, rows_isZero]
  exact ⟨rfl, rfl⟩

theorem selectCircuit_sized {q : ℕ} [NeZero q] (b x y : Lin q) :
    (selectCircuit b x y).Sized 1 1 := fun n => by
  show width ((select b x y).ops n) = 1 ∧ (rows ((select b x y).ops n)).length = 1
  rw [width_select, rows_select]
  exact ⟨rfl, rfl⟩

theorem rangeCircuit_sized (x : Lin Q) (k : ℕ) (hk : 2 ^ k < Q) :
    (rangeCircuit x k hk).Sized k (k + 1) := fun n => by
  show width ((range x k).ops n) = k ∧ (rows ((range x k).ops n)).length = k + 1
  rw [width_range, rows_range, rangeRows]
  simp

theorem nonZeroCircuit_sized {q : ℕ} [NeZero q] [Fact q.Prime] (x : Lin q) :
    (nonZeroCircuit x).Sized 1 1 := fun n => by
  show width ((nonZero x).ops n) = 1 ∧ (rows ((nonZero x).ops n)).length = 1
  rw [width_nonZero, rows_nonZero]
  exact ⟨rfl, rfl⟩

theorem bitCircuit_sized {q : ℕ} [NeZero q] [Fact q.Prime] (x : Lin q) : (bitCircuit x).Sized 0 1 :=
  rowCircuit_sized _ _ _ _ _

theorem forFC_sized {q : ℕ} [NeZero q] {α : Type} {k w k' : ℕ} (d : α) (f : Fin k → FormalCircuit q α)
    (h : ∀ i, (f i).Sized w k') : (forFC d f).Sized (k * w) (k * k') :=
  ((listFC_sized _ fun c hc => by
    obtain ⟨i, rfl⟩ := List.mem_ofFn.mp hc
    exact h i).mapOut _).congr (by rw [List.length_ofFn]) (by rw [List.length_ofFn])

theorem rScaleFC_sized (e : Lin Q) (y : RLin Q 64) : (rScaleFC e y).Sized (64 * 1) (64 * 1) :=
  forFC_sized _ _ fun _ => selectCircuit_sized _ _ _

theorem eScaleFC_sized {q : ℕ} [NeZero q] (e : Lin q) (x : ELin q) : (eScaleFC e x).Sized (1 + 1) (1 + 1) := by
  unfold eScaleFC
  refine (selectCircuit_sized _ _ _).andThen (w₂ := 1) (k₂ := 1) fun _ => ?_
  exact (selectCircuit_sized _ _ _).mapOut _

end Stages

/-! ## The shape's public cells -/

section PubCells

variable {q : ℕ} [NeZero q]

open Poseidon2 (Form formRows formCells)

theorem filter_formCells_length {n M : ℕ} (j : Fin n) (f : Form q M) (P : Fin M → Bool) :
    ((formCells j f).filter (fun x => P x.col)).length =
      ((List.finRange M).filter fun c => P c && decide (f.coeffs[c] ≠ 0)).length := by
  unfold formCells
  generalize List.finRange M = L
  induction L with
  | nil => rfl
  | cons c L ih =>
    rw [List.filterMap_cons, List.filter_cons]
    by_cases h0 : f.coeffs[c] = 0
    · rw [ite_eq_left h0]
      simp only [h0, ne_eq, not_true_eq_false, decide_false, Bool.and_false, Bool.false_eq_true,
        ↓reduceIte]
      exact ih
    · rw [ite_eq_right h0]
      simp only [List.filter_cons, ne_eq, h0, not_false_eq_true, decide_true, Bool.and_true]
      by_cases hP : P c = true
      · simp only [hP, ↓reduceIte, List.length_cons, ih]
      · simp only [hP, Bool.false_eq_true, ↓reduceIte, ih]

theorem finRange_filter_length_one {M : ℕ} (c₀ : Fin M) (p : Fin M → Bool)
    (hQ : ∀ c, p c = true ↔ c = c₀) : ((List.finRange M).filter p).length = 1 := by
  have : p = fun c => c == c₀ :=
    funext fun c => Bool.eq_iff_iff.mpr ((hQ c).trans beq_iff_eq.symm)
  rw [this, ← List.count_eq_length_filter]
  exact List.count_eq_one_of_mem (List.nodup_finRange M) (List.mem_finRange c₀)

theorem finRange_filter_length_zero {M : ℕ} (p : Fin M → Bool) (hQ : ∀ c, p c = false) :
    ((List.finRange M).filter p).length = 0 := by
  simp [hQ]

theorem filter_formRows_length {n M m : ℕ} (P : Fin M → Bool) : ∀ (L : List (Form q M)) (k : ℕ),
    (∀ f ∈ L, ((List.finRange M).filter fun c => P c && decide (f.coeffs[c] ≠ 0)).length = m) →
      k + L.length ≤ n → ((formRows k L : List (FqCell q n M)).filter fun x => P x.col).length =
        m * L.length
  | [], _, _, _ => by simp [formRows]
  | f :: L, k, h, hk => by
    rw [show f :: L = [f] ++ L from rfl, formRows_append, List.length_singleton, List.filter_append,
      List.length_append, filter_formRows_length P L (k + 1) (fun f' hf' => h f' (List.mem_cons_of_mem _ hf'))
        (by simp only [List.length_cons] at hk; omega)]
    have hkn : k < n := by simp only [List.length_cons] at hk; omega
    have h1 : (formRows k [f] : List (FqCell q n M)) = formCells ⟨k, hkn⟩ f := by
      simp [formRows, hkn]
    rw [h1, filter_formCells_length, h f (List.mem_cons_self ..), List.length_append,
      List.length_singleton]
    ring

theorem coeff_toForm (M : ℕ) (f : Lin q) (c : Fin M) :
    (f.toForm M).coeffs[c] = (if c.val = 0 then f.const else 0) +
      (f.terms.map fun t => if c.val = t.1 then t.2 else 0).sum := by
  rw [Lin.toForm, Poseidon2.Form.coeff_add, Form.const, Poseidon2.Form.coeff_smul,
    Poseidon2.Form.coeff_unit, Poseidon2.Form.coeff_sum, List.map_map]
  congr 1
  · split <;> simp
  · congr 1
    refine List.map_congr_left fun t _ => ?_
    simp only [Function.comp_apply, Poseidon2.Form.coeff_smul, Poseidon2.Form.coeff_unit]
    split <;> simp

/-- The link rows' public cells: one per row on matrix `0`, at column `1 + j`, and none on the other
three. -/
theorem pubCells_linkedCCS [Fact q.Prime] {n M w : ℕ} (hn : w + w + 1 ≤ n) (hM : w + w + 1 ≤ M)
    (l : Fin 4) :
    (((linkedCCS (q := q) n w [] M).mats l).filter
      fun c => (linkedCCS (q := q) n w [] M).isPub c.col).length = if l = 0 then w + w else 0 := by
  have h10 : (1 : Fin q) ≠ 0 := by
    have := (Fact.out : q.Prime).two_le
    intro h
    have h' := congrArg Fin.val h
    rw [Fin.val_one', Nat.mod_eq_of_lt (by omega), Fin.val_zero] at h'
    exact one_ne_zero h'
  have hlen : (linkRows (q := q) w).length = w + w := by simp [linkRows]
  have hP : ∀ c : Fin M, (linkedCCS (q := q) n w [] M).isPub c =
      decide (0 < c.val ∧ c.val ≤ w + w) := fun _ => rfl
  fin_cases l
  · show ((formRows 0 ((linkRows w ++ ([] : List (Row q)).map (Row.shift (1 + w + w))).map
      fun r : Row q => r.a.toForm M) : List (FqCell q n M)).filter fun c =>
        (linkedCCS (q := q) n w [] M).isPub c.col).length = _
    rw [List.map_nil, List.append_nil, filter_formRows_length (m := 1) _ _ 0 ?_
      (by rw [List.length_map, hlen]; omega), List.length_map, hlen]
    · simp
    intro f hf
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hf
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hrow
    simp only [List.mem_range] at hj
    show ((List.finRange M).filter fun c => (linkedCCS (q := q) n w [] M).isPub c &&
      decide (((Lin.var (1 + j) - Lin.var (1 + w + w + j) : Lin q).toForm M).coeffs[c] ≠ 0)).length = 1
    refine finRange_filter_length_one ⟨1 + j, by omega⟩ _ fun c => ?_
    have hterms : (Lin.var (1 + j) - Lin.var (1 + w + w + j) : Lin q).terms =
        [(1 + j, 1), (1 + w + w + j, -1 * 1)] := rfl
    have hconst : (Lin.var (1 + j) - Lin.var (1 + w + w + j) : Lin q).const = 0 + -1 * 0 := rfl
    rw [hP, coeff_toForm, hterms, hconst]
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, mul_zero, add_zero,
      Bool.and_eq_true, decide_eq_true_eq, Fin.ext_iff]
    constructor
    · rintro ⟨⟨h0, hw⟩, hne⟩
      by_contra hcj
      apply hne
      rw [ite_eq_right (by omega), ite_eq_right hcj, ite_eq_right (by omega)]
      simp
    · intro hc
      refine ⟨⟨by omega, by omega⟩, ?_⟩
      rw [ite_eq_right (by omega), ite_eq_left hc, ite_eq_right (by omega)]
      simpa using h10
  · show ((formRows 0 ((linkRows w ++ ([] : List (Row q)).map (Row.shift (1 + w + w))).map
      fun r : Row q => r.b.toForm M) : List (FqCell q n M)).filter fun c =>
        (linkedCCS (q := q) n w [] M).isPub c.col).length = _
    rw [List.map_nil, List.append_nil, filter_formRows_length (m := 0) _ _ 0 ?_
      (by rw [List.length_map, hlen]; omega)]
    · simp
    intro f hf
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hf
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hrow
    refine finRange_filter_length_zero _ fun c => ?_
    rw [hP, coeff_toForm]
    by_cases h0 : c.val = 0 <;> simp [Row.equal, Lin.ofConst, h0]
  · show ((formRows 0 ((linkRows w ++ ([] : List (Row q)).map (Row.shift (1 + w + w))).map
      fun r : Row q => r.c.toForm M) : List (FqCell q n M)).filter fun c =>
        (linkedCCS (q := q) n w [] M).isPub c.col).length = _
    rw [List.map_nil, List.append_nil, filter_formRows_length (m := 0) _ _ 0 ?_
      (by rw [List.length_map, hlen]; omega)]
    · simp
    intro f hf
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hf
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hrow
    refine finRange_filter_length_zero _ fun c => ?_
    have h0t : (0 : Lin q).terms = [] := rfl
    have h0c : (0 : Lin q).const = 0 := rfl
    rw [hP, coeff_toForm]
    simp [Row.equal, h0t, h0c]
  · show ((formRows 0 ((linkRows w ++ ([] : List (Row q)).map (Row.shift (1 + w + w))).map
      fun r : Row q => r.s.toForm M) : List (FqCell q n M)).filter fun c =>
        (linkedCCS (q := q) n w [] M).isPub c.col).length = _
    rw [List.map_nil, List.append_nil, filter_formRows_length (m := 0) _ _ 0 ?_
      (by rw [List.length_map, hlen]; omega)]
    · simp
    intro f hf
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hf
    obtain ⟨j, hj, rfl⟩ := List.mem_map.mp hrow
    refine finRange_filter_length_zero _ fun c => ?_
    have h0t : (0 : Lin q).terms = [] := rfl
    have h0c : (0 : Lin q).const = 0 := rfl
    rw [hP, coeff_toForm]
    simp [Row.equal, h0t, h0c]

end PubCells

end ProtogaLattice.Exec.Circuit
