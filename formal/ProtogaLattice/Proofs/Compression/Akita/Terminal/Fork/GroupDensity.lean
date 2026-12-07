import ProtogaLattice.Proofs.Compression.Akita.Terminal.Fork.Density

/-!
# Mixed terminal-tree extraction from accepting replies on a finite challenge grid

Akita Lemma 10.28 and Proposition 10.29 (ePrint 2026/1983). A coordinate pair fixes four
group challenges. Each pair can have a different anchor because the carried data is shared.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaTerminalGroupDensity

open CompressedArgument AkitaTerminalCheck AkitaTerminalColumns AkitaTerminalInterpolation
open AkitaRecursiveExtension AkitaScalarTree AkitaTerminalSources AkitaTerminalPacking
open AkitaTerminalUniform AkitaTerminalDensity AkitaTerminalComparison AkitaTensorSources RoK Finset Fintype

attribute [local instance] Circuit.fact_nonSquare_v1

abbrev ScalarPath := E × (Fin 16 → E)
abbrev GroupPath := Fin 5 → Ring

structure GroupPrefix where
  position : Fin 256 → Ring
  ePrefix : AkitaTerminalCheck.Prefix
  eDigest : Bytes

structure Realizes (f : Fixed) (budget : ℕ) (p : ScalarPath) (g : GroupPrefix)
    (c : GroupPath) (u : Child) : Prop where
  observed : f.reply p.1 p.2 c = some u
  checked : u.Checked budget
  tPrefix : u.pre.tPrefix = f.tPrefix
  tDigest : u.pre.tDigest = f.tDigest
  point : u.pre.openingPoint = f.head :: List.ofFn f.tail
  opening : u.entry.opening = f.value
  position : u.prepared.position = g.position
  ePrefix : u.reply.ePrefix = g.ePrefix
  eDigest : u.reply.eDigest = g.eDigest
  challenges : u.reply.challenges = c
  replay : ∃ v : ScalarReplay, v.ReadFrom u.entry ∧ v.parts 0 = f.a ∧ v.parts 1 = f.b ∧
    v.eta = p.1 ∧ v.point = List.ofFn p.2 ∧ v.trace.rounds.map (fun t => (t.body,t.challenge)) = steps (f.strategy p.1) p.2

def accepts (f : Fixed) (budget : ℕ) (g : ScalarPath → GroupPrefix)
    (p : ScalarPath) (c : GroupPath) : Prop := ∃ u, Realizes f budget p (g p) c u

noncomputable def accepted (C : Finset Ring) (f : Fixed) (budget : ℕ) (g : ScalarPath → GroupPrefix)
    (p : ScalarPath) : Finset GroupPath := by
  classical
  exact (piFinset (fun _ : Fin 5 => C)).filter (accepts f budget g p)

def projectAway (k : Fin 5) (c : GroupPath) : Fin 4 → Ring :=
  fun j => c (k.succAbove j)

theorem projected_pair_iff (B : Finset GroupPath) (k : Fin 5) :
    (B.image (projectAway k)).card < B.card ↔
      ∃ c ∈ B, ∃ d ∈ B, c k ≠ d k ∧ ∀ i, i ≠ k → c i = d i := by
  constructor
  · intro lt
    obtain ⟨c,hc,d,hd,ne,h⟩ := exists_ne_map_eq_of_card_image_lt lt
    have off (i : Fin 5) (diff : i ≠ k) : c i = d i := by
      obtain ⟨j,rfl⟩ := Fin.exists_succAbove_eq diff
      exact congrFun h j
    refine ⟨c,hc,d,hd,?_,off⟩
    intro eqn
    apply ne
    funext i
    by_cases same : i = k
    · exact same ▸ eqn
    · exact off i same
  · rintro ⟨c,hc,d,hd,diff,off⟩
    apply lt_of_le_of_ne card_image_le
    intro eqn
    have erased : projectAway k c = projectAway k d :=
      funext fun j => off _ (Fin.succAbove_ne k j)
    exact diff (congrFun (card_image_iff.mp eqn hc hd erased) k)

theorem coordinate_pair (C : Finset Ring) (B : Finset GroupPath)
    (inside : ∀ c ∈ B, ∀ i, c i ∈ C) (many : C.card^4 < B.card) (k : Fin 5) :
    ∃ c ∈ B, ∃ d ∈ B, c k ≠ d k ∧ ∀ i, i ≠ k → c i = d i := by
  apply (projected_pair_iff B k).mp
  apply lt_of_le_of_lt _ many
  have sub : B.image (projectAway k) ⊆ piFinset (fun _ : Fin 4 => C) := by
    intro v mem
    obtain ⟨c,hc,rfl⟩ := mem_image.mp mem
    exact mem_piFinset.mpr fun _ => inside c hc _
  simpa using card_le_card sub

theorem eligible_of_pairs (C : Finset Ring) (f : Fixed) (budget : ℕ) (g : ScalarPath → GroupPrefix)
    (p : ScalarPath) (B : Finset GroupPath) (sub : B ⊆ accepted C f budget g p)
    (pairs : ∀ k : Fin 5, ∃ c ∈ B, ∃ d ∈ B, c k ≠ d k ∧ ∀ i, i ≠ k → c i = d i) :
    Eligible f budget C p.1 p.2 := by
  classical
  have good (c : GroupPath) (h : c ∈ B) := (Finset.mem_filter.mp (sub h)).2
  have choosePair (k : Fin 5) : ∃ s : Siblings,
      (∃ c ∈ B, Realizes f budget p (g p) c s.left) ∧ (∃ d ∈ B, Realizes f budget p (g p) d s.right) ∧ s.Checked budget k := by
    obtain ⟨c,hc,d,hd,diff,off⟩ := pairs k
    obtain ⟨u,hu⟩ := good c hc
    obtain ⟨v,hv⟩ := good d hd
    refine ⟨⟨u,v⟩,⟨c,hc,hu⟩,⟨d,hd,hv⟩,hu.checked,hv.checked,hu.position.trans hv.position.symm,
      hu.tPrefix.trans hv.tPrefix.symm,hu.tDigest.trans hv.tDigest.symm,
      hu.ePrefix.trans hv.ePrefix.symm,hu.eDigest.trans hv.eDigest.symm,?_,?_⟩
    · exact fun i hi => (congrFun hu.challenges i).trans ((off i hi).trans (congrFun hv.challenges i).symm)
    · simpa only [hu.challenges,hv.challenges] using diff
  choose leaf members partners checked using choosePair
  choose cs withinL left using members
  choose ds withinR right using partners
  have same : Shared leaf := ⟨fun k => (left k).position.trans (left 0).position.symm,
    fun k => (left k).tPrefix.trans (left 0).tPrefix.symm,fun k => (left k).tDigest.trans (left 0).tDigest.symm,
    fun k => (left k).ePrefix.trans (left 0).ePrefix.symm,fun k => (left k).eDigest.trans (left 0).eDigest.symm⟩
  refine ⟨leaf,checked,?_,?_,?_,same,(left 0).tPrefix,(left 0).tDigest,(left 0).point,(left 0).opening,(left 0).replay⟩
  · intro k
    dsimp only
    rw [(left k).challenges]
    exact (left k).observed
  · intro k
    dsimp only
    rw [(right k).challenges]
    exact (right k).observed
  · intro k i
    rw [(left k).challenges,(right k).challenges]
    exact ⟨mem_piFinset.mp (mem_filter.mp (sub (withinL k))).1 i,mem_piFinset.mp (mem_filter.mp (sub (withinR k))).1 i⟩

theorem eligible_of_sparse_pool (C : Finset Ring) (f : Fixed) (budget : ℕ) (g : ScalarPath → GroupPrefix)
    (p : ScalarPath) (B : Finset GroupPath) (checked : B ⊆ accepted C f budget g p)
    (pairs : ∀ k, (B.image (projectAway k)).card < B.card) :
    Eligible f budget C p.1 p.2 :=
  eligible_of_pairs C f budget g p B checked fun k => (projected_pair_iff B k).mp (pairs k)

theorem eligible_of_neighbors (C : Finset Ring) (f : Fixed) (budget : ℕ) (g : ScalarPath → GroupPrefix)
    (p : ScalarPath) (center : GroupPath) (next : Fin 5 → Ring) (fresh : ∀ k, center k ≠ next k)
    (base : center ∈ accepted C f budget g p)
    (neighbors : ∀ k, Function.update center k (next k) ∈ accepted C f budget g p) :
    Eligible f budget C p.1 p.2 := by
  apply eligible_of_pairs C f budget g p _ (Subset.refl _)
  intro k
  refine ⟨center,base,Function.update center k (next k),neighbors k,?_,?_⟩
  · simpa using fresh k
  · exact fun i diff => (Function.update_of_ne diff ..).symm

theorem eligible_of_count (C : Finset Ring) (f : Fixed) (budget : ℕ) (g : ScalarPath → GroupPrefix)
    (p : ScalarPath) (many : C.card^4 < (accepted C f budget g p).card) :
    Eligible f budget C p.1 p.2 := by
  classical
  apply eligible_of_pairs C f budget g p _ (Subset.refl _)
  exact coordinate_pair C _ (fun c h i => mem_piFinset.mp (mem_filter.mp h).1 i) many

noncomputable def acceptedCount (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : ℕ)
    (g : ScalarPath → GroupPrefix) : ℕ :=
  ∑ p ∈ S ×ˢ paths S, (accepted C f budget g p).card

theorem count_le (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : ℕ) (g : ScalarPath → GroupPrefix) :
    letI := Classical.decPred (fun p : ScalarPath => Eligible f budget C p.1 p.2)
    acceptedCount S C f budget g ≤ ((S ×ˢ paths S).filter fun p => Eligible f budget C p.1 p.2).card * C.card^5 +
      S.card^17 * C.card^4 := by
  classical
  have size : (S ×ˢ paths S).card = S.card^17 := by simp [paths,pow_succ,mul_comm]
  rw [← size]
  apply sum_le_card_filter_mul_add
  · intro p _ _
    exact (card_filter_le ..).trans (by simp)
  · intro p _ bad
    exact le_of_not_gt fun many => bad (eligible_of_count C f budget g p many)

theorem extracted_of_count (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : ℕ)
    (g : ScalarPath → GroupPrefix) (fits : 3 ≤ S.card)
    (many : 33*S.card^16*C.card^5 + S.card^17*C.card^4 < acceptedCount S C f budget g) :
    Extracted f budget S C := by
  classical
  apply dense_extraction f budget S C fits
  by_contra! small
  have bound := count_le S C f budget g
  apply Nat.not_lt_of_le (bound.trans (Nat.add_le_add_right (Nat.mul_le_mul_right _ small) _)) many

theorem uniform_threshold (S : Finset E) (C : Finset Ring) (f : Fixed) (budget : ℕ)
    (g : ScalarPath → GroupPrefix) (fits : 3 ≤ S.card) (live : C.Nonempty)
    (mass : 33/(S.card : ℚ) + 1/(C.card : ℚ) <
      (acceptedCount S C f budget g : ℚ) / ((S.card : ℚ)^17 * (C.card : ℚ)^5)) :
    Extracted f budget S C := by
  have hs : (0 : ℚ) < S.card := by exact_mod_cast (show 0 < S.card by omega)
  have hc : (0 : ℚ) < C.card := by exact_mod_cast card_pos.mpr live
  apply extracted_of_count S C f budget g fits
  rw [lt_div_iff₀ (mul_pos (pow_pos hs _) (pow_pos hc _))] at mass
  have normalize : (33/(S.card : ℚ) + 1/(C.card : ℚ))*((S.card : ℚ)^17 * (C.card : ℚ)^5) =
      33*(S.card : ℚ)^16*(C.card : ℚ)^5 + (S.card : ℚ)^17*(C.card : ℚ)^4 := by
    field_simp
  rw [normalize] at mass
  exact_mod_cast mass

end ProtogaLattice.Exec.IVC.Lane.AkitaTerminalGroupDensity
