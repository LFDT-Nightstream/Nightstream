import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.Preseed
import ProtogaLattice.Proofs.IVC.Verifier.Key.Oracle.CacheLookup

/-! # Preset DR-011 streams under an independently sampled target seed -/

namespace ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing
open IdealDR011 IdealDR011.KeyOracleGame IdealDR011.KeyOracleProgramming IdealDR011.KeyOracleSimulator
  KeyOracleSolution KeyOracleWordSolver SeededKernelCoverage Protocols.IVC OracleComp
open scoped BigOperators Classical

abbrev Presets := List (OracleInput × Stream)

def patch (L : Presets) (t : Table) : Table := fun x => (L.lookup x).getD (t x)

def handler (L : Presets) (s : SetupSeed) : QueryImpl Words (OracleComp Sources) :=
  ⟨fun x => match L.lookup x with
    | some value => pure value
    | none => simulator s x⟩

attribute [local irreducible] embed oracleInput sample seedOf eventMass

private theorem answers_eq (L : Presets) (s : SetupSeed) (t : Table) (K : KeyCoefficients) :
    (⟨fun x => evalWithAnswerFn (answers t K) (handler L s x)⟩ : QueryImpl Words Id) =
      ⟨patch L (embed t s K)⟩ := by
  apply QueryImpl.ext
  intro x
  change evalWithAnswerFn _ (match L.lookup x with | some v => pure v | none => simulator s x) = _
  cases h : L.lookup x <;> simp only [patch,h,Option.getD_none,Option.getD_some,evalWithAnswerFn_pure,reply]

theorem simulation (L : Presets) (s : SetupSeed) (t : Table) (K : KeyCoefficients)
    {α : Type} (B : OracleComp Words α) :
    evalWithAnswerFn (answers t K) (simulateQ (handler L s) B) =
      evalWithAnswerFn ⟨patch L (embed t s K)⟩ B := by
  rw [evalWithAnswerFn_simulateQ,answers_eq]

theorem source_calls {α : Type} (L : Presets) (s : SetupSeed) (t : Table) (K : KeyCoefficients)
    (B : OracleComp Words α) :
    let trace := runLog ⟨patch L (embed t s K)⟩ B
    (runLog (answers t K) (simulateQ (handler L s) B)).length =
      (trace.map fun r => if (L.lookup r.1).isSome then 0 else 1+(decode s r.1).toList.length).sum := by
  rw [runLog_simulateQ,answers_eq]
  induction runLog ⟨patch L (embed t s K)⟩ B with
  | nil => rfl
  | cons r rs ih =>
    simp only [List.flatMap_cons,List.length_append,List.map_cons,List.sum_cons,ih]
    congr 1
    change (runLog _ (match L.lookup r.1 with | some v => pure v | none => simulator s r.1)).length = _
    cases L.lookup r.1 <;> simp only [Option.isSome_none,Option.isSome_some,Bool.false_eq_true,ite_false,
      ite_true,runLog_pure,List.length_nil,reply_queries]

theorem fixed_hit_le (F : Finset OracleInput) (P : ℕ) (size : F.card ≤ P) :
    eventMass (fun s : SetupSeed => ∃ e, oracleInput s e ∈ F) ≤ (P : ℚ) / 2^256 := by
  classical
  apply (mass_mono (Q := fun s => s ∈ F.image seedOf) _).trans
  · rw [eventMass_mem, uniformMass, Exec.IVC.AdaptiveFoldGame.SeededKernelCoverage.seedCount,
        Nat.cast_pow, Nat.cast_ofNat]
    apply div_le_div_of_nonneg_right _ (by positivity)
    exact_mod_cast Finset.card_image_le.trans size
  · rintro s ⟨e, he⟩
    exact Finset.mem_image.mpr ⟨_, he, seedOf_entry s e⟩

open LaneCost.KeyOracleCacheLookup in
theorem lookup_result (x : OracleInput) (L : Presets) : output (x,L) = accumulator (x,L.lookup x) := by
  unfold output
  congr 2
  induction L with
  | nil => rfl
  | cons p L ih =>
    rcases p with ⟨y,v⟩
    by_cases eq : y = x
    · subst y
      simp [KeyOracleByteCache.cache,List.lookup]
    · simp only [KeyOracleByteCache.cache,OracleSpec.QueryCache.cacheQuery_of_ne _ _ (Ne.symm eq),
        List.lookup_cons,beq_eq_false_iff_ne.mpr (Ne.symm eq)]
      exact ih

open LaneCost.KeyOracleCacheLookup in
theorem retained_width (L : Presets) : (stored L).length = 758*L.length+1 := by
  unfold stored BytePipeline.RetainByteRecords.frame
  simp only [List.length_append,List.length_cons,List.length_nil,List.length_flatMap,List.map_map]
  simp [Function.comp_def,entryWidth,Nat.mul_comm]

section Payload
open LaneCost KeyOracleByteCache

theorem carried_bytes (rs : Records) :
    (encode rs []).1.length = 757 * rs.length := by
  induction rs with
  | nil => rfl
  | cons p rs ih =>
    change (record p.1 p.2 ++ (encode rs []).1).length = 757 * (rs.length + 1)
    rw [List.length_append, ih, show (record p.1 p.2).length = 757 from KeyOracleCacheLookup.entryWidth p]
    omega
theorem payload_bits (rs : Records) (S P : ℕ) (h : rs.length ≤ P) :
    S + 8 * (encode rs []).1.length ≤ S + 6056 * P := by rw [carried_bytes]; omega
theorem cache_transitions (n P q records fresh t : ℕ) (hn : n ≤ q) (hp : records ≤ P) (hf : fresh ≤ q)
    (ht : t ≤ n*(12*(records+fresh)+34)) : t ≤ q*(12*(P+q)+34) :=
  ht.trans (Nat.mul_le_mul hn (by omega))

end Payload

private def addresses (L : Presets) := (L.map Prod.fst).toFinset

private theorem off_seed (L : Presets) (s : SetupSeed) (off : ¬ ∃ e, oracleInput s e ∈ addresses L) (t : Table) :
    patch L t ∘ oracleInput s = t ∘ oracleInput s := by
  funext e
  have miss : L.lookup (oracleInput s e) = none := by
    apply List.lookup_eq_none_iff.mpr
    intro p hp
    apply bne_iff_ne.mpr
    rintro eq
    exact off ⟨e,List.mem_toFinset.mpr (List.mem_map.mpr ⟨p,hp,eq.symm⟩)⟩
  simp only [Function.comp_apply,patch,miss,Option.getD_none]

set_option maxRecDepth 8192 in
theorem preset_event (L : Presets) (event : SetupSeed → Table → KeyCoefficients → Prop) :
    (𝔼 s : SetupSeed, eventMass (fun t : Table =>
      event s (patch L t) (sample (patch L t ∘ oracleInput s)))) ≤
    (𝔼 s : SetupSeed, eventMass (fun p : Table × KeyCoefficients =>
      event s (patch L (embed p.1 s p.2)) p.2)) + 1/2^1132 + (L.length : ℚ)/2^256 := by
  let bf := fun s : SetupSeed => eventMass (fun t : Table =>
    event s (patch L t) (sample (patch L t ∘ oracleInput s)))
  let sim := fun s : SetupSeed => eventMass (fun p : Table × KeyCoefficients =>
    event s (patch L (embed p.1 s p.2)) p.2)
  have hit := fixed_hit_le (addresses L) L.length (by
    simpa only [addresses,List.length_map] using List.toFinset_card_le (L.map Prod.fst))
  have per (s : SetupSeed) : bf s ≤ (sim s + 1/2^1132) + (if ∃ e, oracleInput s e ∈ addresses L then 1 else 0) := by
    by_cases bad : ∃ e, oracleInput s e ∈ addresses L
    · rw [ite_eq_left bad]
      have upper : bf s ≤ 1 := by
        unfold bf
        rw [KeyOracleAuxiliary.chance]
        exact (Finset.expect_le_expect (g := fun _ => (1:ℚ)) (fun t _ => by split <;> norm_num)).trans_eq (Fintype.expect_const _)
      have pos : 0 ≤ sim s := by
        unfold sim
        rw [KeyOracleAuxiliary.chance]
        positivity
      exact upper.trans (le_add_of_nonneg_left (add_nonneg pos (by positivity)))
    · rw [ite_eq_right bad,add_zero]
      unfold bf sim
      simp_rw [off_seed L s bad]
      exact (neg_lt_sub_iff_lt_add'.mp (abs_lt.mp (joint_law s (fun t K => event s (patch L t) K))).1).le
  let badSeed := fun s : SetupSeed => ∃ e, oracleInput s e ∈ addresses L
  change eventMass badSeed ≤ _ at hit
  have avg : (𝔼 s, bf s) ≤ (𝔼 s, ((sim s + (1:ℚ)/2^1132) + (if badSeed s then 1 else 0))) :=
    Finset.expect_le_expect (fun s _ => per s)
  calc
    _ ≤ _ := avg
    _ = ((𝔼 s, sim s) + 1/2^1132) + eventMass badSeed := by
      rw [KeyOracleAuxiliary.chance]
      simp only [Finset.expect_add_distrib,Fintype.expect_const]
      apply congrArg (fun v : ℚ => ((𝔼 i, sim i) + 1/2^1132) + v)
      exact Finset.expect_congr rfl (fun i _ => by by_cases h : badSeed i <;> simp only [h,ite_true,ite_false])
    _ ≤ _ := add_le_add le_rfl hit

theorem pair_success {S : ℕ} (wire : Wire) (online : (Fin S → Bool) → SetupSeed → KeyOracleWordSolver.Solver)
    (z : Fin S → Bool) (L : Presets) :
    (𝔼 s : SetupSeed, eventMass (fun t : Table => rawWin wire s (online z s) (patch L t))) ≤
      (𝔼 s : SetupSeed, eventMass (uniformWin wire s (simulateQ (handler L s) (online z s)))) +
        1/2^1132 + (L.length : ℚ)/2^256 := by
  unfold rawWin uniformWin
  simp_rw [simulation]
  exact preset_event L (fun s t K => wins wire s (ringMatrix K) (evalWithAnswerFn ⟨t⟩ (online z s)))

theorem mixture_success {S : ℕ} {ι : Type} [Fintype ι] (wire : Wire)
    (online : (Fin S → Bool) → SetupSeed → KeyOracleWordSolver.Solver)
    (z : ι → Fin S → Bool) (L : ι → Presets) (weight : ι → ℚ)
    (nonneg : ∀ i, 0 ≤ weight i) (total : ∑ i, weight i = 1)
    (P : ℕ) (size : ∀ i, (L i).length ≤ P) (η : ℚ)
    (hard : ∀ i, (𝔼 s : SetupSeed,
      eventMass (uniformWin wire s (simulateQ (handler (L i) s) (online (z i) s)))) ≤ η) :
    (∑ i, weight i * (𝔼 s : SetupSeed, eventMass (fun t : Table =>
      rawWin wire s (online (z i) s) (patch (L i) t)))) ≤ η + 1/2^1132 + (P : ℚ)/2^256 := by
  calc
    _ ≤ ∑ i, weight i * (η + 1/2^1132 + (P : ℚ)/2^256) := by
      apply Finset.sum_le_sum
      intro i _
      apply mul_le_mul_of_nonneg_left _ (nonneg i)
      apply (pair_success wire online (z i) (L i)).trans
      exact add_le_add (add_le_add_left (hard i) _) (div_le_div_of_nonneg_right (Nat.cast_le.mpr (size i)) (by positivity))
    _ = _ := by rw [← Finset.sum_mul,total,one_mul]

end ProtogaLattice.Exec.IVC.AdaptiveFoldGame.KeyOracleBitFixing
