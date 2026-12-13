import NightstreamFPrime.Spec.Compression.Akita.SetupInstances

set_option autoImplicit false

namespace ProtogaLattice.Akita.Fresh24.W24
open NightstreamFPrime.Spec.Compression.Akita
open Setup (Instance)

noncomputable section

variable {N : ℕ} (S : Fin N → Zq)

abbrev Solution (I : Instance) := I.Kernel (Setup.view I S)

abbrev Located (views : List Instance) :=
  Σ i : Fin views.length, Solution S (views.get i)

variable {S} {left right : List Instance}

def first {I : Instance} (z : Solution S I) : Located S (I :: right) :=
  ⟨⟨0, by simp⟩, z⟩

def skip {I : Instance} (z : Located S right) : Located S (I :: right) :=
  ⟨z.1.succ, z.2⟩

def before (z : Located S left) : Located S (left ++ right) := by
  refine ⟨⟨z.1.val, by simp [Nat.lt_add_right _ z.1.isLt]⟩, ?_⟩
  rw [List.get_eq_getElem, List.getElem_append_left z.1.isLt]
  exact z.2

def after (z : Located S right) : Located S (left ++ right) := by
  refine ⟨⟨left.length + z.1.val, by simp⟩, ?_⟩
  rw [List.get_eq_getElem, List.getElem_append_right (by simp)]
  simp only [Nat.add_sub_cancel_left]
  exact z.2

variable {cols : Type} {d width : ℕ}

private theorem reorder_eq (code : cols ≃ Fin width) (v : cols → Rq d) :
    v ∘ code.symm = padded code.toEmbedding v := by
  ext j
  obtain ⟨c, rfl⟩ := code.surjective j
  rw [Function.comp_apply, Equiv.symm_apply_apply]
  exact (padded_apply code.toEmbedding v c).symm

/-- Akita (35). Reindex the returned vector by the inverse layout permutation.
The Euclidean branch retains a bound on the squared norm. -/
def reorder (S : Fin N → Zq) (d n : ℕ) [NeZero d] [Fintype cols] (code : cols ≃ Fin width)
    (euclidean : Bool) (bound : ℕ)
    (z : cond euclidean (ShortKernelSq (Setup.shared S d n width code) bound)
      (ShortKernel (Setup.shared S d n width code) bound)) :
    Solution S ⟨d, n, width, euclidean, bound⟩ := by
  cases euclidean
  · change ShortKernel _ bound at z
    let v : ShortKernel (Setup.view ⟨d, n, width, false, bound⟩ S) bound :=
      ShortKernel.carry id code.toEmbedding (fun _ _ => rfl) le_rfl z
    exact (⟨z.vector ∘ code.symm, by rw [reorder_eq]; exact v.nonzero,
      by rw [reorder_eq]; exact v.kernel, by rw [reorder_eq]; exact v.short⟩ :
      ShortKernel (Setup.view ⟨d, n, width, false, bound⟩ S) bound)
  · change ShortKernelSq _ bound at z
    let v : ShortKernelSq (Setup.view ⟨d, n, width, true, bound⟩ S) bound :=
      ShortKernelSq.carry id code.toEmbedding (fun _ _ => rfl) le_rfl z
    exact (⟨z.vector ∘ code.symm, by rw [reorder_eq]; exact v.nonzero,
      by rw [reorder_eq]; exact v.kernel, by rw [reorder_eq]; exact v.short⟩ :
      ShortKernelSq (Setup.view ⟨d, n, width, true, bound⟩ S) bound)

def path (S : Fin N → Zq) : (chain : Option ChainShape) →
    PathKernel chain (PathKey.ofSetup S chain) → Located S (pathInstances chain)
  | none, z => Empty.elim z
  | some _, Sum.inl z => first z
  | some _, Sum.inr z => skip (first z)

variable (S) (T : Shape) (sq : Bool) (bound : ℕ)

def inner (z : cond sq (ShortKernelSq (Key.ofSetup S T).inner bound)
    (ShortKernel (Key.ofSetup S T).inner bound)) : Located S (T.instances sq bound) :=
  first (reorder S T.innerDegree T.innerRank T.innerSetupCode sq bound z)

def outer (z : OuterBreak (Key.ofSetup S T)) : Located S (T.instances sq bound) :=
  skip (z.elim
    (fun v => first (reorder S T.outerDegree T.outerRank T.outerSetupCode false _ v))
    (fun v => skip (path S T.chain v)))

def opening {T : Shape} (O : OpeningShape T) (z : OpenBreak (OpeningKey.ofSetup S O)) :
    Located S O.instances :=
  z.elim (fun v => first (reorder S O.openDegree O.openRank O.openSetupCode false _ v))
    (fun v => skip (path S O.chain v))

def batchOpening {m : ℕ} (B : Batch (Fin m)) (z : B.OpenBreak (Batch.OpenKey.ofSetup S B)) :
    Located S B.openInstances :=
  z.elim (fun v => first (reorder S B.openDegree B.openRank B.openSetupCode false _ v))
    (fun v => skip (path S B.chain v))

end
end ProtogaLattice.Akita.Fresh24.W24
