import tests.V1R.TwoSlotRInstance

/-!
# Both deployed step circuits of variant R at its sizes: the fit, soundness and completeness

Decision record: `paper/decisions/DR-041-refresh-certificate.md`, section 7 (variant R). Roadmap
of variant R, unit U10. The deployed circuits are `rSteps` at `rSideGadgets`: the refresh
circuit verifies a certificate of `rVerifierStep` on Poseidon2.

* `kindBlock_refresh_rows`, `kindBlock_refresh_fitsSpans`, `rStepLayout_laneEncodes`: a kind's
  span layout from the first column past its circuit encodes the prover's assignment of every
  step whose witness is valid for the kind.
* `rDeployed_light`, `rDeployed_refresh`: the light circuit ends at column 126,062 with 120,270
  rows at any number of children; the refresh circuit with 9 children ends at column 1,445,839
  with 1,374,043 rows.
* `rSpanLays`, `RStepFits`, `rStepFits_chain`, `RRestFits`, `rRestFits_nine`: the span layouts
  of both kinds on a key of `2^20` ring elements, what it is for a block to fit the light
  circuit, the reference block fits, and the refresh circuit holds the rest block, which has no
  span (`paper/decisions/DR-046-application-free-refresh.md`).
* `rDeployedLayout`: each kind's layout, writing the certificate of the base step
  `rDefaultCert` on Poseidon2 in the refresh circuit's certificate columns at the base step.
* `rDeployed_sound`, `rDeployed_ranged`, `rDeployed_complete`: at any number of children, from
  the refresh circuit's rows and last column.
* `rLays`, `RDeployedSound`, `RDeployedComplete`: **with 9 children, each kind's deployed step
  circuit is sound and complete for its layout**, for every block that fits. No hypothesis is
  left on either circuit or on a certificate.
-/

namespace ProtogaLattice.Exec.Circuit.TwoSlotStep

open ProtogaLattice.Relations ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Exec.IVC
  ProtogaLattice.Protocols.HashAccumulation ProtogaLattice.Exec.IVC.LaneTwoSlotIVC

local notation "Q" => Params.v1Modulus

attribute [local instance high] neZero_64

attribute [local instance] fact_five_lt_v1

variable {r M κ ℓ₀ ℓ₁ ℓz ℓ₂ t : ℕ} [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)]
  (X : LaneTwoSlotIVC Q r 64 M κ ℓ₀ ℓ₁ ℓz 4 ℓ₂ t) (h8 : 4 + 4 < 2 ^ ℓz)
  {ν lam l₂ sp tq ρ : ℕ}
  (G : ∀ kind, FoldGadget (stepShape X h8) kind) (T : RConsts) (Ms : CircuitKind → SideGadget)
  (lays : Slots (LaneLayoutC ℓz (2 ^ ℓ₁) 64)) (words : Slots (List ℕ))
  (Z : CompiledStep (ZMod Q) (Fq4 Q r) 4 (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz) ν lam l₂ sp tq ρ)
  (S : CircuitKind → EquationSystem (ZMod Q) (ℓ₀ + ℓ₁) (4 + 4) (2 ^ ℓz)) (hold : 0 < l₂)

local notation "𝐑" => rVariant X h8 G T Ms lays words Z S hold

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- The refresh kind's block has one row a state element. -/
theorem kindBlock_refresh_rows : (kindBlock X .refresh).rows.length = X.zw := by
  simp [kindBlock, Block.rest]

omit [Fact (NonSquare Q r)] [Fact (TowerNonSquare Q r)] in
/-- The refresh kind's block fits no span: it has no own column. -/
theorem kindBlock_refresh_fitsSpans : (kindBlock X .refresh).FitsSpans [] :=
  fun _ _ _ j hj => absurd hj (Nat.not_lt_zero j)

/-- A kind's span layout from the first column past its circuit encodes the prover's assignment
of every step whose witness is valid for the kind, for any fold verifiers, updates of the side
state and written columns of the update: the circuit's columns and the `field` spans of the
kind's block hold field values in 41 digits, a `lane` span's column holds `−1`, `0` or `1` in
its one digit, and every column past the block holds `0`. The refresh kind's block is the rest
block, which has no span. -/
theorem rStepLayout_laneEncodes
    (cols : CircuitKind → Input 𝐑.types → Output 𝐑.types → ℕ → Fin Q) (kind : CircuitKind)
    (head : ℕ) (spans : List Span)
    (hlay : lays.get kind = spanLayoutC ℓz (2 ^ ℓ₁) 64 41 head spans)
    (hend : 1 + 4 + 4 + rEnd (G kind) T (Ms kind) = head)
    (hlen : spans.length = (kindBlock X kind).k)
    (hel : spanElements 64 41 head spans ≤ 2 ^ ℓ₁) (hS : (kindBlock X kind).FitsSpans spans)
    (inp : Input 𝐑.types) (out : Output 𝐑.types)
    (hvalid : X.kindValid kind inp.zi inp.witness) :
    (rStepIVC X h8 G T Ms lays words).LaneEncodes kind
      ((rStepLayout X h8 G T Ms lays words Z S hold cols kind).write inp out) := by
  have hk := kindBlock_k_le X kind
  have hlane : ∀ (j : ℕ) (hj : j < (kindBlock X kind).k), spans[j]? = some .lane →
      |centre (inp.witness ⟨X.zw + j, by show X.zw + j < X.zw + X.app.k; omega⟩)| ≤ 1 := by
    cases kind with
    | light => exact fun j hj hs => hS inp.zi inp.witness hvalid j hj hs
    | refresh => exact fun j hj => absurd hj (Nat.not_lt_zero j)
  obtain ⟨bc, e, mc, hw⟩ : ∃ bc e mc,
      (rStepLayout X h8 G T Ms lays words Z S hold cols kind).write inp out =
        ccsOf (rFill (G kind) T (Ms kind) bc e mc inp.witness) := ⟨_, _, _, rfl⟩
  rw [hw]
  have hval : ∀ c : Fin (2 ^ ℓz), 9 ≤ c.val →
      ccsOf (ℓ₁ := ℓz) (rFill (G kind) T (Ms kind) bc e mc inp.witness) c =
        rFill (G kind) T (Ms kind) bc e mc inp.witness (c.val - 9) := by
    intro c hc
    unfold ccsOf
    rw [ite_eq_right (by omega), ite_eq_right (by omega)]
  have hpast : ∀ n, head + (kindBlock X kind).k ≤ n →
      rFill (G kind) T (Ms kind) bc e mc inp.witness (n - 9) = 0 := by
    intro n hn
    have e1 : ¬ n - 9 < rEnd (G kind) T (Ms kind) := by omega
    have e2 : ¬ n - 9 - rEnd (G kind) T (Ms kind) < (kindBlock X kind).k := by omega
    unfold rFill
    rw [ite_eq_right e1, dite_eq_right e2]
  have hown : ∀ j (hj : j < (kindBlock X kind).k),
      rFill (G kind) T (Ms kind) bc e mc inp.witness (head + j - 9) =
        inp.witness ⟨X.zw + j, by show X.zw + j < X.zw + X.app.k; omega⟩ := by
    intro j hj
    have e0 : head + j - 9 - rEnd (G kind) T (Ms kind) = j := by omega
    have e1 : ¬ head + j - 9 < rEnd (G kind) T (Ms kind) := by omega
    have e2 : head + j - 9 - rEnd (G kind) T (Ms kind) < (kindBlock X kind).k := by
      rw [e0]; exact hj
    unfold rFill
    rw [ite_eq_right e1, dite_eq_left e2]
    simp only [e0]
    rfl
  have hl : (rStepIVC X h8 G T Ms lays words).lay kind =
      spanLayoutC ℓz (2 ^ ℓ₁) 64 41 head spans := by
    rw [← hlay]
    cases kind <;> rfl
  unfold LaneTwoSlotIVC.LaneEncodes
  rw [hl]
  refine ⟨fun c hc hp => ?_, fun c hw => ?_⟩
  · by_cases hw : 1 ≤ (spanLayoutC ℓz (2 ^ ℓ₁) 64 41 head spans).span.width c
    · exact Or.inl hw
    right
    have hp' : decide (0 < (binEquiv ℓz c : ℕ) ∧ (binEquiv ℓz c : ℕ) ≤ 4 + 4) = false := by
      cases kind <;> exact hp
    have h0 : (binEquiv ℓz c : ℕ) ≠ 0 := fun h => hc ((binEquiv_eq_zero_iff ℓz c).mp h)
    simp only [decide_eq_false_iff_not, not_and, not_le] at hp'
    have h9 : 9 ≤ (binEquiv ℓz c : ℕ) := by have := hp' (by omega); omega
    have hn : head + (kindBlock X kind).k ≤ binEquiv ℓz c := by
      by_contra hlt
      exact hw (spanLayoutC_width_pos hc (by norm_num) (by rw [hlen]; omega) hel)
    rw [hval _ h9, hpast _ hn]
  · rcases spanLayoutC_width hw with h41 | ⟨hh, hs, h1⟩
    · rw [h41]
      exact abs_centre_le_balReach41 _
    · rw [h1]
      have hj : (binEquiv ℓz c : ℕ) - head < (kindBlock X kind).k := by
        rw [← hlen]
        exact (List.getElem?_eq_some_iff.mp hs).1
      rw [hval _ (by omega), show (binEquiv ℓz c : ℕ) - 9 =
        head + ((binEquiv ℓz c : ℕ) - head) - 9 by omega, hown _ hj]
      have hb1 : balReach 3 1 1 = 1 := by simp [balReach]
      rw [hb1]
      exact hlane _ hj hs

end ProtogaLattice.Exec.Circuit.TwoSlotStep

namespace ProtogaLattice.Tests.TwoSlotRSteps

open ProtogaLattice.Math ProtogaLattice.Protocols ProtogaLattice.Protocols.IVC
  ProtogaLattice.Protocols.TwoSlot ProtogaLattice.Protocols.HashAccumulation
  ProtogaLattice.Protocols.HashAccumulation.CompiledStep ProtogaLattice.RoK
  ProtogaLattice.Exec ProtogaLattice.Exec.IVC
  ProtogaLattice.Exec.IVC.LaneTwoSlotIVC ProtogaLattice.Exec.Circuit
  ProtogaLattice.Exec.Circuit.TwoSlotStep ProtogaLattice.Tests.TwoSlotClosed
  ProtogaLattice.Tests.AccumulationCompiledV1 ProtogaLattice.Tests.CertTagsR
  ProtogaLattice.Tests.AccumulationCompiledR
  ProtogaLattice.Tests.AccVerifierR ProtogaLattice.Tests.AccVerifierCount
  ProtogaLattice.Tests.RStepCount ProtogaLattice.Tests.TwoSlotRInstance

attribute [local instance] fact_nonSquare_v1 fact_towerNonSquare_v1 fact_five_lt_v1

attribute [local instance high] neZero_64

local notation "Q" => Params.v1Modulus

/-! ## The deployed circuits' sizes -/

section Sizes

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)

/-- The deployed light circuit's columns end at 126,062, and it has 120,270 rows, at any number
of children. -/
theorem rDeployed_light :
    rEnd (rFolds children hK params seed circuits B .light)
        (rTags children params seed circuits B T)
        (rSideGadgets children params seed circuits B T .light) = 126062 ∧
      (rRows (rFolds children hK params seed circuits B .light)
        (rTags children params seed circuits B T)
        (rSideGadgets children params seed circuits B T .light)).length = 120270 :=
  rLight_end (rTwoSlot children params seed circuits B) rColumns rfl v1_hk rfl rfl rfl _

/-- The deployed refresh circuit's columns with 9 children end at 1,445,839, and it has
1,374,043 rows. -/
theorem rDeployed_refresh :
    rEnd (rFolds 9 nine_children params seed circuits B .refresh)
        (rTags 9 params seed circuits B T)
        (rSideGadgets 9 params seed circuits B T .refresh) = 1445839 ∧
      (rRows (rFolds 9 nine_children params seed circuits B .refresh)
        (rTags 9 params seed circuits B T)
        (rSideGadgets 9 params seed circuits B T .refresh)).length = 1374043 :=
  rRefresh_end (rTwoSlot 9 params seed circuits B) rColumns rfl nine_children cap_lt rfl rfl rfl
    (rCompiled_rSizes rBaseSystem T) _ _ Nat.one_pos (by norm_num)

end Sizes

/-! ## A block that fits -/

/-- The two kinds' span layouts on `2^20` ring elements of 64 coefficients, 41 digits a field
value: the light kind's from `lightHead` with the block's spans, and the refresh kind's from
`refreshHead` with none, because the refresh circuit holds the rest block. -/
def rSpanLays (lightHead refreshHead : ℕ) (spans : List Span) :
    Slots (LaneLayoutC 21 (2 ^ 20) 64) :=
  ⟨spanLayoutC 21 (2 ^ 20) 64 41 lightHead spans,
    spanLayoutC 21 (2 ^ 20) 64 41 refreshHead []⟩

/-- A block on a state of 4 fits a step circuit of variant R with its spans: its rows from
`firstRow` end within `2^26`, its own columns from `firstCol` within `2^21`, it has one span an
own column, the span layout from `firstCol` on 41 digits takes at most the key's `2^20`
elements, and every own column on a `lane` span holds `−1`, `0` or `1` in every valid witness. -/
def RStepFits (firstRow firstCol : ℕ) (B : Block Q 4) (spans : List Span) : Prop :=
  firstRow + B.rows.length ≤ 2 ^ 26 ∧ firstCol + B.k ≤ 2 ^ 21 ∧ spans.length = B.k ∧
    spanElements 64 41 firstCol spans ≤ 2 ^ 20 ∧ B.FitsSpans spans

/-- A block that fits from a row and a column fits from every earlier row and column. -/
theorem RStepFits.mono {firstRow firstCol firstRow' firstCol' : ℕ} {B : Block Q 4}
    {spans : List Span} (h : RStepFits firstRow firstCol B spans) (hr : firstRow' ≤ firstRow)
    (hc : firstCol' ≤ firstCol) : RStepFits firstRow' firstCol' B spans :=
  ⟨by have := h.1; omega, by have := h.2.1; omega, h.2.2.1,
    le_trans (by unfold spanElements; exact Nat.div_le_div_right (by gcongr)) h.2.2.2.1,
    h.2.2.2.2⟩

/-- **A refresh circuit of `rows` rows whose columns end at `fin` holds the rest block**: the
rest's 4 rows end within `2^26`, the circuit's columns within `2^21`, and the span layout with
no span takes at most the key's `2^20` elements. Nothing is asked of the application's
block. -/
def RRestFits (rows fin : ℕ) : Prop :=
  4 + 4 + rows + 4 ≤ 2 ^ 26 ∧ 1 + 4 + 4 + fin ≤ 2 ^ 21 ∧
    spanElements 64 41 (1 + 4 + 4 + fin) [] ≤ 2 ^ 20

/-- **The deployed refresh circuit with 9 children holds the rest block** and takes 926,246 of
the key's `2^20` ring elements. -/
theorem rRestFits_nine :
    RRestFits 1374043 1445839 ∧ spanElements 64 41 1445848 [] = 926246 := by
  unfold RRestFits spanElements spanLanes
  exact ⟨⟨by norm_num, by norm_num, by decide⟩, by decide⟩

/-- **The reference block fits the deployed light circuit**: a Poseidon2 hash chain of 150 own
columns and 154 rows on `field` spans, from row 120,278 and column 126,071. With it the light
circuit takes 80,860 of the key's `2^20` ring elements. -/
theorem rStepFits_chain :
    RStepFits 120278 126071 chainApp.block chainApp.block.fields ∧
      spanElements 64 41 126071 chainApp.block.fields = 80860 := by
  have hcount : spanLanes 41 chainApp.block.fields = 41 * 150 := by
    rw [spanLanes, Block.fields, chainApp_block_sized.1, List.count_replicate,
      List.count_replicate]
    decide
  unfold RStepFits spanElements
  rw [chainApp_block_sized.1, chainApp_block_sized.2, Block.length_fields,
    chainApp_block_sized.1, hcount]
  exact ⟨⟨by norm_num, by norm_num, rfl, by norm_num, chainApp.block.fitsSpans_fields⟩,
    by norm_num⟩

/-! ## The layouts, soundness and completeness -/

section Steps

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)
  (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64)) (words : Slots (List ℕ))

local notation "𝐌" => rSideGadgets children params seed circuits B T
local notation "𝐑" => rScheme children hK params seed circuits B T
  (rSideGadgets children params seed circuits B T) lays words

/-- **A kind's layout of the deployed scheme.** It reads the inputs, the side state, the
application's witness, the exported statement and the outputs off the circuit's columns, and
writes the prover's assignment. In the refresh circuit's certificate columns it writes a
certificate with the exported statement that the compiled verifier accepts on Poseidon2 when
there is one, and otherwise the certificate of the base step `rDefaultCert` on Poseidon2. The
certificate is chosen among those that exist. -/
noncomputable def rDeployedLayout (kind : CircuitKind) : (𝐑).Layout kind :=
  rStepLayout (rTwoSlot children params seed circuits B) rColumns
    (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐌
    lays words (rVerifierStep T) (rSystems children hK params seed circuits B T 𝐌 lays words)
    Nat.one_pos
    (rCols (rFolds children hK params seed circuits B) 𝐌 lays words (rVerifierStep T)
      (rSystems children hK params seed circuits B T 𝐌 lays words) Nat.one_pos
      (rDefaultCert children hK params seed circuits B T 𝐌 lays words (Duplex.poseidonZ Q)))
    kind

/-- Each kind's deployed step circuit is sound for its layout, with a refresh circuit's exported
statement certified on Poseidon2, for every block whose rows fit after the link rows and the
light circuit's 120,270, when the rest's 4 rows fit after the refresh circuit's `rows`. -/
theorem rDeployed_sound {rows : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐌 .refresh)).length = rows)
    (hrest : 4 + 4 + rows + 4 ≤ 2 ^ 26) (hR : 4 + 4 + 120270 + B.rows.length ≤ 2 ^ 26)
    (kind : CircuitKind) :
    (𝐑).StepSound kind (rDeployedLayout children hK params seed circuits B T lays words kind)
      ((𝐑).Certified (Duplex.poseidonZ Q)) := by
  refine rstep_sound (rTwoSlot children params seed circuits B) rColumns _ lays words
    (rVerifierStep T) _ Nat.one_pos (rCompiled_arities rBaseSystem T) (rEta rBaseSystem)
    (by norm_num) rfl (rCompiled_fits rBaseSystem T)
    (rSystems_dummy children hK params seed circuits B T 𝐌 lays words) _ kind ?_
  cases kind
  · exact le_of_eq_of_le (congrArg (fun n => 4 + 4 + n + B.rows.length)
      (rDeployed_light children hK params seed circuits B T).2) hR
  · exact le_of_eq_of_le
      (by rw [kindBlock_refresh_rows]; exact congrArg (fun n => 4 + 4 + n + 4) hrows) hrest

/-- Each kind's layout of the deployed scheme reads both depths below `q`. -/
theorem rDeployed_ranged (kind : CircuitKind) :
    (𝐑).StepRanged kind (rDeployedLayout children hK params seed circuits B T lays words kind) :=
  rstep_ranged (rTwoSlot children params seed circuits B) rColumns _ lays words
    (rVerifierStep T) _ Nat.one_pos (rCompiled_arities rBaseSystem T) (rEta rBaseSystem)
    (by norm_num) _ kind

end Steps

section Complete

variable (children : ℕ) (hK : children + 1 < 2 ^ 32) (params : List ℕ) (seed : List UInt8)
  (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4)) (B : Block Q 4) (T : V1Tags)

local notation "𝐌" => rSideGadgets children params seed circuits B T

/-- On the span layouts from column 126,071 for the light kind and the first column past the
refresh circuit for the refresh kind, each kind's deployed step circuit is complete for its
layout, with a refresh circuit's exported statement certified on Poseidon2, for every block that
fits the light circuit with its spans, when the refresh circuit of `rows` rows and `fin` columns
holds the rest block. The certificate of the base step is `rDefaultCert`, so no accepted
certificate is assumed. -/
theorem rDeployed_complete {rows fin : ℕ}
    (hrows : (rRows (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐌 .refresh)).length = rows)
    (hend : rEnd (rFolds children hK params seed circuits B .refresh)
      (rTags children params seed circuits B T) (𝐌 .refresh) = fin)
    (rest : RRestFits rows fin) (spans : List Span) (words : Slots (List ℕ))
    (fits : RStepFits (4 + 4 + 120270) 126071 B spans) (kind : CircuitKind) :
    (rScheme children hK params seed circuits B T 𝐌 (rSpanLays 126071 (1 + 4 + 4 + fin) spans)
        words).StepComplete kind
      (rDeployedLayout children hK params seed circuits B T
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words kind)
      ((rScheme children hK params seed circuits B T 𝐌
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words).Certified (Duplex.poseidonZ Q)) := by
  have hl := rDeployed_light children hK params seed circuits B T
  refine rstep_complete (rTwoSlot children params seed circuits B) rColumns _ _ words
    (rVerifierStep T) _ Nat.one_pos (rCompiled_arities rBaseSystem T) (rEta rBaseSystem)
    (by norm_num) rfl cap_lt (rCompiled_fits rBaseSystem T)
    (rSystems_dummy children hK params seed circuits B T 𝐌 _ words) _
    (rDefaultCert_verified children hK params seed circuits B T 𝐌 _ words (Duplex.poseidonZ Q))
    kind ?_ ?_ fun inp out hb _ _ => ?_
  · cases kind
    · exact le_of_eq_of_le (congrArg (fun n => 4 + 4 + n + B.rows.length) hl.2) fits.1
    · exact le_of_eq_of_le
        (by rw [kindBlock_refresh_rows]; exact congrArg (fun n => 4 + 4 + n + 4) hrows) rest.1
  · cases kind
    · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + B.k) hl.1) fits.2.1
    · exact le_of_eq_of_le (congrArg (fun n => 1 + 4 + 4 + n + 0) hend) rest.2.1
  · cases kind
    · exact rStepLayout_laneEncodes (rTwoSlot children params seed circuits B) rColumns
        (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐌
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
        (rSystems children hK params seed circuits B T 𝐌
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos _ .light 126071 spans
        rfl (congrArg (fun n => 1 + 4 + 4 + n) hl.1)
        fits.2.2.1 fits.2.2.2.1 fits.2.2.2.2 inp out hb.2.1
    · exact rStepLayout_laneEncodes (rTwoSlot children params seed circuits B) rColumns
        (rFolds children hK params seed circuits B) (rTags children params seed circuits B T) 𝐌
        (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words (rVerifierStep T)
        (rSystems children hK params seed circuits B T 𝐌
          (rSpanLays 126071 (1 + 4 + 4 + fin) spans) words) Nat.one_pos _ .refresh
        (1 + 4 + 4 + fin) [] rfl
        (congrArg (fun n => 1 + 4 + 4 + n) hend) rfl rest.2.2 (kindBlock_refresh_fitsSpans _)
        inp out hb.2.1

end Complete

/-! ## The claims with 9 children -/

/-- The span layouts of the deployed circuits with 9 children: the light kind's from column
126,071 with the block's spans, and the refresh kind's from column 1,445,848 with none. -/
def rLays (spans : List Span) : Slots (LaneLayoutC 21 (2 ^ 20) 64) :=
  rSpanLays 126071 1445848 spans

/-- The statement of `RDeployedSound` at a parameter list, a seed and any five tags. -/
def RDeployedSoundAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (lays : Slots (LaneLayoutC 21 (2 ^ 20) 64))
    (words : Slots (List ℕ)), 120278 + B.rows.length ≤ 2 ^ 26 →
    ∀ kind, (rScheme 9 nine_children params seed circuits B T
        (rSideGadgets 9 params seed circuits B T) lays words).StepSound kind
      (rDeployedLayout 9 nine_children params seed circuits B T lays words kind)
      ((rScheme 9 nine_children params seed circuits B T
        (rSideGadgets 9 params seed circuits B T) lays words).Certified (Duplex.poseidonZ Q))

theorem rDeployedSoundAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RDeployedSoundAt params seed T := fun circuits B lays words hR kind =>
  rDeployed_sound 9 nine_children params seed circuits B T lays words
    (rDeployed_refresh params seed circuits B T).2 (by norm_num) (by omega) kind

/-- **Both deployed step circuits of variant R with 9 children are sound for their layouts**,
under any lane layouts, for every block whose rows from row 120,278 end within `2^26`, the
light circuit's first block row; the refresh circuit holds the rest block, so nothing is asked
of the block there
(`VariantR.StepSound`): every assignment with the constant `1` in column `0` that satisfies a
kind's CCS reads as an input and output that the circuit binds, with an iteration `i` such that
`i + 1 < q`. Past the base step, `0 < i`, the schedule selects the circuit's kind and a refresh
circuit's exported statement has a certificate that the compiled verifier accepts on Poseidon2.
At the base step nothing is said of the exported statement.

The certificate is in the refresh circuit's witness, and the circuit shows that the compiled
verifier accepts it. That constrains the step instances it certifies only through the decider
that the final verifier runs on the last accumulator.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def RDeployedSound : Prop :=
  AtDeployed RDeployedSoundAt

theorem rDeployedSound : RDeployedSound := fun _ _ =>
  rDeployedSoundAt _ _ _

/-- The statement of `RDeployedComplete` at a parameter list, a seed and any five tags. -/
def RDeployedCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) : Prop :=
  ∀ (circuits : Slots (LaneStepCircuit Q 64 6 20 21 4))
    (B : Block Q 4) (spans : List Span) (words : Slots (List ℕ)),
    RStepFits 120278 126071 B spans →
    ∀ kind, (rScheme 9 nine_children params seed circuits B T
        (rSideGadgets 9 params seed circuits B T) (rLays spans) words).StepComplete kind
      (rDeployedLayout 9 nine_children params seed circuits B T (rLays spans) words kind)
      ((rScheme 9 nine_children params seed circuits B T
        (rSideGadgets 9 params seed circuits B T) (rLays spans) words).Certified
          (Duplex.poseidonZ Q))

theorem rDeployedCompleteAt (params : List ℕ) (seed : List UInt8) (T : V1Tags) :
    RDeployedCompleteAt params seed T :=
  fun circuits B spans words fits kind =>
    rDeployed_complete 9 nine_children params seed circuits B T
      (rDeployed_refresh params seed circuits B T).2 (rDeployed_refresh params seed circuits B T).1
      rRestFits_nine.1 spans words fits kind

/-- **Both deployed step circuits of variant R with 9 children are complete for their
layouts**, on the span layouts `rLays`, for every block that fits the light circuit with its
spans, from row 120,278 and column 126,071; the refresh circuit holds the rest block
(`rRestFits_nine`): every input and output that a kind's circuit binds, with an
iteration `i` such that `i + 1 < q`, at the base step or at a step whose fold the schedule
selects with the circuit's kind, and for a refresh circuit past the base step with an exported
statement that has a certificate that the compiled verifier accepts on Poseidon2
(`VariantR.StepComplete`), is written as an assignment with `1` in column `0` that satisfies the
CCS and that the lane layout encodes.

The binder `circuits` is not read: the instance is the same at any two values of it
(`rSteps_circuits`). -/
def RDeployedComplete : Prop :=
  AtDeployed RDeployedCompleteAt

theorem rDeployedComplete : RDeployedComplete := fun _ _ =>
  rDeployedCompleteAt _ _ _

end ProtogaLattice.Tests.TwoSlotRSteps

#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.kindBlock_refresh_rows
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.kindBlock_refresh_fitsSpans
#audit_axioms ProtogaLattice.Exec.Circuit.TwoSlotStep.rStepLayout_laneEncodes
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rDeployed_light
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rDeployed_refresh
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.RStepFits.mono
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rRestFits_nine
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rStepFits_chain
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rDeployed_sound
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rDeployed_ranged
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rDeployed_complete
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rDeployedSoundAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rDeployedSound
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rDeployedCompleteAt
#audit_axioms ProtogaLattice.Tests.TwoSlotRSteps.rDeployedComplete
