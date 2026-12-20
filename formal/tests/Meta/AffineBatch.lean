import ProtogaLattice.Claims.Compression.History.Affine

/-! # Positive and negative controls on the 32 by 64 reference profile -/

namespace ProtogaLattice.Tests.AffineBatch

open RoK.Batch RoK.Batch.Reference Exec Exec.Circuit Exec.IVC.Lane
open scoped Classical BigOperators RoK.Batch
attribute [local instance] fact_nonSquare_v1
attribute [local irreducible] chainF Duplex.hash
set_option maxRecDepth 4096

local notation "Q" => Params.v1Modulus

theorem unique_output (x : Fin 4 → Fin Q) (ws : List (profile.lane 0).types.Witness)
    (valid : (profile.lane 0).scheme.ValidRun x ws) :
    ws.foldl (profile.lane 0).scheme.step x = chainF^[ws.length] x := by
  induction ws generalizing x with
  | nil => rfl
  | cons w ws ih =>
    have step : (profile.lane 0).scheme.step x w = chainF x := chainApp.block_sound x w valid.1
    exact (ih _ valid.2).trans (congrArg (chainF^[ws.length]) step)

variable (z : Starts)

def changed (c : Fin 32) : CompressedPrefix.Statement :=
  let s := publicInputs z c
  if c = 0 then ⟨s.steps,s.z0,fun i => s.zn i + 1⟩ else s

theorem differs : changed z 0 ≠ publicInputs z 0 := by
  intro eq
  have hit := congrArg (fun s => s.zn 0) eq
  simp only [changed,ite_true] at hit
  exact (show (1 : Fin Q) ≠ 0 by decide) (add_left_cancel (hit.trans (add_zero _).symm))

theorem invalid : profile.Invalid (changed z) := by
  refine ⟨0,?_⟩
  dsimp only
  rintro ⟨ws,len,path,ending⟩
  have eq := unique_output (changed z 0).z0 ws path
  have wrong := ending.symm.trans (eq.trans
    (congrArg (fun n => chainF^[n] (changed z 0).z0) len))
  apply differs z
  simp only [changed,ite_true] at wrong ⊢
  exact congrArg (fun v => CompressedPrefix.Statement.mk 64 (z 0) v) wrong

theorem reject_changed (M : Key) (O : Profile.Oracle 32) :
    profile.Verify profile.encoding M O (publicInputs z) (prover z profile.encoding (M,O)) ∧
    ¬profile.Verify profile.encoding M O (changed z) (prover z profile.encoding (M,O)) := by
  have ok := profile.accepts (runs z) fits (valid z) masks profile.encoding M O
  rw [inputs] at ok
  exact ⟨ok,fun bad => differs z (congrFun (bad.1.trans ok.1.symm) 0)⟩

theorem reference_joint {R : Type} [Fintype R] [Nonempty R] (A : R → Profile.Prover 32)
    (adm : ∀ r, Admitted (A r) (2^72)) (hard : MatrixMSIS (2^116) (1/2^12)) :
    (𝔼 r, 𝔼 M, 𝔼 O, if profile.Verify profile.encoding M O (changed z) (A r (M,O))
      then (1:ℝ) else 0) < 1/2^10 := by
  have h := Claims.CompressedHistory.affine_ten profile profile.encoding A
    (fun _ _ => changed z) adm hard
  refine lt_of_le_of_lt ?_ h
  refine Finset.expect_le_expect fun r _ => Finset.expect_le_expect fun M _ =>
    Finset.expect_le_expect fun O _ => ?_
  split_ifs with ok bad
  · exact le_rfl
  · exact False.elim (bad ⟨ok,invalid z⟩)
  · norm_num
  · exact le_rfl

section Canonical

open Profile

def modulusWord : WordBits := fun j => (Q).testBit j.val

theorem rejects_reduction (x : Base) : writeWord x ≠ modulusWord := by
  intro eq
  have e := congrArg (fun u : WordBits => ∑ j, if u j then (2:ℕ)^j.val else 0) eq
  change (∑ i : Fin 64, if x.val.testBit i.val then (2:ℕ)^i.val else 0) =
    ∑ i : Fin 64, if (Q).testBit i.val then (2:ℕ)^i.val else 0 at e
  rw [sum_bits _ _ ((ZMod.val_lt x).trans (by decide : Q < 2^64)),sum_bits _ _ (by decide)] at e
  exact (ZMod.val_lt x).ne e

theorem bad_response (M : RoK.Batch.Key) (O : Oracle 32) (out : Output 32)
    (bad : out.2 0 (0,0) 0 0 = modulusWord) (s : Request 32) :
    ¬profile.Verify profile.encoding M O s out := by
  apply profile.reject_response_bits
  intro eq
  have bit := congrArg (fun y : ResponseBits (RoK.Batch.Row 32) => y 0 (0,0) 0 0) eq
  exact rejects_reduction _ (bit.trans bad)

theorem bad_tag (M : RoK.Batch.Key) (O : Oracle 32) (out : Output 32)
    (bad : out.1.2.2 (0,0) 0 0 = modulusWord) (s : Request 32) :
    ¬profile.Verify profile.encoding M O s out := by
  apply profile.reject_noncanonical
  intro eq
  have bit := congrArg (fun a : Query 32 => a.2.2 (0,0) 0 0) eq
  exact rejects_reduction _ (bit.trans bad)

theorem header_trailing (M : RoK.Batch.Key) (O : Oracle 32) (out : Output 32)
    (s : Request 32) (b : UInt8) :
    ¬profile.Posted M O (bytes s ++ [b]) out s := by
  intro ok
  have len := (profile.posted_exact ok).2.1
  rw [List.length_append,header_size,List.length_singleton] at len
  omega

theorem header_changed (M : RoK.Batch.Key) (O : Oracle 32) (s : Request 32) :
    ¬profile.Posted M O (bytes (changed z)) (prover z profile.encoding (M,O)) s := by
  intro ok
  have parsed : readHeader (bytes (changed z)) = some (changed z) := by
    refine read_bytes _ fun c => ?_
    unfold changed
    split <;> exact le_rfl
  have eq := Option.some.inj (ok.1.symm.trans parsed)
  exact (reject_changed z M O).2 (eq ▸ ok.2)

end Canonical

section Reissue

open Profile (row_bound)

variable (H : profile.Paths) (W : Tables 32)

noncomputable def centered (h : profile.Paths) (v : Tables 32) (i : profile.Index) :=
  profile.equations h v i - profile.equations h W i

theorem centered_degree (h : profile.Paths) : Along (centered W h) :=
  fun u v i => (profile.degree h u v i).sub (.const _)

def reissue (hw : ∀ j, norm64.vecNorm (W j) ≤ 1) :
    Assignment (fun _ => True) (centered W) where
  x := H
  W := W
  valid := trivial
  constraints _ := sub_self _
  short := hw

noncomputable def rebuilt (hw : ∀ j, norm64.vecNorm (W j) ≤ 1)
    (b : Blinders (RoK.Batch.Row 32)) : Profile.Prover 32 :=
  (reissue H W hw).prove b (centered_degree W) profile.encoding

theorem rejects_reissued (hw : ∀ j, norm64.vecNorm (W j) ≤ 1)
    (b : Blinders (RoK.Batch.Row 32)) (M : Key) (O : Profile.Oracle 32) :
    Admitted (rebuilt H W hw b) (2^55) ∧
    ¬profile.Verify profile.encoding M O (changed z) (rebuilt H W hw b (M,O)) := by
  let a := reissue H W hw
  have cap := row_bound profile.lanes.2
  refine ⟨a.admitted b (centered_degree W) profile.encoding cap,fun ok => ?_⟩
  have ok' := a.accepts b (centered_degree W) profile.encoding (M,O)
  let h := (decode profile.encoding (rebuilt H W hw b (M,O)).1).statement
  have zero (i : profile.Index) : profile.equations h W i = 0 := by
    have test := (ok.2.2.2 0).2 i
    have paired := (ok'.2.2 0).2 i
    unfold centered at paired
    exact sub_eq_self.mp (paired.trans test.symm)
  obtain ⟨c,bad⟩ := invalid z
  rw [ok.1] at bad
  exact bad (profile.history h W (profile.opens h W ok.2.2.1 zero) c)

end Reissue

section ZeroMatrix

open Math Matrix

noncomputable def chord (v : Column) : Secant := ((0,0),(1,v))

theorem accepted_pair {v : Column} (small : norm64.vecNorm v ≤ 2^14) :
    Secant.Valid 0 0 (chord v) := by
  refine ⟨(by decide : (1 : Fin 128) ≠ 0), norm64.vecNorm_le_iff.mpr ?_,small,?_⟩
  · intro i
    simp [chord,NormModel.norm_zero]
  · rw [zero_mulVec,smul_zero]

theorem cross_reports :
    let v := masks.mask 0 (0,0)
    Wins 0 (Secant.cross (chord 0) (chord v)) := by
  intro v
  have nz : v ≠ 0 := by
    intro eq
    have cf := congrArg (fun t : Column => Nega.cf Base 64 (t 0) 0) eq
    simp [v,Reference.masks,cf_negaOfIntCoeffs] at cf
  have a := accepted_pair (v := 0)
    (norm64.vecNorm_le_iff.mpr (fun i => by simp [NormModel.norm_zero]))
  have b := accepted_pair (v := v) ((masks.small 0 (0,0)).trans (by decide))
  apply Secant.kernel a b
  rw [Secant.cross,show (chord 0).dy = 0 from sub_self 0,smul_zero,sub_zero]
  exact smul_ne_zero a.nonzero (by simpa [Secant.dy,chord] using nz)

end ZeroMatrix

theorem repeated (P : Coins → Prop) (x : Coins) : ¬Enough P (fun _ : Fin retries => x) := by
  rintro ⟨i,many⟩
  have sub : values P (fun _ : Fin retries => x) i ⊆ {x i} := by
    intro y h
    obtain ⟨_,_,rfl⟩ := Finset.mem_image.mp h
    exact Finset.mem_singleton_self _
  have le := Finset.card_le_card sub
  rw [Finset.card_singleton] at le
  omega

open RoK.Batch.Gates

section Scratch

def threeReads (a b d : Coins) : Local Bool Key (Coins × Coins × Coins) (fee + (fee + fee)) :=
  .pair (.cell a (.fixed false)) (.pair (.cell b (.fixed true)) (.cell d (.fixed false)))

theorem repeated_address (a b d : Coins) (M : RoK.Batch.Key) :
    ((threeReads a b d).run M Bank.empty).1 = (a,b,a) := by
  simp [threeReads,Local.run,Bank.load,Bank.store,Bank.empty]

theorem one_address {K : Type} [Fintype K] (i : K) (M : RoK.Batch.Key) (pay : Coins → Coins → ℝ) :
    (𝔼 a, 𝔼 d, let v := ((threeReads a 0 d).run M Bank.empty).1
               pay v.1 v.2.2) =
      𝔼 O : K → Coins, pay (O i) (O i) := by
  simp only [repeated_address,Fintype.expect_const]
  conv_rhs => rw [RoK.AddressCharge.expect_update i]
  simp only [Function.update_self,Fintype.expect_const]

end Scratch

/-- Joint acceptance of any false application history falls below 2⁻¹⁰ in the affine batch experiment. -/
def AffineBatchTen : Prop :=
  ∀ {e k : ℕ} (P : Profile e k) (enc : Encoding P.Paths P.Index)
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Profile.Prover k)
    (s : Tape → SampleSpace (RoK.Batch.Row k) → Profile.Request k),
    (∀ r, Admitted (A r) (2^72)) → MatrixMSIS (2^116) (1/2^12) →
    P.success enc A s < 1/2^10

theorem bounded : AffineBatchTen := by
  intro e k P enc Tape fin ne A s adm hard
  refine lt_of_le_of_lt ?_ (Claims.CompressedHistory.affine_ten P enc A s adm hard)
  refine Finset.expect_le_expect fun r _ => Finset.expect_le_expect fun M _ =>
    Finset.expect_le_expect fun O _ => ?_
  split_ifs with ok bad
  · exact le_rfl
  · exact False.elim (bad ok)
  · norm_num
  · exact le_rfl

/-- The affine batch extractor returns source coordinates and has joint loss below 2⁻¹⁰. -/
def AffineBatchReadback : Prop :=
  ∀ {e k : ℕ} (P : Profile e k) (enc : Encoding P.Paths P.Index)
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Profile.Prover k)
    (s : Tape → SampleSpace (RoK.Batch.Row k) → Profile.Request k),
    (∀ r, Admitted (A r) (2^72)) → MatrixMSIS (2^116) (1/2^12) →
    (∀ r (T : Fin (2^42) → Coins), Build id ∅ (P.extract (A r) T) (2^116)) ∧
    (𝔼 r, 𝔼 M, 𝔼 O, 𝔼 T : Fin (2^42) → Coins,
      if P.Lost enc (A r) (s r (M,O)) (M,O) T then (1:ℝ) else 0) < 1/2^10

theorem reads : AffineBatchReadback := by
  intro e k P enc Tape fin ne A s adm hard
  obtain ⟨cost,rate,small⟩ := Claims.CompressedHistory.affine_recovery P enc A s adm hard
  exact ⟨cost,lt_of_le_of_lt rate small⟩

/-- With mean circuit size at most 2⁶¹ over the private tapes, joint error stays below 2⁻¹⁰. -/
def AffineBatchMean : Prop :=
  ∀ {e k : ℕ} (P : Profile e k) (enc : Encoding P.Paths P.Index)
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Profile.Prover k)
    (s : Tape → SampleSpace (RoK.Batch.Row k) → Profile.Request k) (size : Tape → ℕ),
    (∀ r, Admitted (A r) (size r)) → Profile.meanSize size ≤ 2^61 →
    MatrixMSIS (2^116) (1/2^12) → P.success enc A s < 1/2^10

theorem mean : AffineBatchMean := by
  intro e k P enc Tape fin ne A s size adm small hard
  exact (Claims.CompressedHistory.affine_mean_ten P enc A s size adm small hard).2

/-- If joint false acceptance reaches ½, mean circuit size is at least 2¹⁰ weighted units. -/
def AffineBatchHeaders : Prop :=
  ∀ {e k : ℕ} (P : Profile e k)
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Profile.Prover k)
    (header : Tape → SampleSpace (RoK.Batch.Row k) → List UInt8) (size : Tape → ℕ),
    (∀ r, Admitted (A r) (size r)) → MatrixMSIS (2^116) (1/2^12) →
    let p := 𝔼 r, 𝔼 M, 𝔼 O, if ∃ s, P.Posted M O (header r (M,O)) (A r (M,O)) s ∧ P.Invalid s
      then (1:ℝ) else 0
    (Profile.meanSize size ≤ 2^61 → p < 1/2^10) ∧
    (1/2 ≤ p → 2^10 ≤ Profile.meanSize size)

theorem registered : AffineBatchHeaders := by
  intro e k P Tape fin ne A header size adm hard
  exact (Claims.CompressedHistory.affine_bytes P A header size adm hard).2

/-- With mean local cost at most 2⁶³ and at most 1,024 mean oracle calls, joint error
and the loss including all overruns are below 2⁻¹⁰. -/
def AffineBatchQueries : Prop :=
  ∀ {e k : ℕ} (P : Profile e k)
    {Tape : Type} [Fintype Tape] [Nonempty Tape] (A : Tape → Profile.Prover k)
    (header : Tape → SampleSpace (RoK.Batch.Row k) → List UInt8) (gates calls : Tape → ℕ),
    (∀ r, Meter (Profile.Query k) ∅ (A r) (gates r) (calls r)) → MatrixMSIS (2^116) (1/2^12) →
    let n := fun r => gates r + calls r * 2^53
    let p := 𝔼 r, P.falsePosted (A r) (header r)
    let loss := 𝔼 r, P.deliveryLoss (A r) (header r) (n r)
    (∀ r, n r ≤ 2^76 → ∀ T : Fin (planFor (n r)).attempts → Coins,
      Build id ∅ (P.extract (A r) T) (2^116)) ∧
    p ≤ loss ∧
    (Profile.meanSize gates ≤ 2^63 → Profile.meanSize calls ≤ 2^10 → loss < 1/2^10) ∧
    (1/2 ≤ p → 2^10 ≤ Profile.meanSize gates + Profile.meanSize calls)

theorem queries : AffineBatchQueries := by
  intro e k P Tape fin ne A header gates calls adm hard
  obtain ⟨cost,before,_,light,work⟩ :=
    Claims.CompressedHistory.affine_queries P A header gates calls adm hard
  exact ⟨cost,before,light,work⟩

theorem overrun (A : Profile.Prover 32) (header : SampleSpace (RoK.Batch.Row 32) → List UInt8) :
    (planFor (2^72)).attempts = 2^42 ∧ (planFor (2^72+1)).attempts = 2^38 ∧
    (planFor (2^76)).attempts = 2^38 ∧ profile.deliveryLoss A header (2^76+1) = 1 := by
  exact ⟨by decide,by decide,by decide,ite_eq_right (by decide : ¬2^76+1 ≤ (2:ℕ)^76)⟩

attribute [local irreducible] Packet.encode Packet.read Packet.body Profile.verifyFile

/-- With a mean allowance of 1,024 oracle calls and 2⁶³ local gate units, the
complete byte verifier has joint false-acceptance and recovery loss below 2⁻¹⁰. -/
def AffineBatchFile : Prop :=
  ∀ {e k : ℕ} (P : Profile e k)
    {Tape : Type} [Fintype Tape] [Nonempty Tape]
    (file : Tape → SampleSpace (RoK.Batch.Row k) → List UInt8) (gates calls : Tape → ℕ),
    (∀ r, Meter (Profile.Query k) ∅ (fun ω => Packet.body k (file r ω)) (gates r) (calls r)) →
    MatrixMSIS (2^116) (1/2^12) →
    let n := fun r => gates r + calls r * 2^53
    let p := 𝔼 r, 𝔼 M, 𝔼 O, if ∃ s, P.verifyFile M O (file r (M,O)) = some s ∧ P.Invalid s
      then (1:ℝ) else 0
    let loss := 𝔼 r, P.fileLoss (file r) (n r)
    p ≤ loss ∧
    (Profile.meanSize gates ≤ 2^63 → Profile.meanSize calls ≤ 2^10 → loss < 1/2^10) ∧
    (1/2 ≤ p → 2^10 ≤ Profile.meanSize gates + Profile.meanSize calls)

theorem file_limit : AffineBatchFile := by
  intro e k P Tape fin ne file gates calls adm hard
  obtain ⟨_,before,_,light,work⟩ :=
    Claims.CompressedHistory.affine_file P file gates calls adm hard
  exact ⟨before,light,work⟩

noncomputable def submitted (z : Starts) (ω : SampleSpace (RoK.Batch.Row 32)) :=
  Packet.encode (publicInputs z) (prover z profile.encoding ω)

theorem file_budget (z : Starts) :
    Meter (Profile.Query 32) ∅ (fun ω => Packet.body 32 (submitted z ω)) (2^55) 1 := by
  have eq : (fun ω => Packet.body 32 (submitted z ω)) = prover z profile.encoding :=
    funext fun _ => Packet.unpack _ _
  rw [eq]
  exact (Claims.CompressedHistory.affine_reference z).1

theorem file_accept (z : Starts) (M : Key) (O : Profile.Oracle 32) :
    let file := submitted z (M,O)
    profile.verifyFile M O file = some (publicInputs z) ∧
    file.length = 75316724762880 ∧
    (∀ b, profile.verifyFile M O (file ++ [b]) = none) ∧
    profile.verifyFile M O (file.take (file.length-1)) = none := by
  intro file
  have ok := (reference_posted z M O).1.2
  have accepted := (profile.file_iff M O file (publicInputs z)).mpr ⟨_,rfl,ok⟩
  have eq := (profile.file_exact M O accepted).2
  refine ⟨accepted,eq.trans (by decide),fun b => ?_,?_⟩
  · apply profile.wrong_size
    rw [List.length_append,eq,List.length_singleton]
    omega
  · apply profile.wrong_size
    rw [List.length_take,eq]
    omega


theorem changed_limit (c : Fin 32) : (changed z c).steps ≤ 64 := by
  unfold changed
  split <;> exact le_rfl

theorem file_changed (M : Key) (O : Profile.Oracle 32) :
    profile.verifyFile M O
      (Packet.encode (changed z) (prover z profile.encoding (M,O))) = none :=
  profile.reject_encoded M O _ _ (changed_limit z) (reject_changed z M O).2

theorem file_reissued (H : profile.Paths) (W : Tables 32) (hw : ∀ j, norm64.vecNorm (W j) ≤ 1)
    (b : Blinders (RoK.Batch.Row 32)) (M : Key) (O : Profile.Oracle 32) :
    profile.verifyFile M O
      (Packet.encode (changed z) (rebuilt H W hw b (M,O))) = none :=
  profile.reject_encoded M O _ _ (changed_limit z) (rejects_reissued z H W hw b M O).2

/-- The reference circuit fits, always verifies, recovers its tables and rejects a false endpoint. -/
def AffineBatchReference : Prop :=
  ∀ z : Starts, let code := profile.encoding
    let A := prover z code
    Meter (Profile.Query 32) ∅ (fun ω => Packet.body 32 (submitted z ω)) (2^55) 1 ∧
    (∀ M O, profile.verifyFile M O (submitted z (M,O)) = some (publicInputs z) ∧
      (submitted z (M,O)).length = 75316724762880 ∧
      profile.verifyFile M O (Packet.encode (changed z) (A (M,O))) = none) ∧
    Meter (Profile.Query 32) ∅ A (2^55) 1 ∧ Admitted A (2^55) ∧ profile.Invalid (changed z) ∧
    (∀ M O, profile.Posted M O (Profile.bytes (publicInputs z)) (A (M,O)) (publicInputs z) ∧
      (Profile.bytes (publicInputs z)).length = 2304) ∧
    (∀ M O, profile.Verify code M O (publicInputs z) (A (M,O)) ∧
      ¬profile.Verify code M O (changed z) (A (M,O))) ∧
    (∀ M O, profile.Recovered code (publicInputs z) M O (A (M,O))
      (readTables A (M,O) distinctTrials)) ∧
    (𝔼 M, 𝔼 O, 𝔼 T : Fin (2^42) → Coins, if readTables A (M,O) T ≠
      profile.tables (runs z) then (1:ℝ) else 0) ≤ replayError

theorem instantiated : AffineBatchReference := by
  intro z
  obtain ⟨priced,cost,_,read,loss⟩ := Claims.CompressedHistory.affine_reference z
  exact ⟨file_budget z,fun M O => ⟨(file_accept z M O).1,(file_accept z M O).2.1,file_changed z M O⟩,
    priced,cost,invalid z,reference_posted z,reject_changed z,read,loss⟩

end ProtogaLattice.Tests.AffineBatch

namespace ProtogaLattice.Tests.AffineBatch.Mixed

open RoK.Batch RoK.Batch.Gates Exec Exec.Circuit Exec.IVC Exec.IVC.Lane
open CompressedSchedule
open scoped Classical BigOperators RoK.Batch
attribute [local instance] fact_nonSquare_v1
attribute [local instance high] neZero_64
set_option maxRecDepth 4096
attribute [local irreducible] Check readTables chainF Duplex.hash LaneIVC.fold

noncomputable section

def profile : Profile 17 3 where
  h8 := by decide
  lanes := by decide
  app := fun _ => chainApp.block
  spans := fun _ => chainApp.block.fields
  fits := fun _ => laneFprimeOn_v1_fits _ le_rfl

def last : Fin 3 → Fin 64 := ![0,1,63]

abbrev Starts := Fin 3 → Fin 4 → Fin Params.v1Modulus

variable (z : Starts)

def runs : profile.Programs :=
  fun c => ⟨last c,z c,fun i => chainApp.witness (chainF^[i] (z c))⟩

theorem state (c : Fin 3) (i : ℕ) :
    (runs z c).state (profile.lane c) i = chainF^[i] (z c) := by
  induction i with
  | zero => rfl
  | succ i ih =>
    rw [Run.state,ih,Function.iterate_succ_apply']
    exact (chainApp.block_complete _).2

theorem valid (c : Fin 3) : (runs z c).Valid (profile.lane c) := by
  intro i _
  rw [state]
  exact (chainApp.block_complete _).1

theorem spans (c : Fin 3) : (profile.app c).FitsSpans (profile.spans c) :=
  chainApp.block.fitsSpans_fields

def masks : Blinders (RoK.Batch.Row 3) where
  mask i _ := Reference.masks.mask i (0,0)
  small i _ := Reference.masks.small i (0,0)

def inputs (c : Fin 3) : CompressedPrefix.Statement :=
  ⟨(last c).val+1,z c,chainF^[(last c).val+1] (z c)⟩

theorem requested : profile.request (runs z) = inputs z := by
  funext c
  unfold Profile.request
  rw [state]
  rfl

def producer := profile.honest (runs z) spans (valid z) masks profile.encoding

theorem capacities :
    List.ofFn (CompressedPrefix.Statement.steps ∘ inputs z) = [1,2,64] ∧
    pick (List.ofFn (CompressedPrefix.Statement.steps ∘ inputs z)) = some (28,29) ∧
    pick (List.ofFn (fun _ : Fin 32 => 64)) = none := by
  have same : List.ofFn (CompressedPrefix.Statement.steps ∘ inputs z) = [1,2,64] := by
    simp only [List.ofFn_succ,List.ofFn_zero]
    rfl
  rw [same]
  exact ⟨rfl,by decide,by decide⟩

theorem sample :
    Meter (Profile.Query 3) ∅ (producer z) (2^55) 1 ∧
    (Profile.bytes (inputs z)).length = 216 ∧
    ∀ M O, let file := producer z (M,O)
           let H := (decode profile.encoding file.1).statement
           let W := readTables (producer z) (M,O) distinctTrials
           profile.Posted M O (Profile.bytes (inputs z)) file (inputs z) ∧
           W = profile.tables (runs z) ∧
           profile.Recovered profile.encoding (inputs z) M O file W ∧
           profile.RegisteredTables H W ∧
           pick (List.ofFn (stepsOf (profile.terminal H))) = some (28,29) := by
  have priced := (profile.assignment (runs z) spans (valid z)).metered masks profile.degree
    profile.encoding (Profile.row_bound profile.lanes.2)
  refine ⟨priced.pad (by decide) le_rfl,Profile.header_size _,?_⟩
  intro M O file H W
  have accepted := profile.accepts (runs z) spans (valid z) masks profile.encoding M O
  rw [requested] at accepted
  have got := profile.recovers (runs z) spans (valid z) masks profile.encoding M O
  have read := profile.recovery profile.encoding (producer z) (inputs z) M O distinctTrials
    accepted got.2
  refine ⟨(profile.posted_iff M O file (inputs z)).mpr accepted,got.1,read,read.2.2.2.1,?_⟩
  have eq : stepsOf (profile.terminal H) = CompressedPrefix.Statement.steps ∘ inputs z := by
    rw [read.1]
    rfl
  rw [eq]
  exact (capacities z).2.1

/-- Registered lengths 1, 2 and 64 share one batch, fit row (28,29) and open the
registered terminal tables. The 32 lanes of length 64 have no kind-15 row. -/
def AffineBatchSchedule : Prop :=
  ∀ x : Starts, Meter (Profile.Query 3) ∅ (producer x) (2^55) 1 ∧
    List.ofFn (CompressedPrefix.Statement.steps ∘ inputs x) = [1,2,64] ∧
    pick (List.ofFn (fun _ : Fin 32 => 64)) = none ∧
    ∀ M O, let file := producer x (M,O)
           let H := (decode profile.encoding file.1).statement
           let W := readTables (producer x) (M,O) distinctTrials
           profile.verifyFile M O (Packet.encode (inputs x) file) = some (inputs x) ∧
           (Packet.encode (inputs x) file).length = 70832617357528 ∧
           W = profile.tables (runs x) ∧
           profile.RegisteredTables H W ∧
           pick (List.ofFn (stepsOf (profile.terminal H))) = some (28,29)

theorem scheduled : AffineBatchSchedule := by
  intro x
  obtain ⟨price,_,ok⟩ := sample x
  refine ⟨price,(capacities x).1,(capacities x).2.2,fun M O => ?_⟩
  obtain ⟨accepted,same,_,opened,row⟩ := ok M O
  exact ⟨(profile.file_iff M O _ _).mpr ⟨_,rfl,accepted.2⟩,
    (Packet.size _ _).trans (by decide),same,opened,row⟩

end
end ProtogaLattice.Tests.AffineBatch.Mixed
