import tests.Whiteout.LinearResponse
import ProtogaLattice.Implementation.Compression.Akita.Transcript.CommitmentDigest
import ProtogaLattice.Implementation.Compression.Akita.Root.Sponge

/-! # Two singleton completion commitments at the shared fused point -/

namespace Whiteout.BindingPCS
open ProtogaLattice.Exec ProtogaLattice.Exec.IVC.Lane CompressedArgument
open ProtogaLattice.Compression.Lib ProtogaLattice.Math Whiteout.Native Whiteout.FiatShamir
attribute [local instance] Circuit.fact_nonSquare_v1 baseModule
local notation "Q" => ProtogaLattice.Params.v1Modulus
noncomputable section

run_cmd do
  let ns := Lean.mkPrivateNameCore `tests.Whiteout.Authentication `Whiteout.Auth
  Lean.Elab.Command.modifyScope fun s => { s with openDecls := .simple ns [] :: s.openDecls }

open LaneAccCodec

-- akita-types/src/proof/commitment.rs::write_group and adapter/src/support/completion.rs::new.
private def profile (i : Fin 2) : Bytes :=
  let (blocks, basis, digits, innerDim, width, bound, outerWidth) :=
    if i = 0 then ([2048,64,32,4],10,2,1024,128,32505732,1408)
    else ([4096,512,8,1],3,1,512,512,63364,704)
  [4] ++ ([21,1] ++ blocks).flatMap (wordBytes 8) ++ wordBytes 4 basis ++ wordBytes 8 digits ++
    [2,2,1] ++ policyDigest ++ wordBytes 4 innerDim ++ wordBytes 8 1 ++ wordBytes 8 width ++
    wordBytes 16 bound ++ wordBytes 4 3 ++ wordBytes 8 22 ++ [2,2,2] ++ policyDigest ++
    wordBytes 4 128 ++ wordBytes 8 1 ++ wordBytes 8 outerWidth ++ wordBytes 16 7

private def rootBytes (i : Fin 2) (t : Native.Payload) :=
  profile i ++ (word.vector 32).encode (canonicalWords t)

private def rootDigest (root : Opening.Octets 471) : Opening.Octets 32 :=
  ⟨AkitaCommitmentDigest.digest root.val, AkitaCommitmentDigest.digest_length _⟩

private def decodeRoot (i : Fin 2) (root : Opening.Octets 471) : Option Native.Payload := do
  guard (root.val.take (profile i).length = profile i)
  let w ← (word.vector 32).decode (root.val.drop (profile i).length)
  return fun j => (w j).val

private def session (tag : Chunk 2) : Opening.Octets 32 :=
  ⟨(element.vector 2).encode tag,(element.vector 2).size tag⟩

private abbrev Table := Fin (2^21) → B

private structure Sources where
  response : Table
  auxiliary : Table

private def Sources.flat (x : Sources) : Fin 2 → Table := ![x.response,x.auxiliary]

private def entry (t : Table) (j : ℕ) : B := if h : j < 2^21 then t ⟨j,h⟩ else 0

private def Sources.digits (x : Sources) (j : ℕ) := (entry x.response j).valMinAbs

private def Sources.aux (x : Sources) (j : ℕ) := algebraMap B E (entry x.auxiliary j)

-- akita-cpu-backend/src/sources/signed_blocks/owned.rs::SignedBlockPoly.
private def signed {n : ℕ} (t : Fin n → ℤ) (j : ℕ) := if h : j < n then t ⟨j,h⟩ else 0

private def signedTable {n : ℕ} (t : Fin n → ℤ) : Table := fun i => (signed t i.val : B)

private def signedSources (z : Fin 1410304 → ℤ) (a : Fin 1666944 → ℤ) : Sources :=
  ⟨signedTable z,signedTable a⟩

private theorem entry_signed {n : ℕ} (hn : n ≤ 2^21) (t : Fin n → ℤ) (j : ℕ) :
    entry (signedTable t) j = (signed t j : B) := by
  unfold entry
  split
  · rfl
  · rw [signed,dite_eq_right (by omega),Int.cast_zero]

private theorem centered_signed (v : ℤ) (small : v.natAbs ≤ 2^31) :
    (v : B).valMinAbs = v := by
  have bound : v.natAbs ≤ Q / 2 := le_trans small (by decide)
  have centeredNat := ZMod.valMinAbs_natCast_of_le_half bound
  rcases le_total 0 v with pos | neg
  · have eq : v = (v.natAbs : ℤ) := by rw [Int.natCast_natAbs,abs_of_nonneg pos]
    rw [eq,Int.cast_natCast]
    exact centeredNat
  · have eq : v = -(v.natAbs : ℤ) := by rw [Int.natCast_natAbs,abs_of_nonpos neg,neg_neg]
    rw [eq,Int.cast_neg,Int.cast_natCast,ZMod.valMinAbs_neg_of_ne_half,centeredNat]
    unfold ProtogaLattice.Params.v1Modulus
    omega

private theorem signed_columns (z : Fin 1410304 → ℤ) (a : Fin 1666944 → ℤ)
    (width : ∀ i, (z i).natAbs ≤ 2^31) :
    (signedSources z a).digits = signed z ∧
    (signedSources z a).aux = fun j => ((signed a j : ℤ) : E) := by
  constructor
  · funext j
    change (entry (signedTable z) j).valMinAbs = _
    rw [entry_signed (by decide)]
    apply centered_signed
    unfold signed
    split
    · exact width _
    · decide
  · funext j
    change algebraMap B E (entry (signedTable a) j) = _
    rw [entry_signed (by decide),map_intCast]

-- akita-params/src/layout/opening_layout.rs::root_group_order puts the final group first.
private def reverseGroups (i : Fin 2) : Fin 2 := ![1,0] i

private structure Query where
  payloads : Fin 2 → Native.Payload
  points : Fin 2 → Chunk 21
  claims : Chunk 2
  seed : Opening.Octets 32
  proof : Blob

private def Query.rows (q : Query) (i : Fin 2) := q.payloads (reverseGroups i)

private def Query.digest (q : Query) (i : Fin 2) :=
  AkitaCommitmentDigest.digest (rootBytes i (q.rows i))

private def prepare (p : Opening.Payload) (point : Chunk 21) (tag : Chunk 2) : Option Query := do
  let z ← decodeRoot 0 p.completion.zRoot
  let a ← decodeRoot 1 p.completion.auxRoot
  return ⟨![a,z],![point,point],p.completion.fused.terminal,session tag,p.completion.opening⟩

-- akita-verifier/src/fold/root.rs::verify_root and stages/opening_claims/mod.rs::finalize_claims.
private def Query.publicBytes (q : Query) : Bytes :=
  q.digest 0 ++ q.digest 1 ++ (element.vector 21).encode (q.points 0) ++
    (element.vector 21).encode (q.points 1) ++ (element.vector 2).encode q.claims

-- akita-config/src/transcript_binding.rs::transcript_instance_descriptor for CompletionFp64Aux2.
private def pcsSeed : Bytes := [1] ++ wordBytes 8 0xDEADBEEFCAFEBABE ++ List.replicate 24 0

private def pcsDescriptor : Bytes :=
  let words := fun xs : List ℕ => xs.flatMap (wordBytes 8)
  let digest := fun d : BitVec 256 => (wordBytes 32 d.toNat).reverse
  let row := digest 0x5eb0d7999e0c104ec8ad0157ff30dc2f660cfade1c3d80904872b5285e10ca35
  let schedule := digest 0xc65d49f8838252be6c7369abbfd8b451df343a8db24a3ff5b6d9d4f16f61f030
  let plan := digest 0x5a5440ebc254c62af958b2ea3370bb5ba207e1f1360efbcafc70ac8c2951038a
  words [6] ++ (wordBytes 32 Q).reverse ++ words [1,2,3,2,1,64,1,4] ++
    AkitaCommitmentDigest.sha3_256 pcsSeed ++ words [0] ++ row ++ schedule ++ plan ++
    words [2,2,21,21,2,1,1,0] ++ AkitaCommitmentDigest.sha3_256 (words [2,21,1,21,1])

private structure PCS where
  verify : Bytes → Query → Bool
  commit : Fin 2 → Table → Option Native.Payload
  extract : Bytes → Query → Option (Fin 2 → Table)

-- akita-types/src/opening_claims.rs::row_coefficients and jolt-transcript/src/challenge.rs::pooled.
private def weights (descriptor : Bytes) (q : Query) : Option (Chunk 2) := do
  let (payload,suffix) ← (fixed (word.vector 32)).read q.proof.2.val
  let (nonce,_) ← AkitaRootSponge.readNonce suffix
  let state ← AkitaRootSponge.squeezeState (AkitaRootSponge.preamble q.seed.val descriptor ++
    q.publicBytes ++ (word.vector 32).encode payload ++ wordBytes 8 nonce.val)
  let bytes := Keccak.rateBytes 56 state
  guard (wordValue (bytes.take 8) % 4 = 0)
  Transcript.sample 2 ((List.range 6).map fun i => (bytes.drop (8*(i+1))).take 8)

private def pcsCheck (k : PCS) (p : Opening.Payload) (point : Chunk 21) (tag : Chunk 2) : Bool :=
  match prepare p point tag with
  | none => false
  | some q => (weights pcsDescriptor q).isSome && k.verify pcsDescriptor q

private def roots (p : Opening.Payload) : Fin 2 → Opening.Octets 471 :=
  ![p.completion.zRoot,p.completion.auxRoot]

private def Bound (k : PCS) (p : Opening.Payload) (x : Sources) : Prop :=
  ∀ i, ∃ rows, k.commit i (x.flat i) = some rows ∧ rootBytes i rows = (roots p i).val

private def lagrange (pt : Chunk 21) (t : Table) : E :=
  ∑ j, eqAt (List.ofFn pt) j.val * algebraMap B E (t j)

private def batch (gamma v : Chunk 2) : E :=
  ((List.ofFn gamma).zip (List.ofFn v)).foldl (fun a z => a + z.1 * z.2) 0

private def error (q : Query) (x : Sources) (i : Fin 2) :=
  lagrange (q.points i) (x.flat i) - q.claims i

private def Break (k : PCS) (q : Query) (gamma : Chunk 2) :=
  ¬∃ y, k.extract pcsDescriptor q = some y ∧ (∀ i, k.commit i (y i) = some (q.rows i)) ∧
    batch gamma (fun i => lagrange (q.points i) (y i)) = batch gamma q.claims

private def Collision (k : PCS) (q : Query) (x : Sources) :=
  ∃ y, k.extract pcsDescriptor q = some y ∧ ∃ i, x.flat i ≠ y i ∧
    k.commit i (x.flat i) = k.commit i (y i)

private def Secure (k : PCS) (p : Opening.Payload) (point : Chunk 21) (tag : Chunk 2)
    (x : Sources) : Prop :=
  ∀ q, prepare p point tag = some q → ∀ gamma, weights pcsDescriptor q = some gamma →
    k.verify pcsDescriptor q = true → ¬Break k q gamma ∧ ¬Collision k q x ∧
      ¬Completion.LinearMiss 0 (error q x) gamma

private theorem decodeRoot_iff (i : Fin 2) (root : Opening.Octets 471) (t : Native.Payload) :
    decodeRoot i root = some t ↔ rootBytes i t = root.val := by
  constructor
  · intro h
    obtain ⟨_,header,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨w,words,h⟩ := Option.bind_eq_some_iff.mp h
    cases Option.some.inj h
    have id : canonicalWords (fun j => (w j).val) = w := by
      funext j
      apply Fin.ext
      exact (ZMod.val_natCast _ _).trans (Nat.mod_eq_of_lt (w j).isLt)
    simp only [guard,Option.ite_none_right_eq_some,pure,failure] at header
    rw [rootBytes,id,((word.vector 32).canonical ..).mp words]
    exact (congrArg (· ++ root.val.drop (profile i).length) header.1.symm).trans
      (List.take_append_drop ..)
  · intro h
    have id : (fun j => ((canonicalWords t j).val : B)) = t := by
      funext j
      exact ZMod.natCast_zmod_val (t j)
    simp only [decodeRoot,← h,rootBytes,List.take_left,List.drop_left,guard,ite_true,pure,
      Option.bind_eq_bind,Option.bind_some,((word.vector 32).canonical _ _).mpr rfl,id]

private theorem session_injective : Function.Injective session := by
  intro a b h
  have eq := congrArg Subtype.val h
  have left := ((element.vector 2).canonical _ a).mpr eq
  have right := ((element.vector 2).canonical _ b).mpr rfl
  exact Option.some.inj (left.symm.trans right)

private structure Prepared (p : Opening.Payload) (point : Chunk 21) (tag : Chunk 2)
    (q : Query) : Prop where
  root : ∀ i, rootBytes i (q.rows i) = (roots p i).val
  same : ∀ i, q.points i = point
  values : q.claims = p.completion.fused.terminal
  seed : q.seed = session tag
  proof : q.proof = p.completion.opening

variable {k : PCS} {p : Opening.Payload} {point : Chunk 21} {tag : Chunk 2}
  {q : Query} {x : Sources} {gamma : Chunk 2}

private theorem prepared (h : prepare p point tag = some q) : Prepared p point tag q := by
  unfold prepare at h
  obtain ⟨z,hz,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨a,ha,h⟩ := Option.bind_eq_some_iff.mp h
  cases Option.some.inj h
  refine ⟨?_,?_,rfl,rfl,rfl⟩
  · intro i
    fin_cases i
    · exact (decodeRoot_iff ..).mp hz
    · exact (decodeRoot_iff ..).mp ha
  · intro i
    fin_cases i <;> rfl

private theorem Prepared.digest (h : Prepared p point tag q) (i : Fin 2) :
    q.digest i = (rootDigest (roots p i)).val :=
  congrArg AkitaCommitmentDigest.digest (h.root i)

private theorem Prepared.transcript (h : Prepared p point tag q) :
    q.publicBytes = (rootDigest p.completion.zRoot).val ++
      (rootDigest p.completion.auxRoot).val ++ (element.vector 21).encode point ++
      (element.vector 21).encode point ++ (element.vector 2).encode p.completion.fused.terminal := by
  rw [Query.publicBytes,h.digest,h.digest,h.same,h.same,h.values]
  rfl

private theorem Prepared.committed (h : Prepared p point tag q) (bound : Bound k p x)
    (i : Fin 2) : k.commit i (x.flat i) = some (q.rows i) := by
  obtain ⟨rows,committed,encoded⟩ := bound i
  rw [committed]
  exact ((decodeRoot_iff ..).mpr encoded).symm.trans ((decodeRoot_iff ..).mpr (h.root i))

private theorem Prepared.unique {point' : Chunk 21} {tag' : Chunk 2}
    (h : Prepared p point tag q) (g : Prepared p point' tag' q) :
    point = point' ∧ tag = tag' :=
  ⟨(h.same 0).symm.trans (g.same 0),session_injective (h.seed.symm.trans g.seed)⟩

private theorem checked_iff :
    pcsCheck k p point tag = true ↔
      ∃ q, prepare p point tag = some q ∧ ∃ gamma, weights pcsDescriptor q = some gamma ∧
        k.verify pcsDescriptor q = true := by
  unfold pcsCheck
  cases h : prepare p point tag with
  | none => simp
  | some q =>
    cases g : weights pcsDescriptor q <;> simp [g]

private theorem lagrange_eq (pt : Chunk 21) (t : Table) :
    lagrange pt t = mle (List.ofFn pt) (fun j => algebraMap B E (entry t j)) := by
  rw [lagrange,Finset.sum_fin_eq_sum_range,mle_eq_cubeSum,List.length_ofFn,cubeSum_eq_sum_range]
  apply Finset.sum_congr rfl
  intro j hj
  rw [dite_eq_left (Finset.mem_range.mp hj),entry,dite_eq_left (Finset.mem_range.mp hj)]

private theorem centered (x : Sources) (j : ℕ) :
    ((x.digits j : ℤ) : E) = algebraMap B E (entry x.response j) := by
  rw [Sources.digits,← map_intCast (algebraMap B E),ZMod.coe_valMinAbs]

private theorem batch_eq (gamma v : Chunk 2) :
    batch gamma v = gamma 0 * v 0 + gamma 1 * v 1 := by
  simp [batch,List.ofFn_succ]

private theorem extracted (h : Prepared p point tag q) (bound : Bound k p x)
    (sound : ¬Break k q gamma) (binding : ¬Collision k q x) :
    k.extract pcsDescriptor q = some x.flat ∧
      batch gamma (fun i => lagrange (q.points i) (x.flat i)) = batch gamma q.claims := by
  obtain ⟨y,opened,committed,total⟩ := not_not.mp sound
  have same : y = x.flat := by
    funext i
    by_contra different
    exact binding ⟨y,opened,i,Ne.symm different,(h.committed bound i).trans (committed i).symm⟩
  subst y
  exact ⟨opened,total⟩

private theorem source_unique {y : Sources} (checked : pcsCheck k p point tag = true)
    (a : Bound k p x) (b : Bound k p y) (sx : Secure k p point tag x)
    (sy : Secure k p point tag y) : x = y := by
  obtain ⟨q,prep,gamma,draw,ok⟩ := checked_iff.mp checked
  obtain ⟨sound,bindX,_⟩ := sx q prep gamma draw ok
  obtain ⟨_,bindY,_⟩ := sy q prep gamma draw ok
  have both := Option.some.inj ((extracted (prepared prep) a sound bindX).1.symm.trans
    (extracted (prepared prep) b sound bindY).1)
  have z : x.response = y.response := congrFun both 0
  have a : x.auxiliary = y.auxiliary := congrFun both 1
  exact congrArg₂ Sources.mk z a

private theorem split_claims (h : Prepared p point tag q) (bound : Bound k p x)
    (sound : ¬Break k q gamma) (binding : ¬Collision k q x)
    (safe : ¬Completion.LinearMiss 0 (error q x) gamma) :
    ∀ i, lagrange point (x.flat i) = p.completion.fused.terminal i := by
  have total := (extracted h bound sound binding).2
  rw [batch_eq,batch_eq] at total
  have cancel : 0 + ∑ i, gamma i * error q x i = 0 := by
    rw [zero_add,Fin.sum_univ_two]
    unfold error
    linear_combination total
  intro i
  have he := (Completion.separate safe cancel).2 i
  rw [error,h.same,h.values] at he
  exact sub_eq_zero.mp he

private theorem pcs_fields (checked : pcsCheck k p point tag = true) (bound : Bound k p x)
    (safe : Secure k p point tag x) :
    mle (List.ofFn point) (fun j => ((x.digits j : ℤ) : E)) = p.completion.fused.terminal 0 ∧
    mle (List.ofFn point) x.aux = p.completion.fused.terminal 1 := by
  obtain ⟨q,prep,gamma,draw,ok⟩ := checked_iff.mp checked
  obtain ⟨sound,binding,miss⟩ := safe q prep gamma draw ok
  have fields := split_claims (prepared prep) bound sound binding miss
  constructor
  · simp only [centered]
    exact (lagrange_eq point x.response).symm.trans (fields 0)
  · exact (lagrange_eq point x.auxiliary).symm.trans (fields 1)

private theorem altered_terminal {t : Opening.Payload} {tag' : Chunk 2}
    (checked : pcsCheck k p point tag = true) (bound : Bound k p x)
    (safe : Secure k p point tag x) (other : Bound k t x)
    (tested : Secure k t point tag' x)
    (changed : t.completion.fused.terminal ≠ p.completion.fused.terminal) :
    pcsCheck k t point tag' = false := by
  by_contra! accepted
  obtain ⟨z,a⟩ := pcs_fields checked bound safe
  obtain ⟨z',a'⟩ := pcs_fields (Bool.eq_true_of_not_eq_false accepted) other tested
  apply changed
  funext i
  fin_cases i
  · exact z'.symm.trans z
  · exact a'.symm.trans a

private def Reliable (k : PCS) (p : Opening.Payload) (point : Chunk 21) (tag : Chunk 2) : Prop :=
  ∀ q, prepare p point tag = some q → ∀ gamma, weights pcsDescriptor q = some gamma →
    k.verify pcsDescriptor q = true → ¬Break k q gamma ∧
      ∀ x : Sources, k.extract pcsDescriptor q = some x.flat → ¬Completion.LinearMiss 0 (error q x) gamma

private theorem sources_exist (checked : pcsCheck k p point tag = true)
    (reliable : Reliable k p point tag) :
    ∃ x, Bound k p x ∧ Secure k p point tag x := by
  obtain ⟨q,hq,gamma,hg,hv⟩ := checked_iff.mp checked
  obtain ⟨sound,miss⟩ := reliable q hq gamma hg hv
  obtain ⟨y,hy,committed,_⟩ := not_not.mp sound
  let a : Sources := ⟨y 0,y 1⟩
  have eq : y = a.flat := by funext i; fin_cases i <;> rfl
  rw [eq] at hy committed
  refine ⟨a,fun i => ⟨_,committed i,(prepared hq).root i⟩,?_⟩
  intro u hu g hco _
  have same := Option.some.inj (hu.symm.trans hq)
  subst u
  have same := Option.some.inj (hco.symm.trans hg)
  subst g
  refine ⟨sound,?_,miss a hy⟩
  rintro ⟨z,hz,i,ne,_⟩
  exact ne (congrFun (Option.some.inj (hy.symm.trans hz)) i)

end
end Whiteout.BindingPCS
