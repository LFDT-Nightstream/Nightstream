import ProtogaLattice.Proofs.Security.Oracle.FilteredPool
import ProtogaLattice.Implementation.Compression.Akita.Pool.Shared.Reader
import ProtogaLattice.Proofs.Compression.Akita.Pool.Bytes
import ProtogaLattice.Implementation.Compression.Akita.Pool.Candidate

/-!
# Exact conditioning for a shared Akita group message

Akita Lemma 10.2 (ePrint 2026/1983) samples one stream per coordinate. In d50f700
`fold/challenges.rs` and `sampler/stream.rs::first_accepted`, a group squeezes one message.
Conditioning sends uniform successful messages to uniform messages with the prescribed
challenge tuple and preserves the unused padding. A transcript oracle must separately supply the message law.
-/

namespace ProtogaLattice.Exec.IVC.Lane.AkitaSharedPool

open AkitaRecursiveGroups AkitaSharedPoolReader

abbrev Code (s : Shell) := Fin (2^s.width)
abbrev Message (g : Group) (n : ℕ) := Vector UInt8 (g.messageBytes n)
abbrev Padding (g : Group) (n : ℕ) := Fin (2^(8*g.messageBytes n - g.shell.width*n))

def decode (s : Shell) (c : Code s) : Option Support := (AkitaSharedPoolReader.accepted s c.val).map Subtype.val

theorem decode_iff (s : Shell) (c : Code s) (v : Support) :
    decode s c = some v ↔ candidate s c.val = some v ∧ s.keeps v = true := by
  unfold decode AkitaSharedPoolReader.accepted
  constructor
  · intro h
    split at h
    next x c' hx =>
      split at h
      next kept => cases h; exact ⟨c'.property,kept⟩
      next => contradiction
    next => contradiction
  · rintro ⟨h,retained⟩
    rw [Option.attach_eq_some _ ⟨v,h⟩]
    simp [retained]


theorem decode_unique (s : Shell) (a b : Code s) (v : Support)
    (ha : decode s a = some v) (hb : decode s b = some v) : a=b :=
  Fin.ext (AkitaPooledCandidate.same_code s ((decode_iff ..).mp ha).1 ((decode_iff ..).mp hb).1)

theorem capacity (g : Group) (n : ℕ) : g.shell.width*n ≤ 8*g.messageBytes n := by
  unfold Group.messageBytes
  omega

def asVector {α : Type*} {n : ℕ} : (Fin n → α) ≃ Vector α n where
  toFun := Vector.ofFn
  invFun xs := xs.get
  left_inv _ := by funext i; simp [Vector.get]; rfl
  right_inv _ := by ext i hi; simp [Vector.get]

def split (g : Group) (n : ℕ) : Message g n ≃ Padding g n × Vector (Code g.shell) n :=
  (AkitaPooledBytes.split _ _ _ (capacity g n)).trans (Equiv.prodCongr (Equiv.refl _) asVector)

theorem code_at (g : Group) (n : ℕ) (msg : Message g n) (i : Fin n) :
    (((split g n msg).2.get i).val) = codeAt g.shell.width msg.toArray i.val := by
  rw [← AkitaPooledBytes.split_code _ _ _ (capacity g n) msg i]
  simp [split,asVector,Vector.get]; rfl

theorem decoded_message (g : Group) (n : ℕ) (msg : Message g n) (out : Vector Support g.count) :
    g.decodePool n msg.toList = some out ↔ out.toList <+: (split g n msg).2.toList.filterMap (decode g.shell) := by
  let scanned := (List.range n).filterMap (fun i => AkitaSharedPoolReader.accepted g.shell (codeAt g.shell.width msg.toArray i))
  have words : (split g n msg).2.toList.map Fin.val = (List.range n).map (codeAt g.shell.width msg.toArray) := by
    apply List.ext_getElem
    · simp
    · intro i l r
      have fit : i<n := by simpa using r
      simpa [Vector.get] using code_at g n msg ⟨i,fit⟩
  have outputs : (split g n msg).2.toList.filterMap (decode g.shell) = scanned.map Subtype.val := by
    dsimp only [scanned]
    rw [List.map_filterMap]
    have same := congrArg (List.filterMap (fun c => (AkitaSharedPoolReader.accepted g.shell c).map Subtype.val)) words
    simp only [List.filterMap_map,Function.comp_def] at same
    exact same
  rw [outputs]
  unfold Group.decodePool
  rw [reader g n msg.toList (by simp)]
  simp only [Vector.toArray_toList]
  simp only [← show scanned = (List.range n).filterMap (fun i => AkitaSharedPoolReader.accepted g.shell (codeAt g.shell.width msg.toArray i)) from rfl]
  by_cases h : g.count ≤ scanned.length
  · rw [dite_eq_left h,Option.map_some,Option.some.injEq,← Vector.toList_inj,List.prefix_iff_eq_take]
    simp [List.map_take]; tauto
  · rw [dite_eq_right h,Option.map_none]
    constructor
    · intro bad; contradiction
    · intro p
      exact False.elim (h (by simpa using p.length_le))

abbrev Fiber (g : Group) (n : ℕ) (out : Vector Support g.count) :=
  {m : Message g n // g.decodePool n m.toList = some out}

abbrev Symbol (s : Shell) := {c : Code s // (decode s c).isSome}

def value {s : Shell} (x : Symbol s) : Support := (decode s x.val).get x.property

theorem encoded {s : Shell} {k : ℕ} (t : Vector (Symbol s) k) :
    List.Forall₂ (fun a b => decode s a = some b) (t.map Subtype.val).toList (t.map value).toList := by
  apply List.forall₂_of_length_eq_of_get (by simp)
  intro i hi hj
  simp [List.get_eq_getElem,value]

def valid (s : Shell) (x : Code s) := (decode s x).isSome

theorem kept {s : Shell} {k : ℕ} (t : Vector (Symbol s) k) :
    ∀ x ∈ (t.map Subtype.val).toList, valid s x = true := by
  intro x mem
  simp only [Vector.toList_map,List.mem_map] at mem
  obtain ⟨z,_,rfl⟩ := mem
  exact z.property

theorem message_prefix (g : Group) (n : ℕ) (msg : Message g n) (t : Vector (Symbol g.shell) g.count) :
    g.decodePool n msg.toList = some (t.map value) ↔
      (t.map Subtype.val).toList <+: (split g n msg).2.toList.filter (valid g.shell) :=
  (decoded_message g n msg _).trans (RoK.FilteredPool.decoded_prefix _ (decode_unique g.shell) _ _ (encoded t) _).symm

abbrev CodeFiber (g : Group) (n : ℕ) (t : Vector (Symbol g.shell) g.count) :=
  RoK.FilteredPool.Pool n (valid g.shell) (t.map Subtype.val).toList

def fiberEquiv (g : Group) (n : ℕ) (t : Vector (Symbol g.shell) g.count) :
    Fiber g n (t.map value) ≃ Padding g n × CodeFiber g n t where
  toFun msg := ⟨(split g n msg.val).1,⟨(split g n msg.val).2,(message_prefix g n _ t).mp msg.property⟩⟩
  invFun p := ⟨(split g n).symm (p.1,p.2.words), (message_prefix g n _ t).mpr (by simpa using p.2.prefix_read)⟩
  left_inv msg := Subtype.ext (by simp)
  right_inv p := by
    apply Prod.ext
    · simp
    · apply RoK.FilteredPool.Pool.ext
      simp

def reprogram (g : Group) (n : ℕ) (a b : Vector (Symbol g.shell) g.count) :
    Fiber g n (a.map value) ≃ Fiber g n (b.map value) :=
  (fiberEquiv g n a).trans <| (Equiv.prodCongr (Equiv.refl _) (RoK.FilteredPool.between _ (kept a) (kept b) (by simp))).trans
    (fiberEquiv g n b).symm

theorem equal_fibers (g : Group) (n : ℕ) (a b : Vector (Symbol g.shell) g.count) :
    Nat.card (Fiber g n (a.map value)) = Nat.card (Fiber g n (b.map value)) :=
  Nat.card_congr (reprogram g n a b)

abbrev Success (g : Group) (n : ℕ) := {m : Message g n // (g.decodePool n m.toList).isSome}

def acceptedCodes (s : Shell) (xs : List (Code s)) : List (Symbol s) :=
  (xs.filter (valid s)).attachWith (fun x => (decode s x).isSome) (fun _ mem => (List.mem_filter.mp mem).2)

theorem acceptedCodes_val (s : Shell) (xs : List (Code s)) :
    (acceptedCodes s xs).map Subtype.val = xs.filter (valid s) := List.attachWith_map_subtype_val _

def symbols (g : Group) (n : ℕ) (msg : Success g n) : Vector (Symbol g.shell) g.count :=
  let xs := (split g n msg.val).2.toList
  let codes := acceptedCodes g.shell xs
  have room : g.count ≤ codes.length := by
    have read := (decoded_message g n msg.val _).mp (Option.eq_some_of_isSome msg.property)
    have size : codes.length = (xs.filter (valid g.shell)).length := by
      simpa only [List.length_map] using congrArg List.length (acceptedCodes_val g.shell xs)
    rw [size]
    change g.count ≤ (xs.filter (fun c => (decode g.shell c).isSome)).length
    simpa only [xs,Vector.length_toList,List.length_filterMap_eq_countP,List.countP_eq_length_filter] using read.length_le
  ⟨(codes.take g.count).toArray,by simp [Nat.min_eq_left room]⟩

theorem original (g : Group) (n : ℕ) (msg : Success g n) :
    g.decodePool n msg.val.toList = some ((symbols g n msg).map value) := by
  apply (message_prefix g n msg.val _).mpr
  simp only [symbols,Vector.toList_map,Vector.toList_mk, List.map_take,acceptedCodes_val]
  apply List.take_prefix

theorem value_injective {s : Shell} : Function.Injective (value (s := s)) := by
  intro a b eqn
  apply Subtype.ext
  exact decode_unique s a.val b.val (value a) (Option.eq_some_of_isSome a.property)
    ((Option.eq_some_of_isSome b.property).trans (congrArg some eqn.symm))

theorem menu_injective {s : Shell} {k : ℕ} : Function.Injective (Vector.map (n := k) (value (s := s))) := by
  intro a b h
  apply Vector.toList_inj.mp
  exact List.map_injective_iff.mpr value_injective (by simpa only [Vector.toList_map] using congrArg Vector.toList h)

theorem symbols_eq (g : Group) (n : ℕ) (msg : Success g n) (t : Vector (Symbol g.shell) g.count) :
    symbols g n msg = t ↔ g.decodePool n msg.val.toList = some (t.map value) := by
  rw [original,Option.some.injEq]
  exact menu_injective.eq_iff.symm

def successEquiv (g : Group) (n : ℕ) (t : Vector (Symbol g.shell) g.count) :
    Success g n ≃ Vector (Symbol g.shell) g.count × Fiber g n (t.map value) where
  toFun m := ⟨symbols g n m,reprogram g n (symbols g n m) t ⟨m.val,original g n m⟩⟩
  invFun p := let r := (reprogram g n p.1 t).symm p.2
              ⟨r.val,Option.isSome_of_eq_some r.property⟩
  left_inv m := Subtype.ext (by simp)
  right_inv p := by
    rcases p with ⟨a,y⟩
    let z := (reprogram g n a t).symm y
    let m : Success g n := ⟨z.val,Option.isSome_of_eq_some z.property⟩
    have ha := (symbols_eq g n m a).mpr z.property
    apply Prod.ext ha
    change reprogram g n (symbols g n m) t ⟨m.val,original g n m⟩ = y
    have transport (b c : Vector (Symbol g.shell) g.count) (eqn : b=c)
        (x : Fiber g n (b.map value)) (y : Fiber g n (c.map value)) (same : x.val=y.val) :
        reprogram g n b t x = reprogram g n c t y := by
      subst c
      exact congrArg (reprogram g n b t) (Subtype.ext same)
    exact (transport _ a ha _ z rfl).trans ((reprogram g n a t).apply_symm_apply y)

theorem fiber_pos (g : Group) (n : ℕ) (room : g.count ≤ n) (t : Vector (Symbol g.shell) g.count) :
    0 < Nat.card (Fiber g n (t.map value)) := by
  let _ : Finite (Message g n) := Finite.of_injective _ (AkitaPooledBytes.wordEquiv (g.messageBytes n)).injective
  have instancePool : Nonempty (CodeFiber g n t) := by
    let words := (t.map Subtype.val).toList ++ List.replicate (n-g.count) 0
    have len : words.length = n := by simp [words,room]
    refine ⟨⟨⟨words.toArray,by simpa using len⟩,?_⟩⟩
    have all := List.filter_eq_self.mpr (kept t)
    simp only [Vector.toList_mk,words,List.filter_append,all]
    exact List.prefix_append ..
  exact Nat.card_pos_iff.mpr ⟨⟨(fiberEquiv g n t).symm (0,instancePool.some)⟩,inferInstance⟩

theorem finite_law (g : Group) (n : ℕ) (room : g.count ≤ n) (a b : Vector (Symbol g.shell) g.count) :
    0 < Nat.card (Fiber g n (a.map value)) ∧
      Nat.card (Fiber g n (a.map value)) = Nat.card (Fiber g n (b.map value)) :=
  ⟨fiber_pos g n room a,equal_fibers g n a b⟩

def condition (g : Group) (n : ℕ) (t : Vector (Symbol g.shell) g.count) (msg : Success g n) :
    Fiber g n (t.map value) := (successEquiv g n t msg).2

theorem condition_count (g : Group) (n : ℕ) (t : Vector (Symbol g.shell) g.count)
    (event : Fiber g n (t.map value) → Prop) :
    Nat.card {m : Success g n // event (condition g n t m)} =
      Nat.card (Vector (Symbol g.shell) g.count) * Nat.card {m : Fiber g n (t.map value) // event m} := by
  let e := successEquiv g n t
  let equiv : {m : Success g n // event (condition g n t m)} ≃
      Vector (Symbol g.shell) g.count × {m : Fiber g n (t.map value) // event m} := {
    toFun := fun m => ⟨(e m.val).1,⟨(e m.val).2,m.property⟩⟩
    invFun := fun p => ⟨e.symm (p.1,p.2.val),by change event (e (e.symm _)).2; simpa using p.2.property⟩
    left_inv := fun m => Subtype.ext (by simp)
    right_inv := fun p => Prod.ext (by simp) (Subtype.ext (by simp))
  }
  exact (Nat.card_congr equiv).trans (Nat.card_prod _ _)

theorem pool_law (g : Group) (n : ℕ) (room : g.count ≤ n) (t : Vector (Symbol g.shell) g.count)
    (event : Fiber g n (t.map value) → Prop) :
    0 < Nat.card (Fiber g n (t.map value)) ∧
      Nat.card (Success g n) = Nat.card (Vector (Symbol g.shell) g.count) * Nat.card (Fiber g n (t.map value)) ∧
      Nat.card {m : Success g n // event (condition g n t m)} =
        Nat.card (Vector (Symbol g.shell) g.count) * Nat.card {m : Fiber g n (t.map value) // event m} :=
  ⟨fiber_pos g n room t,(Nat.card_congr (successEquiv g n t)).trans (Nat.card_prod _ _),condition_count g n t event⟩

end ProtogaLattice.Exec.IVC.Lane.AkitaSharedPool
