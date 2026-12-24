import ProtogaLattice.Implementation.Folding.Lane.KeyCodec

/-! # LaneKey canonical versions and protocol separation -/

namespace ProtogaLattice.Exec.LaneKey

open IVC.Lane.CompressedArgument

def fields (key : Key) : Bytes :=
  profile.encode (key.kappa,key.ncB,key.maxFolds) ++
    ((if key.opBound ≠ 128 then u64.encode key.opBound else []) ++
      payload.encode (key.ell1,key.ellz,key.summary,key.pp))

theorem body_iff (bounded : Bool) (bs : Bytes) (key : Key) :
    body bounded bs = some key ↔
      bs = fields key ∧ decide (key.opBound ≠ 128) = bounded ∧ key.Valid := by
  constructor
  · intro ok
    obtain ⟨⟨⟨k,b,l⟩,rest⟩,hp,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨op,tail⟩,ho,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,hv,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨⟨m,z,s,pp⟩,hs,ok⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨_,hk,ok⟩ := Option.bind_eq_some_iff.mp ok
    cases Option.some.inj ok
    simp only [guard,Option.ite_none_right_eq_some,pure,failure] at hv hk
    refine ⟨?_, hv.1, hk.1⟩
    rw [(profile.canonical ..).mp hp]
    change (if bounded then u64.read rest else some (128,rest)) = some (op,tail) at ho
    have eq := (payload.exact_iff ..).mp hs
    cases bounded
    · cases ho
      simp only [fields, ne_eq, not_true_eq_false, ite_false, List.nil_append, eq]
    · have h : op ≠ 128 := of_decide_eq_true hv.1
      rw [(u64.canonical ..).mp ho, eq]
      simp only [fields, ite_eq_left h]
  · rintro ⟨rfl,rfl,valid⟩
    rcases key with ⟨k,b,l,op,m,z,s,pp⟩
    by_cases h : op = 128
    · subst op
      simp only [body, readBound, fields, ne_eq, not_true_eq_false, decide_false, ite_false, List.nil_append,
        (profile.canonical ..).mpr rfl, Option.bind_eq_bind, Option.bind_some, Bool.false_eq_true,
        guard, ite_true, pure, (payload.exact_iff ..).mpr rfl, valid]
    · simp only [body, readBound, fields, ne_eq, h, not_false_eq_true, decide_true, ite_true, (profile.canonical ..).mpr rfl,
        Option.bind_eq_bind, Option.bind_some, (u64.canonical ..).mpr rfl, guard, pure,
        (payload.exact_iff ..).mpr rfl, valid]

theorem decode_encode (p : Protocol) (key : Key) (valid : key.Valid) :
    decode p (encode p key) = some key := by
  have hb := (body_iff (decide (key.opBound ≠ 128)) (fields key) key).mpr ⟨rfl,rfl,valid⟩
  have enc : encode p key = header p (decide (key.opBound ≠ 128)) ++ fields key := by
    simp only [encode, fields, decide_eq_true_eq]
  rw [enc]
  generalize decide (key.opBound ≠ 128) = b at *
  cases p <;> cases b <;> exact hb

theorem injective (p : Protocol) {a b : Key} (ha : a.Valid) (hb : b.Valid)
    (eq : encode p a = encode p b) : a = b := by
  apply Option.some.inj
  rw [← decode_encode p a ha, ← decode_encode p b hb, eq]

theorem cross_protocol {p q : Protocol} (h : p ≠ q) (key : Key) :
    decode p (encode q key) = none := by
  unfold encode
  generalize decide (key.opBound ≠ 128) = b
  cases p <;> cases q <;> cases b <;> first | exact (h rfl).elim | rfl

theorem canonical (p : Protocol) (bs : Bytes) (key : Key) :
    decode p bs = some key ↔ bs = encode p key ∧ key.Valid := by
  constructor
  · intro ok
    have issue (v : Bool) (tail : Bytes) (hv : body v tail = some key) :
        header p v ++ tail = encode p key ∧ key.Valid := by
      obtain ⟨rfl,rfl,h⟩ := (body_iff ..).mp hv
      exact ⟨by simp only [encode, fields, decide_eq_true_eq], h⟩
    unfold decode at ok
    split at ok
    · rename_i v tail
      split at ok
      · rename_i he
        subst v
        exact issue false tail ok
      split at ok
      · rename_i he
        subst v
        exact issue true tail ok
      contradiction
    contradiction
  · rintro ⟨rfl,h⟩
    exact decode_encode p key h

theorem disjoint {p q : Protocol} (h : p ≠ q) (bs : Bytes) {key : Key}
    (ok : decode p bs = some key) : decode q bs = none := by
  rw [((canonical ..).mp ok).1, cross_protocol (Ne.symm h)]

end ProtogaLattice.Exec.LaneKey
