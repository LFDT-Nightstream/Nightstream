import ProtogaLattice.Implementation.Circuits.Gadgets.SpongeGen
import ProtogaLattice.Proofs.Transcript.Code.Extract

/-!
# An authentication path of a sponge tree as a formal circuit

Decision record: `paper/decisions/DR-041-refresh-certificate.md`. The compiled accumulation
verifier (`Spec.Accumulation.Hash.Compiled`, `AcceptsOn`) checks every opened row of a sponge tree
against its root with `SpongeTree.VerifiesOn` (`Spec.Transcript.HashTree.Tree`). This module is
that check on forms, for any arity, leaf width and digest length, the path's length being the
tree's height.

* `capForms`: a capacity of the tree as constant forms.
* `OneHot env e i`: the forms `e` are `1` at the child `i` and `0` at every other child. A
  position enters the circuit one level at a time in this form
  (`Implementation.Circuits.Gadgets.Ternary`).
* `placeFC e kids g`: a node's children with the child that `e` marks replaced by the digest `g`,
  `Function.update kids i g` of the specification, one column and one row for each element.
* `pathDigestFC T leaf path`: `SpongeTree.pathDigestM`, the leaf's hash and one node hash for each
  level, the root's last. `pathFC T root leaf path` then asks the digest to be `root`.
* `zPath env pos path`: the specification's path that the forms name at `env`, the child taken at
  each level from `pos` and the node's children from the forms. `zOpen env pos kids` is the same
  from the children's forms alone (`zPath_zip`).
* `pathFC_sound`, `path_rows_sound`: the rows give `T.VerifiesOn Duplex.poseidonZ` of the root,
  the leaf and the path at `env`.
* `pathFC_complete`: for a root, a leaf and a path that verify, the prover's assignment `fill`
  makes every row hold. `pathFC_complete_openAt`: the honest opening `SpongeTree.openAt` verifies.
* `pathFC_sized`: `150` columns for each of the specification's `SpongeTree.pathCalls` permutation
  calls and `arity · digest` for each level, and `digest` more rows.
-/

namespace ProtogaLattice.Exec.Circuit

open Fin.CommRing

open RoK RoK.HashTree

variable {q : ℕ} [NeZero q]

/-- A capacity of field elements as constant forms. -/
def capForms (root : Fin 4 → ZMod q) : Fin 4 → Lin q :=
  fun j => Lin.ofConst (ofZ (root j))

theorem zval_capForms (env : Env q) (root : Fin 4 → ZMod q) :
    (fun j => (capForms root j).zval env) = root := by
  funext j
  rw [capForms, Lin.zval, Lin.eval_ofConst, toZ_ofZ]

theorem capForms_depends (root : Fin 4 → ZMod q) (n : ℕ) (j : Fin 4) :
    (capForms root j).DependsBelow n :=
  Lin.dependsBelow_ofConst _ n

/-- The forms `e` mark the child `i`: `1` there and `0` at every other child. -/
def OneHot {a : ℕ} (env : Env q) (e : Fin a → Lin q) (i : Fin a) : Prop :=
  ∀ j, (e j).eval env = if j = i then 1 else 0

theorem OneHot.congr {a : ℕ} {env env' : Env q} {e : Fin a → Lin q} {i : Fin a} {n : ℕ}
    (he : ∀ j, (e j).DependsBelow n) (hag : ∀ k < n, env' k = env k) (h : OneHot env e i) :
    OneHot env' e i :=
  fun j => (he j env' env hag).trans (h j)

/-! ## A node's children -/

section Place

variable {a d : ℕ}

theorem selectCircuit_assume {b x y : Lin q} {m : ℕ} (hb : b.DependsBelow m)
    (hx : x.DependsBelow m) (hy : y.DependsBelow m) :
    (selectCircuit b x y).Assumptions m ∧
      ((selectCircuit b x y).main.output m).DependsBelow ((selectCircuit b x y).main.next m) :=
  ⟨⟨hb, hx, hy⟩, Lin.dependsBelow_var (Nat.lt_succ_self m)⟩

/-- A node's children on forms: `kids`, with the child that `e` marks replaced by `g`. -/
def placeFC (e : Fin a → Lin q) (kids : Fin a → Fin d → Lin q) (g : Fin d → Lin q) :
    FormalCircuit q (Fin a → Fin d → Lin q) :=
  forFC (fun _ => 0) fun j => forFC 0 fun k => selectCircuit (e j) (g k) (kids j k)

/-- The placed children at `env` are the specification's `Function.update` of the children by
the digest, at the child that `e` marks. -/
theorem placeFC_sound {e : Fin a → Lin q} {kids : Fin a → Fin d → Lin q} {g : Fin d → Lin q}
    {n : ℕ} {env : Env q} {i : Fin a} (hot : OneHot env e i)
    (h : (placeFC e kids g).Spec n env) :
    (fun j k => ((placeFC e kids g).main.output n j k).zval env) =
      Function.update (fun j k => (kids j k).zval env) i fun k => (g k).zval env := by
  have hrow := forFC_sound (fun _ => 0)
    (fun j => forFC 0 fun k => selectCircuit (e j) (g k) (kids j k))
    (fun (row : Fin d → Lin q) k => (row k).eval env)
    (fun j k => (kids j k).eval env + (e j).eval env * ((g k).eval env - (kids j k).eval env))
    (fun j m hs => funext fun k =>
      forFC_sound 0 (fun k => selectCircuit (e j) (g k) (kids j k)) (·.eval env)
        (fun k => (kids j k).eval env + (e j).eval env * ((g k).eval env - (kids j k).eval env))
        (fun _ _ hsel => hsel) hs k) h
  funext j k
  have hjk := congrFun (hrow j) k
  rw [Function.update_apply]
  simp only [Lin.zval]
  rw [show (placeFC e kids g).main.output n j k =
    (forFC (fun _ => 0) fun j => forFC 0 fun k => selectCircuit (e j) (g k) (kids j k)).main.output
      n j k from rfl, hjk, hot j]
  by_cases hj : j = i
  · rw [ite_eq_left hj, ite_eq_left hj, one_mul, add_sub_cancel]
  · rw [ite_eq_right hj, ite_eq_right hj, zero_mul, add_zero]

theorem placeFC_assume {e : Fin a → Lin q} {kids : Fin a → Fin d → Lin q} {g : Fin d → Lin q}
    {n : ℕ} (he : ∀ j, (e j).DependsBelow n) (hk : ∀ j k, (kids j k).DependsBelow n)
    (hg : ∀ k, (g k).DependsBelow n) :
    (placeFC e kids g).Assumptions n ∧ ∀ j k, ((placeFC e kids g).main.output n j k).DependsBelow
      ((placeFC e kids g).main.next n) :=
  forFC_assumptions (fun _ => 0) _ (fun (row : Fin d → Lin q) m => ∀ k, (row k).DependsBelow m)
    (fun _ _ _ h hm k => (h k).mono hm) (fun m _ => Lin.dependsBelow_zero m) fun j _ hm =>
      forFC_assumptions 0 _ (fun (f : Lin q) m => f.DependsBelow m) (fun _ _ _ h hm => h.mono hm)
        Lin.dependsBelow_zero fun k _ hm' =>
          selectCircuit_assume ((he j).mono (hm.trans hm')) ((hg k).mono (hm.trans hm'))
            ((hk j k).mono (hm.trans hm'))

theorem placeFC_noPre (e : Fin a → Lin q) (kids : Fin a → Fin d → Lin q) (g : Fin d → Lin q) :
    (placeFC e kids g).NoPre :=
  forFC_noPre _ _ fun _ => forFC_noPre _ _ fun _ _ _ => trivial

/-- Placing a digest among a node's children: one column and one row for each element. -/
theorem placeFC_sized (e : Fin a → Lin q) (kids : Fin a → Fin d → Lin q) (g : Fin d → Lin q) :
    (placeFC e kids g).Sized (a * d) (a * d) :=
  (forFC_sized _ _ fun _ => forFC_sized _ _ fun _ => selectCircuit_sized _ _ _).congr
    (by rw [Nat.mul_one]) (by rw [Nat.mul_one])

end Place

/-! ## The digest of a path -/

/-- One level of a path on forms: the forms that mark the child taken, and the node's children. -/
abbrev PathStep (q a d : ℕ) := (Fin a → Lin q) × (Fin a → Fin d → Lin q)

/-- The specification's path that the forms `path` name at `env`, with the children taken
`pos`. -/
def zPath {a d : ℕ} (env : Env q) (pos : List (Fin a)) (path : List (PathStep q a d)) :
    List (Step (Fin d → ZMod q) a) :=
  List.zipWith (fun i s => (i, fun j k => (s.2 j k).zval env)) pos path

/-- Every form of the path depends only on the columns below `n`. -/
def PathDepends {a d : ℕ} (path : List (PathStep q a d)) (n : ℕ) : Prop :=
  ∀ s ∈ path, (∀ j, (s.1 j).DependsBelow n) ∧ ∀ j k, (s.2 j k).DependsBelow n

theorem PathDepends.mono {a d : ℕ} {path : List (PathStep q a d)} {n m : ℕ}
    (h : PathDepends path n) (hm : n ≤ m) : PathDepends path m :=
  fun s hs => ⟨fun j => ((h s hs).1 j).mono hm, fun j k => ((h s hs).2 j k).mono hm⟩

theorem zPath_length {a d : ℕ} (env : Env q) {pos : List (Fin a)} {path : List (PathStep q a d)}
    (hot : List.Forall₂ (fun s i => OneHot env s.1 i) path pos) :
    (zPath env pos path).length = path.length := by
  rw [zPath, List.length_zipWith, hot.length_eq, Nat.min_self]

theorem zPath_map_fst {a d : ℕ} (env : Env q) {pos : List (Fin a)} {path : List (PathStep q a d)}
    (hot : List.Forall₂ (fun s i => OneHot env s.1 i) path pos) :
    (zPath env pos path).map Prod.fst = pos := by
  induction hot with
  | nil => rfl
  | cons _ _ ih => simp only [zPath, List.zipWith_cons_cons, List.map_cons] at ih ⊢; rw [ih]

/-- Forms that mark the children `pos`, paired level by level with the nodes' children, are a
path that marks `pos`. -/
theorem oneHot_zip {a d : ℕ} {env : Env q} :
    ∀ {es : List (Fin a → Lin q)} {pos : List (Fin a)} (kids : List (Fin a → Fin d → Lin q)),
      es.length = kids.length → List.Forall₂ (fun e i => OneHot env e i) es pos →
        List.Forall₂ (fun (s : PathStep q a d) i => OneHot env s.1 i) (es.zip kids) pos
  | _, _, [], _, .nil => .nil
  | _, _, _ :: kids, hl, .cons h₁ h₂ =>
    .cons h₁ (oneHot_zip kids (Nat.succ.inj hl) h₂)

/-- The specification's path with the children taken `pos` and the nodes' children the forms
`kids` at `env`. -/
def zOpen {a d : ℕ} (env : Env q) (pos : List (Fin a)) (kids : List (Fin a → Fin d → Lin q)) :
    List (Step (Fin d → ZMod q) a) :=
  pos.zip (kids.map fun k j c => (k j c).zval env)

theorem zPath_zip {a d : ℕ} (env : Env q) :
    ∀ (es : List (Fin a → Lin q)) (pos : List (Fin a)) (kids : List (Fin a → Fin d → Lin q)),
      es.length = kids.length → zPath env pos (es.zip kids) = zOpen env pos kids
  | _, [], _, _ => by simp [zPath, zOpen]
  | [], _ :: _, [], _ => rfl
  | _ :: es, i :: pos, k :: kids, hl => by
    have ih := zPath_zip env es pos kids (Nat.succ.inj hl)
    simp only [zPath, zOpen, List.zip_cons_cons, List.zipWith_cons_cons, List.map_cons] at ih ⊢
    rw [ih]

theorem zOpen_congr {a d : ℕ} {env env' : Env q} {n : ℕ} (hag : ∀ k < n, env' k = env k)
    (pos : List (Fin a)) {kids : List (Fin a → Fin d → Lin q)}
    (hk : ∀ k ∈ kids, ∀ j c, (k j c).DependsBelow n) : zOpen env' pos kids = zOpen env pos kids :=
  congrArg pos.zip (List.map_congr_left fun k hkm =>
    funext fun j => funext fun c => congrArg toZ (hk k hkm j c env' env hag))

/-- A path whose forms depend only on the columns below `n` names the same specification path,
and marks the same children, on assignments that agree below `n`. -/
theorem path_congr {a d : ℕ} {env env' : Env q} {n : ℕ} (hag : ∀ k < n, env' k = env k) :
    ∀ {path : List (PathStep q a d)} {pos : List (Fin a)}, PathDepends path n →
      List.Forall₂ (fun s i => OneHot env s.1 i) path pos →
        List.Forall₂ (fun s i => OneHot env' s.1 i) path pos ∧
          zPath env' pos path = zPath env pos path
  | _, _, _, .nil => ⟨.nil, rfl⟩
  | s :: path, i :: pos, hd, .cons h₁ h₂ => by
    obtain ⟨ih₁, ih₂⟩ := path_congr hag (fun s' hs' => hd s' (List.mem_cons_of_mem _ hs')) h₂
    have hs := hd s (List.mem_cons_self ..)
    refine ⟨.cons (h₁.congr hs.1 hag) ih₁, ?_⟩
    simp only [zPath, List.zipWith_cons_cons] at ih₂ ⊢
    rw [ih₂]
    congr 2
    funext j k
    exact congrArg toZ (hs.2 j k env' env hag)

variable (T : SpongeTree (ZMod q) 4)

/-- **The digest of a path on forms**: the leaf's hash from the leaf capacity, then for each
level, the root's last, the node's children with the digest placed and their hash from the node
capacity. -/
def pathDigestFC (leaf : Fin T.width → Lin q) :
    List (PathStep q T.arity T.digest) → FormalCircuit q (Fin T.digest → Lin q)
  | [] => hashVecFC T.digest (capForms T.leafRoot) leaf
  | s :: path =>
    (pathDigestFC leaf path).andThen fun g =>
      (placeFC s.1 s.2 g).andThen fun ch =>
        hashVecFC T.digest (capForms T.nodeRoot) (Duplex.flat ch)

/-- **The path check on forms**: the path's digest is `root`. -/
def pathFC (root : Fin T.digest → Lin q) (leaf : Fin T.width → Lin q)
    (path : List (PathStep q T.arity T.digest)) : FormalCircuit q Unit :=
  (pathDigestFC T leaf path).andThen fun g =>
    (forFC () fun k => eqCircuit (g k) (root k)).mapOut fun _ => ()

/-- The digest circuit's rows give the specification's digest of the path on Poseidon2. -/
theorem pathDigestFC_run (leaf : Fin T.width → Lin q) :
    ∀ (path : List (PathStep q T.arity T.digest)) (pos : List (Fin T.arity)) (n : ℕ)
      (env : Env q), List.Forall₂ (fun s i => OneHot env s.1 i) path pos →
      (pathDigestFC T leaf path).Spec n env →
        (fun k => ((pathDigestFC T leaf path).main.output n k).zval env) =
          pathDigest (T.leafOn (Duplex.poseidonZ q)) (T.nodeOn (Duplex.poseidonZ q))
            (fun i => (leaf i).zval env) (zPath env pos path)
  | [], _, n, env, .nil, h => by
    have hh := hashVecFC_run T.digest (capForms T.leafRoot) leaf n env h
    rw [zval_capForms] at hh
    exact hh
  | s :: path, i :: pos, n, env, .cons hot hrest, h => by
    obtain ⟨hd, hplace, hhash⟩ := h
    have ih := pathDigestFC_run leaf path pos n env hrest hd
    have hp := placeFC_sound hot hplace
    have hh := hashVecFC_run T.digest (capForms T.nodeRoot) _ _ env hhash
    rw [zval_capForms] at hh
    rw [ih] at hp
    simp only [zPath, List.zipWith_cons_cons, pathDigest]
    rw [show (fun k => ((pathDigestFC T leaf (s :: path)).main.output n k).zval env) = _ from hh]
    exact congrArg (fun kids => T.nodeOn (Duplex.poseidonZ q) kids) hp

/-- **Soundness.** For forms that mark the children `pos`, the path check's rows give the
specification's `VerifiesOn` on Poseidon2 of the root, the leaf and the path at `env`. -/
theorem pathFC_sound {root : Fin T.digest → Lin q} {leaf : Fin T.width → Lin q}
    {path : List (PathStep q T.arity T.digest)} {pos : List (Fin T.arity)} {n : ℕ} {env : Env q}
    (hot : List.Forall₂ (fun s i => OneHot env s.1 i) path pos)
    (h : (pathFC T root leaf path).Spec n env) :
    T.VerifiesOn (Duplex.poseidonZ q) (fun k => (root k).zval env) (fun i => (leaf i).zval env)
      (zPath env pos path) := by
  obtain ⟨hd, heq⟩ := h
  rw [SpongeTree.VerifiesOn, Verifies, ← pathDigestFC_run T leaf path pos n env hot hd]
  funext k
  obtain ⟨m, hk⟩ := forFC_spec () _ heq k
  exact congrArg toZ hk

theorem pathDigestFC_assume {leaf : Fin T.width → Lin q} :
    ∀ {path : List (PathStep q T.arity T.digest)} {n : ℕ}, (∀ i, (leaf i).DependsBelow n) →
      PathDepends path n →
        (pathDigestFC T leaf path).Assumptions n ∧
          ∀ k, ((pathDigestFC T leaf path).main.output n k).DependsBelow
            ((pathDigestFC T leaf path).main.next n)
  | [], n, hl, _ => hashVecFC_assume T.digest (capForms_depends T.leafRoot n) hl
  | s :: path, n, hl, hp => by
    have hs := hp s (List.mem_cons_self ..)
    rw [pathDigestFC]
    refine FormalCircuit.andThen_assume
      (D₁ := fun (g : Fin T.digest → Lin q) m => ∀ k, (g k).DependsBelow m)
      (D₂ := fun (g : Fin T.digest → Lin q) m => ∀ k, (g k).DependsBelow m)
      (pathDigestFC_assume hl fun s' hs' => hp s' (List.mem_cons_of_mem _ hs')) fun g m hm hg => ?_
    refine FormalCircuit.andThen_assume
      (D₁ := fun (ch : Fin T.arity → Fin T.digest → Lin q) m' => ∀ j k, (ch j k).DependsBelow m')
      (D₂ := fun (g : Fin T.digest → Lin q) m => ∀ k, (g k).DependsBelow m)
      (placeFC_assume (fun j => (hs.1 j).mono hm) (fun j k => (hs.2 j k).mono hm) hg)
      fun ch m' _ hch => hashVecFC_assume T.digest (capForms_depends T.nodeRoot m')
        fun k => hch _ _

theorem pathDigestFC_noPre (leaf : Fin T.width → Lin q) :
    ∀ path : List (PathStep q T.arity T.digest), (pathDigestFC T leaf path).NoPre
  | [] => hashVecFC_noPre _ _ _
  | _ :: path => FormalCircuit.andThen_noPre (pathDigestFC_noPre leaf path) fun _ =>
      FormalCircuit.andThen_noPre (placeFC_noPre _ _ _) fun _ => hashVecFC_noPre _ _ _

theorem pathFC_assume {root : Fin T.digest → Lin q} {leaf : Fin T.width → Lin q}
    {path : List (PathStep q T.arity T.digest)} {n : ℕ} (hr : ∀ k, (root k).DependsBelow n)
    (hl : ∀ i, (leaf i).DependsBelow n) (hp : PathDepends path n) :
    (pathFC T root leaf path).Assumptions n := by
  obtain ⟨ha, hd⟩ := pathDigestFC_assume T hl hp
  refine ⟨ha, ?_⟩
  exact (forFC_assumptions () (fun k => eqCircuit (((pathDigestFC T leaf path).main.output n) k)
    (root k)) (fun _ _ => True) (fun _ _ _ _ _ => trivial) (fun _ => trivial) fun k m hm =>
      ⟨eqCircuit_assumptions ((hd k).mono hm)
        ((hr k).mono (((pathDigestFC T leaf path).le_next n).trans hm)), trivial⟩).1

/-- **Soundness from the rows.** -/
theorem path_rows_sound {root : Fin T.digest → Lin q} {leaf : Fin T.width → Lin q}
    {path : List (PathStep q T.arity T.digest)} {pos : List (Fin T.arity)} {n : ℕ} (env : Env q)
    (hr : ∀ k, (root k).DependsBelow n) (hl : ∀ i, (leaf i).DependsBelow n)
    (hp : PathDepends path n) (hot : List.Forall₂ (fun s i => OneHot env s.1 i) path pos)
    (h : RowsHold env (rows ((pathFC T root leaf path).main.ops n))) :
    T.VerifiesOn (Duplex.poseidonZ q) (fun k => (root k).zval env) (fun i => (leaf i).zval env)
      (zPath env pos path) :=
  pathFC_sound T hot ((pathFC T root leaf path).sound n env (pathFC_assume T hr hl hp) h)

/-- The path check's prover makes every row hold of a root, a leaf and a path that verify. -/
theorem pathFC_pre {root : Fin T.digest → Lin q} {leaf : Fin T.width → Lin q}
    {path : List (PathStep q T.arity T.digest)} {pos : List (Fin T.arity)} {n : ℕ} (env : Env q)
    (hr : ∀ k, (root k).DependsBelow n) (hl : ∀ i, (leaf i).DependsBelow n)
    (hp : PathDepends path n) (hot : List.Forall₂ (fun s i => OneHot env s.1 i) path pos)
    (hver : T.VerifiesOn (Duplex.poseidonZ q) (fun k => (root k).zval env)
      (fun i => (leaf i).zval env) (zPath env pos path)) :
    (pathFC T root leaf path).Pre n env := by
  refine FormalCircuit.andThen_pre_of (pathFC_assume T hr hl hp).1
    (pathDigestFC_noPre T leaf path n env) fun env' hspec hag => ?_
  obtain ⟨hot', hpath⟩ := path_congr hag hp hot
  have hrun := pathDigestFC_run T leaf path pos n env' hot' hspec
  have hleaf : (fun i => (leaf i).zval env') = fun i => (leaf i).zval env :=
    funext fun i => congrArg toZ (hl i env' env hag)
  rw [hpath, hleaf, show pathDigest _ _ _ _ = _ from hver] at hrun
  refine forFC_pre_rows () _ (fun _ _ => rfl) fun k m => ?_
  show ((pathDigestFC T leaf path).main.output n k).eval env' = (root k).eval env'
  rw [hr k env' env hag]
  exact toZ_injective (congrFun hrun k)

/-- **Completeness.** For a root, a leaf and a path that verify at `env`, the prover's assignment
`fill` makes every row of the path check hold and changes only the check's own columns. -/
theorem pathFC_complete {root : Fin T.digest → Lin q} {leaf : Fin T.width → Lin q}
    {path : List (PathStep q T.arity T.digest)} {pos : List (Fin T.arity)} {n : ℕ} (env : Env q)
    (hr : ∀ k, (root k).DependsBelow n) (hl : ∀ i, (leaf i).DependsBelow n)
    (hp : PathDepends path n) (hot : List.Forall₂ (fun s i => OneHot env s.1 i) path pos)
    (hver : T.VerifiesOn (Duplex.poseidonZ q) (fun k => (root k).zval env)
      (fun i => (leaf i).zval env) (zPath env pos path)) :
    AgreesOutside env (fill ((pathFC T root leaf path).main.ops n) env) n
        (width ((pathFC T root leaf path).main.ops n)) ∧
      RowsHold (fill ((pathFC T root leaf path).main.ops n) env)
        (rows ((pathFC T root leaf path).main.ops n)) :=
  (pathFC T root leaf path).complete n env (pathFC_assume T hr hl hp)
    (pathFC_pre T env hr hl hp hot hver)

/-- **Completeness from the honest opening.** If the forms at `env` are the commitment to a word
`W` of at most `arity ^ h` symbols, its symbol `j` and the honest opening `openAt` of that symbol,
the prover's assignment makes every row of the path check hold. -/
theorem pathFC_complete_openAt {root : Fin T.digest → Lin q} {leaf : Fin T.width → Lin q}
    {path : List (PathStep q T.arity T.digest)} {pos : List (Fin T.arity)} {n : ℕ} (env : Env q)
    (hr : ∀ k, (root k).DependsBelow n) (hl : ∀ i, (leaf i).DependsBelow n)
    (hp : PathDepends path n) (hot : List.Forall₂ (fun s i => OneHot env s.1 i) path pos)
    {N h : ℕ} (hN : N ≤ T.arity ^ h) (W : Fin N → T.Leaf) (j : Fin N)
    (hroot : (fun k => (root k).zval env) = T.commit (Duplex.poseidonZ q) h W)
    (hleaf : (fun i => (leaf i).zval env) = W j)
    (hpath : zPath env pos path = T.openAt (Duplex.poseidonZ q) h W j) :
    AgreesOutside env (fill ((pathFC T root leaf path).main.ops n) env) n
        (width ((pathFC T root leaf path).main.ops n)) ∧
      RowsHold (fill ((pathFC T root leaf path).main.ops n) env)
        (rows ((pathFC T root leaf path).main.ops n)) :=
  pathFC_complete T env hr hl hp hot (by
    rw [hroot, hleaf, hpath]
    exact T.verifiesOn_openAt (Duplex.poseidonZ q) hN W j)

/-! ## Size -/

/-- The digest of a path of `h` levels: `150` columns and rows for each of the specification's
`pathCalls` permutation calls, and `arity · digest` for each level. -/
theorem pathDigestFC_sized (leaf : Fin T.width → Lin q) :
    ∀ path : List (PathStep q T.arity T.digest),
      (pathDigestFC T leaf path).Sized
        (150 * T.pathCalls 12 path.length + path.length * (T.arity * T.digest))
        (150 * T.pathCalls 12 path.length + path.length * (T.arity * T.digest))
  | [] => (hashVecFC_sized T.digest _ leaf).congr
      (by simp [SpongeTree.pathCalls]) (by simp [SpongeTree.pathCalls])
  | s :: path => by
    refine ((pathDigestFC_sized leaf path).andThen fun n =>
      (placeFC_sized s.1 s.2 _).andThen fun _ => hashVecFC_sized T.digest _ _).congr ?_ ?_ <;>
    · simp only [SpongeTree.pathCalls, List.length_cons]
      ring

/-- **The path check's size**: `150 · pathCalls + height · arity · digest` columns, and `digest`
more rows for the comparison with the root. -/
theorem pathFC_sized (root : Fin T.digest → Lin q) (leaf : Fin T.width → Lin q)
    (path : List (PathStep q T.arity T.digest)) :
    (pathFC T root leaf path).Sized
      (150 * T.pathCalls 12 path.length + path.length * (T.arity * T.digest))
      (150 * T.pathCalls 12 path.length + path.length * (T.arity * T.digest) + T.digest) :=
  ((pathDigestFC_sized T leaf path).andThen fun _ =>
    (forFC_sized () _ fun _ => eqCircuit_sized _ _).mapOut _).congr
      (by rw [Nat.mul_zero, Nat.add_zero]) (by rw [Nat.mul_one])

end ProtogaLattice.Exec.Circuit
