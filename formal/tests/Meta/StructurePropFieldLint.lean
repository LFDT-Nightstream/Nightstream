/-
Copyright 2026 Google LLC

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Provenance: adapted from `PaperLib/Meta/Linter/StructurePropField.lean` of
https://github.com/google-deepmind/formal-papers at commit
a83cc06f548cf3e81555fba2de928e8d66fbe8e5. The module-system keywords are removed for Lean 4.36,
the environment check returns field names in place of a `Batteries.Linter` message, and the
source's syntax linter is not ported.
-/
import Lean.Meta.Basic
import Lean.Structure

/-!
# Structure fields that hold a proposition or a predicate

Finds the fields of a `structure` or `class` whose type is `Prop` or `… → Prop`. A value of such a
structure chooses that proposition freely, so a theorem that binds the structure assumes nothing
about it and one that reads the field as a hypothesis assumes whatever the caller supplies.
-/

namespace ProtogaLattice.Tests.StatementLint

open Lean Meta

/-- `type` is `Prop` after its leading `∀` and `→` binders, reducing with `whnfR` at each step. -/
partial def isUnconstrainedPropOrPred (type : Expr) : MetaM Bool := do
  let t ← whnfR type
  match t with
  | .forallE n d b bi =>
    withLocalDecl n bi d fun x ↦ isUnconstrainedPropOrPred (b.instantiate1 x)
  | .sort .zero => return true
  | _ => return false

/-- The direct fields of structure `declName` of type `Prop` or `… → Prop`. Fields inherited
through a parent structure are reported at the parent. Returns `#[]` for a declaration that is not
a structure. -/
def structurePropFields (declName : Name) : MetaM (Array Name) := do
  let env ← getEnv
  let some structInfo := getStructureInfo? env declName | return #[]
  let mut badFields : Array Name := #[]
  for fieldInfo in structInfo.fieldInfo do
    if fieldInfo.subobject?.isNone then
      if let some constInfo := env.find? fieldInfo.projFn then
        if ← isUnconstrainedPropOrPred constInfo.type then
          badFields := badFields.push fieldInfo.fieldName
  return badFields

end ProtogaLattice.Tests.StatementLint
