//! Typechecking for the `VK_NV_cooperative_matrix2` language surface.
//!
//! Kept apart from `typecheck.rs` so the cooperative-matrix-2 rules read in one place.

use axc_parser::ast::CoopMatScopeAst;

use crate::coopmat::CoopMatScopeHir;

/// The scope tag of a `matrix[T, M, N, use, scope]` type reference.
pub fn scope_ast_to_hir(scope: CoopMatScopeAst) -> CoopMatScopeHir {
    match scope {
        CoopMatScopeAst::Subgroup => CoopMatScopeHir::Subgroup,
        CoopMatScopeAst::Workgroup => CoopMatScopeHir::Workgroup,
    }
}
