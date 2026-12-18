//! Code generation for `SPV_NV_cooperative_matrix2`.
//!
//! A kernel "uses cooperative-matrix 2" when it declares a workgroup-scope matrix or calls
//! one of the tensor / decode builtins. Such a module differs from every other module this
//! code generator emits in three ways, all decided here:
//!
//! 1. it is SPIR-V 1.6 (the extension is written against 1.6 and Vulkan accepts it from
//!    Vulkan 1.3), not 1.3;
//! 2. from SPIR-V 1.4 on, `OpEntryPoint` must list EVERY global variable the entry point
//!    references (storage buffers, the push-constant block, shared arrays), not only the
//!    `Input` ones;
//! 3. it declares `OpExtension "SPV_NV_cooperative_matrix2"`.
//!
//! A module that does not use cooperative-matrix 2 is emitted exactly as before.

use axc_hir::coopmat::{CoopMatKey, CoopMatScopeHir};
use axc_hir::expr::{BindingTy, KernelBodyTyped};

/// SPIR-V `Scope::Workgroup`.
pub const WORKGROUP_SCOPE_VALUE: u32 = 2;
/// SPIR-V `Scope::Subgroup`.
pub const SUBGROUP_SCOPE_VALUE: u32 = 3;

/// SPIR-V version of a module that uses `SPV_NV_cooperative_matrix2`.
pub const COOPMAT2_SPIRV_VERSION: (u8, u8) = (1, 6);

/// The SPIR-V `Scope` operand of `OpTypeCooperativeMatrixKHR` for a matrix type.
pub fn scope_value(key: &CoopMatKey) -> u32 {
    match key.scope {
        CoopMatScopeHir::Subgroup => SUBGROUP_SCOPE_VALUE,
        CoopMatScopeHir::Workgroup => WORKGROUP_SCOPE_VALUE,
    }
}

/// What a kernel body uses of cooperative-matrix 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoopMat2BodyUsage {
    /// A binding has a workgroup-scope matrix type.
    pub workgroup_scope: bool,
}

impl CoopMat2BodyUsage {
    /// True if the module must be emitted as a cooperative-matrix-2 module.
    pub fn any(&self) -> bool {
        self.workgroup_scope
    }
}

/// Scan a kernel body. Every matrix value is bound by a `let` with an explicit type, so
/// the binding table names every matrix type the body uses.
pub fn scan_body(body: &KernelBodyTyped) -> CoopMat2BodyUsage {
    let workgroup_scope = body.bindings.iter().any(|b| {
        matches!(b.ty, BindingTy::CoopMatrix(key) if key.scope == CoopMatScopeHir::Workgroup)
    });
    CoopMat2BodyUsage { workgroup_scope }
}
