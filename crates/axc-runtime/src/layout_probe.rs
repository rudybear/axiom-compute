//! The linear-layout probe (CU2, design §7.4 point 4).
//!
//! The warp-index forms of the uniformity analysis (`lshr(local_invocation_id(0), 5)` and its
//! relatives) assume that the lanes of one subgroup are 32 consecutive local invocation
//! indices starting at a multiple of 32. Vulkan does not promise that. The probe asks the
//! device: a hand-built compute module with the kernel's workgroup shape reads
//! `SubgroupId`, `SubgroupSize`, `SubgroupLocalInvocationId` and `LocalInvocationIndex`, and
//! every invocation writes 1 when
//!
//! `SubgroupId * SubgroupSize + SubgroupLocalInvocationId == LocalInvocationIndex`
//! and `SubgroupSize == expected_size`, else 0.
//!
//! The probe pipeline is built exactly like the kernel's (same required-size flags, same
//! SPIR-V version). It carries no `axc.required_subgroup_size` marker, so preparing it does
//! not run the probe again. Results are cached per [`ProbeKey`]; the cache mutex is held only
//! for lookup and insert, never while the probe runs.

use std::sync::atomic::{AtomicUsize, Ordering};

use axc_hir::buffer::{BufferAccess, BufferTy};
use axc_hir::ty::ScalarTy;
use axc_hir::{BufferBindingSlot, ParamBindingPlan};
use axc_lexer::Span;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{
    AddressingModel, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel,
    FunctionControl, MemoryModel, StorageClass, Word,
};

use crate::context::VulkanContext;
use crate::error::DispatchError;
use crate::kernel_requirements::StageCreateConfig;

/// What one probe run measured. Two runs with equal keys build the same pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProbeKey {
    /// `LocalSize.x` of the probe module.
    pub workgroup_x: u32,
    /// The subgroup size the probe asserts.
    pub expected_size: u32,
    /// `requiredSubgroupSize` chained into the stage, if any.
    pub required_subgroup_size: Option<u32>,
    /// REQUIRE_FULL_SUBGROUPS set on the stage.
    pub full_subgroups: bool,
    /// SPIR-V version word of the probe module.
    pub spirv_version: u32,
}

static PROBE_RUNS: AtomicUsize = AtomicUsize::new(0);

/// Number of probe dispatches this process has run (test hook for AT-3087e: a second
/// prepare of the same kernel must not run another).
#[doc(hidden)]
pub fn layout_probe_run_count() -> usize {
    PROBE_RUNS.load(Ordering::SeqCst)
}

/// Build the probe module. `spirv_version` is the version word of the kernel's module
/// (`(major << 16) | (minor << 8)`).
pub fn build_probe_module(workgroup_x: u32, expected_size: u32, spirv_version: u32) -> Vec<u32> {
    let major: u8 = ((spirv_version >> 16) & 0xFF) as u8;
    let minor: u8 = ((spirv_version >> 8) & 0xFF) as u8;
    let mut b: Builder = Builder::new();
    b.set_version(major, minor);
    b.capability(Capability::Shader);
    b.capability(Capability::GroupNonUniform);
    b.memory_model(AddressingModel::Logical, MemoryModel::GLSL450);

    let void_t: Word = b.type_void();
    let fn_t: Word = b.type_function(void_t, vec![]);
    let u32_t: Word = b.type_int(32, 0);
    let bool_t: Word = b.type_bool();
    let in_ptr: Word = b.type_pointer(None, StorageClass::Input, u32_t);
    let one: Word = b.constant_bit32(u32_t, 1);
    let zero: Word = b.constant_bit32(u32_t, 0);
    let expected: Word = b.constant_bit32(u32_t, expected_size);

    // SSBO { u32 data[]; }
    let arr: Word = b.type_runtime_array(u32_t);
    b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
    let st_id: Word = b.id();
    let st: Word = b.type_struct_id(Some(st_id), [arr]);
    b.decorate(st, Decoration::Block, []);
    b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
    let sb_ptr_st: Word = b.type_pointer(None, StorageClass::StorageBuffer, st);
    let sb_ptr_u32: Word = b.type_pointer(None, StorageClass::StorageBuffer, u32_t);
    let out_var: Word = b.variable(sb_ptr_st, None, StorageClass::StorageBuffer, None);
    b.decorate(out_var, Decoration::DescriptorSet, [Operand::LiteralBit32(0)]);
    b.decorate(out_var, Decoration::Binding, [Operand::LiteralBit32(0)]);

    let mut input = |bi: BuiltIn| -> Word {
        let v: Word = b.variable(in_ptr, None, StorageClass::Input, None);
        b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(bi)]);
        v
    };
    let v_lii: Word = input(BuiltIn::LocalInvocationIndex);
    let v_sgid: Word = input(BuiltIn::SubgroupId);
    let v_sgsz: Word = input(BuiltIn::SubgroupSize);
    let v_lane: Word = input(BuiltIn::SubgroupLocalInvocationId);

    let main_id: Word = b
        .begin_function(void_t, None, FunctionControl::NONE, fn_t)
        .expect("probe: begin_function");
    b.begin_block(None).expect("probe: begin_block");
    let lii: Word = b.load(u32_t, None, v_lii, None, []).expect("probe: load lii");
    let sgid: Word = b.load(u32_t, None, v_sgid, None, []).expect("probe: load sgid");
    let sgsz: Word = b.load(u32_t, None, v_sgsz, None, []).expect("probe: load sgsz");
    let lane: Word = b.load(u32_t, None, v_lane, None, []).expect("probe: load lane");
    let prod: Word = b.i_mul(u32_t, None, sgid, sgsz).expect("probe: imul");
    let lin: Word = b.i_add(u32_t, None, prod, lane).expect("probe: iadd");
    let c1: Word = b.i_equal(bool_t, None, lin, lii).expect("probe: ieq1");
    let c2: Word = b.i_equal(bool_t, None, sgsz, expected).expect("probe: ieq2");
    let both: Word = b.logical_and(bool_t, None, c1, c2).expect("probe: and");
    let val: Word = b.select(u32_t, None, both, one, zero).expect("probe: select");
    let zero_idx: Word = b.constant_bit32(u32_t, 0);
    let p: Word = b
        .access_chain(sb_ptr_u32, None, out_var, [zero_idx, lii])
        .expect("probe: access chain");
    b.store(p, val, None, []).expect("probe: store");
    b.ret().expect("probe: ret");
    b.end_function().expect("probe: end_function");

    let mut interface: Vec<Word> = vec![v_lii, v_sgid, v_sgsz, v_lane];
    if (major, minor) >= (1, 4) {
        interface.push(out_var);
    }
    b.entry_point(ExecutionModel::GLCompute, main_id, "main", interface);
    b.execution_mode(main_id, ExecutionMode::LocalSize, vec![workgroup_x, 1, 1]);
    b.module().assemble()
}

fn probe_plan() -> ParamBindingPlan {
    ParamBindingPlan {
        buffers: vec![BufferBindingSlot {
            name: "probe_out".to_owned(),
            ty: BufferTy { elem: ScalarTy::U32, access: BufferAccess::ReadWrite },
            position: 0,
            buffer_position: 0,
            span: Span { start: 0, end: 0 },
        }],
        scalars: vec![],
        push_constant_total_bytes: 0,
    }
}

impl VulkanContext {
    /// Run the linear-layout probe for a workgroup of `workgroup_x` invocations and report
    /// whether every invocation saw
    /// `SubgroupId * SubgroupSize + SubgroupLocalInvocationId == LocalInvocationIndex`
    /// with `SubgroupSize == expected_size`.
    ///
    /// `stage` is the stage configuration of the kernel being probed (the probe pipeline
    /// uses the same one) and `spirv_version` the version word of its module. A cached
    /// result is returned without a dispatch.
    pub fn run_layout_probe(
        &self,
        workgroup_x: u32,
        expected_size: u32,
        stage: &StageCreateConfig,
        spirv_version: u32,
    ) -> Result<bool, DispatchError> {
        if workgroup_x == 0 {
            return Ok(true);
        }
        let key: ProbeKey = ProbeKey {
            workgroup_x,
            expected_size,
            required_subgroup_size: stage.required_subgroup_size,
            full_subgroups: stage.require_full_subgroups,
            spirv_version,
        };
        if let Some(&r) = self.kernel_requirement_probe_cache.lock().get(&key) {
            return Ok(r);
        }
        // Not holding any lock from here on.
        let words: Vec<u32> = build_probe_module(workgroup_x, expected_size, spirv_version);
        let plan: ParamBindingPlan = probe_plan();
        let handle = self.prepare_kernel_probe(&words, &plan, *stage)?;
        let zeros: Vec<u8> = vec![0u8; workgroup_x as usize * 4];
        PROBE_RUNS.fetch_add(1, Ordering::SeqCst);
        let out: Vec<Vec<u8>> =
            self.dispatch_handle(&handle, (1, 1, 1), &[zeros.as_slice()], &[zeros.len()], &[])?;
        let ok: bool = out
            .first()
            .map(|bytes| {
                bytes.len() == zeros.len()
                    && bytes.chunks_exact(4).all(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]) == 1)
            })
            .unwrap_or(false);
        self.kernel_requirement_probe_cache.lock().insert(key, ok);
        Ok(ok)
    }
}
