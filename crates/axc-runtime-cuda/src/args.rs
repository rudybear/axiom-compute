//! Kernel arguments: packing the std430 push-constant blob into by-value CUDA arguments, and
//! validating buffer ranges when a kernel is bound.

use crate::error::CudaError;
use axc_codegen_cuda::{CudaKernelMeta, CudaParamKind};
use axc_hir::{BufferAccess, ScalarTy};

/// Byte size of a scalar push-constant slot (an f16 slot is 2 bytes).
pub fn scalar_size(ty: ScalarTy) -> usize {
    (ty.bit_width() as usize).div_ceil(8).max(1)
}

/// The by-value argument storage for one launch.
///
/// Each argument occupies its own 8-byte-aligned cell, so a pointer to the cell is a valid
/// argument pointer for a 2-, 4- or 8-byte value on a little-endian host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedArgs {
    /// One 8-byte cell per kernel parameter, in the order of the CUDA signature.
    pub cells: Vec<u64>,
}

impl PackedArgs {
    /// The `void**` array `cuLaunchKernel` wants. Valid while `self` is alive and unmoved.
    pub fn pointers(&mut self) -> Vec<*mut std::ffi::c_void> {
        self.cells.iter_mut().map(|c| c as *mut u64 as *mut std::ffi::c_void).collect()
    }
}

/// Pack the arguments of a launch: scalars sliced out of `push_constants` at their slot offsets,
/// buffers as the device pointers in `buffer_ptrs` (indexed by `buffer_position`).
pub fn pack_args(meta: &CudaKernelMeta, push_constants: &[u8], buffer_ptrs: &[u64]) -> Result<PackedArgs, CudaError> {
    let plan = &meta.binding_plan;
    if push_constants.len() != plan.push_constant_total_bytes as usize {
        return Err(CudaError::PushConstantSizeMismatch { expected: plan.push_constant_total_bytes, got: push_constants.len() });
    }
    let mut cells: Vec<u64> = Vec::with_capacity(meta.param_order.len());
    for p in &meta.param_order {
        match *p {
            CudaParamKind::Buffer { buffer_position } => {
                let ptr = buffer_ptrs.get(buffer_position as usize).copied().ok_or(CudaError::BindingCountMismatch {
                    expected: plan.buffers.len(),
                    got: buffer_ptrs.len(),
                })?;
                cells.push(ptr);
            }
            CudaParamKind::Scalar { member_index } => {
                let slot = plan
                    .scalars
                    .iter()
                    .find(|s| s.member_index == member_index)
                    .ok_or_else(|| CudaError::InvalidArgument { what: format!("no push-constant slot for member {member_index}") })?;
                let size = scalar_size(slot.ty);
                let start = slot.offset as usize;
                let bytes = push_constants.get(start..start + size).ok_or(CudaError::PushConstantSizeMismatch {
                    expected: plan.push_constant_total_bytes,
                    got: push_constants.len(),
                })?;
                let mut cell = [0u8; 8];
                cell[..size].copy_from_slice(bytes);
                cells.push(u64::from_le_bytes(cell));
            }
        }
    }
    Ok(PackedArgs { cells })
}

/// One bound range, reduced to what validation needs.
#[derive(Clone, Copy, Debug)]
pub struct RangeFacts {
    /// Identity of the allocation (its device address).
    pub alloc_id: u64,
    /// Length of the whole allocation.
    pub alloc_len: u64,
    /// Offset of the range inside the allocation.
    pub offset: u64,
    /// Length of the range.
    pub len: u64,
}

/// Check `ranges` (one per buffer binding, in binding order) against the kernel's plan.
///
/// Rules: count; offset alignment (16 when the kernel assumes 16-byte buffers, else the
/// element size); the range fits its allocation; the length is a whole number of elements and,
/// for vector-loaded bindings, of 16 bytes; no two ranges of one allocation overlap unless both
/// are read-only.
pub fn validate_bindings(meta: &CudaKernelMeta, ranges: &[RangeFacts]) -> Result<(), CudaError> {
    let slots = &meta.binding_plan.buffers;
    if ranges.len() != slots.len() {
        return Err(CudaError::BindingCountMismatch { expected: slots.len(), got: ranges.len() });
    }
    for (i, (slot, r)) in slots.iter().zip(ranges).enumerate() {
        let binding = i as u32;
        let elem: u64 = u64::from(slot.ty.elem.bit_width() / 8).max(1);
        let is_vector: bool = meta.vector_buffers.contains(&slot.buffer_position);
        let required: u64 = if meta.codegen_options.assume_buffer_align_16 || is_vector { 16 } else { elem };
        if r.offset % required != 0 {
            return Err(CudaError::MisalignedBindingOffset { binding, offset: r.offset, required });
        }
        let end = r.offset.checked_add(r.len);
        if end.is_none_or(|e| e > r.alloc_len) {
            return Err(CudaError::BindingOutOfRange { binding, offset: r.offset, len: r.len, buffer_len: r.alloc_len });
        }
        if r.len % elem != 0 {
            return Err(CudaError::BindingElementMisaligned { binding, len: r.len, elem });
        }
        if is_vector && r.len % 16 != 0 {
            return Err(CudaError::VectorBindingLengthNotMultipleOf16 { binding, len: r.len });
        }
    }
    for i in 0..ranges.len() {
        for j in (i + 1)..ranges.len() {
            let (a, b) = (&ranges[i], &ranges[j]);
            if a.alloc_id != b.alloc_id || a.len == 0 || b.len == 0 {
                continue;
            }
            let overlap = a.offset < b.offset + b.len && b.offset < a.offset + a.len;
            let writable = |k: usize| slots[k].ty.access != BufferAccess::ReadOnly;
            if overlap && (writable(i) || writable(j)) {
                return Err(CudaError::OverlappingWritableBindings { a: i as u32, b: j as u32 });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axc_codegen_cuda::{emit_cuda, CudaCodegenOptions};

    fn artifact(src: &str) -> CudaKernelMeta {
        let (ast, lex, perr) = axc_parser::parse(src);
        assert!(lex.is_empty() && perr.is_empty(), "{lex:?} {perr:?}");
        let (hir, errs, _) = axc_hir::lower_module(&ast);
        assert!(errs.is_empty(), "{errs:?}");
        emit_cuda(&hir, &CudaCodegenOptions::default()).expect("emits").meta
    }

    const MIXED: &str = "@kernel @workgroup(32,1,1) fn mixed(a: u32, b: buffer[f32], c: f32, d: u64, e: readonly_buffer[f32], f: f64, g: f16) -> void { return; }";

    // AT-3058: argument packing from a std430 blob.
    #[test]
    fn at_3058_packs_scalars_from_the_blob_and_buffers_as_device_pointers() {
        let meta = artifact(MIXED);
        let plan = &meta.binding_plan;
        let mut blob = vec![0u8; plan.push_constant_total_bytes as usize];
        let put = |blob: &mut Vec<u8>, name: &str, bytes: &[u8]| {
            let s = plan.scalars.iter().find(|s| s.name == name).unwrap();
            blob[s.offset as usize..s.offset as usize + bytes.len()].copy_from_slice(bytes);
        };
        put(&mut blob, "a", &0xdead_beefu32.to_le_bytes());
        put(&mut blob, "c", &1.5f32.to_le_bytes());
        put(&mut blob, "d", &0x1122_3344_5566_7788u64.to_le_bytes());
        put(&mut blob, "f", &(-2.25f64).to_le_bytes());
        put(&mut blob, "g", &0x3c00u16.to_le_bytes());
        let packed = pack_args(&meta, &blob, &[0xAAAA_0000, 0xBBBB_0000]).unwrap();
        assert_eq!(packed.cells.len(), 7);
        assert_eq!(packed.cells[0], 0xdead_beef);
        assert_eq!(packed.cells[1], 0xAAAA_0000);
        assert_eq!(f32::from_bits(packed.cells[2] as u32), 1.5);
        assert_eq!(packed.cells[3], 0x1122_3344_5566_7788);
        assert_eq!(packed.cells[4], 0xBBBB_0000);
        assert_eq!(f64::from_bits(packed.cells[5]), -2.25);
        assert_eq!(packed.cells[6], 0x3c00);
        // The argument pointers address the cells.
        let mut p = packed.clone();
        let ptrs = p.pointers();
        assert_eq!(ptrs.len(), 7);
        // SAFETY: each pointer addresses one live 8-byte cell of `p`.
        assert_eq!(unsafe { *(ptrs[3] as *const u64) }, 0x1122_3344_5566_7788);
    }

    #[test]
    fn at_3058_wrong_blob_size_is_an_error() {
        let meta = artifact(MIXED);
        let n = meta.binding_plan.push_constant_total_bytes as usize;
        assert!(matches!(pack_args(&meta, &vec![0; n + 1], &[0, 0]), Err(CudaError::PushConstantSizeMismatch { .. })));
        assert!(matches!(pack_args(&meta, &vec![0; n - 1], &[0, 0]), Err(CudaError::PushConstantSizeMismatch { .. })));
    }

    const TWO: &str = "@kernel @workgroup(32,1,1) fn two(src: readonly_buffer[f32], dst: buffer[f32]) -> void { let g: u32 = gid(0u32); dst[g] = src[g]; return; }";

    fn r(alloc_id: u64, alloc_len: u64, offset: u64, len: u64) -> RangeFacts {
        RangeFacts { alloc_id, alloc_len, offset, len }
    }

    // AT-3059: bind validation.
    #[test]
    fn at_3059_accepts_disjoint_and_overlapping_readonly_views() {
        let meta = artifact(TWO);
        assert!(validate_bindings(&meta, &[r(1, 256, 0, 64), r(2, 256, 0, 64)]).is_ok());
        // Same allocation, disjoint ranges.
        assert!(validate_bindings(&meta, &[r(1, 256, 0, 64), r(1, 256, 64, 64)]).is_ok());
        // Two read-only views of one range are fine: build a kernel with two readonly buffers.
        let ro = artifact("@kernel @workgroup(32,1,1) fn ro(a: readonly_buffer[f32], b: readonly_buffer[f32], c: buffer[f32]) -> void { let g: u32 = gid(0u32); c[g] = a[g] + b[g]; return; }");
        assert!(validate_bindings(&ro, &[r(1, 256, 0, 128), r(1, 256, 64, 128), r(2, 256, 0, 64)]).is_ok());
    }

    #[test]
    fn at_3059_misaligned_offset() {
        let meta = artifact(TWO);
        assert!(matches!(
            validate_bindings(&meta, &[r(1, 256, 4, 64), r(2, 256, 0, 64)]),
            Err(CudaError::MisalignedBindingOffset { binding: 0, offset: 4, required: 16 })
        ));
    }

    #[test]
    fn at_3059_out_of_range() {
        let meta = artifact(TWO);
        assert!(matches!(
            validate_bindings(&meta, &[r(1, 256, 0, 64), r(2, 64, 32, 64)]),
            Err(CudaError::BindingOutOfRange { binding: 1, .. })
        ));
        assert!(matches!(
            validate_bindings(&meta, &[r(1, 256, 0, u64::MAX), r(2, 64, 0, 64)]),
            Err(CudaError::BindingOutOfRange { binding: 0, .. })
        ));
    }

    #[test]
    fn at_3059_overlapping_writable() {
        let meta = artifact(TWO);
        assert!(matches!(
            validate_bindings(&meta, &[r(1, 256, 0, 128), r(1, 256, 64, 128)]),
            Err(CudaError::OverlappingWritableBindings { a: 0, b: 1 })
        ));
    }

    #[test]
    fn at_3059_count_and_element_alignment() {
        let meta = artifact(TWO);
        assert!(matches!(validate_bindings(&meta, &[r(1, 256, 0, 64)]), Err(CudaError::BindingCountMismatch { expected: 2, got: 1 })));
        assert!(matches!(
            validate_bindings(&meta, &[r(1, 256, 0, 62), r(2, 256, 0, 64)]),
            Err(CudaError::BindingElementMisaligned { binding: 0, len: 62, elem: 4 })
        ));
    }

    #[test]
    fn at_3059_vector_bindings_need_a_multiple_of_16() {
        let mut meta = artifact(TWO);
        meta.vector_buffers = vec![0];
        assert!(matches!(
            validate_bindings(&meta, &[r(1, 256, 0, 12), r(2, 256, 0, 64)]),
            Err(CudaError::VectorBindingLengthNotMultipleOf16 { binding: 0, len: 12 })
        ));
        assert!(validate_bindings(&meta, &[r(1, 256, 0, 16), r(2, 256, 0, 64)]).is_ok());
    }

    #[test]
    fn at_3059_vector_bindings_need_a_16_byte_offset_even_without_the_alignment_option() {
        let mut meta = artifact(TWO);
        meta.codegen_options.assume_buffer_align_16 = false;
        meta.vector_buffers = vec![0];
        assert!(matches!(
            validate_bindings(&meta, &[r(1, 256, 4, 16), r(2, 256, 0, 64)]),
            Err(CudaError::MisalignedBindingOffset { binding: 0, offset: 4, required: 16 })
        ));
        // The scalar binding of the same kernel keeps the element alignment.
        assert!(validate_bindings(&meta, &[r(1, 256, 16, 16), r(2, 256, 4, 64)]).is_ok());
    }
}
