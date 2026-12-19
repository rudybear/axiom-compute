//! Command streams: stream-ordered writes, launches and reads, and event timing.

use crate::args::pack_args;
use crate::buffer::{Allocation, DeviceBuffer};
use crate::context::{check_headroom, CudaContext, Inner};
use crate::error::CudaError;
use crate::ffi::{self, Handle};
use crate::module::{BoundInner, BoundKernel, CudaKernel, KernelInner};
use axc_codegen_cuda::CudaParamKind;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);

/// A recorded point in a stream's timeline.
pub struct CudaEvent {
    ctx: Arc<Inner>,
    ev: Handle,
}

// SAFETY: an event handle is only used through the thread-safe driver API, after making its context current.
unsafe impl Send for CudaEvent {}
// SAFETY: as above; the handle is never mutated.
unsafe impl Sync for CudaEvent {}

impl Drop for CudaEvent {
    fn drop(&mut self) {
        if self.ctx.make_current().is_ok() {
            // SAFETY: created by cuEventCreate and destroyed once.
            let rc = unsafe { (self.ctx.driver.event_destroy)(self.ev) };
            let _ = self.ctx.check("cuEventDestroy", rc); // records poisoning; a destructor cannot report
        }
    }
}

/// Nanoseconds between two events of the same device. Waits for `end` to complete.
pub fn elapsed_ns(start: &CudaEvent, end: &CudaEvent) -> Result<u64, CudaError> {
    let ctx = &end.ctx;
    ctx.enter()?;
    // SAFETY: valid events.
    let rc = unsafe { (ctx.driver.event_synchronize)(end.ev) };
    ctx.check("cuEventSynchronize", rc)?;
    let mut ms: f32 = 0.0;
    // SAFETY: valid events and out-pointer.
    let rc = unsafe { (ctx.driver.event_elapsed_time)(&mut ms, start.ev, end.ev) };
    ctx.check("cuEventElapsedTime", rc)?;
    // A negative interval means `end` was recorded before `start` (or the events are from different
    // streams): report it instead of returning a plausible-looking 0 (W7).
    if ms.is_nan() || ms < 0.0 {
        return Err(CudaError::InvalidArgument { what: format!("event interval is {ms} ms; `end` must be recorded after `start`") });
    }
    Ok((f64::from(ms) * 1.0e6) as u64)
}

/// A private non-blocking stream. `Send` and not `Sync`: every method takes `&mut self`.
pub struct CommandStream {
    ctx: Arc<Inner>,
    stream: Handle,
    sync_event: Handle,
    id: u64,
    pending_kernels: Vec<Arc<KernelInner>>,
    pending_allocs: Vec<Arc<Allocation>>,
    completed_waits: u64,
}

// SAFETY: the handles are used through the thread-safe driver API and every method takes `&mut self`.
unsafe impl Send for CommandStream {}

impl CommandStream {
    pub(crate) fn new(ctx: Arc<Inner>) -> Result<CommandStream, CudaError> {
        ctx.enter()?;
        let mut stream: Handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        let rc = unsafe { (ctx.driver.stream_create)(&mut stream, ffi::STREAM_NON_BLOCKING) };
        ctx.check("cuStreamCreate", rc)?;
        let mut ev: Handle = std::ptr::null_mut();
        // The wait event sleeps the host thread and never changes the primary context's flags.
        // SAFETY: valid out-pointer.
        let rc = unsafe { (ctx.driver.event_create)(&mut ev, ffi::EVENT_BLOCKING_NO_TIMING) };
        if let Err(e) = ctx.check("cuEventCreate", rc) {
            // SAFETY: the stream was just created.
            unsafe { (ctx.driver.stream_destroy)(stream) };
            return Err(e);
        }
        Ok(CommandStream {
            ctx,
            stream,
            sync_event: ev,
            id: NEXT_STREAM_ID.fetch_add(1, Ordering::SeqCst),
            pending_kernels: Vec::new(),
            pending_allocs: Vec::new(),
            completed_waits: 0,
        })
    }

    /// This stream's process-unique id (what `BufferBusyOnOtherStream` reports).
    pub fn id(&self) -> u64 {
        self.id
    }

    fn same_device(&self, other: &Arc<Inner>) -> Result<(), CudaError> {
        if self.ctx.ordinal == other.ordinal {
            Ok(())
        } else {
            Err(CudaError::InvalidArgument { what: "buffer or kernel belongs to another device".to_owned() })
        }
    }

    /// Fail if any of `allocs` has pending work on a different stream.
    fn check_not_busy(&self, allocs: &[&Arc<Allocation>]) -> Result<(), CudaError> {
        for a in allocs {
            let cur = a.pending_stream.load(Ordering::SeqCst);
            if cur != 0 && cur != self.id {
                return Err(CudaError::BufferBusyOnOtherStream { buffer: a.ptr, stream: cur });
            }
        }
        Ok(())
    }

    /// Record that this stream has pending work on `a`.
    fn mark(&mut self, a: &Arc<Allocation>) -> Result<(), CudaError> {
        match a.pending_stream.compare_exchange(0, self.id, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => {
                self.pending_allocs.push(a.clone());
                Ok(())
            }
            Err(cur) if cur == self.id => Ok(()),
            Err(cur) => Err(CudaError::BufferBusyOnOtherStream { buffer: a.ptr, stream: cur }),
        }
    }

    /// Everything enqueued so far has completed: drop the keep-alive references and the marks.
    fn clear_pending(&mut self) {
        for a in self.pending_allocs.drain(..) {
            let _ = a.pending_stream.compare_exchange(self.id, 0, Ordering::SeqCst, Ordering::SeqCst);
        }
        self.pending_kernels.clear();
    }

    /// The synchronisation failed twice: the device is in an unknown state and a DMA or kernel may
    /// still reference these. Leak the keep-alives (safe) rather than free them (not safe).
    ///
    /// Consequences, accepted (design section 7.3, R2-W3): each leaked allocation keeps its
    /// `pending_stream` mark, so a handle the caller still holds returns `BufferBusyOnOtherStream` on
    /// every other stream; its bytes never go back to the process allocation cap; and the loaded
    /// modules are never unloaded. This only happens after a failed synchronisation, in practice a
    /// poisoned device, where every later call returns `ContextPoisoned`; restart the process.
    fn leak_pending(&mut self) {
        std::mem::forget(std::mem::take(&mut self.pending_allocs));
        std::mem::forget(std::mem::take(&mut self.pending_kernels));
    }

    /// Number of distinct kernels kept alive for work not yet waited on (test accessor).
    #[doc(hidden)]
    pub fn pending_kernel_count(&self) -> usize {
        self.pending_kernels.len()
    }

    /// Number of host waits on this stream that have completed: one per `submit_and_wait`, `read`
    /// or other call that blocked until the stream's work was done (test accessor).
    #[doc(hidden)]
    pub fn completed_wait_count(&self) -> u64 {
        self.completed_waits
    }

    fn range_check(buf: &DeviceBuffer, offset: u64, len: u64) -> Result<(), CudaError> {
        match offset.checked_add(len) {
            Some(end) if end <= buf.len() => Ok(()),
            _ => Err(CudaError::BindingOutOfRange { binding: 0, offset, len, buffer_len: buf.len() }),
        }
    }

    /// Stream-ordered host-to-device copy. `data` may be reused as soon as this returns.
    pub fn write(&mut self, dst: &DeviceBuffer, offset: u64, data: &[u8]) -> Result<(), CudaError> {
        self.same_device(&dst.alloc.ctx)?;
        Self::range_check(dst, offset, data.len() as u64)?;
        if data.is_empty() {
            return Ok(());
        }
        self.ctx.enter()?;
        self.check_not_busy(&[&dst.alloc])?;
        self.mark(&dst.alloc)?;
        // SAFETY: the range was checked; pageable memory is staged before the call returns.
        let rc = unsafe {
            (self.ctx.driver.memcpy_htod_async)(dst.alloc.ptr + offset, data.as_ptr() as *const std::ffi::c_void, data.len(), self.stream)
        };
        self.ctx.check("cuMemcpyHtoDAsync", rc)
    }

    /// Stream-ordered fill with zero bytes.
    pub fn fill_zero(&mut self, dst: &DeviceBuffer, offset: u64, len: u64) -> Result<(), CudaError> {
        self.same_device(&dst.alloc.ctx)?;
        Self::range_check(dst, offset, len)?;
        if len == 0 {
            return Ok(());
        }
        self.ctx.enter()?;
        self.check_not_busy(&[&dst.alloc])?;
        self.mark(&dst.alloc)?;
        // SAFETY: the range was checked.
        let rc = unsafe { (self.ctx.driver.memset_d8_async)(dst.alloc.ptr + offset, 0, len as usize, self.stream) };
        self.ctx.check("cuMemsetD8Async", rc)
    }

    /// Enqueue one launch of `bound` over `groups` blocks, returning without waiting.
    pub fn dispatch(&mut self, bound: &BoundKernel, groups: [u32; 3], push_constants: &[u8]) -> Result<(), CudaError> {
        let b: &BoundInner = &bound.inner;
        let k: &Arc<KernelInner> = &b.kernel;
        self.same_device(&k.ctx)?;
        self.ctx.enter()?;
        let max = self.ctx.info.max_grid_dim;
        if groups.contains(&0) {
            return Err(CudaError::InvalidArgument { what: "a launch needs at least one block per axis".to_owned() });
        }
        if groups[0] > max[0] || groups[1] > max[1] || groups[2] > max[2] {
            return Err(CudaError::GridExceedsDeviceLimit { requested: groups, max });
        }
        let refs: Vec<&Arc<Allocation>> = b.allocs.iter().collect();
        self.check_not_busy(&refs)?;
        let mut packed = pack_args(&k.meta, push_constants, &b.ptrs)?;
        let mut ptrs = packed.pointers();
        debug_assert_eq!(ptrs.len(), k.meta.param_order.len());
        debug_assert!(k.meta.param_order.iter().all(|p| matches!(p, CudaParamKind::Buffer { .. } | CudaParamKind::Scalar { .. })));
        for a in &b.allocs {
            self.mark(a)?;
        }
        let wg = k.meta.workgroup_size;
        // SAFETY: `ptrs` points into `packed`, which outlives the call (the driver copies the
        // argument values during the call); the function belongs to the current context.
        let rc = unsafe {
            (self.ctx.driver.launch_kernel)(k.func, groups[0], groups[1], groups[2], wg[0], wg[1], wg[2], 0, self.stream, ptrs.as_mut_ptr(), std::ptr::null_mut())
        };
        self.ctx.check("cuLaunchKernel", rc)?;
        // Keep the module alive until the work has completed. De-duplicate by the identity of an Arc this
        // list itself holds: an Arc held here cannot have its address reused, unlike a remembered raw
        // address, which let a module unload under a queued launch (B2).
        if !self.pending_kernels.iter().any(|p| Arc::ptr_eq(p, k)) {
            self.pending_kernels.push(k.clone());
        }
        Ok(())
    }

    /// Record a timing event on this stream.
    pub fn timestamp(&mut self) -> Result<CudaEvent, CudaError> {
        self.ctx.enter()?;
        let mut ev: Handle = std::ptr::null_mut();
        // SAFETY: valid out-pointer.
        let rc = unsafe { (self.ctx.driver.event_create)(&mut ev, ffi::EVENT_DEFAULT) };
        self.ctx.check("cuEventCreate", rc)?;
        let event = CudaEvent { ctx: self.ctx.clone(), ev };
        // SAFETY: valid event and stream.
        let rc = unsafe { (self.ctx.driver.event_record)(ev, self.stream) };
        self.ctx.check("cuEventRecord", rc)?;
        Ok(event)
    }

    fn wait(&mut self) -> Result<(), CudaError> {
        // SAFETY: valid event and stream.
        let rc = unsafe { (self.ctx.driver.event_record)(self.sync_event, self.stream) };
        let r = self.ctx.check("cuEventRecord", rc).and_then(|()| {
            // SAFETY: valid event; the host thread sleeps until it completes.
            let rc = unsafe { (self.ctx.driver.event_synchronize)(self.sync_event) };
            self.ctx.check("cuEventSynchronize", rc)
        });
        match r {
            Ok(()) => {
                self.clear_pending();
                self.completed_waits += 1;
                Ok(())
            }
            Err(first) => {
                // The event could not tell us. Ask the stream itself before releasing anything.
                // SAFETY: valid stream.
                let rc = unsafe { (self.ctx.driver.stream_synchronize)(self.stream) };
                match self.ctx.check("cuStreamSynchronize", rc) {
                    Ok(()) => {
                        // The stream is idle: the work finished, so the keep-alives can go.
                        self.clear_pending();
                    }
                    Err(_) => {
                        // `check` has poisoned the device if the error was sticky. Work may still be
                        // running, so the buffers and modules are leaked rather than freed.
                        self.leak_pending();
                    }
                }
                Err(first)
            }
        }
    }

    /// Wait for everything enqueued on this stream.
    pub fn submit_and_wait(&mut self) -> Result<(), CudaError> {
        self.ctx.enter()?;
        self.wait()
    }

    /// Stream-ordered device-to-host copy: enqueued after all prior work, then waited for.
    ///
    /// Residual unsoundness (design section 7.3, R2-W3): if the wait fails and the fallback
    /// `cuStreamSynchronize` fails too, `out` is released to the caller while a DMA may still target
    /// it. That is only reachable on a device that has already faulted (every later call returns
    /// `ContextPoisoned`); do not trust or reuse `out` after an `Err` from this method, and restart
    /// the process.
    pub fn read(&mut self, src: &DeviceBuffer, offset: u64, out: &mut [u8]) -> Result<(), CudaError> {
        self.same_device(&src.alloc.ctx)?;
        Self::range_check(src, offset, out.len() as u64)?;
        self.ctx.enter()?;
        self.check_not_busy(&[&src.alloc])?;
        if !out.is_empty() {
            self.mark(&src.alloc)?;
            // SAFETY: the range was checked and `out` stays borrowed until the wait below ends.
            let rc = unsafe {
                (self.ctx.driver.memcpy_dtoh_async)(out.as_mut_ptr() as *mut std::ffi::c_void, src.alloc.ptr + offset, out.len(), self.stream)
            };
            if let Err(e) = self.ctx.check("cuMemcpyDtoHAsync", rc) {
                // Make sure the copy is not still writing into `out` if the call half-failed.
                let _ = self.wait();
                return Err(e);
            }
        }
        self.wait()
    }
}

impl Drop for CommandStream {
    fn drop(&mut self) {
        if self.ctx.make_current().is_ok() {
            // Wait first: the pending list holds the last references to buffers and modules.
            // SAFETY: valid stream; a destructor cannot report, but `check` records a sticky error.
            let rc = unsafe { (self.ctx.driver.stream_synchronize)(self.stream) };
            if self.ctx.check("cuStreamSynchronize", rc).is_ok() {
                self.clear_pending();
            } else {
                self.leak_pending();
            }
            // SAFETY: created in `new`, destroyed once.
            unsafe {
                let rc = (self.ctx.driver.event_destroy)(self.sync_event);
                let _ = self.ctx.check("cuEventDestroy", rc);
                let rc = (self.ctx.driver.stream_destroy)(self.stream);
                let _ = self.ctx.check("cuStreamDestroy", rc);
            }
        } else {
            // The context cannot be made current, so nothing can be waited for: leak, do not free.
            self.leak_pending();
        }
    }
}

fn cap_overflow() -> CudaError {
    CudaError::AllocationCapExceeded {
        requested: u64::MAX,
        live: crate::context::process_live_alloc_bytes(),
        cap: crate::context::process_alloc_cap(),
    }
}

/// Buffer sizes for `dispatch_once` (each rounded up to 16 bytes) with their device total and the host
/// total of the outputs, all with checked arithmetic: an overflow is `AllocationCapExceeded`.
pub(crate) fn dispatch_sizes(input_lens: &[u64], output_sizes: &[u64]) -> Result<(Vec<u64>, u64, u64), CudaError> {
    let mut sizes = Vec::with_capacity(input_lens.len());
    let (mut device_total, mut host_out) = (0u64, 0u64);
    for (&len, &out) in input_lens.iter().zip(output_sizes) {
        let s = len.max(out).max(1).checked_add(15).ok_or_else(cap_overflow)? / 16 * 16;
        device_total = device_total.checked_add(s).ok_or_else(cap_overflow)?;
        host_out = host_out.checked_add(out).ok_or_else(cap_overflow)?;
        sizes.push(s);
    }
    Ok((sizes, device_total, host_out))
}

impl CudaContext {
    /// Run one kernel on host-side inputs and return the outputs. Mirrors `VulkanContext`'s
    /// `dispatch`: buffer `i` is allocated at the larger of `inputs[i].len()` and
    /// `output_sizes[i]` (rounded up to 16 bytes), filled from `inputs[i]` (the rest zero),
    /// and `output_sizes[i]` bytes of it are returned after the launch.
    pub fn dispatch_once(
        &self,
        k: &CudaKernel,
        grid: [u32; 3],
        inputs: &[&[u8]],
        output_sizes: &[u64],
        push_constants: &[u8],
    ) -> Result<Vec<Vec<u8>>, CudaError> {
        let n = k.inner.meta.binding_plan.buffers.len();
        if inputs.len() != n || output_sizes.len() != n {
            return Err(CudaError::BindingCountMismatch { expected: n, got: inputs.len().min(output_sizes.len()) });
        }
        let input_lens: Vec<u64> = inputs.iter().map(|i| i.len() as u64).collect();
        // CU2 fix W2: the same length rule as the Vulkan runtime (`max(input, output)` per binding,
        // a multiple of 16 for a vector buffer), checked BEFORE the sizes are rounded up to 16, so
        // that a 20-byte `vload4` input is refused here as it is there.
        for &b in &k.inner.meta.vector_buffers {
            let i = b as usize;
            let len: u64 = input_lens.get(i).copied().unwrap_or(0).max(output_sizes.get(i).copied().unwrap_or(0));
            if !len.is_multiple_of(16) {
                return Err(CudaError::VectorBindingLengthNotMultipleOf16 { binding: b, len });
            }
        }
        // Device buffers, and the output vectors on the host. Overflow is a cap violation, not a wrap (W8).
        let (sizes, device_total, host_out) = dispatch_sizes(&input_lens, output_sizes)?;
        check_headroom(device_total.checked_add(host_out).ok_or_else(cap_overflow)?)?;
        let bufs: Vec<DeviceBuffer> = sizes.iter().map(|&s| self.alloc(s)).collect::<Result<_, _>>()?;
        let ranges: Vec<crate::buffer::BufferRange<'_>> = bufs.iter().map(crate::buffer::BufferRange::whole).collect();
        let bound = k.bind(&ranges)?;
        let mut stream = self.command_stream()?;
        for (i, b) in bufs.iter().enumerate() {
            stream.fill_zero(b, 0, b.len())?;
            stream.write(b, 0, inputs[i])?;
        }
        stream.dispatch(&bound, grid, push_constants)?;
        let mut outs: Vec<Vec<u8>> = Vec::with_capacity(n);
        for (i, b) in bufs.iter().enumerate() {
            let mut v = vec![0u8; output_sizes[i] as usize];
            stream.read(b, 0, &mut v)?;
            outs.push(v);
        }
        stream.submit_and_wait()?;
        Ok(outs)
    }
}

impl CommandStream {
    pub(crate) fn context_inner(&self) -> Arc<Inner> {
        self.ctx.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // W8: sizes that overflow u64 are a cap violation, not a wrap to a small allocation.
    #[test]
    fn w8_dispatch_sizes_overflow_is_allocation_cap_exceeded() {
        let big = 1u64 << 63;
        assert!(matches!(dispatch_sizes(&[0, 0], &[big, big]), Err(CudaError::AllocationCapExceeded { .. })));
        assert!(matches!(dispatch_sizes(&[0], &[u64::MAX]), Err(CudaError::AllocationCapExceeded { .. })));
        let (sizes, dev, host) = dispatch_sizes(&[1, 17], &[0, 4]).unwrap();
        assert_eq!(sizes, vec![16, 32]);
        assert_eq!((dev, host), (48, 4));
    }
}
