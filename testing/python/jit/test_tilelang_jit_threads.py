"""Compile and run kernels from several Python threads at once.

On a free-threaded interpreter the threads below execute Python code in
parallel. With the GIL they still interleave, and every FFI call and compiler
subprocess runs in parallel, so the tests are meaningful on both builds.

The CPU cases need only a host C++ compiler. They also run against the
free-threaded wheels in the wheel workflow, from a copy of this file outside
the repository, so the file must not depend on ``conftest.py``.
"""

import os
import subprocess
import sys
import sysconfig
import threading

import pytest
import torch

import tilelang
import tilelang.language as T
import tilelang.testing

NUM_THREADS = 8

# (target, execution_backend). The CPU target goes through the Cython wrapper.
CUDA_BACKENDS = [
    pytest.param("cuda", "tvm_ffi", id="cuda-tvm_ffi", marks=tilelang.testing.requires_cuda.marks()),
    pytest.param("cuda", "cython", id="cuda-cython", marks=tilelang.testing.requires_cuda.marks()),
]
BACKENDS = [pytest.param("c", "cython", id="cpu-cython"), *CUDA_BACKENDS]


def _run_in_threads(worker, num_threads=NUM_THREADS):
    """Run ``worker(index)`` in ``num_threads`` threads that start together."""
    barrier = threading.Barrier(num_threads)
    results = [None] * num_threads
    errors = []

    def run(index):
        try:
            barrier.wait()
            results[index] = worker(index)
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(index,)) for index in range(num_threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    return results


def _device(target):
    return "cuda" if target == "cuda" else "cpu"


def _make_scale_add(target, execution_backend):
    """Return a lazy factory of ``C = A * alpha + B`` kernels with its own caches."""

    @tilelang.jit(out_idx=[-1], target=target, execution_backend=execution_backend)
    def scale_add(N, alpha, block=64):
        @T.prim_func
        def main(
            A: T.Tensor((N,), T.float32),
            B: T.Tensor((N,), T.float32),
            C: T.Tensor((N,), T.float32),
        ):
            with T.Kernel(T.ceildiv(N, block), threads=block) as bx:
                for i in T.Parallel(block):
                    idx = bx * block + i
                    if idx < N:
                        C[idx] = A[idx] * alpha + B[idx]

        return main

    return scale_add


def _check_scale_add(kernel, size, alpha, device):
    a = torch.randn(size, device=device)
    b = torch.randn(size, device=device)
    torch.testing.assert_close(kernel(a, b), a * alpha + b)


def test_import_keeps_gil_disabled():
    """A free-threaded interpreter enables the GIL when it loads an extension module that needs it."""
    if not sysconfig.get_config_var("Py_GIL_DISABLED"):
        pytest.skip("requires a free-threaded interpreter")
    # A fresh interpreter: other tests in this process may have loaded the
    # Ascend or PTO extension modules, which do enable the GIL.
    env = {key: value for key, value in os.environ.items() if key != "PYTHON_GIL"}
    code = "import sys, tilelang; assert not sys._is_gil_enabled()"
    subprocess.run([sys.executable, "-W", "error::RuntimeWarning", "-c", code], check=True, env=env)


@pytest.mark.parametrize("target,execution_backend", BACKENDS)
def test_threads_compile_and_run_distinct_kernels(target, execution_backend):
    scale_add = _make_scale_add(target, execution_backend)
    device = _device(target)

    def worker(index):
        size = 1000 + 64 * index
        alpha = index + 2
        kernel = scale_add(size, alpha)
        _check_scale_add(kernel, size, alpha, device)
        return kernel

    kernels = _run_in_threads(worker)
    assert len({id(kernel) for kernel in kernels}) == NUM_THREADS


@pytest.mark.parametrize("target,execution_backend", BACKENDS)
def test_threads_request_the_same_kernel(target, execution_backend):
    """Racing first requests for one specialization all get a kernel that computes it."""
    scale_add = _make_scale_add(target, execution_backend)
    device = _device(target)

    def worker(index):
        kernel = scale_add(1000, 3)
        _check_scale_add(kernel, 1000, 3, device)

    _run_in_threads(worker)
    assert scale_add(1000, 3) is scale_add(1000, 3)


@pytest.mark.parametrize("target,execution_backend", BACKENDS)
def test_threads_share_one_kernel(target, execution_backend):
    """One compiled kernel is called from every thread, including its first call."""
    scale_add = _make_scale_add(target, execution_backend)
    device = _device(target)
    kernel = scale_add(1000, 3)

    def worker(index):
        for _ in range(20):
            _check_scale_add(kernel, 1000, 3, device)

    _run_in_threads(worker)


@pytest.mark.parametrize("target,execution_backend", BACKENDS)
def test_threads_look_up_cached_kernels(target, execution_backend):
    """A factory lookup returns the kernel for its own arguments while others look up theirs."""
    scale_add = _make_scale_add(target, execution_backend)
    sizes = [1000 + 64 * index for index in range(4)]
    for size in sizes:
        scale_add(size, 3)

    def worker(index):
        for step in range(2000):
            size = sizes[(index + step) % len(sizes)]
            kernel = scale_add(size, 3)
            assert int(kernel.prim_func.buffer_map[kernel.prim_func.params[0]].shape[0]) == size

    _run_in_threads(worker)


@pytest.mark.parametrize("target,execution_backend", BACKENDS)
def test_threads_first_call_of_eager_kernel(target, execution_backend):
    """The first calls of an eager kernel arrive together, with two different shapes."""
    device = _device(target)

    @tilelang.jit(target=target, execution_backend=execution_backend)
    def scale_add(A, B, alpha: int = 3, block: int = 64):
        N = T.const("N")
        A: T.Tensor[[N], T.float32]
        B: T.Tensor[[N], T.float32]
        C = T.empty((N,), T.float32)
        with T.Kernel(T.ceildiv(N, block), threads=block) as bx:
            for i in T.Parallel(block):
                idx = bx * block + i
                if idx < N:
                    C[idx] = A[idx] * alpha + B[idx]
        return C

    def worker(index):
        size = 1000 + 64 * (index % 2)
        for _ in range(5):
            a = torch.randn(size, device=device)
            b = torch.randn(size, device=device)
            torch.testing.assert_close(scale_add(a, b), a * 3 + b)

    _run_in_threads(worker)


@pytest.mark.parametrize("target,execution_backend", CUDA_BACKENDS)
def test_threads_compile_and_run_gemm(target, execution_backend):
    """GEMM lowering calls back into Python from the compiler, here from every thread."""

    @tilelang.jit(out_idx=[-1], target=target, execution_backend=execution_backend)
    def matmul(M, N, K, block_M=64, block_N=64, block_K=32, dtype=T.float16, accum_dtype=T.float32):
        @T.prim_func
        def main(
            A: T.Tensor((M, K), dtype),
            B: T.Tensor((K, N), dtype),
            C: T.Tensor((M, N), dtype),
        ):
            with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=128) as (bx, by):
                A_shared = T.alloc_shared((block_M, block_K), dtype)
                B_shared = T.alloc_shared((block_K, block_N), dtype)
                C_local = T.alloc_fragment((block_M, block_N), accum_dtype)
                T.clear(C_local)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                    T.copy(A[by * block_M, k * block_K], A_shared)
                    T.copy(B[k * block_K, bx * block_N], B_shared)
                    T.gemm(A_shared, B_shared, C_local)
                T.copy(C_local, C[by * block_M, bx * block_N])

        return main

    def worker(index):
        m = 128 + 64 * index
        kernel = matmul(m, 256, 128)
        a = torch.randn(m, 128, device="cuda").half()
        b = torch.randn(128, 256, device="cuda").half()
        torch.testing.assert_close(kernel(a, b), a @ b, rtol=1e-2, atol=1e-2)

    _run_in_threads(worker)


if __name__ == "__main__":
    tilelang.testing.main()
