"""Import-only stand-in for ``triton`` on s390x, where no triton build exists.

SGLang imports triton unconditionally while ``import sglang`` runs
(``sglang/srt/utils/common.py`` and about 60 kernel modules), before any
platform plugin is discovered, so the stand-in has to be an importable package
rather than a runtime patch. It makes kernel *definitions* import; Spyre never
launches a Triton kernel, and torch's ``has_triton()`` stays False because
``"cpu" not in triton.backends.backends`` and no CUDA device exists.

Adapted from the triton half of SGLang 0.5.21's ``sglang/_platform_stubs.py``
(e00930c5489053f26d86b179cee0d087f846acbb, Apache-2.0), which SGLang installs
only on Apple Silicon. Keep the two in step when the SGLang pin moves.
"""

from __future__ import annotations

import importlib.machinery
import sys
import types


class _StubBase:
    """Base for stub classes that external code subclasses."""

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)


class _MockModule(types.ModuleType):
    """A module whose unknown attributes are child mocks (or stub classes for
    CamelCase names) and which acts as a pass-through decorator when called."""

    def __init__(self, name: str):
        super().__init__(name)
        self.__path__: list[str] = []
        self.__package__ = name
        self.__file__ = __file__
        self.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)

    def __getattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        full = f"{self.__name__}.{name}"
        if full in sys.modules:
            return sys.modules[full]
        if name[0:1].isupper():
            stub_cls = type(name, (_StubBase,), {"__module__": self.__name__})
            setattr(self, name, stub_cls)
            return stub_cls
        child = _MockModule(full)
        sys.modules[full] = child
        setattr(self, name, child)
        return child

    def __call__(self, *args, **kwargs):
        # @triton.jit
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        # @triton.jit(...), @triton.autotune(...), @triton.heuristics(...)
        def _decorator(fn):
            return fn

        return _decorator

    def __instancecheck__(self, instance):
        return False

    def __contains__(self, item):
        return False

    def __iter__(self):
        return iter([])

    def __len__(self):
        return 0

    def __bool__(self):
        return False

    def __repr__(self):
        return f"<triton-stub {self.__name__!r}>"


class _TritonFinder:
    """Serve any ``import triton.<sub>`` not built below as a mock module."""

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith("triton."):
            return None
        if fullname in sys.modules:
            return getattr(sys.modules[fullname], "__spec__", None)
        mod = _make_mock(fullname)
        parent_name, child_name = fullname.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, child_name, mod)
        return mod.__spec__


def _make_mock(name: str) -> _MockModule:
    mod = _MockModule(name)
    sys.modules[name] = mod
    return mod


def _cdiv(a: int, b: int) -> int:
    return -(a // -b)


def _next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length() if n > 0 else 1


def _triton_key() -> str:
    return "triton-stub"


class _Config:
    """Stand-in for ``triton.Config`` in ``@triton.autotune(configs=[...])``."""

    def __init__(self, kwargs=None, num_warps=4, num_stages=2, **extra):
        self.kwargs = kwargs or {}
        self.num_warps = num_warps
        self.num_stages = num_stages


class _constexpr:
    """Stand-in for ``tl.constexpr`` as an annotation and value wrapper."""

    def __init__(self, value=None):
        self.value = value

    def __repr__(self):
        return f"constexpr({self.value!r})"


def _build() -> _MockModule:
    if not any(isinstance(f, _TritonFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _TritonFinder())

    triton = _make_mock("triton")
    triton.__version__ = "3.0.0"
    triton.cdiv = _cdiv
    triton.next_power_of_2 = _next_power_of_2
    triton.Config = _Config

    tl = _make_mock("triton.language")
    tl.constexpr = _constexpr
    triton.language = tl
    extra = _make_mock("triton.language.extra")
    tl.extra = extra
    extra.libdevice = _make_mock("triton.language.extra.libdevice")

    runtime = _make_mock("triton.runtime")
    triton.runtime = runtime
    jit_mod = _make_mock("triton.runtime.jit")

    class _JITFunction:
        pass

    class _KernelInterface(_StubBase):
        pass

    jit_mod.JITFunction = _JITFunction
    jit_mod.KernelInterface = _KernelInterface
    runtime.jit = jit_mod

    cache_mod = _make_mock("triton.runtime.cache")
    cache_mod.triton_key = _triton_key
    runtime.cache = cache_mod

    # torch 2.13's Inductor imports these as exception classes once
    # ``import triton`` succeeds.
    autotuner = _make_mock("triton.runtime.autotuner")

    class _OutOfResources(Exception):
        pass

    class _PTXASError(Exception):
        pass

    autotuner.OutOfResources = _OutOfResources
    autotuner.PTXASError = _PTXASError
    runtime.autotuner = autotuner
    runtime.driver = _make_mock("triton.runtime.driver")

    compiler_root = _make_mock("triton.compiler")

    class _CompiledKernel(_StubBase):
        pass

    compiler_root.CompiledKernel = _CompiledKernel
    compiler_impl = _make_mock("triton.compiler.compiler")

    class _ASTSource(_StubBase):
        pass

    compiler_impl.ASTSource = _ASTSource
    compiler_impl.triton_key = _triton_key
    compiler_root.compiler = compiler_impl
    triton.compiler = compiler_root

    triton.testing = _make_mock("triton.testing")
    tools = _make_mock("triton.tools")
    triton.tools = tools
    tools.tensor_descriptor = _make_mock("triton.tools.tensor_descriptor")

    backends = _make_mock("triton.backends")
    triton.backends = backends
    compiler = _make_mock("triton.backends.compiler")

    class _GPUTarget(_StubBase):
        pass

    compiler.GPUTarget = _GPUTarget
    backends.compiler = compiler
    return triton


# The import system returns sys.modules["triton"] once this file finishes, so
# the mock replaces this module for every importer.
_build()
