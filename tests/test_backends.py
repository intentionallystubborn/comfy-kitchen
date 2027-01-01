import pytest
import torch

import comfy_kitchen as ck
from comfy_kitchen.exceptions import (
    BackendNotFoundError,
    BackendNotImplementedError,
    NoCapableBackendError,
)


class TestBackendSystem:
    def test_list_backends(self):
        import comfy_kitchen as ck

        backends = ck.list_backends()

        assert isinstance(backends, dict)
        assert "eager" in backends
        assert "cuda" in backends
        assert "triton" in backends
        assert "ascend" in backends

        # Eager backend should always be available
        assert backends["eager"]["available"] is True
        assert "capabilities" in backends["eager"]

    def test_backend_priority(self):
        import comfy_kitchen as ck

        ck.set_backend_priority(["eager", "cuda", "triton"])
        ck.set_backend_priority(["cuda", "triton", "eager"])

    def test_disable_enable_backend(self):
        import comfy_kitchen as ck

        # Disable triton
        ck.disable_backend("triton")
        backends = ck.list_backends()
        assert backends["triton"]["disabled"] is True

        # Re-enable
        ck.enable_backend("triton")
        backends = ck.list_backends()
        assert backends["triton"]["disabled"] is False

    def test_int8_capabilities_listed(self):
        """Test that int8 operations are listed in backend capabilities."""
        import comfy_kitchen as ck

        backends = ck.list_backends()

        # Check eager
        eager_caps = backends["eager"]["capabilities"]
        assert "int8_linear" in eager_caps
        assert "quantize_int8_tensorwise" in eager_caps
        assert "quantize_int8_rowwise" in eager_caps
        assert "dequantize_int8_simple" in eager_caps

        # Check cuda (if available)
        if backends["cuda"]["available"]:
            cuda_caps = backends["cuda"]["capabilities"]
            assert "int8_linear" in cuda_caps

        if backends["ascend"]["available"]:
            ascend_caps = backends["ascend"]["capabilities"]
            assert {
                "dequantize_int8_simple",
                "dequantize_int8_simple_dtype",
            }.issubset(ascend_caps)

    def test_backend_context_manager_override(self, small_tensor):
        """Test that use_backend context manager correctly overrides backend selection."""
        import comfy_kitchen as ck

        scale = torch.tensor([1.0], device=small_tensor.device)

        with ck.use_backend("eager"):
            result = ck.quantize_per_tensor_fp8(small_tensor, scale)

        assert isinstance(result, torch.Tensor)
        assert result.shape == small_tensor.shape


class TestBackendExceptions:
    """Tests for backend exception handling."""

    def test_backend_not_found_error_unregistered(self):
        """Test BackendNotFoundError when requesting unregistered backend."""
        with (
            pytest.raises(BackendNotFoundError, match="not_a_real_backend"),
            ck.use_backend("not_a_real_backend"),
        ):
            pass

    def test_backend_not_found_error_disabled(self):
        """Test BackendNotFoundError when backend is disabled."""
        # Disable eager backend temporarily
        ck.disable_backend("eager")
        try:
            with pytest.raises(BackendNotFoundError, match="disabled"), ck.use_backend("eager"):
                pass
        finally:
            # Re-enable for other tests
            ck.enable_backend("eager")

    def test_backend_not_implemented_error(self):
        """Test BackendNotImplementedError when backend doesn't implement function."""
        # Request a function that doesn't exist from eager backend
        with pytest.raises(BackendNotImplementedError, match="nonexistent_function"):
            ck.registry.get_implementation("nonexistent_function", backend="eager")

    def test_no_capable_backend_error(self):
        """Test NoCapableBackendError when no backend implements function."""
        with pytest.raises(NoCapableBackendError, match="totally_fake_function"):
            ck.registry.get_implementation("totally_fake_function")

    def test_backend_not_found_error_attributes(self):
        """Test BackendNotFoundError has correct attributes."""
        try:
            with ck.use_backend("fake_backend"):
                pass
        except BackendNotFoundError as e:
            assert e.backend_name == "fake_backend"

    def test_backend_not_implemented_error_attributes(self):
        """Test BackendNotImplementedError has correct attributes."""
        try:
            ck.registry.get_implementation("fake_func", backend="eager")
        except BackendNotImplementedError as e:
            assert e.backend_name == "eager"
            assert e.func_name == "fake_func"

    def test_no_capable_backend_error_attributes(self):
        """Test NoCapableBackendError has correct attributes."""
        try:
            ck.registry.get_implementation("fake_function_xyz")
        except NoCapableBackendError as e:
            assert e.func_name == "fake_function_xyz"
            assert isinstance(e.failures, dict)


class TestDispatchCache:
    """Tests for BackendRegistry dispatch validation caching."""

    def test_cache_hit_skips_validation(self, monkeypatch):
        import sys
        from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint
        from comfy_kitchen.registry import BackendRegistry

        reg_mod = sys.modules["comfy_kitchen.registry"]

        reg = BackendRegistry()

        class Mod:
            @staticmethod
            def op(**kwargs):
                return "ok"

        reg.register(
            "eager",
            Mod,
            {"op": FunctionConstraints(params={"x": ParamConstraint(dtypes=frozenset({torch.float32}))})},
        )
        calls = 0
        orig = reg_mod.validate_function_call

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(reg_mod, "validate_function_call", counted)
        kw = {"x": torch.zeros(4, dtype=torch.float32)}
        reg.get_implementation("op", kwargs=kw)
        assert calls == 1
        reg.get_implementation("op", kwargs=kw)
        reg.get_capable_backend("op", kwargs=kw)
        assert calls == 1

    def test_cache_invalidation_and_override(self):
        from comfy_kitchen.constraints import FunctionConstraints
        from comfy_kitchen.registry import BackendRegistry

        reg = BackendRegistry()

        class ModA:
            @staticmethod
            def op(**kwargs):
                return "a"

        class ModB:
            @staticmethod
            def op(**kwargs):
                return "b"

        reg.register("a", ModA, {"op": FunctionConstraints()})
        reg.register("b", ModB, {"op": FunctionConstraints()})
        reg.set_priority(["a", "b"])

        kw = {"x": torch.zeros(2, dtype=torch.float32)}
        assert reg.get_implementation("op", kwargs=kw)() == "a"
        with reg.use_backend("b"):
            assert reg.get_implementation("op", kwargs=kw)() == "b"
        assert reg.get_implementation("op", kwargs=kw)() == "a"

        reg.disable("a")
        assert reg.get_implementation("op", kwargs=kw)() == "b"
        reg.enable("a")
        assert reg.get_implementation("op", kwargs=kw)() == "a"

        reg.set_priority(["b", "a"])
        assert reg.get_implementation("op", kwargs=kw)() == "b"

        class ModB2:
            @staticmethod
            def op(**kwargs):
                return "b2"

        reg.register("b", ModB2, {"op": FunctionConstraints()})
        assert reg.get_implementation("op", kwargs=kw)() == "b2"

    def test_cache_key_distinguishes_types_and_never_caches_failures(self):
        from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint
        from comfy_kitchen.registry import BackendRegistry

        reg = BackendRegistry()

        class Mod:
            @staticmethod
            def op(**kwargs):
                return "ok"

        reg.register(
            "eager",
            Mod,
            {
                "op": FunctionConstraints(
                    params={
                        "x": ParamConstraint(dtypes=frozenset({torch.float32})),
                        "flag": ParamConstraint(dtypes=frozenset({bool})),
                    }
                )
            },
        )
        assert reg.get_implementation("op", kwargs={"x": torch.zeros(2), "flag": True})() == "ok"
        with pytest.raises(NoCapableBackendError):
            reg.get_implementation("op", kwargs={"x": torch.zeros(2), "flag": 1})
        with pytest.raises(NoCapableBackendError):
            reg.get_implementation("op", kwargs={"x": torch.zeros(2, dtype=torch.float16), "flag": True})
        assert reg.get_implementation("op", kwargs={"x": None, "flag": True})() == "ok"
        assert len(reg._dispatch_cache) == 2

        # Non-contiguous last dim should not collide with contiguous tensor
        t_contig = torch.zeros(4, 4, dtype=torch.float32)
        t_noncontig = t_contig.t()
        reg.get_implementation("op", kwargs={"x": t_contig, "flag": True})
        reg.get_implementation("op", kwargs={"x": t_noncontig, "flag": True})
        assert len(reg._dispatch_cache) == 4

    def test_cache_key_supports_primitive_lists_and_tuples(self, monkeypatch):
        import sys
        from comfy_kitchen.constraints import FunctionConstraints, ParamConstraint
        from comfy_kitchen.registry import BackendRegistry, _kwargs_cache_key

        reg_mod = sys.modules["comfy_kitchen.registry"]
        reg = BackendRegistry()

        class Mod:
            @staticmethod
            def op(**kwargs):
                return "ok"

        reg.register(
            "eager",
            Mod,
            {"op": FunctionConstraints(params={"x": ParamConstraint(dtypes=frozenset({torch.float32}))})},
        )
        calls = 0
        orig = reg_mod.validate_function_call

        def counted(*args, **kwargs):
            nonlocal calls
            calls += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(reg_mod, "validate_function_call", counted)
        kw_list = {"x": torch.zeros(2, dtype=torch.float32), "kernel_size": [3, 7, 7], "is_causal": [False, False, False]}
        reg.get_implementation("op", kwargs=kw_list)
        reg.get_implementation("op", kwargs=kw_list)
        assert calls == 1

        k_list_bool = _kwargs_cache_key({"a": [True]})
        k_list_int = _kwargs_cache_key({"a": [1]})
        k_tuple_bool = _kwargs_cache_key({"a": (True,)})
        assert k_list_bool is not None
        assert k_list_bool != k_list_int
        assert k_list_bool != k_tuple_bool
        assert _kwargs_cache_key({"a": [float("nan")]}) is None
        assert _kwargs_cache_key({"a": [object()]}) is None

    def test_get_implementation_miss_computes_key_once(self, monkeypatch):
        import sys
        from comfy_kitchen.constraints import FunctionConstraints
        from comfy_kitchen.registry import BackendRegistry

        reg_mod = sys.modules["comfy_kitchen.registry"]
        reg = BackendRegistry()

        class Mod:
            @staticmethod
            def op(**kwargs):
                return "ok"

        reg.register("eager", Mod, {"op": FunctionConstraints()})
        key_calls = 0
        orig = reg_mod._kwargs_cache_key

        def counted(kwargs):
            nonlocal key_calls
            key_calls += 1
            return orig(kwargs)

        monkeypatch.setattr(reg_mod, "_kwargs_cache_key", counted)
        reg.get_implementation("op", kwargs={"x": torch.zeros(2, dtype=torch.float32)})
        assert key_calls == 1

    def test_direct_dispatch_bypass_respects_modes_and_subclasses(self):
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.overrides import TorchFunctionMode

        plain = torch.zeros(2, dtype=torch.float32)
        assert ck._can_bypass_torch_ops(plain) is True
        assert ck._can_bypass_torch_ops(plain, None) is True

        param = torch.nn.Parameter(plain)
        assert ck._can_bypass_torch_ops(param) is False

        class DummySubclass(torch.Tensor):
            pass

        sub = DummySubclass(plain)
        assert ck._can_bypass_torch_ops(sub) is False

        with FakeTensorMode():
            fake = torch.zeros(2, dtype=torch.float32)
            assert ck._can_bypass_torch_ops(fake) is False

        class NoOpMode(TorchFunctionMode):
            def __torch_function__(self, func, types, args=(), kwargs=None):
                return func(*args, **(kwargs or {}))

        with NoOpMode():
            assert ck._can_bypass_torch_ops(plain) is False
