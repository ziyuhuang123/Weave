#pragma once

#include <functional>
#include <memory>
#include <mutex>

#define DG_DECLARE_STATIC_VAR_IN_CLASS(cls, name) decltype(cls::name) cls::name

namespace deep_gemm {

template <typename T>
class LazyInit {
public:
    explicit LazyInit(std::function<std::shared_ptr<T>()> factory)
        : factory(std::move(factory)) {}

    T* operator -> () {
        // The JIT drops the GIL around compile/launch, so two threads can reach first
        // use together. A bare check-then-set races on `ptr` and can run the factory
        // twice, building two singletons (each with its own device cache / handle).
        std::call_once(once, [this] { ptr = factory(); });
        return ptr.get();
    }

private:
    std::shared_ptr<T> ptr;
    std::function<std::shared_ptr<T>()> factory;
    std::once_flag once;
};

} // namespace deep_gemm
