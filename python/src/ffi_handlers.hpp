#pragma once
// What the handlers of the XLA FFI targets share (rl_jax_bindings.cpp: environments and expansions,
// rl_row_jax_bindings.cpp: the goals of rows, encoding_jax_bindings.cpp: encoders, encoding_wl_jax_bindings.cpp: the
// Weisfeiler-Leman refinement): how the body of one runs and how it fails.

#include "xla/ffi/api/ffi.h"

#include <cfenv>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace mymyr::python
{
/// The failure of a call for its arguments. No std::invalid_argument, which the encoders and expanders throw for the
/// contents of rows: a handler may report those in the results.
struct FfiFailure : std::runtime_error
{
    using std::runtime_error::runtime_error;
};

/// The default floating-point environment for a scope. The threads in which XLA runs CPU handlers take denormal numbers
/// for zero, so that the numeric functions of a task would have other values there than on the host and on a device. The
/// threads that a handler starts inherit the environment.
class DefaultFloats
{
public:
    DefaultFloats() noexcept
    {
        std::fegetenv(&m_previous);
        std::fesetenv(FE_DFL_ENV);
    }
    ~DefaultFloats() { std::fesetenv(&m_previous); }
    DefaultFloats(const DefaultFloats&) = delete;
    DefaultFloats& operator=(const DefaultFloats&) = delete;

private:
    std::fenv_t m_previous;
};

/// Runs the body of a handler with the arithmetic of the host and turns its exceptions into an ffi::Error.
template<class F>
xla::ffi::Error guarded(F&& f)
{
    const DefaultFloats floats;
    try
    {
        std::forward<F>(f)();
        return xla::ffi::Error::Success();
    }
    catch (const FfiFailure& x)
    {
        return xla::ffi::Error::InvalidArgument(x.what());
    }
    catch (const std::invalid_argument& x)
    {
        return xla::ffi::Error::InvalidArgument(x.what());
    }
    catch (const std::exception& x)
    {
        return xla::ffi::Error::Internal(x.what());
    }
}
}  // namespace mymyr::python
