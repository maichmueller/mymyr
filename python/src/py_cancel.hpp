#pragma once
// mymyr.search.CancelToken (bound in search_bindings.cpp), which the CPU searches and the device searches take.

#include "mymyr/search/control.hpp"

#include <nanobind/nanobind.h>

namespace mymyr::python
{
struct PyCancelToken
{
    search::CancelToken token;
};

/// The token of an argument that is a CancelToken.
inline search::CancelToken cancel_token(nanobind::handle cancel)
{
    if (!nanobind::isinstance<PyCancelToken>(cancel))
        throw nanobind::type_error("mymyr: cancel must be a mymyr.search.CancelToken");
    return nanobind::inst_ptr<PyCancelToken>(cancel)->token;
}
}  // namespace mymyr::python
