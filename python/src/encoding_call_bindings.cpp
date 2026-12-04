// mymyr._core._encoding: the framework calls of a flat schema (mymyr/encoding/call.hpp), for the torch operator
// mymyr::encode_flat_v2 and mymyr.encoding.jax (mymyr/encoding/_call.py):
//   call_signature(encoder, present, words, sizes, live, scratch) -> dict   the variant's operands and results
//   HostCall(encoder, present, words, live, extents, capacities, collections)
//       .results                         the extents of each result
//       .encode(operands, results, threads)   host addresses (ints) in signature order, on a pool of `threads` workers
//                                        (0: one per hardware thread), without the interpreter

#include "encoding_spec.hpp"
#include "typing.hpp"

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/core/threads.hpp"
#include "mymyr/encoding/call.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace mymyr::python
{
using namespace nb::literals;

std::shared_ptr<const encoding::FlatEncoder> flat_encoder_of(nb::handle obj);  // encoding_bindings.cpp

namespace
{
encoding::WordForm form_of(const std::string& name, const char* what)
{
    if (name == "words")
        return encoding::WordForm::Words;
    if (name == "halves")
        return encoding::WordForm::Halves;
    throw nb::value_error(("mymyr: encoding: " + std::string(what) + " are 'words' or 'halves', not '" + name + "'")
                              .c_str());
}

nb::dict array_dict(const encoding::SignatureArray& a, i64 logical)
{
    nb::dict out;
    out["name"] = a.name;
    out["dtype"] = a.dtype;
    out["extents"] = nb::tuple(nb::cast(a.extents));
    out["optional"] = a.optional;
    out["logical"] = logical;
    return out;
}

RecordDict call_dict(const encoding::CallSignature& s)
{
    nb::list operands, results;
    for (usize i = 0; i < s.operands.size(); ++i)
        operands.append(array_dict(s.operands[i], s.passed[i] == ~u32{0} ? -1 : static_cast<i64>(s.passed[i])));
    for (const encoding::SignatureArray& r : s.results)
        results.append(array_dict(r, -1));
    nb::dict out;
    out["version"] = encoding::CallSignature::k_version;
    out["operands"] = operands;
    out["results"] = results;
    out["size_words"] = nb::tuple(nb::cast(s.logical.size_words));
    out["words"] = nb::tuple(nb::cast(s.words));
    return nb::borrow<RecordDict>(out);
}

encoding::CallSignature signature_of(const encoding::FlatEncoder& encoder, const std::vector<bool>& present,
                                     const std::string& words, const std::string& sizes, bool live, bool scratch)
{
    std::vector<u8> bits(present.begin(), present.end());
    encoding::CallForm form;
    form.words = form_of(words, "words");
    form.sizes = form_of(sizes, "sizes");
    form.live = live;
    form.scratch = scratch;
    return encoding::call_signature(encoder.schema(), bits, form);
}

/// A bound host call with its scratch and pools (one call at a time).
class HostCallHandle
{
public:
    HostCallHandle(Arg<ann::EncodingCallEncoder> encoder, const std::vector<bool>& present, const std::string& words,
                   bool live, const std::vector<std::vector<u64>>& extents, const std::vector<u64>& capacities,
                   const std::vector<u64>& collections)
    {
        if (capacities.size() != 4)
            throw nb::value_error("mymyr: encoding: a host call takes the capacities entities, args, targets, history");
        auto e = flat_encoder_of(encoder);
        encoding::CallShape shape;
        shape.extents = extents;
        shape.capacities = {0, capacities[0], capacities[1], capacities[2], capacities[3], 0};
        shape.collections = collections;
        m_call = std::make_unique<encoding::HostCall>(e, signature_of(*e, present, words, words, live, false),
                                                      std::move(shape));
    }

    [[nodiscard]] std::vector<std::vector<u64>> results() const { return m_call->result_extents(); }

    void encode(const std::vector<std::uintptr_t>& operands, const std::vector<std::uintptr_t>& results, u64 threads)
    {
        std::vector<const void*> ops(operands.size());
        std::vector<void*> rets(results.size());
        for (usize i = 0; i < operands.size(); ++i)
            ops[i] = reinterpret_cast<const void*>(operands[i]);
        for (usize i = 0; i < results.size(); ++i)
            rets[i] = reinterpret_cast<void*>(results[i]);
        const u32 workers = resolve_threads(threads);
        nb::gil_scoped_release release;
        std::lock_guard lock(m_mutex);
        auto it = m_pools.find(workers);
        if (it == m_pools.end())
        {
            if (m_pools.size() >= 4)
                m_pools.clear();
            it = m_pools.emplace(workers, std::make_unique<ThreadPool>(workers)).first;
        }
        m_call->encode(ops, rets, *it->second, m_scratch);
    }

private:
    std::unique_ptr<encoding::HostCall> m_call;
    std::mutex m_mutex;
    encoding::EncodeScratch m_scratch;
    std::map<u32, std::unique_ptr<ThreadPool>> m_pools;
};
}  // namespace

void bind_encoding_call(nb::module_& module)
{
    module.def(
        "call_signature",
        [](Arg<ann::EncodingCallEncoder> encoder, const std::vector<bool>& present, const std::string& words,
           const std::string& sizes, bool live, bool scratch)
        { return call_dict(signature_of(*flat_encoder_of(encoder), present, words, sizes, live, scratch)); },
        "encoder"_a, "present"_a, "words"_a = "words", "sizes"_a = "words", "live"_a = false, "scratch"_a = false,
        "The call signature (version 2) of an encoder's variant: `present` marks the operands of its logical signature "
        "that a call passes; `words` and `sizes` are 'words' (u64) or 'halves' (uint32 pairs, low first); `live` adds "
        "the live-rows operand and `scratch` the framework-owned scratch result.");

    nb::class_<HostCallHandle>(module, "HostCall",
                               "A variant of an encoder's call bound for one shape on the CPU encoder (encode_flat_v2 "
                               "on CPU tensors).")
        .def(nb::init<Arg<ann::EncodingCallEncoder>, const std::vector<bool>&, const std::string&, bool,
                      const std::vector<std::vector<u64>>&, const std::vector<u64>&, const std::vector<u64>&>(),
             "encoder"_a, "present"_a, "words"_a, "live"_a, "extents"_a, "capacities"_a, "collections"_a)
        .def_prop_ro("results", &HostCallHandle::results, "The extents of each result.")
        .def("encode", &HostCallHandle::encode, "operands"_a, "results"_a, "threads"_a = 1,
             "Encodes host arrays (addresses in signature order) into the results.");
}
}  // namespace mymyr::python
