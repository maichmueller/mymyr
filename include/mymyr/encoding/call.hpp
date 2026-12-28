#pragma once

// The framework call of a flat schema: the operands an encode takes as one ordered list and the results it returns as
// another, for every entry point that passes arrays by position (the host call below, the prepared device encode, the
// torch operator `mymyr::encode_flat_v2` and the XLA FFI target `mymyr_encode_flat_v2`). One generator derives it from
// the schema's logical signature (logical_signature), a presence bitmap and the form of the framework's arrays:
//
//   operands  the present operands of the logical signature, in its order (the core arrays, then the definition's
//             inputs by name: of rows the count, ring head and columns by name), then with CallForm::live the live
//             rows. An absent operand is not passed; a present one may have extent 0 along any axis (an empty array).
//             Each presence bitmap is its own variant.
//   words     the u64 words of the word operands (states, derived words, the goal, subgoal and history masks and the
//             state words of a definition's inputs) as 64-bit words [..., W] (uint64, or int64 bit patterns) or as
//             uint32 halves [..., 2 W], the low half first. Counts, ids, object ids and fields are int32.
//   results   the present results of the logical signature in its order (the schema's base arrays, each collection's
//             offsets, entity ids and fields, then `sizes`), `sizes` as uint64 [S] or uint32 [S, 2] (the low half
//             first), then with CallForm::scratch an uint8 scratch result that the framework owns (the CUDA FFI target)
//             and the batch does not show. The first six size words are entities, tuples, args, targets, history and
//             the status (k_overflow_* bits), then one live count per collection.
//
// A call fills its results in the capacity form: the variable-size arrays have their capacities' extents, hold the batch
// and are zero past its sizes; a batch past a capacity, past its index type or with an invalid row writes only its size
// words, every other result being zero. An invalid row counts as an empty graph in the size words, which hold the sizes
// of the batch's valid rows with the status bit 4 (and bit 1 or 2 when those sizes exceed a capacity or the index type).
// Expansion rows with a status word that is not 0 are not encoded: every array and size is zero, with the status bit 1
// for an expansion that overflowed its capacity (word bit 0) and 4 for one with an invalid row (word bit 1).
// With live rows only the first live_graphs(live, G) rows are graphs (the count clamped to [0, G]: a negative count gives
// none), and the per-graph and per-cell arrays are zero past them.
//
// Variants cover flat schemas with relational output: a horizon (no signature), numeric relations, the Simple graph and
// shared static blocks keep their own entry points, which the generator refuses.

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/encoding/encoder.hpp"
#include "mymyr/encoding/signature.hpp"

#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mymyr::encoding
{
/// How a call passes the u64 words of its word operands and returns its size words.
enum class WordForm : u8
{
    Words,   // 64-bit words [..., W]: uint64, or int64 bit patterns
    Halves,  // uint32 halves [..., 2 W], the low half first
};

struct CallForm
{
    WordForm words = WordForm::Words;
    WordForm sizes = WordForm::Words;
    bool live = false;     // a last operand: the live rows, a signed 64-bit count (int64 [1] or uint32 [2] halves)
    bool scratch = false;  // a last result: uint8 scratch the framework owns (CUDA)
};

/// The call signature of one variant of a schema (call_signature).
struct CallSignature
{
    static constexpr u32 k_version = 2;
    LogicalSignature logical;
    CallForm form;
    std::vector<u32> passed;               // the logical operand of each passed operand (the live rows: none)
    std::vector<SignatureArray> operands;  // the passed operands, with the form's dtypes and extents
    std::vector<SignatureArray> results;   // the results, with the form's dtypes and extents
    std::vector<u8> words;                 // per passed operand: whether it holds u64 words
};

/// The call signature of `schema` for the logical operands that `present` marks (one entry per operand of
/// logical_signature(schema); a required operand must be present). Throws std::invalid_argument for a schema without
/// a variant (a horizon, numeric relations, the Simple graph, shared statics) and a bitmap that misses a required
/// operand or has the wrong length.
[[nodiscard]] CallSignature call_signature(const EncodingSchema& schema, std::span<const u8> present,
                                           const CallForm& form);

/// The shape of a call: the extents of each passed operand (CallSignature::operands order, the live rows included),
/// the capacities of the variable-size results (`capacities.graphs` is ignored: the graphs are the rows of the states)
/// and of each collection (SpecProgram::collections order).
struct CallShape
{
    std::vector<std::vector<u64>> extents;
    BatchShape capacities;
    std::vector<u64> collections;
};

/// The values of the extent symbols of a call: its graphs G and the symbols of its operands (W, D, L, H, B, X, Bx,
/// K[name], H[name]) and capacities (R, E, A, T, S, C[name]). Throws std::invalid_argument for an operand whose rank
/// or extents do not match its signature entry (a symbol the same extent wherever it appears, G the rows of the states,
/// halves an even word count).
class CallExtents
{
public:
    CallExtents(const CallSignature& signature, const EncodingSchema& schema, const CallShape& shape);
    [[nodiscard]] u64 graphs() const noexcept { return m_graphs; }
    /// The value of a symbolic extent: a decimal constant, a symbol, or a sum of products of them (`G*R+1`).
    [[nodiscard]] u64 eval(const std::string& extent) const;
    /// The extents of each result (CallSignature::results order).
    [[nodiscard]] std::vector<std::vector<u64>> results() const;
    /// The extents of passed operand `i` along the axes of its logical signature entry (words, not halves).
    [[nodiscard]] std::vector<u64> logical(usize i) const;

private:
    const CallSignature* m_signature = nullptr;
    const CallShape* m_shape = nullptr;
    std::vector<std::pair<std::string, u64>> m_symbols;
    u64 m_graphs = 0;
};

/// The eager host binder: one call of a variant on the CPU encoder, bound once for a shape. Its results equal those of a
/// prepared device encode of the same variant and shape byte for byte.
class HostCall
{
public:
    /// Checks the shape against the variant (CallExtents) and the encoder: expansion rows given together and at least as
    /// wide as the table's labels, the parts of an input given together.
    HostCall(std::shared_ptr<const FlatEncoder> encoder, CallSignature signature, CallShape shape);

    [[nodiscard]] const CallSignature& signature() const noexcept { return m_signature; }
    [[nodiscard]] const CallShape& shape() const noexcept { return m_shape; }
    [[nodiscard]] u64 graphs() const noexcept { return m_graphs; }
    /// The extents of each result.
    [[nodiscard]] const std::vector<std::vector<u64>>& result_extents() const noexcept { return m_results; }

    /// Encodes the operands (host addresses, CallSignature::operands order; null only for an operand without entries)
    /// into the results (host addresses, CallSignature::results order; a result without entries may be null) on `pool`
    /// with `scratch` (one call at a time per scratch).
    void encode(std::span<const void* const> operands, std::span<void* const> results, ThreadPool& pool,
                EncodeScratch& scratch) const;

private:
    std::shared_ptr<const FlatEncoder> m_encoder;
    CallSignature m_signature;
    CallShape m_shape;
    u64 m_graphs = 0;
    std::vector<std::vector<u64>> m_results;
    std::vector<std::vector<u64>> m_logical;  // per passed operand: its logical extents
};

/// The overflow flags of a batch whose expansion rows have no graph to encode (0: they do): k_overflow_capacity for an
/// expansion whose status word (null: 0) says that it overflowed (bit 0), k_overflow_input for one with an invalid row
/// (bit 1) or whose rows do not start at offset 0.
[[nodiscard]] u32 refused_actions(const i32* offsets, const i32* status) noexcept;

/// The static blocks of a batch of `rows` rows of the instances `task_ids` (null: every row is instance 0): one block
/// per distinct instance of the table among them; an id outside the table has none. All 0 unless the schema shares its
/// statics.
[[nodiscard]] StaticSizes static_block_sizes(const FlatEncoder& encoder, const i32* task_ids, u64 rows);

/// The size words of a batch with an invalid row (`in`, G rows): the sizes of its valid rows, each invalid row an empty
/// graph, with k_overflow_input and the capacity and index flags of those sizes against `capacities` and
/// `collection_capacities` (the status a device encode reports). `extra` receives the numeric values of the valid rows,
/// the collections' entities and the static blocks (static_block_sizes of all rows, an invalid one's included: as on the
/// device), which count against `static_capacities` (null: not checked).
[[nodiscard]] FlatSizes invalid_batch_sizes(const FlatEncoder& encoder, const EncodeInput& in,
                                            const BatchShape& capacities, std::span<const u64> collection_capacities,
                                            ThreadPool& pool, EncodeScratch& scratch, ExtraSizes* extra = nullptr,
                                            const StaticShape* static_capacities = nullptr);
}
