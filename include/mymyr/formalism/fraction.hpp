#pragma once
// Exact non-negative fractions of at most 63-bit terms, for the probabilities of outcomes. An operation whose reduced
// result does not fit returns nothing.

#include "mymyr/core/types.hpp"

#include <optional>

namespace mymyr::formalism
{
struct Fraction
{
    u64 numerator = 0, denominator = 1;  // reduced, denominator > 0
    [[nodiscard]] bool operator==(const Fraction&) const = default;
};

inline constexpr u64 k_max_fraction_term = u64{1} << 63;

namespace detail
{
inline std::optional<Fraction> reduced(u128 n, u128 d)
{
    u128 a = n, b = d;
    while (b != 0)
    {
        const u128 r = a % b;
        a = b;
        b = r;
    }
    if (a > 1)
    {
        n /= a;
        d /= a;
    }
    if (n > k_max_fraction_term || d > k_max_fraction_term)
        return std::nullopt;
    return Fraction{static_cast<u64>(n), static_cast<u64>(d)};
}
}  // namespace detail

[[nodiscard]] inline std::optional<Fraction> add(Fraction a, Fraction b)
{
    return detail::reduced(static_cast<u128>(a.numerator) * b.denominator +
                               static_cast<u128>(b.numerator) * a.denominator,
                           static_cast<u128>(a.denominator) * b.denominator);
}
/// a - b for a >= b.
[[nodiscard]] inline std::optional<Fraction> subtract(Fraction a, Fraction b)
{
    return detail::reduced(static_cast<u128>(a.numerator) * b.denominator -
                               static_cast<u128>(b.numerator) * a.denominator,
                           static_cast<u128>(a.denominator) * b.denominator);
}
[[nodiscard]] inline std::optional<Fraction> multiply(Fraction a, Fraction b)
{
    return detail::reduced(static_cast<u128>(a.numerator) * b.numerator,
                           static_cast<u128>(a.denominator) * b.denominator);
}
[[nodiscard]] inline bool greater(Fraction a, Fraction b)
{
    return static_cast<u128>(a.numerator) * b.denominator > static_cast<u128>(b.numerator) * a.denominator;
}
}  // namespace mymyr::formalism
