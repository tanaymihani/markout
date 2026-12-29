// Fill simulator for hypothetical passive orders replayed against a LOBSTER day.
//
// A C++17 port of markout.lob.fills.simulate_python, the Python reference. The algorithm
// and its order of operations are identical, so the two must agree bit for bit
// (tests/test_cpp_*.py checks this on all five stocks and on random event streams).
//
// For message n: (1) expire orders whose deadline is before time[n]; (2) apply the
// message (FIFO queue bookkeeping, fills at our price, prints through our price);
// (3) check book row n for the opposite quote reaching our price and for our price
// leaving the visible levels; (4) activate orders placed after message n. Every
// order's outcome depends only on its own parameters and the message stream, never on
// the other hypothetical orders, so the order in which concurrent orders are visited
// within a message cannot change any result.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace markout {

enum class Model : int { Touch = 0, Fifo = 1, Through = 2, L2 = 3 };

enum End : std::int8_t {
    kActive = 0,
    kFilled = 1,
    kTimeout = 2,
    kLevelExit = 3,
    kHalt = 4,
    kEndOfData = 5,
    kRejected = 6,
};

// LOBSTER message types.
enum MsgType : std::int8_t {
    kSubmit = 1,
    kCancel = 2,
    kDelete = 3,
    kExecute = 4,
    kHidden = 5,
    kCross = 6,
    kTradingHalt = 7,
};

// Non-owning views of the NumPy arrays (row-major book blocks of shape n x levels).
struct Messages {
    const double* time;
    const std::int8_t* type;
    const std::int64_t* order_id;
    const std::int64_t* size;
    const std::int64_t* price;
    const std::int8_t* direction;
    std::size_t n;
};

struct Book {
    const std::int64_t* bid_price;
    const std::int64_t* bid_size;
    const std::int64_t* ask_price;
    const std::int64_t* ask_size;
    std::size_t n;
    std::size_t levels;
};

struct Orders {
    const std::int64_t* place_idx;
    const std::int8_t* side;       // +1 buy, -1 sell
    const std::int64_t* price;
    const std::int64_t* size;
    const double* max_wait;        // seconds after time[place_idx]
    const std::int64_t* own;       // the message that submitted it, for an order that is in the data;
                                   // negative for a hypothetical one (only the L2 model looks)
    std::size_t k;
};

struct Fills {
    std::vector<std::int64_t> filled_qty;
    std::vector<std::int64_t> fill_idx;     // -1 if nothing filled
    std::vector<double> fill_time;          // NaN if nothing filled
    std::vector<std::int64_t> fill_price;   // limit price if anything filled, else 0
    std::vector<std::int64_t> end_idx;
    std::vector<double> end_time;
    std::vector<std::int8_t> end_reason;
    std::vector<std::int64_t> queue_ahead;  // displayed depth ahead of us at placement
    // one entry per piece of a fill, in the order of the messages
    std::vector<std::int64_t> part_order;
    std::vector<std::int64_t> part_qty;
    std::vector<std::int64_t> part_idx;
};

// l2_power: how the L2 model splits a cancel (1 = pro-rata, larger = more of it behind us).
// cancels: if given, two entries per message from match_cancels; the L2 model then takes a cancel
// out of the queue ahead or behind according to when the matched order joined, and ignores l2_power.
// if_behind, if_ahead: the share of such a cancel that leaves the queue ahead when the matched order
// joined after us, and when it joined before (0 and 1: take the match at its word).
// Throws std::invalid_argument on inconsistent inputs.
Fills simulate(const Messages& msg, const Book& book, const Orders& orders, Model model,
               double l2_power = 1.0, const std::int64_t* cancels = nullptr, double if_behind = 0.0,
               double if_ahead = 1.0);

// Two entries per message: the message whose addition this cancel undoes, judged from sizes and
// ages (msg.order_id is never read), and the one it is if the first is ruled out. -1: shares that
// joined unseen; -2: not a cancel. See markout/lob/l2.py for the rules.
std::vector<std::int64_t> match_cancels(const Messages& msg, const Book& book, double tau,
                                        std::uint64_t seed);

}  // namespace markout
