// A sink for itch::Handler that puts hypothetical orders into every book of the exchange at once.
//
// Every few seconds it rests one order at the best bid and one at the best ask of every stock, and
// follows both under four fill rules (touch, FIFO queue, trade-through, L2 estimate) until they
// fill, expire, or drop out of the visible levels. The rules are those of markout.lob.fills, where
// they are explained, and so are the results: tests/test_lob_market.py compares every single order
// with the Python reference.
//
// The difference is the bookkeeping. The batch engine (queue_sim.hpp) needs a stock's whole day in
// memory, ten levels a message. This one sees a message once, updates the few orders it concerns
// and forgets it. That is what lets one pass over the feed answer for all of its 9,000 stocks.
//
// Two shortcuts, both exact:
//   * A displayed order is in front of ours if it joined the book before ours did. The feed numbers
//     its messages, so one comparison replaces the set of order ids the batch engine keeps.
//   * Between two messages of a stock its book stands still, so decisions, deadlines and markouts
//     that fall due in between are settled together when the next message arrives (`advance`).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "itch.hpp"

namespace markout::itch {

inline constexpr std::size_t kModels = 4, kHorizons = 4;  // models in the order of markout::Model
inline constexpr std::size_t kLeans = 3;                  // see lean_of

struct Plan {  // times in nanoseconds, after midnight for `first` and `last`
    std::int64_t first = 0, last = 0, every = 1;  // when orders are placed
    std::int64_t wait = 0;                        // how long one may rest
    std::int64_t shares = 100;
    std::array<std::int64_t, kHorizons> horizons{};  // markouts this long after a fill, shortest first
    std::size_t levels = 10;                      // an order beyond this many price levels is lost sight of
};

// The oldest signal in an order book: which side shows more. 2 (with us): our side of the best prices shows at
// least twice as many shares as the other; 0 (against us): the other side shows twice as many; 1: in between.
inline std::int8_t lean_of(std::int64_t ours, std::int64_t theirs) noexcept {
    return static_cast<std::int8_t>(ours >= 2 * theirs ? 2 : (theirs >= 2 * ours ? 0 : 1));
}

struct Record {  // one order and what became of it under every model
    std::uint16_t locate = 0;
    std::int8_t side = 0;
    std::int8_t lean = 0;
    std::int64_t decided = 0;
    std::int64_t price = 0;
    std::int64_t queue = 0;  // displayed shares ahead of it at the start
    double mid = 0;          // when it was placed
    std::array<std::int64_t, kModels> filled{};
    std::array<std::int64_t, kModels> last_fill{};  // time of the last piece, 0 if none
    // Sum over its pieces of shares x (mid after the horizon - price), signed so that a gain is positive.
    // NaN if one side of the book was empty at such a moment.
    std::array<std::array<double, kHorizons>, kModels> gain{};
};

struct Tally {  // all orders of one stock on one day that were placed under the same lean
    std::int64_t orders = 0;
    double queue = 0, log_queue = 0;  // sums over orders (log2)
    std::array<std::int64_t, kModels> orders_filled{}, shares_filled{};
    std::array<std::array<std::int64_t, kHorizons>, kModels> marked{};  // shares behind the two sums below
    std::array<std::array<double, kHorizons>, kModels> gain{}, relative_gain{};  // `gain`, and over the mid
    // touch fills of orders that the queue never fills
    std::int64_t touch_only = 0, touch_only_shares = 0;
    std::array<double, kHorizons> touch_only_gain{}, touch_only_relative_gain{};
    std::int64_t in_part = 0;                 // orders the queue fills only in part
    std::int64_t l2_only = 0, fifo_only = 0;  // orders on whose fate the L2 estimate and the queue disagree
};

struct Summary {  // one stock on one day
    std::int64_t decisions = 0;  // moments with both sides quoted; two orders each
    std::int64_t one_sided = 0;  // moments without: no order
    std::int64_t one_tick = 0;   // decisions at a spread of one tick
    std::int64_t crossed = 0;    // decisions with bid >= ask (quotes pile up in a halt): both orders are rejected
    double mid = 0, inverse_mid = 0, spread = 0, relative_spread = 0;  // sums over decisions
    // trades while orders may be resting
    std::int64_t trades = 0, traded = 0, hidden_trades = 0, hidden_traded = 0;
    std::array<Tally, kLeans> lean{};
};

class Market {
  public:
    // `trace`: stocks whose orders are kept one by one (`records`), besides the sums every stock gets.
    explicit Market(const Plan& plan, std::vector<std::string> trace = {});

    void clock(std::uint16_t locate, std::int64_t ts, std::uint32_t number, const Stock& s) {
        Desk& d = desk(locate);
        if (d.wake < ts) advance(d, locate, ts, number, s);
    }
    void event(std::uint16_t locate, const Event& e, const Stock& s) {
        Desk& d = desks_[locate];
        if (e.type >= kExecute && e.ts >= plan_.first && e.ts < plan_.last + plan_.wait) count(d.sum, e);
        if (!d.resting[0].empty() || !d.resting[1].empty()) apply(d, locate, e, s);
    }
    void finish(const std::vector<Stock>& stocks);  // after the feed: settle what is still open

    const Summary& summary(std::size_t locate) const noexcept { return desks_[locate].sum; }  // after `finish`
    const std::vector<Record>& records() const noexcept { return records_; }

  private:
    static constexpr std::int64_t kNever = std::numeric_limits<std::int64_t>::max();
    enum : std::size_t { kTouch = 0, kFifo = 1, kThrough = 2, kL2 = 3 };

    struct Resting {  // one of our orders, under all four models
        Record record;
        std::int64_t deadline = 0;
        std::uint32_t placed = 0;  // orders with a later number are behind it
        std::array<std::int64_t, kModels> left{};
        int alive = 0;  // models under which it still rests
        int open = 0;   // reasons to keep it: one while it rests, one for every markout to come
        std::int64_t ahead = 0;                     // FIFO: displayed shares in front of it
        std::int64_t passed = 0, passed_at = -1;    // FIFO: shares behind it that traded at this time
        double ahead2 = 0, behind2 = 0;             // L2: estimated shares in front of it and behind
    };
    struct Place {
        std::int64_t key;  // the order's price, signed like the book's: larger is better
        std::uint32_t slot;
    };
    struct Mark {
        std::int64_t due;
        std::int64_t shares;
        std::uint32_t slot;
        std::uint32_t model;
    };
    class Marks {  // first in, first out; for one horizon they come due in the order of the fills
      public:
        bool empty() const noexcept { return head_ == q_.size(); }
        const Mark& front() const noexcept { return q_[head_]; }
        void push(const Mark& m) { q_.push_back(m); }
        void pop() {
            if (++head_ == q_.size()) {
                q_.clear();
                head_ = 0;
            } else if (head_ >= 256 && head_ * 2 >= q_.size()) {
                q_.erase(q_.begin(), q_.begin() + static_cast<std::ptrdiff_t>(head_));
                head_ = 0;
            }
        }

      private:
        std::vector<Mark> q_;
        std::size_t head_ = 0;
    };
    struct Desk {  // everything we have in one stock
        std::int64_t wake = 0;  // nothing is due before this
        std::int64_t next = 0;  // the next decision
        std::array<std::vector<Place>, 2> resting;  // our bids and our asks, oldest first
        std::vector<Resting> orders;
        std::vector<std::uint32_t> free;
        std::array<Marks, kHorizons> marks;
        bool traced = false, swept = true;
        Summary sum;
    };

    Desk& desk(std::uint16_t locate) {
        while (locate >= desks_.size()) {
            desks_.emplace_back();
            desks_.back().next = desks_.back().wake = plan_.first;
        }
        return desks_[locate];
    }
    static std::size_t index(int side) noexcept { return side > 0 ? 0 : 1; }
    static void count(Summary& sum, const Event& e) noexcept;
    void advance(Desk& d, std::uint16_t locate, std::int64_t ts, std::uint32_t number, const Stock& s);
    void decide(Desk& d, std::uint16_t locate, std::int64_t at, std::int64_t until, std::uint32_t number,
                const Stock& s);
    void apply(Desk& d, std::uint16_t locate, const Event& e, const Stock& s);
    void reach(Desk& d, std::uint32_t slot, const Event& e);
    void queue_trade(Desk& d, std::uint32_t slot, const Event& e);
    static void queue_cancel(Resting& o, const Event& e) noexcept;
    void fill(Desk& d, std::uint32_t slot, std::size_t model, std::int64_t shares, std::int64_t ts);
    void sweep(Desk& d);
    void close(Desk& d, std::uint32_t slot);
    void release(Desk& d, std::uint32_t slot);
    void settle(Desk& d, const Record& r);

    Plan plan_;
    std::vector<std::string> trace_;
    std::vector<Desk> desks_;  // by stock locate
    std::vector<Record> records_;
};

}  // namespace markout::itch
