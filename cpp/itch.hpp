// NASDAQ TotalView-ITCH 5.0, every stock at once: the feed of a day goes in, order books come out.
//
// The C++ side of markout.lob.itch. `Handler` walks the length-prefixed messages, keeps every
// displayed order of every stock in one table and every book as two sorted arrays, and tells a
// `Sink` what happened in LOBSTER's terms (`Event`). There are four sinks. `Rows` (rows.hpp) writes
// the LOBSTER rows of chosen stocks and equals the Python converter row for row. The others place
// hypothetical orders in every book and follow them through the queue: `Market` (market.hpp) one after
// the other, `Execution` (execution.hpp) the way a desk works that has to buy or sell, and `Maker`
// (maker.hpp) the way a small market maker does.
//
// Three things make it fast:
//   * all orders of the day share one open-addressing table, so an order costs no allocation;
//   * the next messages are already in memory, so the table slot each of them needs is fetched a
//     few messages early (kLookAhead), instead of waiting for memory once per message;
//   * price levels are sorted arrays with the best price last, where nearly everything happens.
//
// The feed is untrusted input: a message whose length does not fit its type is an error, and a
// message about an unknown order is counted (`Stats::unmatched`) and changes nothing.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "queue_sim.hpp"  // MsgType

#if defined(_MSC_VER) && !defined(__clang__)
#define MARKOUT_PREFETCH(address) ((void)(address))
#else
#define MARKOUT_PREFETCH(address) __builtin_prefetch(address)
#endif

namespace markout::itch {

// ------------------------------------------------------------------ reading big-endian fields
inline std::uint16_t be16(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>((p[0] << 8) | p[1]);
}
inline std::uint32_t be32(const std::uint8_t* p) noexcept {
    return (std::uint32_t{p[0]} << 24) | (std::uint32_t{p[1]} << 16) | (std::uint32_t{p[2]} << 8) | p[3];
}
inline std::uint64_t be64(const std::uint8_t* p) noexcept {
    return (std::uint64_t{be32(p)} << 32) | be32(p + 4);
}
inline std::int64_t be48(const std::uint8_t* p) noexcept {  // timestamps: nanoseconds after midnight
    return static_cast<std::int64_t>((std::uint64_t{be16(p)} << 32) | be32(p + 2));
}

// ------------------------------------------------------------------ the orders of the day
struct Order {
    std::uint64_t ref = 0;
    std::uint32_t price = 0;
    std::uint32_t shares = 0;
    std::uint32_t born = 0;  // number of the message that showed it: its place in every queue
    std::uint16_t locate = 0;
    std::int8_t side = 0;  // +1 bid, -1 ask, 0 a free slot
};
static_assert(sizeof(Order) == 24, "three to a cache line and a bit");

// Order reference number -> order. Open addressing with linear probing; a removal closes the gap it
// leaves (backward shift), so there are no tombstones and a lookup never gets slower over the day.
class OrderTable {
  public:
    OrderTable() : slots_(std::size_t{1} << kStartBits), mask_(slots_.size() - 1), shift_(64 - kStartBits) {}

    std::size_t size() const noexcept { return n_; }
    std::size_t peak() const noexcept { return peak_; }
    std::size_t bytes() const noexcept { return slots_.size() * sizeof(Order); }
    void prefetch(std::uint64_t ref) const noexcept { MARKOUT_PREFETCH(&slots_[home(ref)]); }

    Order* find(std::uint64_t ref) noexcept {
        for (std::size_t i = home(ref);; i = after(i)) {
            Order& o = slots_[i];
            if (o.side == 0) return nullptr;
            if (o.ref == ref) return &o;
        }
    }

    // The slot of a new order, or nullptr if an order with this number is still in the book. The caller
    // fills the slot in, `side` included.
    Order* add(std::uint64_t ref) {
        if ((n_ + 1) * 8 > (mask_ + 1) * 5) grow();
        std::size_t i = home(ref);
        for (; slots_[i].side != 0; i = after(i)) {
            if (slots_[i].ref == ref) return nullptr;
        }
        peak_ = std::max(peak_, ++n_);
        slots_[i].ref = ref;
        return &slots_[i];
    }

    void remove(Order* gone) noexcept {
        std::size_t hole = static_cast<std::size_t>(gone - slots_.data());
        for (std::size_t i = after(hole); slots_[i].side != 0; i = after(i)) {
            const std::size_t from_home = (i - home(slots_[i].ref)) & mask_;
            const std::size_t from_hole = (i - hole) & mask_;
            if (from_home >= from_hole) {  // the hole lies between this order's home and its slot
                slots_[hole] = slots_[i];
                hole = i;
            }
        }
        slots_[hole].side = 0;
        --n_;
    }

  private:
    static constexpr int kStartBits = 16;

    // Numbers are handed out in sequence; multiplying by 2^64 / golden ratio spreads a sequence evenly.
    std::size_t home(std::uint64_t ref) const noexcept {
        return static_cast<std::size_t>((ref * 0x9E3779B97F4A7C15ULL) >> shift_);
    }
    std::size_t after(std::size_t i) const noexcept { return (i + 1) & mask_; }

    void grow() {
        std::vector<Order> old(slots_.size() * 2);
        old.swap(slots_);
        mask_ = slots_.size() - 1;
        --shift_;
        for (const Order& o : old) {
            if (o.side == 0) continue;
            std::size_t i = home(o.ref);
            while (slots_[i].side != 0) i = after(i);
            slots_[i] = o;
        }
    }

    std::vector<Order> slots_;  // a power of two of them
    std::size_t mask_;
    int shift_;
    std::size_t n_ = 0, peak_ = 0;
};

// ------------------------------------------------------------------ one side of one book
struct Level {
    std::int64_t key;  // the price for bids, minus the price for asks: larger is better on both sides
    std::int64_t shares;
};

class BookSide {
  public:
    bool empty() const noexcept { return n_ == 0; }
    std::size_t size() const noexcept { return n_; }
    Level level(std::size_t k) const noexcept { return levels_[end() - 1 - k]; }  // 0: the best

    // `shares` join the level at `key`, or leave it if negative.
    void change(std::int64_t key, std::int64_t shares) {
        const std::size_t i = worse_than(key);
        if (i < end() && levels_[i].key == key) {
            if ((levels_[i].shares += shares) > 0) return;
            --n_;
            for (std::size_t k = i; k < end(); ++k) levels_[k] = levels_[k + 1];
        } else if (shares > 0) {
            if (end() == levels_.size()) levels_.resize(2 * levels_.size(), kWorst);
            for (std::size_t k = end(); k > i; --k) levels_[k] = levels_[k - 1];
            levels_[i] = {key, shares};
            ++n_;
        }
    }

  private:
    static constexpr std::size_t kNear = 16;
    static constexpr Level kWorst{std::numeric_limits<std::int64_t>::min(), 0};

    std::size_t end() const noexcept { return kNear + n_; }

    // How many entries are worse than `key`. Nearly every change is close to the best price, but how close is
    // as good as random, and a search that stops when it is there makes the processor guess wrong each time.
    // So the best 16 are always compared, all of them, and the bisection for the few deeper ones does not
    // branch on what it finds either.
    std::size_t worse_than(std::int64_t key) const noexcept {
        const Level* const near = levels_.data() + n_;
        std::size_t not_worse = 0;
        for (std::size_t i = 0; i < kNear; ++i) not_worse += static_cast<std::size_t>(near[i].key >= key);
        if (not_worse < kNear) return end() - not_worse;
        const Level* at = levels_.data();
        for (std::size_t left = n_; left > 0;) {
            const std::size_t half = (left + 1) / 2;
            at += at[half - 1].key < key ? half : 0;
            left -= half;
        }
        return static_cast<std::size_t>(at - levels_.data());
    }

    // Worst first, best last, behind 16 entries worse than any price, so that there are always 16 to compare.
    std::vector<Level> levels_ = std::vector<Level>(2 * kNear, kWorst);
    std::size_t n_ = 0;
};

// ------------------------------------------------------------------ one stock
struct Stats {  // the same counts as markout.lob.itch.Stats
    std::int64_t messages = 0;
    std::int64_t adds = 0, executions = 0, improved = 0, cancels = 0, deletes = 0, replaces = 0;
    std::int64_t hidden = 0, crosses = 0;
    std::int64_t repeated = 0;                    // adds under the number of an order that is still there
    std::array<std::int64_t, 5> unmatched{};      // E, C, X, D, U that name an unknown order
};

struct Listing {  // from the stock directory (message R)
    std::string symbol;       // empty: the directory never named this stock
    char market = ' ';        // Q, G, S: listed on NASDAQ; N: NYSE; A: NYSE American; P: Arca; Z: Cboe; V: IEX
    char issue = ' ';         // C common stock, A depositary receipt, P preferred, W warrant, ...
    char etp = ' ';           // Y for an exchange-traded product
    bool test = false;        // a made-up symbol for testing
    std::uint32_t round_lot = 0;
};

struct Stock {
    BookSide bids, asks;
    Stats stats;
    Listing listing;
    const BookSide& side(int s) const noexcept { return s > 0 ? bids : asks; }
};

// What happened, as LOBSTER would write it. Prices are dollars x 10^4.
struct Event {
    std::int64_t ts;  // nanoseconds after midnight
    std::uint64_t ref;
    std::int64_t shares;
    std::int64_t price;
    std::uint32_t born;  // when the order behind it joined its queue; 0 if no displayed order is
    std::int8_t type;    // MsgType
    std::int8_t side;    // of the resting order
    bool improved;       // shares that left the book because they traded at a better price than shown
};

inline bool is_trade(const Event& e) noexcept {  // rows LOBSTER writes even if the visible book stays the same
    return e.type >= kExecute;
}

// Message types that can change a book or report a trade, and how long they are. 0: skipped.
inline constexpr std::array<std::uint8_t, 256> kLength = [] {
    std::array<std::uint8_t, 256> n{};
    n['A'] = 36, n['F'] = 40, n['E'] = 31, n['C'] = 36, n['X'] = 23, n['D'] = 19, n['U'] = 35;
    n['P'] = 44, n['Q'] = 40, n['R'] = 39, n['H'] = 25;
    return n;
}();

// ------------------------------------------------------------------ the feed
// A Sink has two functions:
//   clock(locate, ts, number, stock)   before message `number` touches the stock at ts: the book until then
//   event(locate, e, stock)            after the event e: the book with it
template <class Sink>
class Handler {
  public:
    explicit Handler(Sink& sink) : sink_(sink) {}

    // The next piece of the feed. Pieces may end anywhere, also inside a message.
    void feed(const std::uint8_t* p, std::size_t n) {
        const std::uint8_t* const end = p + n;
        if (!cut_.empty()) {  // a message that began in the last piece: first its length, then the rest
            const auto whole = [&] { return cut_.size() < 2 ? std::size_t{2} : std::size_t{2} + be16(cut_.data()); };
            while (cut_.size() < whole()) {
                const std::size_t take = std::min(whole() - cut_.size(), static_cast<std::size_t>(end - p));
                if (take == 0) return;
                cut_.insert(cut_.end(), p, p + take);
                p += take;
            }
            message(cut_.data() + 2, cut_.size() - 2);
            cut_.clear();
        }
        const std::uint8_t* ahead = p;  // everything before this is complete, and its table slot is on its way
        for (int lead = 0;; --lead) {
            while (lead < kLookAhead && end - ahead >= 2) {
                const std::size_t length = be16(ahead);
                if (static_cast<std::size_t>(end - ahead) < 2 + length) break;
                prefetch(ahead + 2, length);
                ahead += 2 + length;
                ++lead;
            }
            if (lead == 0) break;
            const std::size_t length = be16(p);
            message(p + 2, length);
            p += 2 + length;
        }
        cut_.assign(p, end);
    }

    // After the last piece.
    void finish() const {
        if (!cut_.empty())
            throw std::invalid_argument("feed ends inside a message (" + std::to_string(cut_.size()) +
                                        " bytes left over)");
    }

    const std::vector<Stock>& stocks() const noexcept { return stocks_; }
    const OrderTable& orders() const noexcept { return orders_; }
    const std::array<std::int64_t, 256>& by_type() const noexcept { return by_type_; }

  private:
    static constexpr int kLookAhead = 12;

    void prefetch(const std::uint8_t* m, std::size_t length) const noexcept {
        if (length < 19 || kLength[m[0]] == 0) return;
        if (m[0] == 'P' || m[0] == 'Q' || m[0] == 'R' || m[0] == 'H') return;  // no displayed order behind these
        orders_.prefetch(be64(m + 11));
        if (const std::size_t locate = be16(m + 1); locate < stocks_.size()) MARKOUT_PREFETCH(&stocks_[locate]);
        if (m[0] == 'U' && length >= 27) orders_.prefetch(be64(m + 19));
    }

    void message(const std::uint8_t* m, std::size_t length) {
        if (length == 0) throw std::invalid_argument("message without a type");
        const std::uint8_t type = m[0];
        ++by_type_[type];
        ++number_;
        const std::size_t want = kLength[type];
        if (want == 0) {
            if (length >= 3) ++stock(be16(m + 1)).stats.messages;
            return;
        }
        if (length != want)
            throw std::invalid_argument(std::string("message ") + static_cast<char>(type) + " has " +
                                        std::to_string(length) + " bytes instead of " + std::to_string(want));
        const std::uint16_t locate = be16(m + 1);
        const std::int64_t ts = be48(m + 5);
        Stock& s = stock(locate);
        if (type == 'R') {
            directory(m, s);
            return;
        }
        ++s.stats.messages;
        sink_.clock(locate, ts, number_, s);
        switch (type) {
            case 'A':
            case 'F':
                ++s.stats.adds;
                add(locate, ts, s, be64(m + 11), side_of(m[19]), be32(m + 20), be32(m + 32));
                break;
            case 'E':
                if (Order* o = known(m, s, 0)) execute(locate, ts, s, o, be32(m + 19), o->price, true);
                break;
            case 'C':
                if (Order* o = known(m, s, 1)) execute(locate, ts, s, o, be32(m + 19), be32(m + 32), m[31] == 'Y');
                break;
            case 'X':
                if (Order* o = known(m, s, 2)) {
                    ++s.stats.cancels;
                    leave(locate, ts, s, o, be32(m + 19), false);
                }
                break;
            case 'D':
                if (Order* o = known(m, s, 3)) {
                    ++s.stats.deletes;
                    leave(locate, ts, s, o, o->shares, false);
                }
                break;
            case 'U':  // a new order: it goes to the back of its queue
                if (Order* o = known(m, s, 4)) {
                    const std::int8_t side = o->side;
                    ++s.stats.replaces;
                    leave(locate, ts, s, o, o->shares, false);
                    add(locate, ts, s, be64(m + 19), side, be32(m + 27), be32(m + 31));
                }
                break;
            case 'P':
                ++s.stats.hidden;
                sink_.event(locate, Event{ts, 0, be32(m + 20), be32(m + 32), 0, kHidden, side_of(m[19]), false}, s);
                break;
            case 'Q': {
                ++s.stats.crosses;
                const auto shares = static_cast<std::int64_t>(be64(m + 11));
                if (shares != 0) sink_.event(locate, Event{ts, 0, shares, be32(m + 27), 0, kCross, -1, false}, s);
                break;
            }
            default: {  // H: -1 halted, 0 quotes only or paused, 1 trading
                const std::int64_t code = m[19] == 'H' ? -1 : (m[19] == 'T' ? 1 : 0);
                sink_.event(locate, Event{ts, 0, 0, code, 0, kTradingHalt, -1, false}, s);
            }
        }
    }

    Stock& stock(std::uint16_t locate) {
        if (locate >= stocks_.size()) stocks_.resize(std::size_t{locate} + 1);
        return stocks_[locate];
    }

    static std::int8_t side_of(std::uint8_t c) noexcept { return c == 'B' ? 1 : -1; }

    // The order a message is about, or nullptr (and a count) if nobody added it.
    Order* known(const std::uint8_t* m, Stock& s, int kind) noexcept {
        Order* o = orders_.find(be64(m + 11));
        if (o == nullptr || o->locate != be16(m + 1)) {
            ++s.stats.unmatched[static_cast<std::size_t>(kind)];
            return nullptr;
        }
        return o;
    }

    void add(std::uint16_t locate, std::int64_t ts, Stock& s, std::uint64_t ref, std::int8_t side,
             std::uint32_t shares, std::uint32_t price) {
        Order* o = orders_.add(ref);
        if (o == nullptr) {
            ++s.stats.repeated;
            return;
        }
        *o = Order{ref, price, shares, number_, locate, side};
        (side > 0 ? s.bids : s.asks).change(side * std::int64_t{price}, shares);
        sink_.event(locate, Event{ts, ref, shares, price, number_, kSubmit, o->side, false}, s);
    }

    // Shares of a resting order trade at the price `at`. At a better price than it showed, the trade and the
    // shares leaving their level are two events, and only the second one if the message is not printable.
    void execute(std::uint16_t locate, std::int64_t ts, Stock& s, Order* o, std::uint32_t shares, std::uint32_t at,
                 bool printable) {
        ++s.stats.executions;
        if (at != o->price) {
            ++s.stats.improved;
            if (printable) {
                const std::int64_t n = std::min(shares, o->shares);
                sink_.event(locate, Event{ts, o->ref, n, at, o->born, kHidden, o->side, false}, s);
            }
            leave(locate, ts, s, o, shares, true);
            return;
        }
        Event e{ts, o->ref, std::min(shares, o->shares), at, o->born, kExecute, o->side, false};
        take(s, o, static_cast<std::uint32_t>(e.shares));
        sink_.event(locate, e, s);
    }

    // Shares leave the book without a trade at the price they stood at.
    void leave(std::uint16_t locate, std::int64_t ts, Stock& s, Order* o, std::uint32_t shares, bool improved) {
        const bool all = shares >= o->shares;
        const Event e{ts,       o->ref, std::min(shares, o->shares), o->price, o->born, all ? kDelete : kCancel,
                      o->side, improved};
        take(s, o, static_cast<std::uint32_t>(e.shares));
        sink_.event(locate, e, s);
    }

    void take(Stock& s, Order* o, std::uint32_t shares) {
        (o->side > 0 ? s.bids : s.asks).change(o->side * std::int64_t{o->price}, -std::int64_t{shares});
        o->shares -= shares;
        if (o->shares == 0) orders_.remove(o);
    }

    static void directory(const std::uint8_t* m, Stock& s) {
        if (!s.listing.symbol.empty()) return;
        std::string symbol(reinterpret_cast<const char*>(m + 11), 8);
        symbol.erase(symbol.find_last_not_of(' ') + 1);
        s.listing = Listing{std::move(symbol),          static_cast<char>(m[19]), static_cast<char>(m[26]),
                            static_cast<char>(m[33]), m[29] == 'T',             be32(m + 21)};
    }

    Sink& sink_;
    std::vector<Stock> stocks_;  // by stock locate, the number the directory gives every stock each morning
    OrderTable orders_;
    std::array<std::int64_t, 256> by_type_{};
    std::uint32_t number_ = 0;  // messages so far; a day has under 5 x 10^8
    std::vector<std::uint8_t> cut_;  // the start of a message that continues in the next piece
};

}  // namespace markout::itch
