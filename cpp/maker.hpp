// A sink for itch::Handler that makes markets in every stock at once.
//
// A small market maker keeps one order at the best bid and one at the best ask, moves them when the best
// prices move, never holds more than a limit, and closes what it holds at the end of the shift by crossing
// the spread. A policy says when it steps aside: it has no order on a side that shows less than a given
// share of the best quotes, because the price is about to run over that side.
//
// Every policy runs under each of the four fill rules of market.hpp, each with its own orders, position and
// money. It looks at the book once all messages with the same time are in, because one incoming order can be
// many of them. A change of its orders reaches the exchange `delay` later, and it sends no other one until then.
// An order that moves goes to the back of the queue with what is left of it.
// tests/test_lob_maker.py compares every fill with a Python version that is built on markout.lob.fills.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "itch.hpp"
#include "market.hpp"  // kModels

namespace markout::itch {

inline constexpr std::size_t kMarks = 2;  // horizons at which fills are marked to the mid

struct Policy {
    double aside = 0;         // no order on a side with less than this share of the best quotes
    std::int64_t limit = 0;   // shares it may hold, long or short
    std::int64_t delay = 0;   // nanoseconds from an event to a change of its orders
};

struct Shift {  // times in nanoseconds, after midnight for `first` and `last`
    std::int64_t first = 0, last = 0;
    std::int64_t shares = 100;  // an order
    std::array<std::int64_t, kMarks> horizons{};
    std::vector<Policy> policies;
};

struct Account {  // one policy under one fill rule in one stock on one day; money in dollars x 10^4
    double cash = 0;  // when the position is closed: the profit before fees
    double edge = 0;  // over all fills, shares x the distance from the mid just before
    std::array<double, kMarks> marked{};  // over all fills, shares x (mid after the horizon - price), signed: a gain is positive
    std::int64_t added = 0, taken = 0;  // shares traded by resting orders, and to close the position
    std::int64_t orders = 0;            // sent, moves included
};

struct Trade {  // one fill, for the traced stocks
    std::uint16_t locate = 0;
    std::uint16_t trader = 0;  // policy x kModels + model
    std::int8_t side = 0;
    std::int64_t ts = 0, shares = 0, price = 0;
};

class Maker {
  public:
    // `only`: make markets in these stocks (all, if empty). `trace`: stocks whose fills are kept one by one.
    explicit Maker(Shift shift, std::vector<std::string> only = {}, std::vector<std::string> trace = {});

    void clock(std::uint16_t locate, std::int64_t ts, std::uint32_t number, const Stock& s) {
        Desk& d = desk(locate);
        if (d.news < ts) look(d, s);
        if (d.wake < ts) advance(d, locate, ts, number, s);
    }
    void event(std::uint16_t locate, const Event& e, const Stock& s) {
        Desk& d = desks_[locate];
        if (e.type == kTradingHalt) d.halted = e.price != 1;
        if (d.open) apply(d, locate, e, s);
    }
    void finish(const std::vector<Stock>& stocks);  // after the feed: settle what is still open

    const Shift& shift() const noexcept { return shift_; }
    const std::vector<Account>& accounts(std::size_t locate) const noexcept { return desks_[locate].accounts; }
    const std::vector<Trade>& trades() const noexcept { return trades_; }

  private:
    static constexpr std::int64_t kNever = std::numeric_limits<std::int64_t>::max();
    static constexpr std::int64_t kNone = std::numeric_limits<std::int64_t>::min();  // the price of no order
    static constexpr std::int64_t kStay = kNone + 1;  // a change that leaves an order alone
    enum : std::size_t { kTouch = 0, kFifo = 1, kThrough = 2, kL2 = 3 };

    struct Quote {
        std::int64_t key = kNone;  // its price, signed like the book's: larger is better
        std::int64_t left = 0;
        std::uint32_t placed = 0;  // orders with a later number are behind it
        std::int64_t ahead = 0, passed = 0, passed_at = -1;  // the queue
        double ahead2 = 0, behind2 = 0;                      // the L2 estimate of it
    };
    struct Trader {
        std::array<Quote, 2> quotes;  // bid, ask
        std::array<std::int64_t, 2> want{kStay, kStay};  // the change that is on its way,
        std::array<bool, 2> had{};                       // whether it is about an order that was there,
        std::int64_t act = kNever;                       // and when it arrives
        std::int64_t position = 0;
        double aside = 0;
        std::int64_t limit = 0, delay = 0;
        std::size_t model = 0;
    };
    struct Fill {
        std::int64_t ts;
        double shares, paid;  // signed: negative for a sale
        std::uint32_t trader;
    };
    struct View {  // the best quotes
        std::array<std::int64_t, 2> key{kNone, kNone}, shares{};
        bool good = false;  // both sides quoted, bid < ask, trading
        bool operator==(const View& o) const noexcept { return key == o.key && shares == o.shares && good == o.good; }
    };
    struct Desk {
        std::int64_t wake = 0;  // nothing is due before this
        std::int64_t news = kNever;  // the time of the last event, until the traders have looked at what came of it
        bool known = false, open = false, halted = false, traced = false;
        bool filled = false;  // an order of ours traded, or was taken out, at `news`
        double mid = 0;  // of the last good view
        View view;
        std::vector<Trader> traders;
        std::vector<Account> accounts;
        std::vector<Fill> fills;               // in the order of time, until they are marked at every horizon
        std::array<std::size_t, kMarks> head{};  // the first fill that is not marked yet
    };

    Desk& desk(std::uint16_t locate) {
        while (locate >= desks_.size()) {
            desks_.emplace_back();
            desks_.back().wake = shift_.first;
        }
        return desks_[locate];
    }
    static int sign(std::size_t side) noexcept { return side == 0 ? 1 : -1; }
    static View see(const Stock& s, bool halted) noexcept;
    void begin(Desk& d, const Stock& s);
    void advance(Desk& d, std::uint16_t locate, std::int64_t ts, std::uint32_t number, const Stock& s);
    void apply(Desk& d, std::uint16_t locate, const Event& e, const Stock& s);
    std::int64_t reached(Quote& q, std::size_t model, int side, const Event& e, const Stock& s) const noexcept;
    void look(Desk& d, const Stock& s) const noexcept;
    void think(const View& v, Trader& t, std::int64_t ts) const noexcept;
    void change(Desk& d, std::size_t k, std::uint32_t number, const Stock& s) const noexcept;
    void close(Desk& d, const Stock& s) const;
    void mark(Desk& d, std::int64_t ts, const Stock& s) const;

    Shift shift_;
    std::vector<std::string> only_, trace_;
    std::vector<Desk> desks_;  // by stock locate
    std::vector<Trade> trades_;
};

}  // namespace markout::itch
