// A sink for itch::Handler that does a trading desk's daily job in every stock at once: buy, or sell, a
// hundred shares within a few minutes, as cheaply as possible.
//
// Every so often one job to buy and one to sell starts in each stock. A job is done once by every tactic
// of the plan and under each of the four fill rules of market.hpp, as if the others did not exist. Its
// cost is the price paid against the mid at the start (the implementation shortfall), signed so that a
// cost is positive.
//
// A tactic rests an order at the best price of its own side, or crosses the spread:
//   wait 0      cross at once
//   wait        rest, and cross with what is left after `wait`
//   peg         keep the order at the best price of all others: move it there each time that price changes, at the
//               same moment, as an exchange does for a pegged order, or `lag` later, as a desk does by itself
//   back        whether it also moves back, away from the other side, when everybody else has left its price. An
//               exchange's pegged order does; without it the order only chases a price that runs away
//   thin        cross earlier, `delay` after the other side of the best quotes first shows less than this share
//               of the two: the price is about to run away
//   tight       cross earlier, `delay` after the spread is first at most this many times its average at the
//               starts so far today: crossing is cheap now
//
// The first order, or the market order, needs `latency` to get there. The desk looks at the book once all messages
// with the same time are in, and an order that it moves by itself goes to the price it saw then. If it would trade
// at once by the time it arrives, it is refused (post-only), and the desk looks again.
//
// Crossing takes what the book shows, level by level. The rules for a resting order are those of
// market.hpp and markout.lob.fills; tests/test_lob_execution.py compares every job with a Python version
// that is built on them.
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

inline constexpr std::size_t kLopsided = 5;  // jobs are also added up by the far side's share at the start, in fifths

struct Tactic {  // times in nanoseconds
    std::int64_t wait = 0;
    bool peg = false, back = true;
    double thin = 0, tight = 0;  // 0: never
    std::int64_t delay = 0;
    std::int64_t lag = 0;
};

struct Work {  // times in nanoseconds, after midnight for `first` and `last`
    std::int64_t first = 0, last = 0, every = 1;  // when jobs start
    bool staggered = false;  // each stock starts at its own moment within `every`, not all on the minute
    std::int64_t shares = 100;
    std::size_t levels = 10;  // an order that stays and is beyond this many price levels is lost sight of; the feed needs no limit
    std::int64_t latency = 0;  // from the start of a job to the arrival of its first order
    std::vector<Tactic> tactics;
};

struct Bill {  // all jobs of one stock on one day
    std::array<std::int64_t, kLopsided> jobs{};
    std::array<double, kLopsided> inverse_mid{};
    std::int64_t one_sided = 0, crossed = 0, halted = 0;  // moments without a job: a side was empty, bid >= ask, a halt
    std::int64_t spoiled = 0;                 // jobs cut off by a halt or an empty side: not counted anywhere
    double mid = 0, spread = 0;               // sums over the jobs
    std::vector<double> cost, got;            // [tactic][model]: dollars x 10^4 a share; share that rested and filled
    std::vector<double> relative_cost, relative_got;  // [fifth][tactic][model]: both over the mid
};

struct Done {  // one job, for the traced stocks
    std::uint16_t locate = 0;
    std::int8_t side = 0;
    std::int64_t start = 0;
    double mid = 0, spread = 0;
    std::int64_t near = 0, far = 0;  // shares at the best prices when it started
};

class Execution {
  public:
    // `only`: work in these stocks (all, if empty). `trace`: stocks whose jobs are kept one by one.
    explicit Execution(Work work, std::vector<std::string> only = {}, std::vector<std::string> trace = {});

    void clock(std::uint16_t locate, std::int64_t ts, std::uint32_t number, const Stock& s) {
        Desk& d = desk(locate);
        if (d.news < ts) look(d, s);
        if (d.wake < ts) advance(d, locate, ts, number, s);
    }
    void event(std::uint16_t locate, const Event& e, const Stock& s) {
        Desk& d = desks_[locate];
        if (e.type == kTradingHalt) d.halted = e.price != 1;
        if (!d.live.empty()) apply(d, e, s);
    }
    void finish(const std::vector<Stock>& stocks);  // after the feed: settle what is still open

    const Work& work() const noexcept { return work_; }
    const Bill& bill(std::size_t locate) const noexcept { return desks_[locate].bill; }  // after `finish`
    const std::vector<Done>& done() const noexcept { return done_; }
    const std::vector<double>& costs() const noexcept { return costs_; }  // [job][tactic][model], as `done`
    const std::vector<double>& gots() const noexcept { return gots_; }

  private:
    static constexpr std::int64_t kNever = std::numeric_limits<std::int64_t>::max();
    static constexpr std::int64_t kNone = std::numeric_limits<std::int64_t>::min();  // the price of no order
    enum : std::size_t { kTouch = 0, kFifo = 1, kThrough = 2, kL2 = 3 };

    struct Way {  // how a resting order moves; tactics that share one share the order
        bool peg = false, back = false;
        std::int64_t lag = 0;  // from what the desk sees to an order's arrival
        bool operator==(const Way& o) const noexcept { return peg == o.peg && back == o.back && lag == o.lag; }
    };
    struct Line {  // one resting order under all four models
        std::int64_t key = kNone;   // its price, signed like the book's: larger is better
        std::int64_t want = kNone;  // the price of the order on its way; kNone: the best one when it arrives
        std::int64_t move = kNever;  // when that is
        double edge = 0;       // what a share costs there, against the mid at the start (negative: a gain)
        std::uint32_t placed = 0;  // orders with a later number are behind it
        bool live = false;
        std::array<std::int64_t, kModels> left{};
        std::array<double, kModels> paid{};
        std::int64_t ahead = 0, passed = 0, passed_at = -1;
        double ahead2 = 0, behind2 = 0;
    };
    struct Job {
        Done done;
        std::vector<Line> lines;  // one for each of `ways_`
        double usual = 0;                 // the average spread so far today
        double thinnest = 0, tightest = 0;  // the smallest share of the far side and the smallest spread so far
        std::int64_t next = 0;  // the first of `due` and of the moves
        std::size_t open = 0;   // tactics that are not settled
        std::size_t fifth = 0;
        bool spoiled = false;
        std::vector<std::int64_t> due;  // [tactic]: when it crosses with what is left
        std::vector<double> cost, got;  // [tactic][model]
    };
    struct Desk {
        std::int64_t wake = 0;  // nothing is due before this
        std::int64_t news = kNever;  // the time of the last event, until the desk has looked at what came of it
        std::int64_t next = 0;  // the next job
        double spreads = 0;     // sum over the moments at which jobs started, and their number
        std::int64_t starts = 0;
        bool known = false, traced = false, halted = false;
        std::vector<Job> jobs;
        std::vector<std::uint32_t> live, free;
        Bill bill;
    };

    Desk& desk(std::uint16_t locate) {
        while (locate >= desks_.size()) {
            desks_.emplace_back();
            desks_.back().wake = work_.first - 1;
        }
        return desks_[locate];
    }
    void open(Desk& d, std::uint16_t locate, const Stock& s);
    void advance(Desk& d, std::uint16_t locate, std::int64_t ts, std::uint32_t number, const Stock& s);
    void start(Desk& d, std::uint16_t locate, std::int64_t at, const Stock& s);
    void look(Desk& d, const Stock& s) const noexcept;
    void watch(Job& j, double far_share, double spread, std::int64_t ts) const noexcept;
    void apply(Desk& d, const Event& e, const Stock& s);
    void meet(Line& l, int side, const Event& e, const Stock& s) const noexcept;
    void arrive(Line& l, const Job& j, const Way& w, std::uint32_t number, const Stock& s) const noexcept;
    static void steer(Line& l, const Way& w, int side, const Stock& s, std::int64_t ts) noexcept;
    bool lost(const BookSide& own, std::int64_t key) const noexcept;
    void settle(Job& j, std::int64_t ts, std::uint32_t number, const Stock& s) const;
    void close(Desk& d, Job& j);

    Work work_;
    std::vector<Way> ways_;          // the first one is the order that stays where it is
    std::vector<std::size_t> line_;  // [tactic]: which of them it uses
    std::vector<std::string> only_, trace_;
    std::vector<Desk> desks_;  // by stock locate
    std::vector<Done> done_;
    std::vector<double> costs_, gots_;
};

}  // namespace markout::itch
