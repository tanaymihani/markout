// See execution.hpp.
#include "execution.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace markout::itch {
namespace {

constexpr double kDust = 1e-6;  // shares: rounding error in the L2 estimate (fills.DUST)

bool contains(const std::vector<std::string>& names, const std::string& name) {
    return std::find(names.begin(), names.end(), name) != names.end();
}

std::int64_t depth_at(const BookSide& book, std::int64_t key) noexcept {
    for (std::size_t k = 0; k < book.size(); ++k) {
        const Level l = book.level(k);
        if (l.key == key) return l.shares;
        if (l.key < key) break;
    }
    return 0;
}

// What it costs to take `shares` from one side of the book, a share at a time from the best price on, against
// the mid at the start. NaN if that side is empty. A book too thin for all of it gives the rest at its last price.
double sweep(const BookSide& book, std::int64_t shares, double signed_mid) {
    if (shares == 0) return 0.0;
    if (book.empty()) return std::numeric_limits<double>::quiet_NaN();
    double cost = 0;
    for (std::size_t k = 0; shares > 0 && k < book.size(); ++k) {
        const Level l = book.level(k);
        const std::int64_t n = k + 1 == book.size() ? shares : std::min(shares, l.shares);
        cost += static_cast<double>(n) * (-static_cast<double>(l.key) - signed_mid);
        shares -= n;
    }
    return cost;
}

}  // namespace

Execution::Execution(Work work, std::vector<std::string> only, std::vector<std::string> trace)
    : work_(std::move(work)), only_(std::move(only)), trace_(std::move(trace)) {
    if (work_.every <= 0 || work_.shares <= 0 || work_.levels == 0 || work_.first < 0 || work_.latency < 0)
        throw std::invalid_argument("jobs need a positive interval, order size and number of levels, and a latency >= 0");
    if (work_.tactics.empty()) throw std::invalid_argument("no tactics");
    ways_.push_back(Way{false, false, work_.latency});
    for (const Tactic& t : work_.tactics) {
        if (t.wait < 0 || t.delay < 0 || t.lag < 0 || !(t.thin >= 0 && t.thin <= 1) || !(t.tight >= 0))
            throw std::invalid_argument("a tactic needs wait, delay, lag and tight >= 0 and thin between 0 and 1");
        const Way way = t.peg ? Way{true, t.back, t.lag} : ways_[0];
        const auto known = std::find(ways_.begin(), ways_.end(), way);
        line_.push_back(static_cast<std::size_t>(known - ways_.begin()));
        if (known == ways_.end()) ways_.push_back(way);
    }
}

// The first message of a stock that comes after `first`: is there anything to do here, and from when on?
void Execution::open(Desk& d, std::uint16_t locate, const Stock& s) {
    d.known = true;
    if (!only_.empty() && !contains(only_, s.listing.symbol)) {
        d.next = kNever;
        return;
    }
    d.traced = contains(trace_, s.listing.symbol);
    d.next = work_.first;
    if (work_.staggered) {  // spread the stocks evenly over the interval (Knuth's multiplicative hash)
        const auto h = static_cast<std::uint32_t>(std::uint32_t{locate} * 2654435761U);
        d.next += static_cast<std::int64_t>(static_cast<double>(h) / 4294967296.0 * static_cast<double>(work_.every));
    }
    const std::size_t cells = work_.tactics.size() * kModels;
    d.bill.cost.assign(cells, 0.0);
    d.bill.got.assign(cells, 0.0);
    d.bill.relative_cost.assign(kLopsided * cells, 0.0);
    d.bill.relative_got.assign(kLopsided * cells, 0.0);
}

// Everything that falls due before a message at ts. The book has not changed since the last one.
void Execution::advance(Desk& d, std::uint16_t locate, std::int64_t ts, std::uint32_t number, const Stock& s) {
    if (!d.known) open(d, locate, s);
    for (; d.next <= work_.last && d.next < ts; d.next += work_.every) start(d, locate, d.next, s);
    d.wake = d.next <= work_.last ? d.next : kNever;
    std::size_t kept = 0;
    for (const std::uint32_t slot : d.live) {
        Job& j = d.jobs[slot];
        if (j.next < ts) settle(j, ts, number, s);
        if (j.open == 0) {
            close(d, j);
            d.free.push_back(slot);
        } else {
            d.live[kept++] = slot;
            d.wake = std::min(d.wake, j.next);
        }
    }
    d.live.resize(kept);
}

// One job to buy and one to sell, with the book as it stood at `at`.
void Execution::start(Desk& d, std::uint16_t locate, std::int64_t at, const Stock& s) {
    if (d.halted) {
        ++d.bill.halted;
        return;
    }
    if (s.bids.empty() || s.asks.empty()) {
        ++d.bill.one_sided;
        return;
    }
    const std::int64_t bid = s.bids.level(0).key, ask = -s.asks.level(0).key;
    if (bid >= ask) {
        ++d.bill.crossed;
        return;
    }
    const std::size_t n = work_.tactics.size();
    const auto spread = static_cast<double>(ask - bid);
    d.spreads += spread;
    ++d.starts;
    for (const int side : {1, -1}) {
        std::uint32_t slot;
        if (d.free.empty()) {
            slot = static_cast<std::uint32_t>(d.jobs.size());
            d.jobs.emplace_back();
        } else {
            slot = d.free.back();
            d.free.pop_back();
        }
        Job& j = d.jobs[slot];
        const Level near = s.side(side).level(0), far = s.side(-side).level(0);
        j.done = Done{locate, static_cast<std::int8_t>(side), at, 0.5 * static_cast<double>(bid + ask), spread,
                      near.shares, far.shares};
        Line l;
        l.live = true;
        l.left.fill(work_.shares);
        l.move = at + work_.latency;
        j.lines.assign(ways_.size(), l);
        for (std::size_t k = 0; k < ways_.size(); ++k)  // a pegged order gets its price from the exchange when it arrives
            if (!ways_[k].peg || ways_[k].lag > 0) j.lines[k].want = near.key;
        j.open = n;
        j.spoiled = false;
        j.cost.assign(n * kModels, 0.0);
        j.got.assign(n * kModels, 0.0);
        j.due.resize(n);
        j.next = at + work_.latency;
        for (std::size_t i = 0; i < n; ++i) j.due[i] = at + std::max(work_.tactics[i].wait, work_.latency);
        const double share = static_cast<double>(far.shares) / static_cast<double>(near.shares + far.shares);
        j.fifth = std::min(static_cast<std::size_t>(share * static_cast<double>(kLopsided)), kLopsided - 1);
        j.usual = d.spreads / static_cast<double>(d.starts);
        j.thinnest = j.tightest = std::numeric_limits<double>::infinity();
        watch(j, share, spread, at);
        d.live.push_back(slot);
    }
}

// An order that is not where it should be is sent there: `lag` from now it arrives at what is the best price now.
void Execution::steer(Line& l, const Way& w, int side, const Stock& s, std::int64_t ts) noexcept {
    if (!l.live || l.move != kNever) return;
    const BookSide &own = s.side(side), &far = s.side(-side);
    if (own.empty()) return;  // nobody to follow
    const std::int64_t best = own.level(0).key;
    if (!far.empty() && best >= -far.level(0).key) return;  // no order can rest there
    if (l.key != kNone && !(w.peg && (best > l.key || (w.back && best < l.key)))) return;
    l.want = best;
    l.move = ts + w.lag;
}

// The order on its way joins the end of the line at its price. Orders with a number from `number` on will be behind it.
void Execution::arrive(Line& l, const Job& j, const Way& w, std::uint32_t number, const Stock& s) const noexcept {
    const std::int64_t at = std::exchange(l.move, kNever);
    const int side = j.done.side;
    const BookSide &own = s.side(side), &far = s.side(-side);
    if (!l.live) return;
    l.key = l.want != kNone ? l.want : own.empty() ? kNone : own.level(0).key;
    if (!far.empty() && l.key >= -far.level(0).key) l.key = kNone;  // it would trade at once: refused
    if (l.key != kNone) {
        l.edge = static_cast<double>(l.key) - side * j.done.mid;
        l.placed = number - 1;
        l.ahead = depth_at(own, l.key);
        l.ahead2 = static_cast<double>(l.ahead);
        l.behind2 = 0;
        l.passed = 0;
        if (!w.peg && lost(own, l.key)) l.live = false;
    }
    steer(l, w, side, s, at);
}

// Whether a price is beyond the levels that are in sight.
bool Execution::lost(const BookSide& own, std::int64_t key) const noexcept {
    return own.size() >= work_.levels && key < own.level(work_.levels - 1).key;
}

// The far side is thinner, or the spread tighter, than ever since the job began: tactics that waited for this now cross.
void Execution::watch(Job& j, double far_share, double spread, std::int64_t ts) const noexcept {
    if (!(far_share < j.thinnest) && !(spread < j.tightest)) return;
    for (std::size_t i = 0; i < work_.tactics.size(); ++i) {
        const Tactic& t = work_.tactics[i];
        const bool thin = far_share < t.thin && t.thin <= j.thinnest;
        const bool tight = spread <= t.tight * j.usual && t.tight * j.usual < j.tightest;
        if ((thin || tight) && j.due[i] != kNever) {
            j.due[i] = std::min(j.due[i], ts + t.delay);
            j.next = std::min(j.next, j.due[i]);
        }
    }
    j.thinnest = std::min(j.thinnest, far_share);
    j.tightest = std::min(j.tightest, spread);
}

void Execution::apply(Desk& d, const Event& e, const Stock& s) {
    if (e.type == kTradingHalt) {
        for (const std::uint32_t slot : d.live) {
            ++d.bill.spoiled;
            d.free.push_back(slot);
        }
        d.live.clear();
        return;
    }
    d.news = e.ts;
    for (const std::uint32_t slot : d.live) {
        Job& j = d.jobs[slot];
        const int side = j.done.side;
        for (Line& l : j.lines)
            if (l.live && l.key != kNone) meet(l, side, e, s);
        if (Line& post = j.lines[0]; e.type == kSubmit && e.side == side && post.key != kNone && lost(s.side(side), post.key))
            post.live = false;
    }
}

// Everything that happened at d.news is in, so the best quotes can be judged. In between they may show what nobody has
// ever seen: an order that is replaced has left and is not back yet, or a large one has only begun to walk the book.
void Execution::look(Desk& d, const Stock& s) const noexcept {
    const std::int64_t ts = std::exchange(d.news, kNever);
    const bool quoted = !s.bids.empty() && !s.asks.empty() && s.bids.level(0).key < -s.asks.level(0).key;
    const Level bid = quoted ? s.bids.level(0) : Level{}, ask = quoted ? s.asks.level(0) : Level{};
    const auto spread = static_cast<double>(-ask.key - bid.key), all = static_cast<double>(bid.shares + ask.shares);
    for (const std::uint32_t slot : d.live) {
        Job& j = d.jobs[slot];
        const int side = j.done.side;
        for (std::size_t k = 0; k < ways_.size(); ++k) {
            steer(j.lines[k], ways_[k], side, s, ts);
            j.next = std::min(j.next, j.lines[k].move);
        }
        if (quoted) watch(j, static_cast<double>(side > 0 ? ask.shares : bid.shares) / all, spread, ts);
        d.wake = std::min(d.wake, j.next);
    }
}

// What an event does to one resting order: Market::apply, for a single order.
void Execution::meet(Line& l, int side, const Event& e, const Stock& s) const noexcept {
    const auto fill = [&](std::size_t m, std::int64_t shares) {
        shares = std::min(shares, l.left[m]);
        if (shares <= 0) return;
        l.left[m] -= shares;
        l.paid[m] += static_cast<double>(shares) * l.edge;
    };
    const auto reach = [&] {  // the shares went past our price, so they would have met us first
        l.ahead2 = l.behind2 = 0;
        fill(kTouch, work_.shares);
        fill(kFifo, e.shares);
        fill(kThrough, e.shares);
        fill(kL2, e.shares);
    };
    const std::int64_t at = side * e.price;  // the event's price, as a key of our side
    const bool own = e.side == side;
    switch (e.type) {
        case kSubmit:
            if (!own) {
                if (l.key >= at) reach();
            } else if (l.key == at) {
                l.behind2 += static_cast<double>(e.shares);
            }
            break;
        case kCancel:
        case kDelete:
            if (own && l.key == at) {
                if (e.born <= l.placed) l.ahead = std::max<std::int64_t>(0, l.ahead - e.shares);
                const double c = static_cast<double>(e.shares), a = l.ahead2, b = l.behind2, all = a + b;
                if (all > 0) {
                    const double from_ahead = c * (a / all), left = b - (c - from_ahead);
                    l.ahead2 = std::max(0.0, a - from_ahead + std::min(left, 0.0));
                    l.behind2 = std::max(0.0, left);
                }
            }
            break;
        case kExecute:
            if (l.key == at) {
                fill(kTouch, work_.shares);
                if (!own) break;
                if (e.born <= l.placed) {
                    l.ahead = std::max<std::int64_t>(0, l.ahead - e.shares);
                    if (l.ahead == 0 && l.passed > 0 && l.passed_at == e.ts) fill(kFifo, std::exchange(l.passed, 0));
                } else if (l.ahead == 0) {
                    fill(kFifo, e.shares);
                } else {
                    l.passed = e.shares + (l.passed_at == e.ts ? l.passed : 0);
                    l.passed_at = e.ts;
                }
                const auto x = static_cast<double>(e.shares);
                const double took = std::min(l.ahead2, x);
                l.ahead2 -= took;
                fill(kL2, static_cast<std::int64_t>(std::floor(x - took + kDust)));
            } else if (own && l.key > at) {
                reach();
            }
            break;
        case kHidden:
            if (l.key > at) {
                reach();
            } else if (l.key == at) {
                fill(kTouch, work_.shares);
                const BookSide& book = s.side(side);
                if (book.empty() || book.level(0).key < at) {  // no displayed order is left at the price
                    l.ahead2 = l.behind2 = 0;
                    fill(kFifo, e.shares);
                    fill(kL2, e.shares);
                }
            }
            break;
        default:  // a cross trades outside the queue
            break;
    }
    l.live = l.left[kTouch] + l.left[kFifo] + l.left[kThrough] + l.left[kL2] > 0;
}

// What falls due before the message at ts, with the book as it stood until then: orders on their way arrive, and the
// tactics whose time has come cross with what is left.
void Execution::settle(Job& j, std::int64_t ts, std::uint32_t number, const Stock& s) const {
    const int side = j.done.side;
    const BookSide& far = s.side(-side);
    const double shares = static_cast<double>(work_.shares), signed_mid = side * j.done.mid;
    j.next = kNever;
    for (std::size_t k = 0; k < ways_.size(); ++k) {
        Line& l = j.lines[k];
        while (l.move < ts) arrive(l, j, ways_[k], number, s);
        j.next = std::min(j.next, l.move);
    }
    for (std::size_t i = 0; i < work_.tactics.size(); ++i) {
        if (j.due[i] >= ts) {
            j.next = std::min(j.next, j.due[i]);
            continue;
        }
        const Line& l = j.lines[line_[i]];
        for (std::size_t m = 0; m < kModels; ++m) {
            const bool now = work_.tactics[i].wait == 0;  // never rested
            const std::int64_t left = now ? work_.shares : l.left[m];
            const double cost = (now ? 0.0 : l.paid[m]) + sweep(far, left, signed_mid);
            j.spoiled |= std::isnan(cost);
            j.cost[i * kModels + m] = cost / shares;
            j.got[i * kModels + m] = 1.0 - static_cast<double>(left) / shares;
        }
        j.due[i] = kNever;
        --j.open;
    }
}

void Execution::close(Desk& d, Job& j) {
    Bill& b = d.bill;
    if (j.spoiled) {
        ++b.spoiled;
        return;
    }
    const std::size_t cells = j.cost.size();
    ++b.jobs[j.fifth];
    b.inverse_mid[j.fifth] += 1.0 / j.done.mid;
    b.mid += j.done.mid;
    b.spread += j.done.spread;
    for (std::size_t c = 0; c < cells; ++c) {
        b.cost[c] += j.cost[c];
        b.got[c] += j.got[c];
        b.relative_cost[j.fifth * cells + c] += j.cost[c] / j.done.mid;
        b.relative_got[j.fifth * cells + c] += j.got[c] / j.done.mid;
    }
    if (d.traced) {
        done_.push_back(j.done);
        costs_.insert(costs_.end(), j.cost.begin(), j.cost.end());
        gots_.insert(gots_.end(), j.got.begin(), j.got.end());
    }
}

void Execution::finish(const std::vector<Stock>& stocks) {
    for (std::size_t k = 0; k < stocks.size(); ++k) {
        const auto locate = static_cast<std::uint16_t>(k);
        Desk& d = desk(locate);
        if (stocks[k].listing.symbol.empty()) continue;
        if (d.news != kNever) look(d, stocks[k]);
        advance(d, locate, kNever, std::numeric_limits<std::uint32_t>::max(), stocks[k]);
    }
}

}  // namespace markout::itch
