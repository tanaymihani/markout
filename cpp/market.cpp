// See market.hpp. The comments (1) to (4) name the steps of markout.lob.fills.simulate_python.
#include "market.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace markout::itch {
namespace {

constexpr double kDust = 1e-6;  // shares: rounding error in the L2 estimate (fills.DUST)
constexpr std::int64_t kTick = 100;

}  // namespace

Market::Market(const Plan& plan, std::vector<std::string> trace)
    : plan_(plan), trace_(std::move(trace)) {
    if (plan.every <= 0 || plan.wait < 0 || plan.shares <= 0 || plan.levels == 0 || plan.first < 0)
        throw std::invalid_argument("a plan needs a positive interval, order size and number of levels");
    if (!std::is_sorted(plan.horizons.begin(), plan.horizons.end()) || plan.horizons[0] < 0)
        throw std::invalid_argument("horizons must be given shortest first");
}

void Market::count(Summary& sum, const Event& e) noexcept {
    if (e.type == kExecute) {
        ++sum.trades;
        sum.traded += e.shares;
    } else if (e.type == kHidden) {
        ++sum.hidden_trades;
        sum.hidden_traded += e.shares;
    }
}

// Everything that falls due before a message at ts. The book has not changed since the last one.
void Market::advance(Desk& d, std::uint16_t locate, std::int64_t ts, std::uint32_t number, const Stock& s) {
    if (d.next == plan_.first && !trace_.empty())
        d.traced = std::find(trace_.begin(), trace_.end(), s.listing.symbol) != trace_.end();
    for (; d.next <= plan_.last && d.next < ts; d.next += plan_.every) decide(d, locate, d.next, ts, number, s);
    d.wake = d.next <= plan_.last ? d.next : kNever;

    for (auto& side : d.resting) {  // (1) orders whose time is up; all wait equally long, so the oldest go first
        std::size_t n = 0;
        while (n < side.size() && d.orders[side[n].slot].deadline < ts) close(d, side[n++].slot);
        side.erase(side.begin(), side.begin() + static_cast<std::ptrdiff_t>(n));
        if (!side.empty()) d.wake = std::min(d.wake, d.orders[side.front().slot].deadline);
    }

    const double mid = s.bids.empty() || s.asks.empty()
                           ? std::numeric_limits<double>::quiet_NaN()
                           : 0.5 * static_cast<double>(s.bids.level(0).key - s.asks.level(0).key);
    for (std::size_t h = 0; h < kHorizons; ++h) {
        Marks& marks = d.marks[h];
        while (!marks.empty() && marks.front().due < ts) {
            const Mark m = marks.front();
            marks.pop();
            Record& r = d.orders[m.slot].record;
            r.gain[m.model][h] += static_cast<double>(m.shares) * r.side * (mid - static_cast<double>(r.price));
            release(d, m.slot);
        }
        if (!marks.empty()) d.wake = std::min(d.wake, marks.front().due);
    }
}

// (4) One order on each side at the best prices, as the book stood at `at`. `until` is the next message.
void Market::decide(Desk& d, std::uint16_t locate, std::int64_t at, std::int64_t until, std::uint32_t number,
                    const Stock& s) {
    Summary& sum = d.sum;
    if (s.bids.empty() || s.asks.empty()) {
        ++sum.one_sided;
        return;
    }
    const std::int64_t bid = s.bids.level(0).key, ask = -s.asks.level(0).key;
    const double mid = 0.5 * static_cast<double>(bid + ask), spread = static_cast<double>(ask - bid);
    ++sum.decisions;
    sum.one_tick += ask - bid == kTick;
    sum.crossed += bid >= ask;
    sum.mid += mid;
    sum.inverse_mid += 1.0 / mid;
    sum.spread += spread;
    sum.relative_spread += spread / mid;
    for (const int side : {1, -1}) {
        Record r;
        r.locate = locate;
        r.side = static_cast<std::int8_t>(side);
        r.decided = at;
        r.price = side > 0 ? bid : ask;
        r.queue = s.side(side).level(0).shares;
        r.lean = lean_of(r.queue, s.side(-side).level(0).shares);
        r.mid = mid;
        Tally& t = sum.lean[static_cast<std::size_t>(r.lean)];
        ++t.orders;
        t.queue += static_cast<double>(r.queue);
        t.log_queue += std::log2(static_cast<double>(r.queue));
        if (bid >= ask || at + plan_.wait < until) {  // rejected, or gone before anything happens
            settle(d, r);
            continue;
        }
        std::uint32_t slot;
        if (d.free.empty()) {
            slot = static_cast<std::uint32_t>(d.orders.size());
            d.orders.emplace_back();
        } else {
            slot = d.free.back();
            d.free.pop_back();
        }
        Resting& o = d.orders[slot] = Resting{};
        o.record = r;
        o.deadline = at + plan_.wait;
        o.placed = number - 1;
        o.left.fill(plan_.shares);
        o.alive = static_cast<int>(kModels);
        o.open = 1;
        o.ahead = r.queue;
        o.ahead2 = static_cast<double>(r.queue);
        d.resting[index(side)].push_back(Place{side * r.price, slot});
    }
}

// (2) and (3): the event itself, and orders whose price leaves the visible levels.
void Market::apply(Desk& d, std::uint16_t, const Event& e, const Stock& s) {
    auto& own = d.resting[index(e.side)];
    auto& other = d.resting[index(-e.side)];
    const std::int64_t key = e.side * e.price;  // the same price is -key on the other side
    switch (e.type) {
        case kSubmit: {
            for (const Place& p : other)  // at our price or beyond it: it would have traded with us
                if (p.key >= -key) reach(d, p.slot, e);
            for (const Place& p : own)
                if (p.key == key) d.orders[p.slot].behind2 += static_cast<double>(e.shares);
            const BookSide& side = s.side(e.side);  // only a new price can push another one out of view
            if (side.size() >= plan_.levels) {
                const std::int64_t deepest = side.level(plan_.levels - 1).key;
                const auto gone = [&](const Place& p) {
                    if (p.key >= deepest) return false;
                    close(d, p.slot);
                    return true;
                };
                own.erase(std::remove_if(own.begin(), own.end(), gone), own.end());
            }
            break;
        }
        case kCancel:
        case kDelete:
            for (const Place& p : own)
                if (p.key == key) queue_cancel(d.orders[p.slot], e);
            break;
        case kExecute:
            for (const Place& p : own) {
                if (p.key == key) {
                    fill(d, p.slot, kTouch, plan_.shares, e.ts);
                    queue_trade(d, p.slot, e);
                } else if (p.key > key) {  // the trade went past our price
                    reach(d, p.slot, e);
                }
            }
            for (const Place& p : other)
                if (p.key == -key) fill(d, p.slot, kTouch, plan_.shares, e.ts);
            break;
        case kHidden:  // may have hit either side
            for (const int side : {1, -1}) {
                const std::int64_t at = side * e.price;
                const BookSide& book = s.side(side);
                const bool alone = book.empty() || book.level(0).key < at;  // no displayed order is left at the price
                for (const Place& p : d.resting[index(side)]) {
                    if (p.key > at) {
                        reach(d, p.slot, e);
                    } else if (p.key == at) {
                        fill(d, p.slot, kTouch, plan_.shares, e.ts);
                        if (!alone) continue;
                        Resting& o = d.orders[p.slot];
                        o.ahead2 = o.behind2 = 0;
                        fill(d, p.slot, kFifo, e.shares, e.ts);
                        fill(d, p.slot, kL2, e.shares, e.ts);
                    }
                }
            }
            break;
        case kTradingHalt:
            for (auto& side : d.resting) {
                for (const Place& p : side) close(d, p.slot);
                side.clear();
            }
            break;
        default:  // a cross trades outside the queue
            break;
    }
    if (!d.swept) sweep(d);
}

// Shares went past our price, so they would have met us first. Nobody else is left there.
void Market::reach(Desk& d, std::uint32_t slot, const Event& e) {
    Resting& o = d.orders[slot];
    o.ahead2 = o.behind2 = 0;
    fill(d, slot, kTouch, plan_.shares, e.ts);
    fill(d, slot, kFifo, e.shares, e.ts);
    fill(d, slot, kThrough, e.shares, e.ts);
    fill(d, slot, kL2, e.shares, e.ts);
}

// A displayed order traded at our price.
void Market::queue_trade(Desk& d, std::uint32_t slot, const Event& e) {
    Resting& o = d.orders[slot];
    if (e.born <= o.placed) {  // it was in front of us
        o.ahead = std::max<std::int64_t>(0, o.ahead - e.shares);
        if (o.ahead == 0 && o.passed > 0 && o.passed_at == e.ts)
            fill(d, slot, kFifo, std::exchange(o.passed, 0), e.ts);
    } else if (o.ahead == 0) {
        fill(d, slot, kFifo, e.shares, e.ts);
    } else {  // it passed us with a queue still ahead: remember it for this timestamp
        o.passed = e.shares + (o.passed_at == e.ts ? o.passed : 0);
        o.passed_at = e.ts;
    }
    const auto x = static_cast<double>(e.shares);
    const double took = std::min(o.ahead2, x);
    o.ahead2 -= took;
    fill(d, slot, kL2, static_cast<std::int64_t>(std::floor(x - took + kDust)), e.ts);
}

// Shares left our price without a trade there.
void Market::queue_cancel(Resting& o, const Event& e) noexcept {
    if (e.born <= o.placed) o.ahead = std::max<std::int64_t>(0, o.ahead - e.shares);
    const double c = static_cast<double>(e.shares), a = o.ahead2, b = o.behind2, all = a + b;
    if (all > 0) {  // the L2 model cannot know whose they were: pro rata
        const double from_ahead = c * (a / all), left = b - (c - from_ahead);
        o.ahead2 = std::max(0.0, a - from_ahead + std::min(left, 0.0));
        o.behind2 = std::max(0.0, left);
    }
}

void Market::fill(Desk& d, std::uint32_t slot, std::size_t model, std::int64_t shares, std::int64_t ts) {
    Resting& o = d.orders[slot];
    shares = std::min(shares, o.left[model]);
    if (shares <= 0) return;
    o.left[model] -= shares;
    o.record.filled[model] += shares;
    o.record.last_fill[model] = ts;
    for (std::size_t h = 0; h < kHorizons; ++h)
        d.marks[h].push(Mark{ts + plan_.horizons[h], shares, slot, static_cast<std::uint32_t>(model)});
    o.open += static_cast<int>(kHorizons);
    d.wake = std::min(d.wake, ts + plan_.horizons[0]);
    if (o.left[model] == 0 && --o.alive == 0) d.swept = false;
}

// Orders that are filled under every model leave the lists.
void Market::sweep(Desk& d) {
    for (auto& side : d.resting) {
        const auto done = [&](const Place& p) {
            if (d.orders[p.slot].alive > 0) return false;
            release(d, p.slot);
            return true;
        };
        side.erase(std::remove_if(side.begin(), side.end(), done), side.end());
    }
    d.swept = true;
}

// The order stops resting: too old, out of view, or halted. (The caller takes it off its list.)
void Market::close(Desk& d, std::uint32_t slot) {
    Resting& o = d.orders[slot];
    o.left.fill(0);
    o.alive = 0;
    release(d, slot);
}

void Market::release(Desk& d, std::uint32_t slot) {
    if (--d.orders[slot].open > 0) return;
    settle(d, d.orders[slot].record);
    d.free.push_back(slot);
}

// Everything about this order is known.
void Market::settle(Desk& d, const Record& r) {
    Tally& sum = d.sum.lean[static_cast<std::size_t>(r.lean)];
    for (std::size_t m = 0; m < kModels; ++m) {
        if (r.filled[m] == 0) continue;
        ++sum.orders_filled[m];
        sum.shares_filled[m] += r.filled[m];
        for (std::size_t h = 0; h < kHorizons; ++h) {
            if (std::isnan(r.gain[m][h])) continue;
            sum.marked[m][h] += r.filled[m];
            sum.gain[m][h] += r.gain[m][h];
            sum.relative_gain[m][h] += r.gain[m][h] / r.mid;
        }
    }
    const bool touch = r.filled[kTouch] > 0, fifo = r.filled[kFifo] > 0, l2 = r.filled[kL2] > 0;
    if (touch && !fifo) {
        ++sum.touch_only;
        sum.touch_only_shares += r.filled[kTouch];
        for (std::size_t h = 0; h < kHorizons; ++h) {
            if (std::isnan(r.gain[kTouch][h])) continue;
            sum.touch_only_gain[h] += r.gain[kTouch][h];
            sum.touch_only_relative_gain[h] += r.gain[kTouch][h] / r.mid;
        }
    }
    sum.in_part += fifo && r.filled[kFifo] < plan_.shares;
    sum.l2_only += l2 && !fifo;
    sum.fifo_only += fifo && !l2;
    if (d.traced) records_.push_back(r);
}

void Market::finish(const std::vector<Stock>& stocks) {
    for (std::size_t k = 0; k < stocks.size(); ++k) {
        const auto locate = static_cast<std::uint16_t>(k);
        Desk& d = desk(locate);
        if (!stocks[k].listing.symbol.empty())
            advance(d, locate, kNever, std::numeric_limits<std::uint32_t>::max(), stocks[k]);
    }
}

}  // namespace markout::itch
