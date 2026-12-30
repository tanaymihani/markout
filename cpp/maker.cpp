// See maker.hpp.
#include "maker.hpp"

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

}  // namespace

Maker::Maker(Shift shift, std::vector<std::string> only, std::vector<std::string> trace)
    : shift_(std::move(shift)), only_(std::move(only)), trace_(std::move(trace)) {
    if (shift_.shares <= 0 || shift_.first < 0 || shift_.last < shift_.first)
        throw std::invalid_argument("a shift needs an order size and an end after its beginning");
    if (!std::is_sorted(shift_.horizons.begin(), shift_.horizons.end()) || shift_.horizons[0] < 0)
        throw std::invalid_argument("horizons must be given shortest first");
    if (shift_.policies.empty() || shift_.policies.size() * kModels > 65535)
        throw std::invalid_argument("a shift needs between 1 and 16383 policies");
    for (const Policy& p : shift_.policies)
        if (!(p.aside >= 0 && p.aside <= 1) || p.limit < shift_.shares || p.delay < 0)
            throw std::invalid_argument("a policy needs a share between 0 and 1, a limit of an order or more and a delay >= 0");
}

Maker::View Maker::see(const Stock& s, bool halted) noexcept {
    View v;
    for (const std::size_t side : {0, 1}) {
        const BookSide& book = s.side(sign(side));
        if (book.empty()) return View{};
        v.key[side] = book.level(0).key;
        v.shares[side] = book.level(0).shares;
    }
    v.good = v.key[0] < -v.key[1] && !halted;
    return v;
}

// The first message of a stock after the shift began: is this one of ours?
void Maker::begin(Desk& d, const Stock& s) {
    d.known = true;
    if (!only_.empty() && !contains(only_, s.listing.symbol)) return;
    d.open = true;
    d.traced = contains(trace_, s.listing.symbol);
    d.traders.reserve(shift_.policies.size() * kModels);
    for (const Policy& p : shift_.policies) {
        for (std::size_t m = 0; m < kModels; ++m) {
            Trader t;
            t.aside = p.aside, t.limit = p.limit, t.delay = p.delay, t.model = m;
            d.traders.push_back(t);
        }
    }
    d.accounts.resize(d.traders.size());
    d.view = see(s, d.halted);
    if (d.view.good) d.mid = 0.5 * static_cast<double>(d.view.key[0] - d.view.key[1]);
    for (Trader& t : d.traders) think(d.view, t, shift_.first);
}

// Everything that falls due before a message at ts. The book has not changed since the last one.
void Maker::advance(Desk& d, std::uint16_t, std::int64_t ts, std::uint32_t number, const Stock& s) {
    if (!d.known) begin(d, s);
    d.wake = kNever;
    if (d.open) {
        const std::int64_t until = std::min(ts, shift_.last);
        for (std::size_t k = 0; k < d.traders.size(); ++k) {
            while (d.traders[k].act < until) change(d, k, number, s);
            d.wake = std::min(d.wake, d.traders[k].act);
        }
        if (shift_.last < ts) close(d, s);
        d.wake = d.open ? std::min(d.wake, shift_.last) : kNever;
    }
    mark(d, ts, s);
}

// What the trader wants to have in the market, given what it sees. If that is something else than it has, a change
// is on its way.
void Maker::think(const View& v, Trader& t, std::int64_t ts) const noexcept {
    bool same = true;
    const auto all = static_cast<double>(v.shares[0] + v.shares[1]);
    for (const std::size_t side : {0, 1}) {
        const Quote& q = t.quotes[side];
        const std::int64_t size = q.key == kNone ? shift_.shares : q.left;
        const bool room = sign(side) * t.position + size <= t.limit;
        const bool calm = v.good && static_cast<double>(v.shares[side]) >= t.aside * all;
        const std::int64_t want = room && calm ? v.key[side] : kNone;
        t.want[side] = want == q.key ? kStay : want;
        t.had[side] = q.key != kNone;
        same &= want == q.key;
    }
    t.act = same ? kNever : ts + t.delay;
}

// The change arrives. What it says about an order that has been filled in the meantime is void.
void Maker::change(Desk& d, std::size_t k, std::uint32_t number, const Stock& s) const noexcept {
    Trader& t = d.traders[k];
    for (const std::size_t side : {0, 1}) {
        Quote& q = t.quotes[side];
        const std::int64_t want = t.want[side];
        if (want == kStay || (t.had[side] && q.key == kNone)) continue;
        const std::int64_t left = t.had[side] ? q.left : shift_.shares;
        q = Quote{};
        if (want == kNone || !d.view.good || want >= -d.view.key[1 - side]) continue;  // gone, or it would trade at once
        q.key = want;
        q.left = left;
        q.placed = number - 1;
        q.ahead = depth_at(s.side(sign(side)), want);
        q.ahead2 = static_cast<double>(q.ahead);
        ++d.accounts[k].orders;
    }
    think(d.view, t, t.act);
}

void Maker::apply(Desk& d, std::uint16_t locate, const Event& e, const Stock& s) {
    d.news = e.ts;
    if (e.type == kTradingHalt) {  // the exchange takes every order of ours out
        for (Trader& t : d.traders) t.quotes = {};
        d.filled = true;
    }
    for (std::size_t k = 0; k < d.traders.size(); ++k) {
        Trader& t = d.traders[k];
        for (const std::size_t side : {0, 1}) {
            Quote& q = t.quotes[side];
            if (q.key == kNone) continue;
            const std::int64_t n = std::min(q.left, reached(q, t.model, sign(side), e, s));
            if (n <= 0) continue;
            const std::int64_t price = sign(side) * q.key, signed_shares = sign(side) * n;
            const auto shares = static_cast<double>(signed_shares), paid = shares * static_cast<double>(price);
            Account& a = d.accounts[k];
            a.cash -= paid;
            a.edge += shares * d.mid - paid;
            a.added += n;
            t.position += signed_shares;
            d.fills.push_back(Fill{e.ts, shares, paid, static_cast<std::uint32_t>(k)});
            d.wake = std::min(d.wake, e.ts + shift_.horizons[0]);
            if (d.traced)
                trades_.push_back(Trade{locate, static_cast<std::uint16_t>(k), static_cast<std::int8_t>(sign(side)), e.ts, n, price});
            if ((q.left -= n) == 0) q = Quote{};
            d.filled = true;
        }
    }
}

// Everything that happened at d.news is in, so the best quotes can be judged. In between they may show what nobody has
// ever seen: an order that is replaced has left and is not back yet, or a large one has only begun to walk the book.
void Maker::look(Desk& d, const Stock& s) const noexcept {
    const std::int64_t ts = std::exchange(d.news, kNever);
    const bool filled = std::exchange(d.filled, false);
    const View now = see(s, d.halted);
    if (now.good) d.mid = 0.5 * static_cast<double>(now.key[0] - now.key[1]);
    if (!filled && now == d.view) return;
    d.view = now;
    for (Trader& t : d.traders) {
        if (t.act == kNever) think(now, t, ts);
        d.wake = std::min(d.wake, t.act);
    }
}

// How many shares of an event come to one resting order: Market::apply, for a single order and fill rule.
std::int64_t Maker::reached(Quote& q, std::size_t model, int side, const Event& e, const Stock& s) const noexcept {
    const std::int64_t at = side * e.price;  // the event's price, as a key of our side
    const bool own = e.side == side;
    const auto past = [&] {  // the shares went past our price, so they would have met us first
        q.ahead2 = q.behind2 = 0;
        return model == kTouch ? q.left : e.shares;
    };
    switch (e.type) {
        case kSubmit:
            if (!own) return q.key >= at ? past() : 0;
            if (q.key == at) q.behind2 += static_cast<double>(e.shares);
            return 0;
        case kCancel:
        case kDelete:
            if (!own || q.key != at) return 0;
            if (model == kFifo) {
                if (e.born <= q.placed) q.ahead = std::max<std::int64_t>(0, q.ahead - e.shares);
            } else if (model == kL2) {
                const double c = static_cast<double>(e.shares), a = q.ahead2, b = q.behind2, all = a + b;
                if (all > 0) {
                    const double from_ahead = c * (a / all), left = b - (c - from_ahead);
                    q.ahead2 = std::max(0.0, a - from_ahead + std::min(left, 0.0));
                    q.behind2 = std::max(0.0, left);
                }
            }
            return 0;
        case kExecute:
            if (own && q.key > at) return past();
            if (q.key != at) return 0;
            if (model == kTouch) return q.left;
            if (!own || model == kThrough) return 0;
            if (model == kFifo) {
                if (e.born <= q.placed) {
                    q.ahead = std::max<std::int64_t>(0, q.ahead - e.shares);
                    return q.ahead == 0 && q.passed > 0 && q.passed_at == e.ts ? std::exchange(q.passed, 0) : 0;
                }
                if (q.ahead == 0) return e.shares;
                q.passed = e.shares + (q.passed_at == e.ts ? q.passed : 0);
                q.passed_at = e.ts;
                return 0;
            } else {
                const auto x = static_cast<double>(e.shares);
                const double took = std::min(q.ahead2, x);
                q.ahead2 -= took;
                return static_cast<std::int64_t>(std::floor(x - took + kDust));
            }
        case kHidden: {
            if (q.key > at) return past();
            if (q.key != at) return 0;
            if (model == kTouch) return q.left;
            const BookSide& book = s.side(side);
            if (model == kThrough || !(book.empty() || book.level(0).key < at)) return 0;
            q.ahead2 = q.behind2 = 0;  // no displayed order is left at the price
            return e.shares;
        }
        default:  // a cross trades outside the queue
            return 0;
    }
}

// The end of the shift: the orders go, and what is left crosses the spread, level by level.
void Maker::close(Desk& d, const Stock& s) const {
    d.open = false;
    for (std::size_t k = 0; k < d.traders.size(); ++k) {
        Account& a = d.accounts[k];
        std::int64_t left = std::abs(d.traders[k].position);
        const int side = d.traders[k].position > 0 ? 1 : -1;  // a long position is sold to the bids
        a.taken = left;
        const BookSide& book = s.side(side);
        for (std::size_t j = 0; left > 0 && j < book.size(); ++j) {
            const Level l = book.level(j);
            const std::int64_t n = j + 1 == book.size() ? left : std::min(left, l.shares);
            a.cash += static_cast<double>(n) * static_cast<double>(l.key);
            left -= n;
        }
        a.cash += static_cast<double>(left) * side * d.mid;  // nobody there: worth the last mid
    }
    d.traders.clear();
    d.traders.shrink_to_fit();
}

// Fills whose horizon has passed are compared with the mid as it stands.
void Maker::mark(Desk& d, std::int64_t ts, const Stock& s) const {
    if (d.fills.empty()) return;
    if (const View now = see(s, false); now.good) d.mid = 0.5 * static_cast<double>(now.key[0] - now.key[1]);
    for (std::size_t h = 0; h < kMarks; ++h) {
        std::size_t& i = d.head[h];
        for (; i < d.fills.size() && d.fills[i].ts + shift_.horizons[h] < ts; ++i)
            d.accounts[d.fills[i].trader].marked[h] += d.fills[i].shares * d.mid - d.fills[i].paid;
        if (i < d.fills.size()) d.wake = std::min(d.wake, d.fills[i].ts + shift_.horizons[h]);
    }
    const std::size_t past = d.head[kMarks - 1];  // the longest horizon comes last
    if (past == d.fills.size() || past >= 4096) {
        d.fills.erase(d.fills.begin(), d.fills.begin() + static_cast<std::ptrdiff_t>(past));
        for (std::size_t& i : d.head) i -= past;
    }
}

void Maker::finish(const std::vector<Stock>& stocks) {
    for (std::size_t k = 0; k < stocks.size(); ++k) {
        const auto locate = static_cast<std::uint16_t>(k);
        Desk& d = desk(locate);
        if (stocks[k].listing.symbol.empty()) continue;
        if (d.news != kNever) look(d, stocks[k]);
        advance(d, locate, kNever, std::numeric_limits<std::uint32_t>::max(), stocks[k]);
    }
}

}  // namespace markout::itch
