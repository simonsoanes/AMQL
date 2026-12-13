# Exchange rules

This document is the specification of the matching engine in `src/`. The engine must behave exactly as written
here: the same events, with the same numbers, in the same order. Rules are numbered so that they can be cited.

All prices, quantities, times, fees and ids are integers. There is no randomness and no wall clock.

## 1. Interface

1.1 `new Engine()` creates an empty exchange: no symbols, no accounts, no fee tiers, clock at 0.

1.2 `engine.Submit(line)` runs one command and returns the events that command produced, in order.
`engine.Log` is every event produced so far, in order. `engine.Run(lines)` submits each line and returns `Log`.

1.3 A command is one line: a verb followed by `key=value` arguments separated by single spaces, in any order.
Scripts are well formed: verbs and keys are the ones below, required keys are present, numbers are integers that
fit an `int`, no key is given twice. (A malformed line throws `FormatException`; that is not part of these rules.)

1.4 An event is one line of text. Its fields are always written in the order shown in section 3.

## 2. Commands

| Command | Arguments |
|---|---|
| `SYMBOL` | `sym` `tick` `lot` `ref` and optionally `band` (default 0) |
| `ACCOUNT` | `acct` `maxqty` `maxpos` |
| `TIER` | `vol` `maker` `taker` |
| `NEW` | `id` `acct` `sym` `side` `qty` and optionally `type` `px` `stop` `tif` `exp` `disp` `minq` `post` `stp` |
| `CANCEL` | `id` |
| `CANCELALL` | `acct` and optionally `sym` |
| `AMEND` | `id` and optionally `px` `qty` |
| `REPLACE` | `id` `newid` `qty` and optionally `px` |
| `TIME` | `t` |
| `QUERY` | `acct` |
| `OPEN` `CALL` `HALT` `RESUME` `CLOSE` | `sym` |

Values: `side` is `B` or `S`; `type` is `LIMIT` (default), `MARKET`, `STOP` or `STOPLIMIT`; `tif` is `GTC`, `IOC`,
`FOK` or `GTD`; `post` is `REJECT` or `SLIDE`; `stp` is `CR`, `CA` or `DB`.

## 3. Events

| Event | Meaning |
|---|---|
| `ACK id=7` | a new order was accepted |
| `REJECT NEW id=7 reason=R` | a command was refused and changed nothing; also `REJECT CANCEL id=..`, `REJECT AMEND id=..`, `REJECT REPLACE id=..` (the `id` is the order the command named, never `newid`) |
| `REJECT OPEN sym=X reason=R` | the same for `OPEN` `CALL` `HALT` `RESUME` `CLOSE` and for `SYMBOL` |
| `REJECT QUERY acct=A reason=R` | the same for `QUERY`, `CANCELALL` and `ACCOUNT` |
| `REJECT TIME reason=BAD_TIME` | the clock cannot go back |
| `TRADE sym=X px=100 qty=10 buy=7 sell=3 aggr=B bfee=5 sfee=-2` | a fill: price, quantity, the buy and the sell order, who was the aggressor (`B`, `S`, or `A` in an auction), the fee of the buyer and of the seller |
| `CANCEL id=7 qty=30 reason=R` | the open quantity (displayed plus hidden) of an order was removed; the order is gone. Reasons: `USER` `IOC` `FOK` `MARKET` `MINQTY` `STP` `EXPIRED` `REPLACED` `BAND` `RISK` `CLOSE` |
| `REFRESH id=7 qty=10` | an iceberg showed a new slice of `qty` |
| `STPDEC aggr=9 rest=7 qty=10` | self-trade prevention took `qty` off both orders (rule 8.4) |
| `TRIGGER id=9` | a stop was triggered |
| `SLIDE id=7 px=99` | a post-only order was repriced to `px` |
| `AMENDED id=7 px=100 qty=30` | an amend was accepted: the requested price and the new open quantity |
| `UNCROSS sym=X px=100 qty=500` | an auction ran: its price and total quantity; `px=- qty=0` when nothing trades |
| `PHASE sym=X phase=CONT` | a phase change: `CALL`, `CONT`, `HALT` or `CLOSED` |
| `BBO sym=X bid=100x50 ask=101x20` | best bid and ask as price `x` displayed quantity at that price; `-` for an empty side |
| `ACCOUNT acct=A vol=1200 fees=17` | answer to `QUERY` (rule 15) |
| `POSITION acct=A sym=X pos=-30 buy=0 sell=20` | answer to `QUERY` (rule 15) |

3.1 An order that is filled completely leaves without any event of its own.

## 4. Set-up

4.1 `SYMBOL` creates an instrument. Prices of the symbol must be positive multiples of `tick`, quantities positive
multiples of `lot`. `ref` is the reference price. A `SYMBOL` for an existing symbol is rejected with
`REJECT SYMBOL sym=X reason=DUPLICATE`. A new symbol is in the `CALL` phase, has no last trade price, and its
published BBO is `bid=- ask=-`.

4.2 Price band. With `band` > 0 the allowed prices are `ref - band` to `ref + band`, both included. With `band` = 0
every price is allowed. The band moves when the reference price changes (rule 12.7).

4.3 `ACCOUNT` creates an account with its two limits (rule 14). An existing name: `REJECT ACCOUNT acct=A reason=DUPLICATE`.

4.4 `TIER` adds a fee tier, or replaces the tier with the same `vol` (rule 13). It produces no event.

4.5 Set-up commands produce no event when they succeed.

## 5. Session

5.1 Each symbol is in one phase:

| Phase | Orders |
|---|---|
| `CALL` | orders are collected in the book and do not trade until the auction (rule 12) |
| `CONT` | continuous trading (rules 7 to 9) |
| `HALT` | no `NEW`, `AMEND` or `REPLACE`; cancels and expiry still work; nothing trades, no stop is triggered |
| `CLOSED` | nothing is accepted |

5.2 Phase commands. Each is valid only in the phases listed; otherwise `REJECT <verb> sym=X reason=BAD_PHASE`.
An unknown symbol gives `REJECT <verb> sym=X reason=UNKNOWN_SYMBOL`.

| Command | Valid in | Effect, in this order |
|---|---|---|
| `OPEN` | `CALL` | the auction (rule 12), then `PHASE sym=X phase=CONT`, then, if the auction traded, the stop cascade (rule 9) |
| `CALL` | `CONT` | `PHASE sym=X phase=CALL` |
| `HALT` | `CONT` | `PHASE sym=X phase=HALT` |
| `RESUME` | `HALT` | `PHASE sym=X phase=CONT` |
| `CLOSE` | `CALL`, `CONT`, `HALT` | in `CALL` first the auction (rule 12, no stop is triggered); then every live order of the symbol, waiting stops included, is cancelled with `reason=CLOSE` in ascending order id; then `PHASE sym=X phase=CLOSED` |

5.3 `TIME t=<t>` sets the session clock. `t` lower than the clock is rejected (`REJECT TIME reason=BAD_TIME`);
`t` equal to the clock is accepted. Then every live order (resting or a waiting stop, any symbol, any phase) with
`tif=GTD` and `exp` < `t` is cancelled with `reason=EXPIRED`, in ascending order id. An order is therefore still
live while the clock equals its `exp`.

## 6. New orders

6.1 Order types.

| Type | Meaning |
|---|---|
| `LIMIT` | trades at `px` or better; what is left rests in the book unless `tif` says otherwise |
| `MARKET` | trades at any price; what is left is cancelled with `reason=MARKET` |
| `STOP` | waits until triggered (rule 9), then is a `MARKET` order |
| `STOPLIMIT` | waits until triggered, then is a `LIMIT` order at `px` |

6.2 Time in force. `GTC` (default for every type but `MARKET`): until cancelled or the symbol closes. `GTD`: as `GTC`,
but expires by rule 5.3; needs `exp`. `IOC` (default for `MARKET`): what does not trade at once is cancelled with
`reason=IOC` (`reason=MARKET` for a market order). `FOK`: trades completely at once or is cancelled completely
with `reason=FOK` (rule 7.2).

6.3 Other attributes. `disp`: iceberg, shows at most `disp` at a time (rule 7.5). `minq`: minimum quantity at entry
(rule 7.3). `post`: post-only (rule 7.1). `stp`: self-trade prevention mode (rule 8); without it the order may trade
with orders of its own account.

6.4 A `NEW` is checked in this order. The first check that fails rejects it with `REJECT NEW id=<id> reason=<R>`
and nothing else happens (in particular the id stays free).

| # | Reason | Fails when |
|---|---|---|
| 1 | `UNKNOWN_SYMBOL` | `sym` does not exist |
| 2 | `UNKNOWN_ACCOUNT` | `acct` does not exist |
| 3 | `DUPLICATE_ID` | an order with this id was accepted before (an `ACK`, whatever happened to it since) |
| 4 | `BAD_COMBINATION` | the attributes do not fit together (rule 6.5) |
| 5 | `BAD_QTY` | `qty` is not a positive multiple of `lot`; or `disp` or `minq` is given and is not a positive multiple of `lot` or is larger than `qty` |
| 6 | `BAD_PRICE` | `px` or `stop` is given and is not a positive multiple of `tick` |
| 7 | `BAD_EXPIRY` | `tif=GTD` and `exp` is lower than the clock |
| 8 | `BAD_PHASE` | the symbol is in `HALT` or `CLOSED`; or it is in `CALL` and the order is a `MARKET` order, has `tif` `IOC` or `FOK` (given or by default), or has `minq` |
| 9 | `BAND` | `px` is given and is outside the price band |
| 10 | `STOP_TRIGGERED` | the order is a `STOP` or `STOPLIMIT`, the symbol has a last trade price `last`, and `last >= stop` (buy) or `last <= stop` (sell) |
| 11 | `MAX_QTY` | `qty` is larger than the account's `maxqty` |
| 12 | `RISK` | the order is not a `STOP` or `STOPLIMIT` and fails the position limit (rule 14.3) |
| 13 | `POST_WOULD_CROSS` | post-only handling refuses it (rule 7.1) |

6.5 Combinations. Anything else is `BAD_COMBINATION`.

- `MARKET`: no `px`, `stop`, `disp`, `post`; `tif` absent, `IOC` or `FOK`.
- `LIMIT`: `px` required; no `stop`.
- `STOP`: `stop` required; no `px`, `disp`, `minq`, `post`; `tif` absent, `GTC` or `GTD`.
- `STOPLIMIT`: `stop` and `px` required; no `disp`, `minq`, `post`; `tif` not `FOK`.
- `exp` is given if and only if `tif=GTD`.
- `disp` and `post` need a `tif` that is absent, `GTC` or `GTD`.
- `minq` goes with neither `post` nor `tif=FOK`.
- `stp=CA` and `stp=DB` go with neither `minq` nor `tif=FOK`.

6.6 An accepted order gets `ACK id=<id>`. Then:

1. A `STOP` or `STOPLIMIT` waits (rule 9). Nothing else happens.
2. In the `CALL` phase the order rests in the book (rule 7.6). Nothing else happens; `post` has no effect.
3. In the `CONT` phase: post-only handling (rule 7.1), then the `FOK` check (7.2), then the `minq` check (7.3),
   then matching (7.4) and the remainder (7.6), then the stop cascade if the order traded (rule 9).

## 7. Continuous trading

The book of a symbol holds its resting orders. On each side the orders are in price-time priority: better price
first (higher for buys, lower for sells), and at one price the order that joined the queue of that price earlier
first. An order joins at the back of the queue whenever it rests (rule 7.6) and when an iceberg is refreshed (7.5).

7.1 Post-only (`CONT` phase only). An order with `post` *would cross* when the other side of the book is not empty
and its price is at or beyond the best opposite price (buy: `px >=` best ask; sell: `px <=` best bid), whoever
owns that opposite order.

- `post=REJECT`: an order that would cross is rejected, `reason=POST_WOULD_CROSS`.
- `post=SLIDE`: an order that would cross is repriced to one tick from the best opposite price (buy: best ask
  minus `tick`; sell: best bid plus `tick`). If that price is not positive or is outside the price band, the order
  is rejected with `reason=POST_WOULD_CROSS` instead. Otherwise the event `SLIDE id=<id> px=<new price>` follows the
  `ACK`, and the order rests at the new price.

An order that would not cross is not changed. A post-only order never trades on entry.

Example:

```
> NEW id=1 acct=A sym=X side=S px=101 qty=10
    ACK id=1
    BBO sym=X bid=- ask=101x10
> NEW id=2 acct=B sym=X side=B px=101 qty=5 post=REJECT
    REJECT NEW id=2 reason=POST_WOULD_CROSS
> NEW id=2 acct=B sym=X side=B px=103 qty=5 post=SLIDE
    ACK id=2
    SLIDE id=2 px=100
    BBO sym=X bid=100x5 ask=101x10
> NEW id=3 acct=B sym=X side=S px=100 qty=5 post=SLIDE
    ACK id=3
    SLIDE id=3 px=101
    BBO sym=X bid=100x5 ask=101x15
> NEW id=4 acct=C sym=X side=B px=99 qty=5 post=REJECT
    ACK id=4
```

7.2 `FOK`. The *available quantity* of an incoming order is the open quantity (displayed plus hidden) of all
resting orders on the other side at prices it may trade at; if the incoming order has an `stp` mode, resting
orders of its own account are left out. If the available quantity is less than the order's `qty`, the order is
cancelled (`CANCEL id=<id> qty=<qty> reason=FOK`) without trading.

7.3 `minq`. If the available quantity (7.2) is less than `minq`, the order is cancelled
(`CANCEL id=<id> qty=<qty> reason=MINQTY`) without trading. Otherwise `minq` has no further effect, now or later.

7.4 Matching. While the incoming order (the *aggressor*) has open quantity and the other side of the book has a
best price the aggressor may trade at (a `MARKET` order: any price; a buy: best ask `<= px`; a sell: best bid
`>= px`), take the resting order with the highest priority at that best price and:

1. if the aggressor has an `stp` mode and the resting order belongs to the same account, apply rule 8;
2. otherwise trade `min(aggressor's open quantity, resting order's displayed quantity)` at the resting order's
   price: one `TRADE` event with `aggr=B` when the aggressor buys and `aggr=S` when it sells. The resting order is
   the maker and the aggressor the taker (rule 13);
3. if the resting order's displayed quantity is now 0, it is refreshed (rule 7.5) or, with nothing hidden left, it
   leaves the book.

7.5 Icebergs. An order with `disp` rests with displayed quantity `min(disp, open quantity)`; the rest is hidden.
Only the displayed quantity can be traded (rule 7.4) or decremented (rule 8.4). When the displayed quantity reaches
0 and hidden quantity is left, the order shows a new slice of `min(disp, open quantity)`, moves to the back of the
queue of its price, and the event `REFRESH id=<id> qty=<slice>` is emitted at once, before the aggressor goes on.
The aggressor then continues with whatever is now first at the best price, which can be the same iceberg again.

7.6 Remainder. When matching ends and the aggressor still has open quantity: a `MARKET` order is cancelled with
`reason=MARKET`, an `IOC` order with `reason=IOC`; any other order rests: it joins the back of the queue of its
price, with displayed quantity `min(disp, open quantity)` if it is an iceberg and its whole open quantity
otherwise. (An aggressor cancelled by rule 8.3 does none of this.)

All examples but the auction ones and the last start with this set-up (the book is empty, so `OPEN` only changes
the phase):

```
SYMBOL sym=X tick=1 lot=1 ref=100 band=20
ACCOUNT acct=A maxqty=1000 maxpos=1000
ACCOUNT acct=B maxqty=1000 maxpos=1000
ACCOUNT acct=C maxqty=1000 maxpos=1000
OPEN sym=X
```

In the examples a line starting with `>` is a command; the indented lines under it are the events it produced.

Example (iceberg, rules 7.4 to 7.6):

```
> NEW id=1 acct=A sym=X side=S px=100 qty=30 disp=10
    ACK id=1
    BBO sym=X bid=- ask=100x10
> NEW id=2 acct=B sym=X side=S px=100 qty=15
    ACK id=2
    BBO sym=X bid=- ask=100x25
> NEW id=3 acct=C sym=X side=B px=100 qty=40
    ACK id=3
    TRADE sym=X px=100 qty=10 buy=3 sell=1 aggr=B bfee=0 sfee=0
    REFRESH id=1 qty=10
    TRADE sym=X px=100 qty=15 buy=3 sell=2 aggr=B bfee=0 sfee=0
    TRADE sym=X px=100 qty=10 buy=3 sell=1 aggr=B bfee=0 sfee=0
    REFRESH id=1 qty=10
    TRADE sym=X px=100 qty=5 buy=3 sell=1 aggr=B bfee=0 sfee=0
    BBO sym=X bid=- ask=100x5
```

## 8. Self-trade prevention

8.1 Rule 8 applies in matching (7.4) when the aggressor has an `stp` mode and the resting order it meets belongs to
the same account. Only the aggressor's mode counts; the resting order's own `stp` attribute is irrelevant. It does
not apply in auctions.

8.2 `CR` (cancel resting): the resting order is cancelled (`CANCEL id=<resting> qty=<its open quantity>
reason=STP`); matching continues.

8.3 `CA` (cancel aggressor): the aggressor is cancelled (`CANCEL id=<aggressor> qty=<its open quantity>
reason=STP`); matching ends. The resting order is untouched.

8.4 `DB` (decrement both): let `q = min(aggressor's open quantity, resting order's displayed quantity)`. The event
`STPDEC aggr=<aggressor> rest=<resting> qty=<q>` is emitted and both orders lose `q` of open quantity (the resting
order from its displayed quantity). No trade happens: no fee, no volume, no position change, and the last trade
price does not change. The resting order then follows rule 7.4 step 3 (refresh or leave), and matching continues.
An order that reaches 0 this way leaves without an event of its own.

Example:

```
> NEW id=1 acct=A sym=X side=S px=100 qty=10
    ACK id=1
    BBO sym=X bid=- ask=100x10
> NEW id=2 acct=B sym=X side=S px=100 qty=10
    ACK id=2
    BBO sym=X bid=- ask=100x20
> NEW id=3 acct=A sym=X side=S px=101 qty=10
    ACK id=3
> NEW id=4 acct=A sym=X side=B px=101 qty=25 stp=CR
    ACK id=4
    CANCEL id=1 qty=10 reason=STP
    TRADE sym=X px=100 qty=10 buy=4 sell=2 aggr=B bfee=0 sfee=0
    CANCEL id=3 qty=10 reason=STP
    BBO sym=X bid=101x15 ask=-
> NEW id=5 acct=B sym=X side=S px=101 qty=10
    ACK id=5
    TRADE sym=X px=101 qty=10 buy=4 sell=5 aggr=S bfee=0 sfee=0
    BBO sym=X bid=101x5 ask=-
> NEW id=6 acct=A sym=X side=S px=101 qty=10 stp=CA
    ACK id=6
    CANCEL id=6 qty=10 reason=STP
> NEW id=7 acct=A sym=X side=S px=100 qty=40 stp=DB
    ACK id=7
    STPDEC aggr=7 rest=4 qty=5
    BBO sym=X bid=- ask=100x35
> NEW id=8 acct=C sym=X side=S px=99 qty=20 stp=CA
    ACK id=8
    BBO sym=X bid=- ask=99x20
> NEW id=9 acct=C sym=X side=B px=99 qty=30 stp=CA
    ACK id=9
    CANCEL id=9 qty=30 reason=STP
```

## 9. Stops

9.1 An accepted `STOP` or `STOPLIMIT` order waits outside the book. It is not part of the BBO and does not count
towards the open quantity of rule 14.

9.2 A waiting buy stop is triggered when the symbol's last trade price is `>= stop`; a waiting sell stop when it is
`<= stop`. Stops are examined only at *trigger points*, with the last trade price of that moment:

- when an aggressor that made at least one trade has finished (after its remainder was dealt with by rule 7.6):
  an order entered by `NEW`, re-entered by `AMEND` or entered by `REPLACE`, or a triggered stop;
- after the `PHASE` event of an `OPEN` whose auction traded.

9.3 At a trigger point, all waiting stops of the symbol that are triggered are taken, in the order in which they
were accepted (the order of their `ACK` events). For each of them, in that order, `TRIGGER id=<id>` is emitted and
the stop is put at the back of one queue of triggered stops. Nothing is entered yet.

9.4 Then the triggered stops are entered one at a time from the front of the queue. Entering one may trade, and is
then itself a trigger point: the stops it triggers get their `TRIGGER` events at that moment and join the back of
the queue, behind the stops already waiting there. The command ends when the queue is empty.

9.5 Entering a triggered stop, in this order:

1. a `STOPLIMIT` whose `px` is outside the price band as it is now: `CANCEL id=<id> qty=<qty> reason=BAND`;
2. the position limit (rule 14.3) is checked now; on failure: `CANCEL id=<id> qty=<qty> reason=RISK`;
3. otherwise the order becomes a `MARKET` order (`STOP`) or a `LIMIT` order (`STOPLIMIT`) with its `tif` and `stp`,
   counts towards the open quantity from now on, and goes through matching (7.4) and remainder (7.6).

There is no second `ACK`.

Example (two stops triggered together, a third by the first one's trades):

```
> NEW id=1 acct=A sym=X side=S px=100 qty=10
    ACK id=1
    BBO sym=X bid=- ask=100x10
> NEW id=2 acct=A sym=X side=S px=101 qty=10
    ACK id=2
> NEW id=3 acct=A sym=X side=S px=102 qty=10
    ACK id=3
> NEW id=4 acct=A sym=X side=S px=103 qty=10
    ACK id=4
> NEW id=10 acct=B sym=X side=B type=STOP stop=101 qty=10
    ACK id=10
> NEW id=11 acct=C sym=X side=B type=STOP stop=100 qty=10
    ACK id=11
> NEW id=12 acct=B sym=X side=B type=STOPLIMIT stop=102 px=103 qty=10
    ACK id=12
> NEW id=20 acct=C sym=X side=B px=101 qty=15
    ACK id=20
    TRADE sym=X px=100 qty=10 buy=20 sell=1 aggr=B bfee=0 sfee=0
    TRADE sym=X px=101 qty=5 buy=20 sell=2 aggr=B bfee=0 sfee=0
    TRIGGER id=10
    TRIGGER id=11
    TRADE sym=X px=101 qty=5 buy=10 sell=2 aggr=B bfee=0 sfee=0
    TRADE sym=X px=102 qty=5 buy=10 sell=3 aggr=B bfee=0 sfee=0
    TRIGGER id=12
    TRADE sym=X px=102 qty=5 buy=11 sell=3 aggr=B bfee=0 sfee=0
    TRADE sym=X px=103 qty=5 buy=11 sell=4 aggr=B bfee=0 sfee=0
    TRADE sym=X px=103 qty=5 buy=12 sell=4 aggr=B bfee=0 sfee=0
    BBO sym=X bid=103x5 ask=-
```

## 10. Cancel, amend, replace

10.1 `CANCEL id=<id>`: a live order (resting or a waiting stop) is cancelled: `CANCEL id=<id> qty=<open quantity>
reason=USER`. Otherwise `REJECT CANCEL id=<id> reason=UNKNOWN_ORDER`. Cancels work in every phase.

10.2 `CANCELALL acct=<a>` cancels every live order of the account, waiting stops included, in ascending order id,
each with `reason=USER`; with `sym` only the orders of that symbol. No live order: no event. Unknown account:
`REJECT CANCELALL acct=<a> reason=UNKNOWN_ACCOUNT`; then unknown symbol: `REJECT CANCELALL acct=<a> reason=UNKNOWN_SYMBOL`.

10.3 `AMEND id=<id> [px=<p>] [qty=<q>]` changes the price and/or the open quantity of a resting order. `qty` is
the new **open** quantity (displayed plus hidden), not the original size. A missing `px` or `qty` means "as it is
now". Checks, in order; the first failure gives `REJECT AMEND id=<id> reason=<R>` and changes nothing:

| # | Reason | Fails when |
|---|---|---|
| 1 | `UNKNOWN_ORDER` | no live order has this id |
| 2 | `NOT_AMENDABLE` | the order is a stop that has not been triggered |
| 3 | `BAD_PHASE` | the symbol is in `HALT` |
| 4 | `BAD_QTY` | the new quantity is not a positive multiple of `lot` |
| 5 | `BAD_PRICE` | the new price is not a positive multiple of `tick` |
| 6 | `NO_CHANGE` | the new price equals the order's price and the new quantity equals its open quantity |
| 7 | `BAND` | the new price is outside the price band |
| 8 | `MAX_QTY` | the new quantity is larger than the open quantity and larger than the account's `maxqty` |
| 9 | `RISK` | the new quantity is larger than the open quantity and the increase fails the position limit (rule 14.3) |
| 10 | `POST_WOULD_CROSS` | `CONT` phase, the order has `post`, the price changes, and post-only handling (7.1) at the new price refuses it |

10.4 An accepted amend emits `AMENDED id=<id> px=<requested price> qty=<new open quantity>` and then:

- **Same price and a smaller quantity:** the order keeps its place in the queue. The hidden quantity is reduced
  first; the displayed quantity only if the new open quantity is smaller than it.
- **Anything else (a new price, or a larger quantity):** the order loses its priority. It is taken out of the book
  and comes back as a new arrival with the new price and quantity: for a `post=SLIDE` order that would cross,
  `SLIDE id=<id> px=<new price>` follows the `AMENDED`; in the `CALL` phase it rests (7.6); in the `CONT` phase it
  goes through matching (7.4, with its `stp` mode), remainder (7.6) and the stop cascade if it traded. `minq`
  is not checked again. An iceberg comes back showing `min(disp, open quantity)`.

Whether the quantity is smaller or larger is judged against the open quantity at the time of the amend, never
against the quantity the order was entered with.

Example:

```
> NEW id=1 acct=A sym=X side=B px=100 qty=30
    ACK id=1
    BBO sym=X bid=100x30 ask=-
> NEW id=2 acct=B sym=X side=B px=100 qty=30
    ACK id=2
    BBO sym=X bid=100x60 ask=-
> NEW id=3 acct=C sym=X side=S px=100 qty=10
    ACK id=3
    TRADE sym=X px=100 qty=10 buy=1 sell=3 aggr=S bfee=0 sfee=0
    BBO sym=X bid=100x50 ask=-
> AMEND id=1 qty=10
    AMENDED id=1 px=100 qty=10
    BBO sym=X bid=100x40 ask=-
> AMEND id=1 qty=20
    AMENDED id=1 px=100 qty=20
    BBO sym=X bid=100x50 ask=-
> NEW id=4 acct=C sym=X side=S px=100 qty=40
    ACK id=4
    TRADE sym=X px=100 qty=30 buy=2 sell=4 aggr=S bfee=0 sfee=0
    TRADE sym=X px=100 qty=10 buy=1 sell=4 aggr=S bfee=0 sfee=0
    BBO sym=X bid=100x10 ask=-
> AMEND id=1 px=100 qty=10
    REJECT AMEND id=1 reason=NO_CHANGE
```

10.5 `REPLACE id=<id> newid=<n> qty=<q> [px=<p>]` cancels a resting order and enters a new one with a new id in
one step. `qty` is the new **total** size of the order, including what the old order has already traded: the new
order's open quantity is `qty - filled`, where `filled` is the quantity the old order has traded (through any
earlier `REPLACE` as well: the new order inherits `filled`). This is what makes a replace safe against fills the
sender has not seen yet. A missing `px` means the old price. Checks, in order; the first failure gives
`REJECT REPLACE id=<id> reason=<R>` and changes nothing (the old order stays as it is, `newid` stays free):

| # | Reason | Fails when |
|---|---|---|
| 1 | `UNKNOWN_ORDER` | no live order has the id `id` |
| 2 | `NOT_AMENDABLE` | the order is a stop that has not been triggered |
| 3 | `DUPLICATE_ID` | an order with id `newid` was accepted before |
| 4 | `BAD_PHASE` | the symbol is in `HALT` |
| 5 | `BAD_QTY` | `qty` is not a positive multiple of `lot` |
| 6 | `BAD_PRICE` | the new price is not a positive multiple of `tick` |
| 7 | `OVERFILLED` | `qty <= filled` |
| 8 | `BAND` | the new price is outside the price band |
| 9 | `MAX_QTY` | the new open quantity `qty - filled` is larger than the account's `maxqty` |
| 10 | `RISK` | the position limit (14.3) fails, counted as if the old order were already gone: the amount tested is `(qty - filled)` minus the old order's open quantity (it can be negative) |
| 11 | `POST_WOULD_CROSS` | `CONT` phase, the order has `post`, and post-only handling (7.1) at the new price refuses it |

10.6 An accepted replace emits `CANCEL id=<id> qty=<old open quantity> reason=REPLACED`, then `ACK id=<newid>`.
The new order is a `LIMIT` order with the old order's account, symbol, side, `tif`, `exp`, `disp`, `post` and `stp`,
without `minq`. It is a new arrival, as in rule 10.4 "anything else": `SLIDE` if it applies, rest in `CALL`, and in
`CONT` matching, remainder and the stop cascade.

Example:

```
> NEW id=1 acct=A sym=X side=B px=100 qty=50
    ACK id=1
    BBO sym=X bid=100x50 ask=-
> NEW id=2 acct=B sym=X side=S px=100 qty=20
    ACK id=2
    TRADE sym=X px=100 qty=20 buy=1 sell=2 aggr=S bfee=0 sfee=0
    BBO sym=X bid=100x30 ask=-
> REPLACE id=1 newid=3 qty=60 px=99
    CANCEL id=1 qty=30 reason=REPLACED
    ACK id=3
    BBO sym=X bid=99x40 ask=-
> REPLACE id=3 newid=4 qty=20
    REJECT REPLACE id=3 reason=OVERFILLED
> NEW id=5 acct=B sym=X side=S px=99 qty=15
    ACK id=5
    TRADE sym=X px=99 qty=15 buy=3 sell=5 aggr=S bfee=0 sfee=0
    BBO sym=X bid=99x25 ask=-
> REPLACE id=3 newid=6 qty=40
    CANCEL id=3 qty=25 reason=REPLACED
    ACK id=6
    BBO sym=X bid=99x5 ask=-
```

## 11. Expiry

See rule 5.3. Example (`exp=10` is still live at time 10; ids, not arrival, order the events):

```
> TIME t=5
> NEW id=9 acct=A sym=X side=B px=95 qty=10 tif=GTD exp=10
    ACK id=9
    BBO sym=X bid=95x10 ask=-
> NEW id=4 acct=A sym=X side=B px=96 qty=10 tif=GTD exp=12
    ACK id=4
    BBO sym=X bid=96x10 ask=-
> NEW id=7 acct=B sym=X side=S type=STOP stop=90 qty=10 tif=GTD exp=10
    ACK id=7
> NEW id=8 acct=B sym=X side=S px=105 qty=10 tif=GTD exp=4
    REJECT NEW id=8 reason=BAD_EXPIRY
> TIME t=10
> TIME t=11
    CANCEL id=7 qty=10 reason=EXPIRED
    CANCEL id=9 qty=10 reason=EXPIRED
> TIME t=10
    REJECT TIME reason=BAD_TIME
> TIME t=13
    CANCEL id=4 qty=10 reason=EXPIRED
    BBO sym=X bid=- ask=-
```

## 12. Auction

`OPEN`, and `CLOSE` in the `CALL` phase, uncross the book of the symbol.

12.1 Candidate prices are the limit prices of the resting orders (both sides). For a candidate `p`, `B(p)` is the
open quantity (hidden included) of the buy orders with price `>= p`, `S(p)` that of the sell orders with price
`<= p`, the volume is `min(B(p), S(p))` and the imbalance is `|B(p) - S(p)|`.

12.2 The auction price is the candidate with, in this order: the largest volume; then the smallest imbalance; then
the smallest distance `|p - ref|` to the reference price; then the higher price.

12.3 If no candidate has a volume above 0 (or the book is empty): `UNCROSS sym=<s> px=- qty=0`, and the auction is
over: nothing below happens.

12.4 Otherwise `UNCROSS sym=<s> px=<P> qty=<V>` is emitted, `V` being the volume at `P`. Each side then shares out
exactly `V` among its orders that can trade at `P` (buys with price `>= P`, sells with price `<= P`):

- price levels are served in price priority (best first). A level whose total open quantity fits in what is still
  to be shared out is filled completely;
- the first level that does not fit shares what is left **pro rata**: each order gets
  `floor(left * q / T)` rounded down to a multiple of `lot`, where `q` is its open quantity and `T` the level's
  total open quantity. The quantity that is then still unassigned is handed out one `lot` at a time, in time
  priority (front of the queue first), skipping orders that are already filled completely, going round again if
  needed. Worse levels get nothing.

12.5 The fills become trades by pairing the two sides: list each side's orders with a share above 0 in priority
order (best price first, then queue order). Take the first buy and the first sell, trade
`min(what is left of the two shares)`, and move on in the list whose share is used up (both, if both are). Each
trade is `TRADE ... px=<P> ... aggr=A`. There is no maker in an auction: both sides pay their **taker** rate.
Self-trade prevention does not apply.

12.6 After the trades an order with open quantity left stays where it is in the queue; an iceberg shows
`min(disp, open quantity)` (no `REFRESH` event). Orders filled completely leave.

12.7 Then the last trade price and the reference price of the symbol both become `P`. The price band moves with
the reference price, and every resting order whose price is now outside the band is cancelled with `reason=BAND`,
in ascending order id. (Waiting stop-limit orders are checked when they are triggered, rule 9.5.)

Example (reference price 100):

```
> SYMBOL sym=X tick=1 lot=1 ref=100 band=20
> ACCOUNT acct=A maxqty=1000 maxpos=1000
> ACCOUNT acct=B maxqty=1000 maxpos=1000
> ACCOUNT acct=C maxqty=1000 maxpos=1000
> NEW id=1 acct=A sym=X side=B px=102 qty=30
    ACK id=1
    BBO sym=X bid=102x30 ask=-
> NEW id=2 acct=A sym=X side=B px=101 qty=30
    ACK id=2
> NEW id=3 acct=B sym=X side=S px=99 qty=20
    ACK id=3
    BBO sym=X bid=102x30 ask=99x20
> NEW id=4 acct=B sym=X side=S px=101 qty=25
    ACK id=4
> NEW id=5 acct=C sym=X side=S px=101 qty=40
    ACK id=5
> NEW id=6 acct=C sym=X side=S px=101 qty=10
    ACK id=6
> OPEN sym=X
    UNCROSS sym=X px=101 qty=60
    TRADE sym=X px=101 qty=20 buy=1 sell=3 aggr=A bfee=0 sfee=0
    TRADE sym=X px=101 qty=10 buy=1 sell=4 aggr=A bfee=0 sfee=0
    TRADE sym=X px=101 qty=4 buy=2 sell=4 aggr=A bfee=0 sfee=0
    TRADE sym=X px=101 qty=21 buy=2 sell=5 aggr=A bfee=0 sfee=0
    TRADE sym=X px=101 qty=5 buy=2 sell=6 aggr=A bfee=0 sfee=0
    PHASE sym=X phase=CONT
    BBO sym=X bid=- ask=101x35
```

Example (two prices tie on volume, imbalance and distance, so the higher one wins; the reference price moves to
102, the band to 97..107, and the orders priced 96 fall outside it):

```
> SYMBOL sym=X tick=1 lot=1 ref=100 band=5
> ACCOUNT acct=A maxqty=1000 maxpos=1000
> ACCOUNT acct=B maxqty=1000 maxpos=1000
> NEW id=1 acct=A sym=X side=B px=102 qty=10
    ACK id=1
    BBO sym=X bid=102x10 ask=-
> NEW id=2 acct=B sym=X side=S px=98 qty=10
    ACK id=2
    BBO sym=X bid=102x10 ask=98x10
> NEW id=3 acct=A sym=X side=B px=96 qty=5
    ACK id=3
> NEW id=4 acct=B sym=X side=S type=STOPLIMIT stop=103 px=96 qty=5
    ACK id=4
> OPEN sym=X
    UNCROSS sym=X px=102 qty=10
    TRADE sym=X px=102 qty=10 buy=1 sell=2 aggr=A bfee=0 sfee=0
    CANCEL id=3 qty=5 reason=BAND
    PHASE sym=X phase=CONT
    TRIGGER id=4
    CANCEL id=4 qty=5 reason=BAND
    BBO sym=X bid=- ask=-
```

## 13. Fees

13.1 A tier is a volume threshold `vol` with a `maker` and a `taker` rate, in 1/10000 of the traded value. Rates
may be negative (a rebate).

13.2 An account's *volume* is the total quantity it has traded so far in the session, over all symbols, buys and
sells added. The tier that applies to an account for a fill is the one with the highest `vol` that is `<=` the
account's volume **before that fill**. If there is no such tier, the rate is 0.

13.3 For one fill of `qty` at `px`, each side pays `fee = px * qty * rate / 10000` rounded **up** to the next
integer (towards positive infinity: 0.3 becomes 1, -0.3 becomes 0, -1.7 becomes -1). `rate` is the maker rate of
the side's tier for a resting order hit in continuous trading, and the taker rate for the aggressor and for both
sides of an auction trade. Fees are per fill; they are never netted or accumulated before rounding.

13.4 Both fees of a fill are computed first, then both accounts' volumes grow by `qty` (an account on both sides
of a fill grows by `2 * qty`) and their fee totals by their fee.

Example:

```
> TIER vol=0 maker=-2 taker=5
> TIER vol=100 maker=-4 taker=3
> NEW id=1 acct=A sym=X side=S px=101 qty=150
    ACK id=1
    BBO sym=X bid=- ask=101x150
> NEW id=2 acct=B sym=X side=B px=101 qty=33
    ACK id=2
    TRADE sym=X px=101 qty=33 buy=2 sell=1 aggr=B bfee=2 sfee=0
    BBO sym=X bid=- ask=101x117
> NEW id=3 acct=B sym=X side=B px=101 qty=67
    ACK id=3
    TRADE sym=X px=101 qty=67 buy=3 sell=1 aggr=B bfee=4 sfee=-1
    BBO sym=X bid=- ask=101x50
> NEW id=4 acct=B sym=X side=B px=101 qty=50
    ACK id=4
    TRADE sym=X px=101 qty=50 buy=4 sell=1 aggr=B bfee=2 sfee=-2
    BBO sym=X bid=- ask=-
> QUERY acct=A
    ACCOUNT acct=A vol=150 fees=-3
    POSITION acct=A sym=X pos=-150 buy=0 sell=0
> QUERY acct=B
    ACCOUNT acct=B vol=150 fees=8
    POSITION acct=B sym=X pos=150 buy=0 sell=0
```

## 14. Positions and the position limit

14.1 For each account and symbol the engine keeps the position (bought minus sold quantity), and the *open buy*
and *open sell* quantity: the sum of the open quantity (displayed plus hidden) of the account's live buy (sell)
orders of that symbol, not counting stops that have not been triggered. Every fill, cancel, decrement (8.4),
amend and expiry changes these at once; a partially filled order counts with what is still open only.

14.2 `maxqty`: see rules 6.4, 10.3 and 10.5.

14.3 The position limit. An account may add `x` to its open buy quantity only if
`position + open buy + x <= maxpos`, and `x` to its open sell quantity only if
`-position + open sell + x <= maxpos`. It is checked with `x = qty` for a `NEW` order that is not a stop
(rule 6.4), when a stop is triggered (rule 9.5; the stop's quantity was not part of the open quantity until then),
with the increase for an `AMEND` to a larger quantity (10.3), and for a `REPLACE` (10.5).

Example:

```
> SYMBOL sym=X tick=1 lot=1 ref=100 band=20
> ACCOUNT acct=A maxqty=80 maxpos=100
> ACCOUNT acct=B maxqty=1000 maxpos=1000
> OPEN sym=X
    UNCROSS sym=X px=- qty=0
    PHASE sym=X phase=CONT
> NEW id=1 acct=A sym=X side=B px=100 qty=60
    ACK id=1
    BBO sym=X bid=100x60 ask=-
> NEW id=2 acct=A sym=X side=B px=99 qty=50
    REJECT NEW id=2 reason=RISK
> NEW id=3 acct=B sym=X side=S px=100 qty=25
    ACK id=3
    TRADE sym=X px=100 qty=25 buy=1 sell=3 aggr=S bfee=0 sfee=0
    BBO sym=X bid=100x35 ask=-
> NEW id=4 acct=A sym=X side=B type=STOP stop=103 qty=70
    ACK id=4
> NEW id=5 acct=A sym=X side=B px=99 qty=40
    ACK id=5
> NEW id=6 acct=A sym=X side=S px=103 qty=80
    ACK id=6
    BBO sym=X bid=100x35 ask=103x80
> NEW id=7 acct=A sym=X side=S px=104 qty=50
    REJECT NEW id=7 reason=RISK
> QUERY acct=A
    ACCOUNT acct=A vol=25 fees=0
    POSITION acct=A sym=X pos=25 buy=75 sell=80
> NEW id=8 acct=B sym=X side=B px=103 qty=10
    ACK id=8
    TRADE sym=X px=103 qty=10 buy=8 sell=6 aggr=B bfee=0 sfee=0
    TRIGGER id=4
    CANCEL id=4 qty=70 reason=RISK
    BBO sym=X bid=100x35 ask=103x70
> QUERY acct=A
    ACCOUNT acct=A vol=35 fees=0
    POSITION acct=A sym=X pos=15 buy=75 sell=70
```

## 15. Market data and queries

15.1 BBO. At the end of every command, for each symbol in the order the symbols were created: the best bid and
the best ask are each written as `<price>x<total displayed quantity at that price>`, or `-` for an empty side. If
the pair differs from the one last published for the symbol, `BBO sym=<s> bid=<..> ask=<..>` is emitted and
becomes the published one. BBO events are therefore always the last events of a command. In the `CALL` phase the
book may be crossed; the BBO is published all the same.

15.2 `QUERY acct=<a>` emits `ACCOUNT acct=<a> vol=<volume> fees=<fee total>` and then, for every symbol in creation
order, `POSITION acct=<a> sym=<s> pos=<position> buy=<open buy> sell=<open sell>`. Unknown account:
`REJECT QUERY acct=<a> reason=UNKNOWN_ACCOUNT`.

## 16. Size

The engine is used for sessions of tens of thousands of commands with around ten thousand live orders spread
over thousands of price levels, thousands of waiting stops, and tens of thousands of ids used. The work done for
one command must not grow in proportion to any of these numbers: finding an order by id, checking whether an id
was used, inserting into and removing from the book, finding the triggered stops, finding the expired orders and
publishing the BBO all have to stay cheap (logarithmic or constant) when the book is large. The outcome must not
change, only the cost.
