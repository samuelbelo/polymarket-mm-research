# Polymarket contracts, checked on 2026-12-21

Everything here was observed in real responses, or comes from the official docs where noted.

## Names in the brief versus names in the API

| Brief | API | Unit |
| - | - | - |
| `min_incentive_size` | Gamma `rewardsMinSize`, CLOB `rewards_min_size` | shares |
| `max_incentive_spread` | Gamma `rewardsMaxSpread`, CLOB `rewards_max_spread` | cents (4.5 is 0.045) |
| `rewards_daily_rate` | Gamma `clobRewards[].rewardsDailyRate`, CLOB `total_daily_rate` | USD per day |

## Gamma `GET /markets`

- Returns a plain list. A page has at most 100 items, whatever `limit` says.
- `clobTokenIds`, `outcomes` and `outcomePrices` are JSON encoded strings.
- `clobRewards` is missing on markets without rewards.
- `endDate` looks like `2026-12-22T00:00:00Z`. `gameStartTime` looks like `2026-12-22 00:00:00+00`.
- `condition_ids` can be repeated, 100 per request worked. Markets that closed are left out.
- Large offsets fail with 422 and point to `/markets/keyset`.
- Short crypto markets have slugs like `btc-updown-15m-1797895800` and
  `events[].series[].recurrence` of `5m`, `15m`, `hourly` or `4h`.

## CLOB REST

- `GET /rewards/markets/current`: `{data, next_cursor, limit, count}`, 500 per page, cursor `LTE=`
  ends the list. 7,841 markets had rewards at check time. `native_daily_rate` can be missing on
  sponsored markets, `total_daily_rate` was always present.
- `GET /book?token_id=` and `POST /books` with `[{"token_id": "..."}]`. Sizes and prices are
  strings, `timestamp` is a string in milliseconds. Bids come ascending and asks descending, so the
  best price is the last item. There is no `epoch` or `seq` in REST.
- `POST /books` accepted 440 tokens in one call and silently skips unknown tokens.

## Market WebSocket

`wss://ws-subscriptions-clob.polymarket.com/ws/market`

- Subscribe with `{"type": "market", "assets_ids": [...], "custom_feature_enabled": true}`.
- Send the text `PING` every 10 seconds. The answer is the text `PONG`, not JSON.
- The first message is a JSON list of `book` events. Later messages are single objects.
- `book`: `market`, `asset_id`, `bids`, `asks`, `timestamp`, `hash`, `epoch`, `seq`. It is also sent
  for both tokens after a trade.
- `price_change`: `market`, `timestamp`, `price_changes[]` with `asset_id`, `price`, `size`, `side`
  (`BUY` or `SELL`), `best_bid`, `best_ask`, `epoch`, `seq`. `size` is the new total of the level and
  `"0"` removes it. One message carries legs for both tokens, from 2 to 8 legs seen.
- `last_trade_price`: `market`, `asset_id`, `price`, `size`, `side`, `fee_rate_bps`, `timestamp`,
  `transaction_hash`.
- Docs also list `tick_size_change`, `best_bid_ask`, `new_market` and `market_resolved`
  (`market`, `assets_ids`, `winning_asset_id`, `winning_outcome`).
- `seq` had no holes in 658 updates. Docs say to compare it only inside one `epoch`, and that a
  snapshot may omit both during rollout.
- Replaying a capture, the local book matched `best_bid` and `best_ask` in 656 of 656 legs.
- The YES asks mirror the NO bids exactly, so one token per market holds all the information.

## Liquidity rewards (official docs)

- Order score: `((v - s) / v)^2 * size`, with `v` the max spread and `s` the distance to the midpoint
  adjusted for the minimum size.
- With the midpoint in [0.10, 0.90], one-sided liquidity counts a third. Outside it, only two-sided
  liquidity counts.
- One random sample per minute. The daily pool is split by share of the total score.
- Payouts below 1 USD per day are not paid.

## Crypto above (fase 3)

- `GET /events?tag_slug=bitcoin|ethereum|solana&active=true&closed=false&limit=100&offset=N`
  devolve eventos paginados. Com `limit` acima de 50 a API exige `Accept-Encoding: gzip`, então o
  cliente manda esse header sempre. A paginação para quando a página vem menor que `limit`, com teto
  de 30 páginas.
- Eventos alvo têm slug `<asset>-above-on-<mes>-<dia>-<ano>` e `negRisk: false`. Cada mercado do
  evento é um strike. Campos usados: `slug`, `question`, `groupItemTitle`, `conditionId`,
  `orderPriceMinTickSize`, `orderMinSize`, `rewardsMinSize`, `rewardsMaxSpread`,
  `clobRewards[].rewardsDailyRate`, `active`, `closed`, `acceptingOrders`, `enableOrderBook`,
  `endDate`, `outcomePrices`, `feesEnabled`. `endDate` do mercado pode divergir do dia do slug.
- `GET /clob-markets/{condition_id}` devolve `r` (rewards, `mi` em shares e `ma` em centavos), `t`
  (tokens com `t` e `o`), `mts` (tick), `mos` (tamanho mínimo) e `fd` (fee com `r`, `e` e `to`).
  404 não é erro. `fd` ausente ou malformado significa sem fee.
- `GET /markets?condition_ids=...&closed=true` devolve mercados fechados com `outcomePrices` em
  `["1","0"]` (Yes) ou `["0","1"]` (No) para leitura da resolução.
- O vencimento é 12:00 America/New_York do dia do slug do evento (17:00 UTC no inverno, 16:00 UTC no
  horário de verão). Se `endDate` do mercado divergir mais de 60 s, vale o horário ET.
