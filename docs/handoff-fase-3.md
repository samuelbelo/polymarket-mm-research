# Handoff da Fase 3

Documento para continuar o trabalho em outro computador, sem memória desta sessão. Leia também o [README](../README.md) e o [handoff da Fase 2](handoff-fase-2.md).

## 1. Estado atual

Fase 3 implementada na branch `feat/phase-3-oracle`, criada a partir de `feat/phase-2-simulator`. O PR está aberto, sem merge.

Tudo é gravação de dados públicos e simulação offline. Nenhuma ordem real é enviada, nenhuma chave privada é usada e o relatório abre o banco somente leitura.

O fluxo de ponta a ponta já rodou ao vivo por 6 minutos. O `oracle-report` levou cerca de 5,5 s, deu `insufficient_data` com provisório e gravou o JSON.

O gravador de 72 h foi ligado em 23/12/2026 às 16:58 UTC, antes de qualquer mudança no modelo de vol. Termina sozinho em 26/12/2026 às ~16:58 UTC. Banco `data/oracle.db`, 27 mercados na partida (12 BTC, 9 ETH, 6 SOL).

A suíte tem 440 testes passando com `uv run pytest`, `uv run ruff check .` e `uv run ruff format --check .` limpos.

## 2. Gravação em curso

O gravador está rodando nesta pasta desde 23/12/2026 às 16:58 UTC. O processo grava em `data/oracle.db` e escreve os logs em `data/oracle-record.log`.

```powershell
# ligar (72 h, some sozinho no fim)
$repo = "<pasta do repositório>"
Start-Process -FilePath "$repo\.venv\Scripts\python.exe" `
  -ArgumentList '-m','polymarket_mm.cli','oracle-record','--assets','btc,eth,sol','--max-days','3','--db','data/oracle.db' `
  -WorkingDirectory $repo -WindowStyle Hidden `
  -RedirectStandardOutput "$repo\data\oracle-record.out.log" -RedirectStandardError "$repo\data\oracle-record.log"
# conferir
Get-Content data\oracle-record.log -Tail 3
Get-Process python
# relatório parcial a qualquer momento (somente leitura)
uv run polymarket-mm oracle-report --db data/oracle.db --out out/oracle_report.json
```

Enquanto ele roda, não rodar `uv sync` nem `uv add` nesta pasta e não editar `recorder/`, `scanner/`, `storage/` nem `oracle/`. O processo já carregou os módulos, mas um reinício pegaria código diferente no meio da coleta.

Se o processo cair, religar com o mesmo comando continua no mesmo banco, em uma sessão nova. Se o PC dormir ou reiniciar, a coleta para. Desligar a suspensão durante as 72 h.

## 3. Comandos

```powershell
uv sync
uv run polymarket-mm oracle-record --assets btc,eth,sol --max-days 3
uv run polymarket-mm oracle-report --db data/oracle.db --out out/oracle_report.json
uv run --no-sync polymarket-mm oracle-live --db data/oracle.db --port 8001
```

`--max-days` é o horizonte de vencimento dos mercados gravados e também a duração padrão da gravação, 3 dias ou 72 h. `--duration-hours` sobrescreve a duração. `--strike-band-pct` tem padrão 10, então a descoberta só aceita strikes a até 10% do spot.

O gravador usa um banco próprio, `data/oracle.db`. O `data/polymarket.db` da Fase 1 não é tocado. A projeção medida na gravação real é de cerca de 25 KB por segundo, aproximadamente 6,4 GB em 72 h com 27 mercados. `book_snapshots` responde por cerca de 79% desse total.

O `oracle-report` abre o banco em modo somente leitura com `connect_readonly` e pode rodar com o gravador ligado. O JSON traz `runtime_sec`. A CLI usa 4 workers por padrão, ajustável com `--workers`.

`--hedge` liga o delta hedge hipotético na Binance, cobrando 0,05% de taxa de taker (perpétuo USD-M) e só rebalanceando quando o ajuste passa de US$ 50 de notional. Depois de `stop_before_expiry_ms` o hedge fica congelado e é fechado uma única vez no fim da simulação. Sem `--hedge` o hedge fica desligado.

No Windows, o pytest desta máquina precisa de `--basetemp` apontando para um diretório com permissão, por exemplo:

```powershell
uv run pytest -q --basetemp "<diretório temporário com permissão de escrita>"
```

## 4. Escopo

O alvo da Fase 3 são os mercados "Bitcoin/Ethereum/Solana above $K on <data>", com slug `<ativo>-above-on-<mês>-<dia>-<ano>`. São digitais europeus, resolvidos pelo close do candle de 1 minuto da Binance que fecha às 12:00 ET.

A Fase seguinte deve atacar os mercados "What price will Bitcoin hit/dip", que são one-touch com High/Low de candle de 1 minuto. É o único tipo com Liquidity Rewards ativos. A matemática do one-touch já está em `oracle/fair.py`, sem descoberta de mercado nem simulação.

Ficam fora do escopo os mercados Up/Down de 5 min, 15 min, 1 h, 4 h e 1 dia, que resolvem por TWAP de 60 s da Chainlink. O de 15 min também tem taker fee de 0,05 e taxa de taker delay. Também ficam fora neg-risk e range ("price on").

## 5. Arquitetura

- `oracle/types.py`: especificações dos ativos BTC, ETH e SOL, `FeeSchedule`, `NO_FEE` e o registro `CryptoMarket` com serialização para linha do banco.
- `oracle/fair.py`: matemática do digital e do one-touch, `VolSurface`, vol realizada EWMA, probabilidade do último candle, inversão de sigma e helpers vetorizados.
- `scanner/crypto.py`: descobre mercados cripto above por tag e slug, extrai strike, fee, rewards e tokens, calcula o vencimento às 12:00 ET e busca resoluções na Gamma.
- `client.py`: métodos novos para eventos da Gamma (`fetch_events`), metadados públicos do CLOB (`fetch_clob_market`) e mercados brutos da Gamma por condition id (`fetch_gamma_markets_raw`).
- `recorder/feed.py`: `MarketFeed` ganhou callbacks `on_trade` e `on_event`, auditoria configurável e `stop_on_normal_close` para encerrar em close 1000.
- `recorder/policy.py`: `SnapshotPolicy` aceita `top_depth` e grava os motivos `sync`, `mid`, `depth` e `heartbeat`.
- `recorder/binance.py`: assina bookTicker, aggTrade e kline_1m, amostra book e trades a cada 100 ms, agrega trades e faz backfill de klines fechados.
- `recorder/deribit.py`: consulta o resumo de opções e o índice a cada 10 s, seleciona opções OTM perto do dinheiro e grava `deribit_iv`.
- `recorder/oracle_service.py`: orquestra sessão, descoberta de mercados, feed da Polymarket, feeds auxiliares, cálculo ao vivo do preço justo, resoluções e escrita em lote.
- `storage/oracle_db.py`: schema das quatro tabelas novas, índices, `connect_oracle`, upsert e leitura dos mercados cripto.
- `simulator/fees.py`: fórmula oficial de fee de taker e maker com Decimal e arredondamento para 5 casas.
- `simulator/sizing.py`: regras decimais do CLOB para shares com 2 casas, preço no tick, custo exato e tamanho por notional.
- `simulator/oracle_sim.py`: simulador puro em torno de um `p_fair` externo, com fila, latência, post-only, fees, reward, hedge e markouts.
- `analytics/oracle_data.py`: carregador offline do banco do oráculo, malha de 100 ms, livro, trades YES-equivalentes e recálculo do preço justo.
- `analytics/oracle_leadlag.py`: correlação cruzada, regressão em janelas de 10 s e tempo de alcance após salto.
- `analytics/oracle_calibration.py`: Brier, log-loss, resolução, sigma implícita da PM e diagnóstico de vol.
- `analytics/oracle_pnl.py`: cenários do simulador, agregação de P&L por mercado e por dia UTC.
- `analytics/oracle.py`: configuração, carregamento, orquestração paralela, veredito, JSON e renderização Rich.
- `dashboard/live.py`: tailer somente leitura do banco do oráculo, snapshot, lotes incrementais por `rowid` e `PRAGMA data_version`, leitura incremental do log do gravador e séries de histórico com downsample.
- `dashboard/live_app.py`: app FastAPI com SSE, estado e rotas de histórico do dashboard ao vivo do oráculo.
- `dashboard/money.py`: `LiveMoney` para oportunidades ao vivo e `MoneyEngine` para PnL e veredito em segundo plano.
- `cli.py`: comandos `oracle-record`, `oracle-report` e `oracle-live`, com opções de ativos, horizonte, banda de strike, capital, hedge, filtro de mercados, workers, capital do painel, workers do motor e intervalo do motor.

## 6. Dados gravados

As quatro tabelas novas ficam em `storage/oracle_db.py`. Tempos em milissegundos da época UTC, exceto `recv_ns`, que está em nanossegundos. Preços em USD, tamanhos em shares e cripto na unidade do ativo.

- `oracle_markets`: `condition_id` chave primária, `asset`, `kind`, `strike`, `expiry_ts_ms` (12:00 ET em ms UTC), `event_slug`, `slug`, `question`, `yes_token`, `no_token`, `tick_size`, `min_order_size`, `fee_rate`, `fee_exponent`, `fee_taker_only`, `reward_daily_usd`, `rewards_min_size`, `rewards_max_spread`, `discovered_ms`, `updated_ms`, `resolved_outcome`, `resolved_ms` e `binance_close`.
- `binance_ticks`: `recv_ns`, `event_ms`, `symbol`, `kind` e colunas específicas do tipo. Em `kind='book'`, `bid`, `ask`, `bid_qty`, `ask_qty` e `update_id`. Em `kind='trade'`, `price`, `qty`, `is_buyer_maker`, `trade_ms`, `agg_id` e `trade_count`. Em `kind='kline'`, `kline_open_ms`, `kline_open`, `kline_high`, `kline_low`, `kline_close`, `kline_volume` e `kline_closed`.
- `deribit_iv`: `recv_ns`, `ts_ms` do poll, `asset`, `instrument_name`, `expiry_ts_ms`, `strike`, `option_type`, `mark_iv` em percentual, `underlying_price` (forward do vencimento), `index_price`, `mark_price`, `bid_price`, `ask_price` e `open_interest`.
- `fair_values`: `ts_ms`, `recv_ns`, `condition_id`, `asset`, `spot`, `strike`, `t_years`, `sigma` em vol anual decimal, `sigma_source` (`deribit` ou `realized`), `p_fair`, `pm_bid`, `pm_ask` e `pm_mid`.

As tabelas da Fase 1 reaproveitadas são `sessions`, `session_markets`, `reward_rates`, `markets`, `book_snapshots`, `trades` e `feed_events`. `book_snapshots` guarda só o token YES por padrão, com os `top_depth` melhores níveis em JSON `[[preco, tamanho], ...]` e motivos `sync`, `mid`, `depth` e `heartbeat`. `trades` guarda tokens YES e NO, com lado do taker naquele token. `feed_events` guarda `connected`, `disconnected`, `resync_requested`, `resynced`, `tick_size_change` e `market_resolved`.

Amostragem da Binance: `bookTicker` do spot não tem hora de evento, então o relógio é o recebimento local. O book é amostrado no máximo uma linha por símbolo a cada 100 ms e só quando bid ou ask muda. Trades são agregados por intervalo com `trade_count` e só o último preço do intervalo. Só kline fechado é gravado, com backfill de até 240 candles de 1 minuto.

Deribit: um lote por ativo a cada 10 s. `mark_iv` em percentual, só o lado OTM, strikes com `|ln(K/F)| <= 0.35`, vencimento Deribit às 08:00 UTC. SOL usa `SOL_USDC`. O instante de disponibilidade do lote no relatório é o maior `recv_ns // 1_000_000` do lote por ativo, não o `ts_ms` do poll, que é carimbado antes das chamadas HTTP.

`fair_values` grava por mudança de `p_fair` maior ou igual a 0,0005, mudança do topo do livro ou heartbeat de 30 s.

## 7. Preço justo

Taxa zero. `S` é o mid do bookTicker da Binance, `K` o strike, `sigma` a vol anualizada e `T` o tempo até o vencimento em anos de 365 dias.

`d2 = (ln(S/K) - 0.5 * sigma^2 * T) / (sigma * sqrt(T))`

`p_fair = N(d2)`

A superfície da Deribit interpola a variância total `sigma^2 * t` de forma linear no tempo entre os dois vencimentos Deribit que cercam o vencimento alvo. Antes do primeiro vencimento e depois do último, a vol fica plana. O smile é linear em log-moneyness com extrapolação plana. No alvo o eixo do smile é `ln(K/spot)`. Nos nós Deribit o eixo é `ln(K/forward)`. Em caso de arbitragem de calendário nos marks, cai para o vencimento mais próximo.

Fallback de vol: se a superfície Deribit não estiver disponível ou válida, usa a vol realizada EWMA dos closes de klines de 1 minuto anteriores, com meia-vida de 30 barras e, no mínimo, 3 closes válidos.

Último candle: com menos de 60 s para o vencimento, troca a distribuição digital pela distribuição do close do candle em curso em torno do último trade da Binance. A variância log inclui `sigma_short^2 * segundos_restantes / anos` mais o termo de meio spread (`half_spread_frac^2`).

One-touch: as duas fórmulas de reflexão para barreira superior e inferior estão implementadas e foram conferidas contra Monte Carlo. `log_ratio = ln(S/B)`, `vol_sqrt_t = sigma * sqrt(T)` e `half_var = 0.5 * sigma^2 * T`. Para barreira superior, `N((log_ratio - half_var) / vol_sqrt_t) + (S/B) * N((log_ratio + half_var) / vol_sqrt_t)`. Para barreira inferior, `N((-log_ratio + half_var) / vol_sqrt_t) + (S/B) * N((-log_ratio - half_var) / vol_sqrt_t)`. Se o spot ou o extremo já visto cruzou a barreira, devolve 1.

## 8. Simulador

- Cotação em torno de `p_fair` com half-spread `h` e skew de inventário, sem repreçar contra o livro.
- Shares com 2 casas e `cost = price * shares`, preço no tick `mts`.
- Resto de fill parcial abaixo de `min_size` é descartado com status MATCHED.
- Fee `fd`: `fee = shares * r * (p * (1 - p))^e`, arredondada para 5 casas. Maker é 0 quando `to=true`. A fórmula foi conferida em docs.polymarket.com/trading/fees em 23/12/2026 e os exemplos da tabela oficial batem.
- Latência vale para postar e cancelar. 100 ms representa uma conexão residencial, 15 ms representa AWS Dublin com PrivateLink.
- Post-only rejeita sem repreçar.
- GTC usa expiration 0. GTD exige expiration maior ou igual a agora + 3 min + 60 s, e a vida útil efetiva termina 60 s antes do expiration.
- Fila conservadora: fila à frente é o tamanho exibido no nível ao ativar. Trade no preço exato só executa depois de consumir a fila. Trade que atravessa o nosso preço executa limitado ao tamanho do trade. Livro que cruza executa limitado à profundidade que cruza, sem contar o mesmo nível duas vezes. Nível que some sem trade não executa.
- Modo "fila pior" do estresse dobra a fila inicial e não deixa a fila andar por trade.
- FAILED não volta ao livro.
- Sem impacto de mercado: nossas ordens não alteram o livro gravado.

No relatório, cada mercado usa `max_inventory_usd = capital / 3` e `order_notional_usd = max_inventory_usd / 2`. Os cenários base são latências 100 e 15 ms cruzadas com half-spreads 0,005, 0,01, 0,02 e 0,03. O simulador para de cotar 120 s antes do vencimento.

## 9. Notas para a fase live

Nada disto está implementado. São anotações para quando houver envio de ordens.

- Ordem rejeitada por `makerAmount` ou `takerAmount` quando as shares têm mais de 2 casas ou o custo não fecha exatamente com o preço.
- Ordem post-only que cruzaria o livro é rejeitada.
- Depois de um FAILED, o restante não volta ao livro. O reenvio exige salt novo.
- O `order_id` é o hash EIP-712 da ordem assinada, então dá para calcular antes de enviar.
- GTC usa expiration 0. GTD precisa de pelo menos 3 minutos mais 60 s de folga.
- A fee é cobrada no match, não vai assinada na ordem.
- `initial_dump` explícito acima de 750 assets no WebSocket. Close 1013 pede backoff e snapshot limpo. Close 1000 encerra limpo.

## 10. Análises e GO/NO-GO

O relatório recarrega as séries do SQLite, recalcula o `p_fair` offline na malha de 100 ms e usa `fair_values` só para conferência (`fair_check`).

- Lead-lag: diferenças de 100 ms das séries de `p_fair` e `pm_mid` nos trechos válidos com `p_fair` entre 0.05 e 0.95. A curva de correlação cruzada tem 201 lags, de -10 s a +10 s em passos de 100 ms. `tau > 0` significa oráculo antes da Polymarket. A versão oficial do pico usa diferenças de 100 ms. A versão de 1 s alarga o pico e também é reportada. A regressão usa janelas de 10 s sem sobreposição deslocadas pelo lag de pico e reporta `beta` e `r2`. O tempo de alcance mede eventos em que o spot anda mais de 0,1% em 1 s e o `p_fair` muda pelo menos 0.005 entre `t - 1 s` e `t + 1 s`, até o `pm_mid` percorrer 50% do movimento na mesma direção em até 60 s. Eventos a menos de 60 s um do outro contam uma vez. Mercados com menos de 200 mudanças do `pm_mid` ficam fora do agregado e marcados como `insufficient`.
- Calibração: mercados resolvidos, com `y` vindo de `resolved_outcome` ou, na falta, de `binance_close > strike`. Amostras a cada 60 s com `p_fair` e `pm_mid` presentes. Brier e log-loss com clip em 1e-4 para os dois lados, nas mesmas amostras, por tempo até o vencimento (`>6h`, `1h-6h`, `10min-1h`, `<10min`), por ativo e total. O Brier médio por mercado é a média dos Brier de cada mercado. Divergência entre `resolved_outcome` e `binance_close` entra em `resolution_mismatch`.
- Diagnóstico de vol implícita da PM: nas amostras de 60 s com `pm_mid` entre 0.05 e 0.95 e mais de 60 s até o vencimento, inverte `pm_mid = N(d2)` para achar a sigma implícita da PM pelo menor ramo positivo, descarta pontos sem raiz e reporta mediana de sigma da PM, sigma do modelo, razão PM/modelo e vol realizada EWMA, por faixa e por ativo. É diagnóstico e não entra no veredito.
- P&L de market making: o simulador roda para cada mercado em latências 100 e 15 ms e half-spreads 0,005, 0,01, 0,02 e 0,03. Reporta fills, volume, P&L líquido, spread capturado, seleção adversa e markout a 5 s, 30 s e 5 min em USD e por share, fees de maker e taker, reward, inventário final marcado em `p_fair` ou na resolução, P&L e fees do hedge e P&L líquido com hedge. O P&L diário UTC é somado entre mercados.
- Estresse: para cada latência, no `h` de melhor P&L líquido total do cenário base, roda `reward_multiplier=0`, latência dobrada (200 e 30 ms), `queue_mode="worse"`, `iv_scale=0.9` e `iv_scale=1.1`. Reporta P&L líquido, variação contra o base e o pior caso. O `h` é escolhido dentro da amostra.

Regras do veredito, na ordem implementada em `decide_verdict`:

1. Menos de 72 h observadas entre o primeiro e o último dado: `verdict = "insufficient_data"` e `provisional_verdict` recebe o que as regras dariam agora.
2. `no_go` se o lag de pico agregado for menor ou igual a 0, ou se o P&L líquido total com 15 ms no melhor `h` for negativo.
3. `go` se todas valerem com latência de 100 ms no melhor `h`: lag de pico maior ou igual a 300 ms, markout médio de 30 s por share maior ou igual a 0, P&L líquido positivo em pelo menos 2 de 3 dias UTC (com mais de 3 dias observados, pelo menos 2/3 dos dias) e em pelo menos 60% dos mercados cotados, e Brier do `p_fair` menor ou igual ao Brier do mid da PM na média por mercado. Mercado cotado é aquele com `quoted_ms > 0`.
4. `go_conditional_aws` se as mesmas condições falharem com 100 ms mas valerem com 15 ms. Exige VPS AWS eu-west-1 com PrivateLink.
5. O resto é `no_go`.

Sem mercado resolvido, a calibração fica `null` e o critério falha por falta de dado. O JSON traz cada critério com valor medido, limiar e `pass` para as duas latências, mais `reasons` em português. Também traz a fração de mercados cotados com pelo menos um fill.

## 11. Limites conhecidos e perguntas em aberto

- Vol de curto prazo: no teste ao vivo de 23/12, a 33 min do vencimento, a vol implícita da PM ficou 23% acima da do modelo, 0,64 contra 0,52, e a realizada estava em 0,79. Acima de 6 h a razão foi de 1,00. Antes do primeiro vencimento Deribit o modelo usa vol plana e ignora a sazonalidade intradiária. O estresse de IV de mais ou menos 10% derrubou o P&L nos dois sentidos, então o resultado é sensível a isso. A tabela "Vol implícita da PM" do relatório mede esse desvio nas 72 h. Foi decidido em 23/12 não mexer na vol agora. Como o `oracle-report` recalcula o preço justo offline a partir dos dados brutos (`binance_ticks`, `deribit_iv`, `book_snapshots`), o mesmo dataset de 72 h serve para comparar depois Deribit pura contra mistura com vol realizada. Trabalho futuro: parâmetro de modelo de vol no relatório, por exemplo `--vol-model deribit|blend`, para rodar as duas variantes no mesmo banco.
- Sigma no instante do lote: a sigma é avaliada no instante do lote Deribit e não em cada ponto da malha. Com lotes a cada 10 s o erro em T é de até 10 s, ou 120 s no pior caso de lote velho, e some quando o alvo vence antes do primeiro vencimento Deribit, onde a vol é plana. Fica como aproximação conhecida.
- Lookahead da Deribit corrigido: o carregador agrupa o lote por `(asset, ts_ms)` e usa o maior `recv_ns // 1_000_000` do lote por ativo como instante de disponibilidade para o forward-fill e para a validade de 120 s. O `ts_ms` do poll é carimbado antes das chamadas HTTP e não é mais usado como disponibilidade.
- Reinício do feed da Polymarket depois de um close 1000 dentro dos 10 min do vencimento: está certo reiniciar. O feed morreu sozinho e ficar sem feed seria pior. A regra dos 10 min vale só para paradas voluntárias, como troca de assinatura.
- Convenção do candle: o código assume o candle com `open = vencimento - 60 s`, que fecha às 12:00:00 ET. A redação antiga das regras usava o candle rotulado 12:00. O gravador loga os dois closes e o relatório lista `resolution_mismatch` quando a resolução real diverge do `binance_close`.
- `mos`: tratado como shares, 5. A documentação da Gamma descreve `orderMinSize` como "minimum order size in USDC". Conferir na fase live.
- Lead-lag usa o relógio local de recebimento desta máquina para as duas fontes. A latência medida entre a Binance e a máquina de gravação, nos trades, tem mediana de cerca de 140 ms.
- Livro com um lado vazio não é gravado. Strikes muito ITM ou OTM ficam sem esses dados e fora das análises. O relatório conta esses mercados em `markets_without_book`.
- O `h` de melhor P&L é escolhido dentro da amostra.
- A fila real é desconhecida. O simulador descarta estratégia ruim, não prova lucro. É a mesma ressalva da Fase 2.
- Validado ao vivo em 23/12 às 17:00 UTC: o gravador capturou o candle de resolução dos 9 mercados que venceram (BTC 46752.08, ETH 1502.69, SOL 58.61) em menos de 2 s depois do fechamento, e logou o close do candle seguinte (BTC 46766.37, ETH 1503.95, SOL 58.66) para a conferência da convenção.
- Falta conferir contra a resolução real da Polymarket quando ela sair (`resolved_outcome` e a lista `resolution_mismatch` do relatório), e o tempo do relatório num banco real de 72 h. A estimativa é de minutos a dezenas de minutos com 4 workers.
- O simulador da Fase 2 (`simulate`) não foi alterado. As correções de arredondamento, `min_size`, fee e fila valem para o simulador do oráculo.
- Hedge simulado: nas primeiras horas o hedge simulado perde muito mais que a estratégia, cerca de US$ 8.200 de custo contra US$ 126 de perda líquida sem hedge, com 3,1 h gravadas e capital 200. Isso precisa ser investigado no simulador antes de confiar em qualquer número com hedge.
- Inventário aberto: nas primeiras 3 h o resultado marcado a preço justo ficou perto de zero e o líquido negativo vinha quase todo do custo de zerar o inventário aberto em 6 mercados.

## 12. Regras que não mudam

- Nada de dinheiro real, chave privada ou envio de ordens. O relatório e o simulador só leem o SQLite. O gravador só acessa endpoints públicos.
- Nunca fazer stage de `out/` nem de sessões exportadas como `fase-1-polymarket-market-making.json`.
- Rodar `uv run pytest`, `uv run ruff check .` e `uv run ruff format --check .` limpos antes de cada commit.
- Commit e push são automáticos e esperados, em português, com conventional commits e push para `feat/phase-3-oracle` no `origin`, sem force.
- Não rodar `uv sync` dentro da pasta onde o `record` está rodando. No Windows, use um worktree ao lado com `.venv` próprio.
- Tem que funcionar em macOS e Windows.

## 13. Próximos passos

1. Aguardar a gravação de 72 h em curso terminar em 26/12/2026 às ~16:58 UTC. Se o processo cair, religar com o comando da seção 2.
2. Rodar `oracle-report --db data/oracle.db --out out/oracle_report.json`.
3. Ler o veredito, os critérios, a calibração e a tabela de vol implícita da PM.
4. Decidir sobre mistura de vol realizada no curto prazo e sobre um teste live pequeno apenas se o veredito permitir.
5. Acompanhar o andamento pelo `oracle-live` durante a gravação e depois dela.
