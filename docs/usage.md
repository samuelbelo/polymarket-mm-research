# polymarket-mm

Ferramenta de estudo para market making passivo em recompensas de liquidez da Polymarket. Ela lê os mercados com recompensa, calcula uma estimativa de retorno e grava os livros de ofertas e negociações em SQLite para análise depois. O projeto é 100% somente leitura: não usa chave privada, não assina nada e não envia ordens. A Fase 1 termina no relatório e no painel web local. A Fase 2 tem um simulador offline que usa apenas o banco gravado. A Fase 3 grava o oráculo de preço justo cripto e compara esse preço com a Polymarket, também sem enviar ordens.

## Instalação

Requer Python 3.11 ou mais novo e [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env
```

Todos os valores do `.env.example` já são os padrões. Ajuste o `.env` se precisar.

## Comandos

Escanear os mercados com recompensa e ver as 20 melhores posições:

```bash
uv run polymarket-mm scan --top 20
```

Desligar os filtros do Top N e ver as 20 primeiras posições de todos os mercados que passam nos filtros base:

```bash
uv run polymarket-mm scan --top 20 --include-wide
```

Gravar os 10 mercados do último scan:

```bash
uv run polymarket-mm record --top 10
```

Gravar mercados específicos por slug ou condition id:

```bash
uv run polymarket-mm record --markets slug-a,0x...
```

Gravar por uma hora e depois parar:

```bash
uv run polymarket-mm record --duration 3600
```

`record` usa o último scan salvo quando ele é mais novo que `SCAN_MAX_AGE_MIN`. Caso contrário, faz um scan novo antes de gravar. `--top` e `--markets` não podem ser usados juntos. Ctrl+C interrompe a gravação e grava as linhas pendentes.

## Filtros do Top N

Por padrão, um mercado só entra no Top N quando as três condições valem:

- tem liquidez concorrente dentro da faixa de incentivo (`competing_usd > 0`),
- o spread atual é no máximo `MAX_SPREAD_MULTIPLE` vezes `max_incentive_spread`,
- o volume das últimas 24 horas é no mínimo `MIN_VOLUME_24H_USD`.

Valores de `MAX_SPREAD_MULTIPLE` iguais a 2 ou mais não têm efeito, porque o filtro de concorrência já implica esse limite.

Use `--include-wide` no `scan` ou no `record` para desligar esses três filtros. Com `record --markets` o flag não tem efeito, pois mercados explícitos já pulam esses filtros.

O scan salva todos os mercados que passam nos filtros base. Os filtros do Top N só são aplicados na hora de escolher o Top N e de mostrar a tabela, então um `scan --include-wide` não muda o que um `record --top N` escolhe depois.

Para gravar por vários dias no macOS sem o computador dormir:

```bash
mkdir -p data
caffeinate -i uv run polymarket-mm record --top 10 2>> data/record.log
```

## Gravação de vários dias no Windows

No PowerShell, instale o uv com o comando oficial:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Clone o repositório e prepare o ambiente:

```powershell
git clone https://github.com/samuelbelo/polymarket-mm-research
cd polymarket-mm
uv sync
Copy-Item .env.example .env
```

Desligue a suspensão na tomada. Anote o valor atual antes, com `powercfg /query`, para poder restaurar o tempo desejado depois:

```powershell
powercfg /change standby-timeout-ac 0
```

Para voltar ao valor anterior, troque 30 pelos minutos originais:

```powershell
powercfg /change standby-timeout-ac 30
```

O Windows Update pode reiniciar o computador. Se isso acontecer, inicie a gravação de novo à mão.

Crie a pasta de dados e grave 20 mercados com o log em `data\record.log`:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
cmd /c "uv run polymarket-mm record --top 20 2>> data\record.log"
```

Use `cmd /c` porque o `2>>` do PowerShell 5.1 grava UTF-16 e trata as linhas do programa nativo como erros. Assim as linhas JSON ficam limpas no PowerShell 5.1 e no 7.

Pare com Ctrl+C. Não feche a janela para encerrar, porque isso pode perder os últimos segundos gravados.

Em pior caso, 20 mercados gravando por uma semana usam cerca de 9 GB de disco.

Gerar o relatório das últimas 24 horas com 200 USD de capital simulado:

```bash
uv run polymarket-mm report --hours 24 --capital 200 --csv out/report.csv --json out/report.json
```

O comando `report` abre o banco em modo somente leitura, então pode rodar enquanto o `record` ainda grava e também depois que a gravação termina.

## Simulador offline (`simulate`)

Rodar o backtest dos mercados gravados, com os dois cenários de estresse e exportação:

```bash
uv run polymarket-mm simulate --stress --csv out/sim.csv --json out/sim.json
```

Simular um mercado por slug ou condition id e limitar a janela horas para trás a partir do último dado gravado:

```bash
uv run polymarket-mm simulate --market slug-a --hours 48
```

O `simulate` lê o banco em modo somente leitura, não abre rede e não envia ordens. Sem `--hours` usa toda a gravação. Sem `--market` simula os `--top` mercados gravados na janela com maior `reward_daily_usd` mais recente. Com `--stress` roda também dois cenários com latência dobrada, concorrência dobrada e captura de fila pela metade em um e dobrada até 1.0 no outro. O veredito usa o `worst_net` base para `no_go` e para o piso de 0.5% ao dia. Os cenários de estresse só afetam o `go`: o pior `worst_net` do estresse precisa ser positivo e kill switch em qualquer cenário de estresse bloqueia o `go` e vira `marginal`. Estresse negativo não força `no_go`.

A leitura é paginada e não mantém transação longa aberta. Linhas ainda no buffer do recorder durante a execução podem faltar nos últimos segundos da janela, então copie o banco para um resultado repetível.

| Opção | Padrão | Significado |
| - | - | - |
| `--capital` | `200` | Capital simulado por mercado em USD |
| `--hours` | tudo | Janela para trás a partir do último dado gravado |
| `--market` | top N | Condition id ou slug de um único mercado |
| `--top` | `TOP_N_MARKETS` | Quantos mercados gravados simular |
| `--spread-fraction` | `0.5` | Distância da cotação como fração do spread máximo |
| `--requote-ticks` | `1` | Movimento em ticks que dispara requote |
| `--latency-ms` | `500` | Latência de ordem e cancelamento em milissegundos |
| `--max-inventory-pct` | `0.5` | Exposição máxima como fração do capital |
| `--min-edge-price` | `0.05` | Pausa perto de 0 e de 1 |
| `--queue-capture-ratio` | `0.25` | Fração de um trade no nosso preço que executa |
| `--inventory-skew` | `0.5` | Deslocamento das cotações com inventário |
| `--max-drawdown-pct` | `0.10` | Gatilho do kill switch |
| `--end-buffer-hours` | `24` | Para de cotar perto do vencimento |
| `--stress` | desligado | Roda os cenários de estresse |
| `--csv` / `--json` | nenhum | Exportam linhas e relatório completo |

Premissas do motor:

- Taxa de maker 0 e rebates são ignorados. Só existe o banco local, sem rede e sem ordens reais.
- A posição na fila é desconhecida. Trade no nosso preço executa `queue_capture_ratio` do volume, trade além do nosso preço executa 100%, e snapshot que cruza nossa ordem executa o restante todo.
- Trades do token NO viram trades do token YES com preço `1 - preco` e lado invertido. O mesmo `transaction_hash` nos dois tokens conta uma vez.
- O inventário é uma posição líquida `q`. Um par YES + NO vale 1 USD e pode ser fundido sem custo.
- O turnover é quantidade vezes o preço YES de execução. O drawdown usa PnL realizado mais MTM sem recompensas.
- O PnL líquido é `reward + realized + MTM`. O veredito usa o pior entre MTM e liquidação pelos níveis visíveis do último snapshot.
- A recompensa usa a fatia de cada instante, `nossa nota / (nossa nota + concorrência)`, e soma no tempo. O `report` usa a fatia contra a concorrência média, que dá um número menor quando a concorrência oscila muito. A Polymarket sorteia uma amostra por minuto e paga pela fatia de cada amostra, então o `simulate` fica mais perto do método oficial. Por isso a recompensa do `simulate` pode passar a do `report` no mesmo mercado, mesmo com ordens menores.
- Markouts de 30s e 60s medem seleção adversa e não entram no PnL. Se o feed está doente ou a janela acabou, contam como ausentes.
- O PnL diário é a variação líquida no dia UTC de recompensa, realizado e MTM. O drawdown máximo do consolidado é a soma dos mercados e serve como limite superior.
- Dias UTC contam no veredito somente quando cruzam horas saudáveis do mercado, mais qualquer dia com PnL diferente de zero.
- Mercados inelegíveis ficam fora do consolidado. O capital, as horas, o uptime e os dias do consolidado usam só os mercados elegíveis, e a saída mostra quantos ficaram de fora.
- `below_min_size` e `inventory_cap_below_min_size` marcam mercados que o capital ou o limite de inventário não deixam cotar em nenhum momento da janela. `never_quoted_edge` marca mercados cujo midpoint ficou a janela inteira abaixo de `--min-edge-price` ou acima de `1 - --min-edge-price`. Mercado com alguma execução continua elegível.

Regras do veredito:

- `insufficient_data`: menos de `MIN_HOURS_OBSERVED` horas saudáveis observadas, 12 por padrão.
- `no_go`: mercado inelegível, `worst_net <= 0` ou kill switch no mercado base. No consolidado, kill switch em um mercado ou em cenário de estresse apenas bloqueia `go`, e se todos os mercados forem inelegíveis o total é `no_go`.
- `go`: pelo menos 72 horas, stress rodado com `worst_net > 0`, mais da metade dos dias UTC positivos, `worst_net` base por dia de pelo menos 0.5% do capital, recompensa de pelo menos 1 USD por dia, sem profundidade curta na liquidação e sem kill switch em mercado ou estresse.
- `marginal`: tudo que não cai nos casos acima, inclusive estresse negativo ou kill switch em cenário de estresse.

A posição na fila e a reação do mercado são desconhecidas. O simulador serve para descartar mercados ruins, não para provar lucro.

## Fase 3: oráculo de preço justo

Gravar os dados do oráculo e gerar o relatório comparativo:

```powershell
uv run polymarket-mm oracle-record --assets btc,eth,sol --max-days 3
uv run polymarket-mm oracle-report --db data/oracle.db --out out/oracle_report.json
```

O `oracle-record` grava livros e trades dos mercados cripto above da Polymarket, ticks da Binance, superfície de IV da Deribit e o preço justo em `data/oracle.db`. O `oracle-report` lê esse banco em modo somente leitura e calcula lead-lag, calibração, P&L de market making, estresse e o veredito de GO/NO-GO.

Nada aqui envia ordens. Detalhes de arquitetura, dados, fórmulas e veredito estão em [docs/handoff-fase-3.md](docs/handoff-fase-3.md).

## Painel web local

O painel mostra no navegador o ranking do último scan, as métricas do `report` e os gráficos de cada mercado gravado. Ele só lê o banco.

Deixe o `record` gravando em um terminal:

```bash
uv run polymarket-mm record --top 10
```

Em outro terminal, suba o painel e abra `http://127.0.0.1:8000`:

```bash
uv run polymarket-mm dashboard --port 8000
```

Os dois comandos podem rodar ao mesmo tempo. O painel abre o SQLite em modo somente leitura (`mode=ro`) a cada requisição e o banco usa WAL, então a leitura não trava a gravação. O painel usa o mesmo `DB_PATH` do `.env`. Um arquivo de banco ausente ou vazio aparece como sem gravações.

O que aparece na tela:

- Cabeçalho: recorder ativo ou parado, último snapshot, mercados monitorados, reconexões nas últimas 24 horas, resumo do último scan e tempo do último cálculo do relatório. O recorder conta como ativo quando a sessão ainda está aberta (`ended_ms` nulo) e o último snapshot tem menos de duas vezes `SNAPSHOT_HEARTBEAT_SEC` mais `BATCH_FLUSH_SEC`. Uma parada limpa aparece como parada na hora. O botão `Auto 10s` liga e desliga a atualização automática.
- Ranking: capital simulado, janela de horas, `include wide`, busca por texto e ordenação por coluna. A seta de cada linha abre o mercado na Polymarket. Mercados gravados que saíram do último scan aparecem no fim com a marca `fora do scan`.
- Detalhe: clique em uma linha. O primeiro gráfico mostra midpoint, best bid e best ask, com os trades e os saltos acima de 2 e de 5 centavos marcados. O segundo mostra o spread e a liquidez concorrente dentro da faixa de reward. Ctrl + scroll dá zoom e duplo clique volta ao período todo.

Os filtros, a ordenação e o mercado aberto ficam na URL, então dá para salvar a página nos favoritos.

O painel escuta só em `127.0.0.1` por padrão. Ele não tem login, então evite `--host 0.0.0.0` fora de uma rede de confiança. Com um `--host` específico, o Host header aceita apenas os nomes locais e esse host. Com `--host 0.0.0.0` ou `--host ::`, aceita os nomes locais e qualquer IP literal, mas recusa nomes de domínio para barrar DNS rebinding. Um `--host` vazio é recusado com erro. O ECharts vem de uma CDN: sem internet, a tabela e os cards funcionam, mas os gráficos não aparecem.

O relatório de cada janela e capital fica em cache por pelo menos 60 segundos, e por mais tempo quando o cálculo demora, até 20 vezes o tempo de cálculo. O cabeçalho e o status do recorder continuam atualizando a cada 10 segundos. O tempo de cálculo do relatório aparece no cabeçalho. A série de um mercado também fica em cache por alguns segundos, então o `Auto 10s` não refaz uma janela longa a cada atualização.

A API JSON também pode ser usada direto:

| Rota | Retorno |
| - | - |
| `GET /api/overview` | Resumo do último scan, estado do recorder e caminho do banco |
| `GET /api/markets` | Mercados do último scan com as métricas do `report` e o tempo de cálculo em `report_compute_ms`. Aceita `include_wide`, `min_vol`, `max_spread_mult`, `capital` e `hours` |
| `GET /api/markets/{id}/series` | Séries de midpoint, best bid, best ask, spread e `competing_usd`, mais trades e saltos. `{id}` é o condition id ou o slug. Aceita `hours` e `max_points` (padrão 1500) |

## Dashboard ao vivo do oráculo

No topo ficam o dinheiro e a decisão: veredito GO/NO_GO provisório até completar 72 h, PnL simulado e oportunidades ao vivo. O PnL usa as mesmas funções do `oracle-report` e é recalculado a cada 5 min ou mais em um processo de baixa prioridade com 2 workers. As oportunidades vêm do `LiveMoney` do tailer, alimentado com mercados, livros e todo o histórico de `fair_values` em ordem de `rowid`.

O corpo usa tabelas e gráficos do Perspective via CDN (`cdn.jsdelivr.net`). Isso precisa de internet e o CSP da página ao vivo libera a CDN e WebAssembly (`wasm-unsafe-eval`), sem `unsafe-eval` e sem `unsafe-inline` em `script-src`. A telemetria do gravador fica embaixo.

O topo e os cards do painel seguem estas regras:

- O veredito e o half-spread seguem o `oracle-report` padrão, sem hedge. O resultado com hedge aparece ao lado, no mesmo half-spread.
- O card de PnL separa o resultado marcado a preço justo do custo de zerar as posições abertas. A soma dos dois é o líquido, igual ao `pnl_net` do relatório. A curva do painel é a marcada.
- Antes do primeiro cálculo terminar (alguns minutos, cresce com as horas gravadas) o veredito aparece como "calculando".
- O painel usa capital padrão de 200 por mercado e o `oracle-report` usa 150. Para comparar os dois, use o mesmo capital (`--capital`).
- Oportunidade acionável: cruzar o spread, pagar a taxa de taker e sobrar pelo menos 1 centavo por share, com o tamanho limitado pelo topo do livro e pelo capital. É uma medida contra o preço justo do modelo, não um lucro garantido.
- Os processos de cálculo rodam com prioridade abaixo do normal e encerram sozinhos se o servidor for fechado.

Com o `oracle-record` rodando em um terminal, suba o painel em outro:

```powershell
uv run --no-sync polymarket-mm oracle-live
```

Abre em `http://127.0.0.1:8001`. O comando usa `data/oracle.db` e o log `data/oracle-record.log` por padrão. Aceita `--db`, `--log`, `--port`, `--host`, `--capital` (padrão 200, mínimo 1), `--money-workers` (padrão 2, mínimo 1) e `--money-interval-sec` (padrão 600, mínimo 30). Esse intervalo é uma espera fixa entre o fim de um ciclo do motor e o início do próximo. O dashboard abre o SQLite somente em modo leitura (`mode=ro`) e nunca escreve no banco.

Latência: o gravador grava em lotes de `BATCH_FLUSH_SEC` (2 s por padrão). O dado chega ao dashboard com cerca de 1 s de atraso médio e até cerca de 2 s no pior caso. Depois do commit o dashboard entrega cada lote em até cerca de 50 ms.

| Rota | Retorno |
| - | - |
| `GET /` | Página ao vivo com Perspective via CDN, CSP e nonce |
| `GET /api/live/stream` | SSE com os eventos `hello`, `batch`, `log`, `money`, `live_money` e `ping`. O `hello` e cada `batch` trazem `live_money`, e o `hello` traz `money` completo |
| `GET /api/live/state` | Mesmo payload do evento `hello` em JSON, com `money` e `live_money` |
| `GET /api/live/money` | Snapshot completo do `MoneyEngine`, incluindo `pnl_rows` |
| `POST /api/live/capital` | Corpo JSON `{"capital": number}` com `Content-Type: application/json`. Valida valor finito entre 1 e 1.000.000, aplica no motor de dinheiro e no `LiveMoney` do tailer. Recusa formulário, texto simples e `Origin` de outra origem |
| `GET /api/live/fair` | Pontos de `p_fair`, `pm_bid`, `pm_ask`, `spot` e `sigma` de um mercado. Aceita `condition_id`, `minutes` (padrão 15, máximo 1440) e `max_points` (padrão 2000) |
| `GET /api/live/spot` | Pontos de midpoint da Binance de um `symbol`. Aceita `symbol`, `minutes` e `max_points` |

Durante o backfill de `fair_values`, quando não há lote novo, e depois de uma troca de capital, o stream emite o evento `live_money` com o payload completo do `LiveMoney`. O evento sai no máximo uma vez por segundo durante o backfill, sai sempre no fim do backfill e não cria um `batch` vazio, para o estado ativo ou parado do gravador continuar vindo só dos commits. O poller roda do startup ao shutdown do servidor, mesmo sem assinante. Depois de um salto grande de atraso ele reposiciona os cursores, manda um novo evento `hello` aos assinantes e inclui `live_money.catching_up` enquanto o cursor de `fair_values` termina de alcançar o presente.

## Como ler os números

- `score` é `reward_daily_usd / max(competing USD, 1)`. Quanto maior, mais recompensa por dólar de concorrência.
- O tamanho mínimo (`min_incentive_size`) está em SHARES, não em dólar.
- A estimativa de recompensa usa a nota quadrática oficial `((v - s) / v)^2 * size` contra um limite superior da concorrência visível no livro. Fora de [0.10, 0.90] só liquidez dos dois lados pontua. Dentro dessa faixa, um lado só pontua um terço. Como o livro público não mostra quem é cada maker, a sua fatia estimada é um piso.
- A estimativa ignora execuções, perda por seleção adversa e taxas. O yield não é lucro.
- As médias de spread, concorrência, midpoint e taxa de recompensa são ponderadas pelo tempo observado, não pelo tamanho da janela.
- A estimativa usa a configuração de recompensa mais recente que tem snapshots e só os snapshots gravados depois que ela entrou em vigor. Spread, saltos de preço e uptime usam todos os snapshots da janela.
- Paradas normais do gravador não contam como desconexão.
- A Polymarket não paga recompensas abaixo de 1 USD por dia.
- Saltos de preço que acontecem enquanto a conexão está fora não são contados, então com pouco uptime o risco parece menor do que é.

O relatório classifica cada mercado em um veredito:

- `candidate`: tem horas observadas suficientes, sem saltos que marquem risco, yield igual ou acima de `CANDIDATE_MIN_YIELD_PCT`, recompensa estimada de pelo menos 1 USD por dia e capital que alcança o tamanho mínimo.
- `neutral`: tem dados suficientes, mas não passa nos critérios de candidato.
- `risky`: tem `RISKY_JUMPS_5C_PER_DAY` saltos de 5 centavos por dia ou mais, ou mais de `CANDIDATE_MAX_JUMPS_2C_PER_DAY` saltos de 2 centavos por dia.
- `insufficient_data`: menos de `MIN_HOURS_OBSERVED` horas gravadas.

## Configurações principais

| Nome | Padrão | Significado |
| - | - | - |
| `DB_PATH` | `data/polymarket.db` | Arquivo SQLite de saída |
| `TOP_N_MARKETS` | `20` | Mercados usados por `scan` e `record` sem `--top` |
| `MIN_HOURS_TO_EXPIRY` | `48` | Expiração mínima do mercado no scan |
| `SCAN_MAX_AGE_MIN` | `60` | Idade máxima do scan reaproveitado pelo `record` |
| `MAX_SPREAD_MULTIPLE` | `1` | Spread atual máximo como múltiplo de `max_incentive_spread` no Top N |
| `MIN_VOLUME_24H_USD` | `500` | Volume 24h mínimo em USD para entrar no Top N |
| `SNAPSHOT_INTERVAL_SEC` | `1` | Intervalo entre snapshots do livro |
| `BATCH_MAX_ROWS` / `BATCH_FLUSH_SEC` | `500` / `2` | Limite de linhas e tempo de descarga em lote |
| `CAPITAL_USD` | `200` | Capital simulado padrão do relatório |
| `MIN_HOURS_OBSERVED` | `12` | Horas mínimas para o veredito |
| `CANDIDATE_MIN_YIELD_PCT` | `0.5` | Yield mínimo de candidato |
| `CANDIDATE_MAX_JUMPS_2C_PER_DAY` | `6` | Saltos de 2 centavos por dia aceitos |
| `RISKY_JUMPS_5C_PER_DAY` | `2` | Saltos de 5 centavos por dia que marcam risco |

## Estrutura

```
src/polymarket_mm/  cli.py, config.py, client.py, models.py, logs.py
src/polymarket_mm/  rewards.py, orderbook.py
src/polymarket_mm/  oracle/, scanner/, recorder/, analytics/, simulator/
src/polymarket_mm/  dashboard/ (API FastAPI e static/index.html)
src/polymarket_mm/  storage/db.py, storage/oracle_db.py
docs/contracts.md   contratos da API verificados
docs/handoff-fase-2.md, docs/handoff-fase-3.md
tests/
data/, out/         banco, logs e relatórios locais, ignorados pelo git
```

As tabelas da Fase 1 ficam em `storage/db.py`: `markets`, `scans`, `scan_results`, `sessions`, `session_markets`, `reward_rates`, `book_snapshots`, `trades` e `feed_events`. As tabelas da Fase 3 ficam em `storage/oracle_db.py`: `oracle_markets`, `binance_ticks`, `deribit_iv` e `fair_values`.

O simulador fica em `simulator/` e lê o SQLite em modo somente leitura pelo `connect_readonly` de `storage/db.py`. O `BookStore` em `orderbook.py` segue disponível para um cliente ao vivo futuro.

## Testes

```bash
uv run pytest
uv run ruff check .
```