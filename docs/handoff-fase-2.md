# Handoff da Fase 2

Documento para continuar o trabalho em outro computador, sem memória desta sessão. Leia também o [README](../README.md) e [docs/contracts.md](contracts.md).

## 1. Estado atual

Fase 2 implementada e revisada. No macOS, `uv run pytest` passa com 237 testes e `ruff check` e `ruff format --check` estão limpos. Falta validar no Windows e no banco real.

A Fase 1 está na `main` (commit `da21764`): `scan`, `record`, `report` e `dashboard`, 100% somente leitura.

A Fase 2 está na branch `feat/phase-2-simulator`: o simulador offline e as correções de teste para Windows.

Nada disto foi rodado no Windows nem no banco real gravado. Só rodou em dados sintéticos no macOS.

## 2. Regras que não mudam

- O simulador só lê o SQLite. Não muda schema nem o código do gravador. O PC Windows grava sem parar.
- Nada de dinheiro real, chave privada ou rede na simulação.
- Tem que funcionar em macOS e Windows.
- Nunca fazer stage de `fase-1-polymarket-market-making.json`. É uma sessão exportada e fica fora do git. Também nunca fazer stage de outras sessões exportadas nem da pasta `out`, que não está no `.gitignore`.
- Rodar `uv run pytest` e `uv run ruff check .` limpos antes de cada commit.
- Commit e push são automáticos e esperados, sempre, sem perguntar. Toda mudança que passou nos testes vira commit (conventional commits, em português) e push para `feat/phase-2-simulator` no `origin`. No worktree do Windows o branch local se chama `polymarket-mm-fase2`, então o push usa `git push origin HEAD:feat/phase-2-simulator`. Push sem force. Decidido no Windows em 22/12.

## 3. Continuar no Windows (PowerShell)

Não troque de branch nem rode `uv sync` dentro da pasta onde o `record` está rodando. O gravador usa o `.venv` dessa pasta, e o Windows trava arquivos em uso. Use um worktree do git ao lado, com `.venv` próprio.

Os comandos abaixo supõem que a branch `feat/phase-2-simulator` está publicada no `origin`. Rode a partir da pasta do clone que grava. Troque `polymarket-mm` pelo nome real da pasta, se for diferente.

```powershell
git fetch origin
git worktree add ..\polymarket-mm-fase2 feat/phase-2-simulator
cd ..\polymarket-mm-fase2
uv sync
uv run pytest
uv run ruff check .
```

Depois aponte para o banco ao vivo. Ele abre somente leitura (`connect_readonly` em `storage/db.py`). A variável `$env:DB_PATH` vale só nesta janela do PowerShell.

```powershell
$env:DB_PATH = (Resolve-Path ..\polymarket-mm\data\polymarket.db).Path
New-Item -ItemType Directory -Force out | Out-Null
uv run polymarket-mm simulate --stress --csv out\sim.csv --json out\sim.json
```

O `DB_PATH` do ambiente vence o `.env`. Confirmado em `src/polymarket_mm/config.py`: `Settings` usa `pydantic-settings` com `env_file=".env"`, e variável de ambiente tem prioridade sobre o arquivo.

Resultado esperado dos testes: os 3 testes que falhavam no Windows passam.

- `test_empty_database_report_and_render` (correção em `analytics/report.py`, `_format_time` usa época mais `timedelta`)
- `test_run_recorder_sigint_fallback_restores_handlers` (usa `signal.raise_signal(signal.SIGINT)`)
- `test_run_recorder_sigint_ends_long_duration_quickly` (usa `signal.raise_signal(signal.SIGINT)`)

Linhas que o gravador ainda tem no buffer durante a execução podem faltar nos últimos segundos da janela. O gravador grava em lote de até 500 linhas ou a cada 2 s. Para repetir o resultado exatamente, use uma cópia consistente do banco. Não copie só o arquivo `.db` enquanto grava, porque os dados recentes ficam no `-wal`.

One-liner para PowerShell 5.1 com a API de backup do `sqlite3`. Abre a origem com `mode=ro`, faz uma cópia consistente em `out\live-snapshot.db` e roda a simulação na cópia. Troque `polymarket-mm` pelo nome real da pasta também no caminho dentro do comando.

```powershell
New-Item -ItemType Directory -Force out | Out-Null
Remove-Item out\live-snapshot.db -ErrorAction SilentlyContinue
uv run python -c "import sqlite3; from pathlib import Path; src = sqlite3.connect(Path(r'..\polymarket-mm\data\polymarket.db').resolve().as_uri() + '?mode=ro', uri=True); dst = sqlite3.connect(r'out\live-snapshot.db'); src.backup(dst); dst.close(); src.close()"
$env:DB_PATH = (Resolve-Path out\live-snapshot.db).Path
uv run polymarket-mm simulate --stress --csv out\sim.csv --json out\sim.json
```

O trecho Python do one-liner foi testado contra um SQLite WAL descartável, com o escritor aberto e linhas só no `-wal`. A cópia levou todas as linhas e passou no `PRAGMA integrity_check`. A parte do PowerShell 5.1 não foi testada aqui.

## 4. Arquitetura do simulador

Arquivos em `src/polymarket_mm/simulator/` e o comando `simulate` em `src/polymarket_mm/cli.py`. Em cada mercado, o replay lê o banco uma vez e entrega os mesmos eventos para o motor base e para os dois cenários de estresse.

- `config.py`: `SimConfig` com padrões e validação. `build_scenarios` monta o base e, com `stress=True`, `stress_queue_halved` e `stress_queue_doubled`.
- `replay.py`: janela pelo primeiro e último dado gravado, seleção de mercados, estado inicial (reward, tick e sessão), leitura paginada por `(ts_ms, rowid)`, conversão de trades NO para YES, dedupe por `transaction_hash` e merge dos eventos por `(ts_ms, prioridade, rowid)`.
- `quoting.py`: arredondamento em tick com `Decimal`, inferência de tick, preço alvo com skew e trava post-only, custo unitário e tamanho base da ordem.
- `orders.py`: estados `pending_new`, `live`, `pending_cancel` e `done`, cancelamento com latência, checagem de cruzamento, regras de execução por trade e `apply_fill`.
- `ledger.py`: posição líquida e custo médio, PnL realizado, reward por intervalo, MTM, PnL diário UTC, drawdown sem reward, PnL de liquidação nos níveis visíveis e markouts de 30 s e 60 s.
- `engine.py`: `MarketEngine`, laço de eventos de um mercado em um cenário, janelas de saúde, gap de snapshot, eventos de feed, ordens congeladas, acúmulo de reward, decisão de cotação e kill switch. Retorna `SimulationMetrics`.
- `report.py`: dataclasses de resultado, consolidação sem mercados inelegíveis, veredito (`decide_verdict`), `build_simulation`, exportação CSV e JSON e renderização Rich.
- `cli.py`: comando `simulate`, opções e padrões, abre o banco com `connect_readonly`, chama `build_simulation`, imprime e exporta.

## 5. Decisões aprovadas e o motivo

- **Relógio e janela.** O relógio é `ts_ms` (hora local de recebimento). A janela termina no último dado gravado, nunca em `now`. Motivo: replay estável e repetível.
- **Ordem no mesmo ms.** Prioridade: `connected`, `resync_requested` e `tick_size_change` primeiro, depois reward, trade, snapshot, depois `resynced`, `disconnected` e `market_resolved`. Empate desfaz por `rowid`. Motivo: replay determinístico.
- **Desconexão e gap.** `disconnected` é retroagido para a última mensagem recebida, então snapshots posteriores são velhos. Mais de 60 s sem snapshot é gap (2x o heartbeat de 30 s). Motivo: segue o timestamp real do gravador e evita usar livro parado.
- **Cotações.** Bid compra YES. Ask vende YES ou compra NO a `1 - ask`. Metade do capital por lado. O tamanho base usa metade do capital do lado, convertido em cotas pelo custo unitário, com piso em `min_incentive_size`. O teto de inventário pode reduzir ou barrar a ordem. O mercado só fica inelegível (`below_min_size`, `inventory_cap_below_min_size` ou `never_quoted_edge`) se nunca pôde cotar em toda a janela. `never_quoted_edge` vale quando o midpoint ficou a janela inteira fora da faixa de `--min-edge-price`, decidido no Windows em 22/12 por causa do `fear-greed`, que punha US$ 200 de capital parado no consolidado. Mercado com alguma execução continua elegível, para o prejuízo não sumir do consolidado.
- **Post-only.** Ordem que cruzaria ao chegar é rejeitada como post-only. Motivo: só fazemos mercado passivo.
- **Execuções.** Snapshot que cruza a nossa ordem executa todo o restante. Trade no nosso preço executa `queue_capture_ratio * tamanho`. Trade além do nosso preço executa 100% do tamanho do trade. Cancelamento e trade no mesmo ms: o trade executa contra nós. Depois de uma queda, se o mercado volta além da nossa ordem, execução total. Uma ordem em trânsito durante a queda não é cancelada e continua exposta, quando ativa durante a queda fica `live` e congelada. Motivo: modelo conservador sem posição na fila conhecida, e a latência não salva de trade no mesmo ms.
- **Taxas.** Taxa de maker 0, rebates ignorados.
- **PnL e veredito de risco.** `net = reward + realized + mtm`. `liquidation_pnl_usd` usa os níveis visíveis do livro. O veredito usa o pior entre `net` e `net_liquidation`. Seleção adversa de 30 s e 60 s é medida contra o mid imediatamente antes da execução. Markout contra o preço de execução aparece separado. Nenhum dos dois entra no `net`. Motivo: conservadorismo e não contar a mesma coisa duas vezes.
- **Kill switch.** Drawdown de 10% sem contar reward. Cancela tudo e nunca mais cota. Motivo: limite de risco não depende de reward.
- **Estresse.** Latência 2x, concorrência 2x, captura de fila pela metade em um cenário e dobrada no outro (até 1.0). O pior é reportado. Motivo: incerteza sobre fila e concorrência.
- **Veredito.** Menos de 12 h observadas: `insufficient_data`. `no_go` com `worst_net <= 0`, kill switch no mercado ou mercado inelegível. `go` exige 72 h ou mais, estresse rodado e com pior net positivo, mais da metade dos dias UTC observados positivos, 0.5% ou mais do capital por dia, reward de 1 USD por dia ou mais, sem profundidade curta na liquidação e sem kill switch no estresse. O resto é `marginal`. Na linha consolidada, kill switch em um mercado bloqueia `go` e não força `no_go`. Mercados inelegíveis ficam fora da soma e do capital. Motivo: filtro conservador, 72 h reduz ruído, um mercado ruim não derruba o total, mas bloqueia o `go`.
- **Padrões.** `--spread-fraction` 0.5, `--requote-ticks` 1, `--max-inventory-pct` 0.5, `--inventory-skew` 0.5, `--min-edge-price` 0.05, `--end-buffer-hours` 24, `--latency-ms` 500, `--queue-capture-ratio` 0.25, `--capital` 200 e `--max-drawdown-pct` 0.10. Sem `--hours`, usa todos os dados gravados.
- **Fatia da recompensa.** O `simulate` calcula a fatia a cada instante e soma no tempo. O `report` usa a concorrência média. Com concorrência que oscila, o `simulate` dá mais. Exemplo real, `will-spider-man`, 22/12: fatia média 0,281 no `simulate` contra 0,115 no `report`, porque a concorrência ficou abaixo de 100 em 58% do tempo e entre 400 e 800 em 35%. Motivo para manter: a Polymarket paga por amostra de minuto, então a média das fatias é o método mais fiel. O estresse com concorrência 2x cobre parte do risco. Decidido no Windows em 22/12, não "corrigir" para a concorrência média.
- **Limite conhecido.** Posição na fila e reação do mercado são desconhecidas. O simulador serve para descartar mercados ruins, não para provar lucro.

## 6. Pontos da revisão descartados de propósito

Para ninguém "consertar" de novo:

- (a) O piso de 0.5% ao dia e o `no_go` valem só para o cenário base. Estresse negativo gera `marginal`, não `no_go`.
- (b) Trades que chegam durante um resync com a sessão conectada executam ordens congeladas.
- (c) O dedupe de trade exige `transaction_hash` e ignora o lado. Sem hash, o trade não é deduplicado. O mesmo hash nos dois tokens, com mesmo tamanho e preço normalizado, conta uma vez só.
- (d) Não usar uma única transação longa de leitura. Ela faria o `-wal` crescer no PC que grava. O replay usa consultas paginadas.
- (e) `_iter_paged` usa um único limite inferior e um único superior em `ts_ms`. Repetir o limite inicial nas páginas seguintes deixa a leitura quadrática (2 milhões de linhas: 23,5 s contra 0,45 s).

## 7. Semântica do gravador que afeta o replay

- **Snapshots (`book_snapshots`).** Motivos: `sync`, `mid` (mudança de melhor bid ou ask, salvo na hora), `depth` (no máximo um por `snapshot_interval_sec`) e `heartbeat` (30 s sem mudança). Só grava com sessão conectada, livro sincronizado e não cruzado. Guarda só os 5 melhores níveis de cada lado.
- **Tokens.** Por padrão só snapshot YES (`record_both_tokens` False). Trades são gravados para YES e NO.
- **Eventos (`feed_events`).** `connected`, `disconnected`, `resync_requested`, `resynced`, `tick_size_change` (detail com o novo tick) e `market_resolved` (`asset_id` do token vencedor). O `disconnected` usa o horário da última mensagem recebida como `ts_ms` e traz detail `stale`, `stopped`, `frozen`, `closed`, `closed:<codigo>:<motivo>`, `error:<Tipo>` e outros de erro (`resync_error`, `audit_error`, `reader_error:<Tipo>`, `recv_error:<Tipo>`, `ping_failed`, `ping_stopped`). Um snapshot `sync` pode chegar antes do evento `resynced`. O replay aceita snapshot `sync` ou depois de `resynced` para sair do estado de sincronização.
- **Sessão.** Crash deixa `ended_ms` NULL. `last_seen_ms` é atualizado a cada 5 s. Parada normal grava `ended_ms`. O replay usa `COALESCE(ended_ms, last_seen_ms)` no fim de sessão da janela.
- **Rewards.** `reward_rates` ganha linha no início da sessão e a cada atualização horária (`rewards_refresh_sec` 3600), quando a busca funciona. Mercado que sai das rewards recebe `reward_daily_usd` 0.
- **Índices.** `book_snapshots` não tem índice em `condition_id`. As consultas usam `asset_id` pelo índice `ix_snapshots(asset_id, ts_ms)`. `trades`, `reward_rates` e `feed_events` têm índices próprios.
- **Unidades.** Tamanhos em cotas. Spreads e distâncias em unidades de preço. Tempos em milissegundos da época UTC. `top_bids` e `top_asks` são JSON `[preco, tamanho]`, com tamanhos em cotas.

## 8. Próximos passos

1. Rodar `uv run pytest` e `uv run ruff check .` no Windows.
2. Rodar `simulate --stress` no banco real, ou em uma cópia consistente.
3. Conferir se os números fazem sentido: `observed_hours` e uptime contra o comando `report`, `fills_count`, reward contra a estimativa de reward do `report`.
4. Corrigir o que os dados reais mostrarem.
5. Abrir o PR para `main`.

A Fase 3 (ordens reais) não foi discutida nem aprovada. Não comece sem nova aprovação.

## 9. Prompt para colar na nova sessão

```text
Leia docs/handoff-fase-2.md, README.md e docs/contracts.md.
Siga as regras da seção 2.
Comece no passo 1 da seção 8.
Não toque no gravador em execução.
Relate os resultados antes de mudar código.
```
