# polymarket-mm-research

> **Projeto arquivado.** Este repositório é o arquivo público de um experimento quantitativo de market making na Polymarket, feito entre 21/12/2026 e 26/12/2026. **Resultado final: NO_GO** nas duas estratégias testadas. O código fica publicado como referência e não recebe manutenção.

Experimento para medir, **somente em modo leitura e simulação em papel** (sem chave privada, sem assinatura de ordens e sem nenhuma ordem real), se existia edge sustentável em market making na Polymarket. Foram testadas duas abordagens:

1. **Fases 1 e 2 (21–23/12/2026):** market making passivo para capturar **Liquidity Rewards**, com scanner de mercados premiados, gravador L2 por WebSocket e simulador offline.
2. **Fase 3 (23–26/12/2026):** pivô para **market making em torno de um preço justo externo**, calculado com spot da Binance e volatilidade implícita da Deribit, nos mercados BTC/ETH/SOL "Above $K".

As duas reprovaram. O restante deste documento descreve o método, os números medidos e as lições.

## Resumo dos resultados

| Etapa | Janela | Resultado principal | Veredito |
| - | - | - | - |
| Fases 1 e 2: reward farming passivo | 10,27 h; ~22 h (cesta de 18 mercados); backtest de 23,7 h | Líquido **-US$ 66,74** (stress -US$ 131,34) em 10,27 h; **-US$ 53,93** (stress -US$ 129,70) em ~22 h; Spearman **0,287** entre metades da amostra | **NO_GO** |
| Fase 3: oráculo externo | 72,002 h, 13,93 milhões de snapshots | Melhor cenário (sem hedge, h = 1,0c, 100 ms): **-US$ 110,63**; 5 de 6 critérios do scorecard falharam | **NO_GO** |

![Scorecard GO/NO_GO e PnL por cenário da Fase 3](docs/images/fase-3-scorecard-cenarios.png)

## Contexto e objetivo

A pergunta era se um participante pequeno, cotando de forma passiva, conseguia lucro líquido consistente na Polymarket depois de seleção adversa, custo de liquidar inventário e latência realista. Todo o trabalho foi feito com dados públicos:

- leitura das APIs públicas Gamma e CLOB e do WebSocket de mercado da Polymarket;
- feeds públicos da Binance (spot) e da Deribit (IV de opções) na Fase 3;
- simulação offline sobre o livro gravado em SQLite.

Nenhuma chave privada foi usada e nenhuma ordem foi enviada. Os valores em US$ abaixo são **PnL simulado**, não dinheiro real.

---

## Fases 1 e 2: market making passivo para Liquidity Rewards (21–23/12/2026)

### O que foi construído

- **Scanner** de mercados com recompensa de liquidez, com ranking Top N. Filtros padrão do Top N: liquidez concorrente dentro da faixa de incentivo (`competing_usd > 0`), spread atual de no máximo 1x `max_incentive_spread` e volume de 24 h de pelo menos US$ 500.
- **Gravador L2** pelo WebSocket de mercado, com snapshots do livro (Top 20 mercados por padrão), trades e taxas de recompensa, gravados em SQLite.
- **Relatório** de estimativa de recompensa e risco (saltos de preço) e **painel web local** somente leitura.
- **Simulador offline (Fase 2)** que reproduz o livro gravado: posição na fila desconhecida modelada por `queue_capture_ratio`, latência de ordem e cancelamento, skew de inventário, kill switch por drawdown e cenários de stress (latência dobrada, concorrência dobrada, captura de fila alterada).

### Resultados

| Execução | Recompensas | Seleção adversa (30 s) | PnL líquido | PnL líquido (stress) |
| - | - | - | - | - |
| 10,27 h | — | — | **-US$ 66,74** | **-US$ 131,34** |
| ~22,1 h, cesta de 18 mercados (US$ 200 cada) | +US$ 49,07 | -US$ 144,55 | **-US$ 53,93** | **-US$ 129,70** |

No backtest de 23,7 h:

- a correlação de Spearman entre o ranking de mercados da primeira metade e o da segunda metade foi **0,287**, ou seja, escolher mercados pelo desempenho passado quase não previa o desempenho futuro;
- os 5 mercados "limpos" da primeira metade renderam **+US$ 5,53** e depois **-US$ 0,31** na segunda metade, com os pools de recompensa caindo cerca de 31%;
- as perdas eram assimétricas: poucos fills tóxicos (seleção adversa) apagavam a recompensa acumulada de muitas horas.

![Backtest de reward farming passivo, 22,1 h](docs/images/fase-2-backtest-reward-farming.png)

![Saída do simulador offline da Fase 2, 22,1 h de livro L2](docs/images/fase-2-simulador-terminal.png)

**Veredito das Fases 1 e 2: NO_GO** para reward farming cego. A recompensa recebida (+US$ 49,07 em ~22 h) foi bem menor que a perda por seleção adversa (-US$ 144,55), e o stress piorou o resultado.

---

## Fase 3: oráculo externo em BTC/ETH/SOL "Above $K" (23–26/12/2026)

### Hipótese

Os mercados "Bitcoin/Ethereum/Solana above $K on <data>" são digitais europeus, resolvidos pelo close do candle de 1 minuto da Binance que fecha às 12:00 ET, com taxa de maker 0. Se o preço justo calculado a partir da Binance e da Deribit se movesse **antes** do livro da Polymarket, um market maker poderia reposicionar as cotações antes de ser executado por fluxo informado.

### Preço justo

Com taxa zero, `S` o mid do spot da Binance, `K` o strike, `sigma` a vol anualizada e `T` o tempo até o vencimento:

`d2 = (ln(S/K) - 0,5 · sigma² · T) / (sigma · √T)`, `p_fair = N(d2)`

- `sigma` vem da superfície de IV da Deribit (interpolação linear da variância total no tempo, smile linear em log-moneyness). Sem superfície válida, usa vol realizada EWMA dos candles de 1 minuto.
- Com menos de 60 s para o vencimento, usa a distribuição do close do candle em curso.
- As cotações ficam em torno de `p_fair`, a uma distância `h` (half-spread), com skew de inventário.

### Simulação

- Capital simulado de **US$ 200 por mercado**; `max_inventory_usd = capital / 3` e `order_notional_usd = max_inventory_usd / 2`.
- Latências de **100 ms** e **15 ms** para postar e cancelar; half-spreads `h` de **0,5c, 1,0c, 2,0c e 3,0c**.
- Fila conservadora: trade no preço exato só executa depois de consumir a fila à frente; trade que atravessa o preço executa limitado ao tamanho do trade. Sem impacto de mercado.
- Cenário com hedge: delta hedge hipotético no perpétuo da Binance, com taxa de taker de 0,05%.

### Coleta

| Item | Valor |
| - | - |
| Início | 23/12/2026 16:58 UTC |
| Fim | 26/12/2026 16:58 UTC |
| Duração | **72,002 horas** |
| Snapshots | **13,93 milhões** |
| Banco SQLite | **10,31 GiB** |
| Lacunas | 2 micro-lacunas (5 min em 24/12 e 1 min em 26/12) |

### Resultados (US$ 200 por mercado)

**Melhor cenário: sem hedge, `h = 1,0c`, 100 ms**

| Componente | Valor |
| - | - |
| Spread capturado | +US$ 1.053,34 |
| Marcado a preço justo | +US$ 168,14 |
| Liquidação do inventário aberto (38 mercados) | -US$ 278,78 |
| Seleção adversa em 30 s | -US$ 117,32 |
| **PnL líquido** | **-US$ 110,63** (~-US$ 36,88/dia) |
| Fills | 3.572 |
| Volume | US$ 40.334 |
| Drawdown máximo estimado (série de 15 min) | -US$ 1.657,08 |

O spread capturado foi positivo, mas foi consumido pela liquidação do inventário aberto e pela seleção adversa.

**Outros cenários**

| Cenário | PnL líquido | Por dia | Fills |
| - | - | - | - |
| Sem hedge, h = 1,0c, 100 ms | **-US$ 110,63** | ~-US$ 36,88 | 3.572 |
| Sem hedge, h = 1,0c, 15 ms | **-US$ 51,08** | ~-US$ 17,03 | 3.600 |
| Com hedge, h = 1,0c, 100 ms | **-US$ 5.967,07** | ~-US$ 1.988,96 | — |
| Com hedge, h = 3,0c (menos pior com hedge) | **-US$ 2.399,43** | — | — |

No cenário com hedge a 100 ms e h = 1,0c, o hedge sozinho perdeu **-US$ 5.856,44**. Reduzir a latência de 100 ms para 15 ms melhorou o resultado, mas não o tornou positivo.

**Decomposição do melhor cenário (sem hedge, h = 1,0c, 100 ms)**

| Por ativo | PnL líquido |
| - | - |
| ETH | **+US$ 444,50** (puxado pela janela de 1 h a 6 h: +US$ 411,00 marcado) |
| BTC | **-US$ 68,67** |
| SOL | **-US$ 486,46** |

| Por prazo até o vencimento | PnL líquido |
| - | - |
| < 1 h | **+US$ 56,88** |
| 1 h – 6 h | **+US$ 470,27** |
| > 6 h | **-US$ 637,78** |

| Por dia UTC | PnL líquido (arredondado) |
| - | - |
| 23/12 | **+US$ 214** |
| 24/12 | **+US$ 1.106** |
| 25/12 | **-US$ 592** |
| 26/12 | **-US$ 838** |

![Decomposição do PnL da Fase 3 por ativo, prazo e dia](docs/images/fase-3-decomposicao-pnl.png)

ETH e a faixa de 1 h a 6 h foram positivos, mas o ganho não se repetiu nos outros ativos nem nos outros prazos, e os dois últimos dias viraram o acumulado para negativo.

### Scorecard GO/NO_GO

| # | Critério | Medido | Meta | Resultado |
| - | - | - | - | - |
| 1 | Lag de pico do oráculo sobre a Polymarket | **0,0 ms** | ≥ 300 ms | Falhou |
| 2 | Calibração (Brier do `p_fair` vs preço da Polymarket) | **+0,0001003 pior** que o preço da própria Polymarket | não pior | Falhou |
| 3 | Mercados com PnL positivo | **16/61 (26,2%)** | ≥ 60% | Falhou |
| 4 | Dias UTC com PnL positivo | **2/4** | ≥ 2/3 | Falhou |
| 5 | PnL líquido | **negativo** em todos os h testados (0,5c, 1,0c, 2,0c, 3,0c) | positivo | Falhou |
| 6 | Markout de 30 s por ação | **+0,00974** | ≥ 0 | Passou |

**Veredito da Fase 3: NO_GO** (5 de 6 critérios falharam).

---

## Lições aprendidas

- **Não havia vantagem de latência.** O lag de pico de 0,0 ms indica que o livro da Polymarket nesses mercados já se move junto com a Binance ou antes dela. A hipótese central da Fase 3 não se confirmou.
- **O modelo não foi melhor que o mercado.** O Brier do preço justo ficou ligeiramente pior que o do próprio preço da Polymarket, então o oráculo não trazia informação adicional útil para precificar.
- **Spread capturado não é lucro.** Na Fase 3 o spread capturado foi +US$ 1.053,34, mas liquidar o inventário aberto e a seleção adversa levaram o líquido a -US$ 110,63. Na Fase 2, a recompensa (+US$ 49,07) foi pequena perto da seleção adversa (-US$ 144,55).
- **Hedge não salvou.** O delta hedge simulado adicionou custo (o hedge sozinho perdeu US$ 5.856,44 no cenário de h = 1,0c a 100 ms) sem tornar o resultado positivo.
- **Latência menor ajudou, mas não bastou.** De 100 ms para 15 ms, o melhor cenário foi de -US$ 110,63 para -US$ 51,08, ainda negativo.
- **Resultados positivos isolados não são edge.** ETH, a janela de 1 h a 6 h e os dias 23 e 24/12 foram positivos, mas o agregado, a consistência entre mercados (26,2%) e entre dias (2/4) reprovaram.
- **Simulação é otimista em alguns pontos e pessimista em outros.** A posição real na fila é desconhecida e as ordens simuladas não alteram o livro gravado; o simulador serve para descartar estratégia ruim, não para provar lucro.

## Por que foi arquivado

As duas estratégias testadas deram PnL líquido simulado negativo e reprovaram nos critérios definidos antes do teste. Sem vantagem de latência e sem vantagem de calibração sobre o preço da própria Polymarket, não havia base para passar a ordens reais. O projeto foi encerrado e publicado como registro do experimento.

## Código

O código das três fases está incluído, sem os bancos de dados gravados (10,31 GiB na Fase 3) e sem logs locais.

| Caminho | Conteúdo |
| - | - |
| `src/polymarket_mm/scanner/` | Scanner de mercados premiados e descoberta dos mercados cripto "above" |
| `src/polymarket_mm/recorder/` | Gravador L2 da Polymarket e feeds da Binance e da Deribit |
| `src/polymarket_mm/simulator/` | Simulador offline da Fase 2 e simulador em torno do preço justo da Fase 3 |
| `src/polymarket_mm/oracle/` | Matemática do preço justo (digital e one-touch) e superfície de vol |
| `src/polymarket_mm/analytics/` | Relatórios, lead-lag, calibração, PnL e veredito |
| `src/polymarket_mm/dashboard/` | Painéis locais somente leitura (Fases 1/2 e painel ao vivo do oráculo) |
| `docs/usage.md` | Instruções de instalação e comandos |
| `docs/contracts.md` | Contratos das APIs públicas verificados |
| `docs/handoff-fase-2.md`, `docs/handoff-fase-3.md` | Notas técnicas de arquitetura, dados, fórmulas e regras de veredito |
| `docs/images/` | Gráficos e capturas dos resultados |
| `tests/` | Testes automatizados |

```bash
uv sync
uv run pytest
```

## Aviso

Conteúdo apenas educacional e de pesquisa. Não é recomendação de investimento. Resultados simulados não garantem resultados reais.
