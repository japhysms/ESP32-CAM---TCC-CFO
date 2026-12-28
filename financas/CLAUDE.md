# Minhas Finanças: contexto do projeto

Este arquivo é a memória do projeto: visão, decisões, arquitetura, integrações, aprendizados e roteiro. Leia antes de mexer no código e atualize quando algo importante mudar.

---

## 1. Visão

Sistema pessoal para **acompanhar todo o fluxo de dinheiro** (contas, cartões, investimentos, financiamento imobiliário e consórcios) com **o máximo de automação e o mínimo de digitação**.

O dono do sistema tem:
- contas e cartões em bancos brasileiros (Nubank, Itaú, BB, Inter…);
- carteira de investimentos (ações, FIIs, ETFs, Tesouro, renda fixa, cripto);
- **financiamento imobiliário na Caixa** (SAC ou Price) e quer quitá-lo mais rápido;
- **dois consórcios** e quer acelerar a contemplação.

Referências visuais que inspiraram a interface:
1. Painel com "Boa tarde, Nome!", cartões de resultado, receitas, despesas e saldo em conta, **calendário de calor "Saídas por dia"** e **rosca "Por tags"** com alternância Despesas/Receitas.
2. App estilo "Mobills/Organizze": saldo geral com o olho de esconder, **Minhas contas** com logo do banco, **Cartões de crédito** com disponível e fatura atual, acesso rápido (despesa/receita/transferência), **Primeiros passos** com barra de progresso, **Metas do mês** e **Equilíbrio financeiro** (gastos essenciais × não essenciais), navegação inferior no celular com botão ＋ central.

## 2. Princípios (não negociáveis)

- **Português do Brasil** em toda a interface; formatos `R$ 1.234,56` e `dd/mm/aaaa`.
- **Automatizar tudo que der.** O usuário pediu explicitamente para "depender o mínimo do usuário". Toda nova função deve se perguntar: dá para preencher sozinho?
- **Privacidade.** Os dados ficam no aparelho. Nada sai sem criptografia, exceto tickers ao buscar cotações e chamadas públicas (Banco Central).
- **Nunca prever mercado.** Análises mostram **fatos e simulações** (× CDI, concentração, máximas e mínimas, impostos) com aviso de que **não é recomendação de investimento**. A decisão é do usuário.
- **Honestidade nos números.** Quando algo é estimativa (TR não prevista, seguros fixos, lance calculado sobre a carta), a tela diz.
- **Sem build e sem dependências.** HTML, CSS e JS puros: abrir o `index.html` funciona, inclusive via `file://`. Sem frameworks e sem CDNs.
- **Visual limpo**, tema claro/escuro automático, **funcionar bem no celular** (390 px).
- **Funções novas não podem quebrar as antigas.** Rode os testes (seção 9) antes de cada commit.

## 3. Arquitetura

```
index.html     estrutura, abas, modal, barra inferior do celular
styles.css     visual (tokens :root, dark mode, responsivo)
importers.js   leitores de OFX, CSV bancário e CSV de operações (B3/corretora)
sync.js        sincronização criptografada via GitHub Gist
app.js         estado, cálculos, telas, ações, automações
exemplos/      arquivos de teste para importação
```

- **Renderização:** `render()` monta a view ativa via `innerHTML` (`VIEWS = { overview, transactions, investments, debts, import, settings }`). Subtelas ficam em `ui.sim` (simulador de amortização), `ui.cons` (estratégia de contemplação) e `ui.analysis` (análise da carteira).
- **Eventos:** delegação global por atributos.
  - `data-action="nome"` para cliques, tratados no objeto `actions`;
  - `data-change="chave"` para selects e inputs no evento change;
  - `data-input` para digitação;
  - `data-drop` para arrastar arquivos.
- **Modal:** `openModal(título, html, onSubmit, { submitLabel, onOpen, noSubmit })` usa um único `<dialog>`. O submit chama `save()` e `render()`.
- **`safeRender()`:** não re-renderiza enquanto o usuário digita ou com o modal aberto (atualizações automáticas usam esta).

### Chaves no localStorage
| Chave | Conteúdo | Sincroniza? |
|---|---|---|
| `minhas-financas.v1` | estado principal (abaixo) | ✅ |
| `minhas-financas.prefs` | esconder valores, primeiros passos dispensados | ❌ por aparelho |
| `minhas-financas.sync` | token do GitHub, senha, id do Gist, últimas versões | ❌ por aparelho |
| `minhas-financas.quotes` | cache de cotações (ticker e `TD:código`) | ❌ por aparelho |
| `minhas-financas.market` | CDI e IPCA 12m do Banco Central | ❌ por aparelho |
| `minhas-financas.backup-conflito` | versão descartada em conflito de sincronização | ❌ |

### Modelo de dados (`state`)
```js
{
  version, meta: { updatedAt },                 // updatedAt muda a cada save() → base da sincronização
  settings: { name, brapiToken, cdi },          // cdi = valor manual opcional
  accounts: [{ id, name, type: 'corrente'|'cartao'|'corretora', initialBalance, limit, color, bank, logo }],
  tags: [{ name, color, icon, group: 'essencial'|'livre'|'investimento'|'', exclude }],
  rules: [{ id, pattern: 'a|b|c', tag, sign: 'any'|'in'|'out' }],   // primeira que casar vence
  recurring: [{ id, description, amount, day, tag, accountId, startMonth, endMonth, generated: ['AAAA-MM'], debtId? }],
  budgets: { [tag]: limiteMensal },
  transactions: [{ id, date, description, amount /* + receita, − despesa */, tag, accountId, source, externalId, ignore }],
  investments: {
    assets: [{ id, ticker, class, currentPrice, priceUpdatedAt, high52, low52, quoteId, manualValue,
               indexer: ''|'cdi'|'pre'|'ipca', idxRate, tdSymbol, tdQty, tdPrice, tdPriceAt }],
    operations: [{ id, assetId, date, type: 'compra'|'venda'|'provento', qty, price, fees }],
    history: { 'AAAA-MM': valorDaCarteira }, targets: { [classe]: % }, quotesAt,
  },
  debts: [ // financiamentos e consórcios
    { id, kind: 'financiamento', name, institution, system: 'SAC'|'PRICE', principal, rate /* % a.a. efetiva */, term, fees,
      firstDue, assetValue, extras: [{ date, value, mode: 'prazo'|'parcela', bankBalance, bankInstallment, bankRemaining }],
      anchor: { ym, balance, installment, remaining }, plan: [{ value, every: 0|1|6|12|24, start, end, mode }], strategy: {…} },
    { id, kind: 'consorcio', name, institution, credit, term, adminFee, reserveFund, insurance, adjust, firstDue,
      paidOverride, contemplated, contemplatedDate, bid, strategy: { members, day, draws, bids, history, bidBase, embMax, saved, saving, imovel, fgts } },
  ],
}
```
`normalizeState()` faz a migração de dados antigos. Ao adicionar um campo, dê um valor padrão lá.

## 4. O que já existe (por área)

**Visão geral:**
- primeiros passos, acesso rápido e indicadores (resultado, receitas, despesas, saldo);
- calendário "Saídas por dia" (clique leva às transações) e rosca por tag (clique filtra);
- minhas contas e cartões (disponível, fatura, ajustar saldos), com financiamentos e consórcios resumidos;
- metas do mês e equilíbrio financeiro 50/30/20;
- receitas × despesas em 6 meses, resumo dos investimentos e maiores gastos.

**Transações:**
- filtros por mês, dia, tag, conta e busca;
- tag editável na linha, ⚡ cria regra a partir da transação;
- aplicar regras às transações sem tag.

**Importar:**
- OFX (FITID), CSV de bancos e faturas (detecta colunas, número BR e encoding latin1);
- inversão automática de sinal em fatura de cartão;
- deduplicação por `externalId`, aviso de "possível duplicada" com lançamentos manuais e recorrentes, pré-visualização com tag sugerida;
- CSV de operações da B3 ("Negociação") ou da corretora.

**Investimentos:**
- carteira (preço médio, custo, valor, resultado, peso), alocação, aportes por mês, evolução;
- cotações automáticas;
- renda fixa e Tesouro por indexador (% CDI, prefixado, IPCA+) ou por PU de mercado;
- **análise da carteira:**
  - rebalanceamento por % alvo, inclusive só com aporte;
  - sinais por ativo (× CDI, concentração > 15%, 52 semanas, DY de FII × CDI líquido, prejuízo compensável);
  - simulador de venda ou troca com IR.

**Financiamentos (SAC/Price):**
- saldo devedor, parcelas, juros a pagar, quitação, gráfico e tabela;
- amortizações realizadas, com números do banco que recalculam a tabela;
- "Atualizar pelos dados do banco" (âncora: saldo, parcela, parcelas restantes);
- economia já obtida.

**Simulador de amortização:**
- plano com itens únicos ou recorrentes (mensal, 13º, FGTS a cada 24 meses);
- comparação hoje × plano, gráficos de saldo e de parcela, tabela ano a ano;
- **"✔ Realizei"** concretiza um item do plano;
- **estratégias:**
  - amortizar × investir (CDI líquido de IR);
  - reserva de emergência (6 meses);
  - meta de quitação (busca binária do valor mensal);
  - FGTS;
  - comparação de 3 ou 4 estratégias com 🏆.

**Consórcios:**
- parcela com taxa de administração, fundo de reserva, seguro e reajuste anual;
- contemplação, simulador de lance (inclusive embutido);
- **estratégia de contemplação:**
  - chance por sorteio, na próxima assembleia e em 12 meses;
  - análise dos lances vencedores (mediana, tendência, recomendado = percentil 75 + 1 ponto);
  - poder de lance (guardado + embutido + FGTS) e plano para chegar lá, rendendo a 85% do CDI;
  - checklist de ações.

**Configurações:**
- perfil e token da brapi, sincronização;
- contas (banco/ícone, imagem própria, limite), regras (ordem de prioridade), recorrentes, tags (ícone, cor, grupo 50/30/20, fora dos totais);
- backup JSON, dados de exemplo, apagar tudo.

**Geral:**
- 👁 esconder valores;
- navegação inferior no celular (Início, Transações, ＋, Investir, ☰ Mais);
- selos de bancos (cor e sigla, **não** os logotipos oficiais, que são marcas registradas).

## 5. Integrações e conexões

| Serviço | Uso | Endpoint / detalhe | Observações |
|---|---|---|---|
| **brapi.dev** | cotações B3, máxima e mínima de 52 semanas | `GET /api/quote/{TICKER}?token=` → `results[0].regularMarketPrice`, `fiftyTwoWeekHigh/Low` | precisa de **token gratuito**; sem ele, só ativos de teste |
| **brapi.dev** | PU do Tesouro | `GET /api/v2/treasury/indicators?symbols=tesouro-ipca-15052035,...` (até 20) | ⚠️ formato da resposta **não confirmado** (o leitor aceita vários nomes de campo); histórico exige plano Pro |
| **CoinGecko** | cripto em BRL | `GET /api/v3/simple/price?ids=bitcoin&vs_currencies=brl` | sem token; `quoteId` mapeia BTC→bitcoin |
| **Banco Central (SGS)** | CDI, IPCA | `api.bcb.gov.br/dados/serie/bcdata.sgs.{código}/dados/ultimos/1?formato=json` | 4389 = CDI % a.a., 13522 = IPCA 12m; **226 = TR** (ainda não usada); 432 = Selic, 433 = IPCA mensal |
| **GitHub Gist** | sincronização | Gist secreto `minhas-financas.json`, descrição fixa para achar | token com **apenas** o escopo `gist`; PBKDF2 (250 mil) + AES-256-GCM + gzip; vence o último a escrever, a versão perdedora vira backup |

Regras de automação:
- **Cotações:** ao abrir o app, a cada 20 minutos (B3 só no pregão, das 10h às 18h em dias úteis; cripto 24h) e ao voltar para a aba.
- **Preços não marcam o estado como alterado** (`persist()` em vez de `save()`) e vão para o cache local, para **não brigar com a sincronização**. Lançamentos sempre vencem.

## 6. Conhecimento de domínio (resumo da pesquisa)

- **Amortização:** reduzir o **prazo** economiza mais juros; reduzir a **parcela** alivia o orçamento.
- **FGTS na amortização:** a cada **24 meses** desde o último uso, pedido pelo app Habitação Caixa ou App FGTS. O FGTS rende pouco (≈3% a.a. + TR), então usá-lo quase sempre compensa.
- **Amortizar × investir:** compare o custo do financiamento (juros + TR) com o **rendimento líquido de IR**. Considere liquidez e reserva de emergência (6 meses de despesas).
- **TR:** a Caixa corrige o saldo pela TR, que o app ainda não prevê. Por isso existe a "Atualizar pelos dados do banco".
- **Consórcio:**
  - **lance livre**: maior oferta vence;
  - **lance fixo**: % definido pela administradora, sorteado entre quem oferta;
  - **embutido**: sai da própria carta e reduz o crédito liberado;
  - combinações costumam ser permitidas;
  - ofertar todo mês não custa nada se não vencer;
  - o histórico de lances vencedores se pede à administradora;
  - no consórcio de imóvel, o FGTS pode compor o lance (confirmar regras).
- **IR na venda (pessoa física):**
  - ações: 15%, isentas se as vendas do mês somarem até **R$ 20 mil**;
  - day trade: 20%, sem isenção;
  - FIIs: **20%** sem isenção (rendimentos mensais isentos);
  - ETFs e BDRs: 15% sem isenção;
  - cripto: isenta até **R$ 35 mil** de vendas no mês;
  - DARF código 6015 até o último dia útil do mês seguinte;
  - prejuízo compensa ganhos da mesma categoria.
  - Sempre recomendar confirmar com a Receita ou um contador.
- **API da Área do Investidor B3:** só é vendida para instituições, não para pessoa física. Caminho para o usuário: exportar o CSV de Negociação.
- **Push no iOS:** só com o PWA instalado na tela inicial (iOS 16.4+).

## 7. Roteiro (backlog priorizado)

Legenda de esforço: 🟢 baixo · 🟡 médio · 🔴 alto. ⭐ = recomendado como próximo.

**Organização e inteligência (sem servidor)**
1. ⭐🟢 **Aprendizado de categorias:** ao corrigir uma tag, criar a regra sozinho e sugerir pelo histórico do estabelecimento.
2. ⭐🟢 **Evolução do patrimônio líquido:** foto mensal de contas + investimentos + bens − dívidas, com gráfico.
3. ⭐🟢 **Fechamento do mês:** resumo automático com destaques ("+30% em Alimentação", metas batidas).
4. ⭐🟢 **Objetivos e reserva de emergência:** metas com prazo e progresso (a checagem de 6 meses já existe no simulador).
5. ⭐🟡 **Previsão de caixa ("quanto posso gastar até o fim do mês")**, somando recorrentes, parcelas, faturas e consórcios.
6. ⭐🟡 **Calendário de vencimentos e alertas:** faturas, parcelas, assembleias, FGTS liberado, DARF; exportar `.ics` para o Google Agenda.
7. 🟢 **TR automática** (SGS 226) no financiamento.
8. 🟡 **Imposto de renda dos investimentos:** DARF mensal, prejuízo acumulado, relatório anual (bens e direitos, rendimentos isentos).

**Plataforma e qualidade**
9. ⭐🟡 **PWA instalável:** `manifest.json`, service worker offline, ícone, notificações.
10. ⭐🟢 **Hospedagem no Cloudflare Pages:** link próprio e repositório privado, grátis. O GitHub Pages gratuito exige repositório público.
11. 🟢 **Testes automáticos no GitHub Actions** (Playwright, seção 9) e quebrar `app.js` em módulos sem exigir build.
12. 🟡 **Bloqueio com PIN ou biometria (WebAuthn)** e criptografia também do armazenamento local.
13. 🟡 **Sincronização mais fina:** juntar alterações transação por transação em vez de "vence o último".

**Automação de entrada (exige servidor ou serviço externo)**
14. 🟡 **Open Finance via Meu Pluggy:** o próprio usuário conecta os bancos; precisa de um backend mínimo (ex.: Cloudflare Worker) para guardar a chave. O plano gratuito para uso pessoal **não está claro**: validar com um teste antes de construir.
15. 🟡 **Notificações viram lançamentos:** iPhone pela automação "Transação" da Carteira no app Atalhos (falha ao pagar com Apple Watch); Android pelo MacroDroid. Os dois mandam para uma "caixa de entrada" do app.
16. 🔴 **Bot no Telegram** (texto, áudio ou foto do comprovante) com IA para extrair e categorizar.

**Descartado:** API da B3 para pessoa física (indisponível).

**Pendências do usuário:** criar o token gratuito da brapi.dev e colar em Configurações; validar as APIs de verdade, que só foram testadas com respostas simuladas.

## 8. Decisões tomadas (e por quê)

- **App estático + localStorage + Gist**, em vez de backend com banco: zero custo, zero servidor, privacidade. O custo é a sincronização no nível do documento inteiro.
- **Selos de banco com cor e sigla**, não logotipos (marcas registradas). O usuário pode enviar a própria imagem, redimensionada para 96 px, que sincroniza junto.
- **Lance recomendado = percentil 75 + 1 ponto** dos vencedores recentes: simples, explicável, ajustável.
- **Renda fixa: quantidade = R$ aplicado e preço = 1**, com valor por indexador. O Tesouro pode usar o PU de mercado × quantidade de títulos, que tem prioridade.
- **Recorrente ligado a dívida** (`debtId`) calcula o valor da parcela do mês pela tabela e **não cria lançamentos retroativos**: começa na próxima parcela.
- **Amortização na mesma data da parcela** entra **antes** da parcela daquele mês.

## 9. Como testar

Não há suíte comitada ainda (item 11 do roteiro). Os testes desta fase foram roteiros Playwright, com o Chromium já instalado no ambiente, que:
- carregam `file://…/index.html`, clicam em **Carregar dados de exemplo** e percorrem todas as abas em desktop (1360 px) e celular (390 px);
- simulam a **API do GitHub Gist** em memória com dois contextos de navegador (PC e celular): conectar, senha errada, despesa no celular chega ao PC, exclusão no PC chega ao celular, conflito;
- simulam **brapi, CoinGecko e BCB** com `context.route(...)`, porque a rede da sessão bloqueia essas APIs;
- conferem a matemática:

| Caso | Valor esperado |
|---|---|
| Price: R$ 100 mil, 1% a.m., 120 meses | parcela R$ 1.434,71 |
| SAC: R$ 120 mil, 1% a.m., 120 meses | 1ª parcela R$ 2.200,00, última R$ 1.010,00 |
| Consórcio: R$ 100 mil, adm. 15% + fundo 2%, 100 meses | parcela R$ 1.170,00 |
| Dados do banco: SAC, saldo R$ 100 mil, parcela informada R$ 2.000 | amortização de R$ 1.000 |

- exigem **zero erros de JavaScript** no console (falhas de rede para APIs bloqueadas são esperadas).

## 10. Histórico

- 2026-11: criado na pasta `financas/` do repositório `japhysms/ESP32-CAM---TCC-CFO` (branch `claude/financial-tracking-system-4ymcyw`). Evolução: painel → importação e regras → investimentos → contas, metas e 50/30/20 → sincronização → ícones → financiamentos e consórcios → simulador de amortização → realizar amortizações com dados do banco → estratégias de quitação e de contemplação → automação de cotações, renda fixa e Tesouro → análise da carteira.
- 2026-12: decisão de virar projeto próprio (repositório `japhysms/Dinheiro`, projeto "Minhas Finanças" no Claude Code).
